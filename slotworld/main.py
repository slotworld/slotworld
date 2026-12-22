"""Entry point for training SlotWorld.

Usage:

    python main.py --config configs/sa-mujoco.py \\
        --recipe configs/paper/tpushing.yaml [--data_dir /path/to/data]

A recipe (configs/paper/*.yaml) selects the dataset and every model
hyper-parameter.  All of them are also exposed as CLI arguments; the
recipe's values take precedence, except for an explicit --data_dir on the
command line.  Checkpoints are written to
<save_dir>/<ckpt_dir_name>/ (output/slotworld_tpushing/ for the recipe
above).
"""

import argparse
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Optional

import torch as pt
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler

try:
    import wandb as _wandb
except ImportError:
    _wandb = None

# ---------------------------------------------------------------------------
# Path setup: slotworld/ first, so its packages (lib, modules, tools) win
# ---------------------------------------------------------------------------
_SA_DIR = pathlib.Path(__file__).resolve().parent
if str(_SA_DIR) in sys.path:
    sys.path.remove(str(_SA_DIR))
sys.path.insert(0, str(_SA_DIR))

from tools.utils import Config                             # noqa: E402
from tools.learn import SaveBestModel, append_log         # noqa: E402
from tools.runtime_tools import (                         # noqa: E402
    prepare_checkpoint_dir,
    save_recipe_into_ckpt_dir,
    seed_everything,
)
from tools.config_tools import (                          # noqa: E402
    apply_recipe_args_override,
    apply_recipe_override,
)

# ---------------------------------------------------------------------------
# Imports from slotworld/ (this package)
# ---------------------------------------------------------------------------
from modules import (                                     # noqa: E402
    SA,
    FrameEncoder,
    SlotAttention,
    BboxEmbedding,
    GaussianSlotInitializer,
    LearnedSlotInitializer,
    SegMaskEmbedding,
    SpatialBroadcastDecoder,
    SlotDynamicsTransformer,
    MLP,
    PositionEmbedding2d,
    SimpleCnn,
)
from lib import TotalLoss, train_epoch, eval_epoch        # noqa: E402
from lib.metrics import ReconstructionImageMetrics       # noqa: E402
from lib.mujoco_dataset import MuJoCoHDF5Dataset          # noqa: E402
from lib.langtable_h5_dataset import LanguageTableH5Dataset  # noqa: E402
from lib.distributed_window_sampler import DistributedWindowSampler  # noqa: E402


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def _spatial_pair(value, name: str) -> tuple[int, int]:
    """Normalize a scalar or ``[height, width]`` config value."""
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            pair = (int(value[0]), int(value[0]))
        elif len(value) == 2:
            pair = (int(value[0]), int(value[1]))
        else:
            raise ValueError(f"{name} must be a scalar or [height, width], got {value!r}")
    else:
        pair = (int(value), int(value))
    if min(pair) <= 0:
        raise ValueError(f"{name} dimensions must be positive, got {pair}")
    return pair


def build_model(args) -> SA:
    """Construct the SlotWorld model (class SA).

    ``args`` holds a recipe's ``args`` entries as attributes, or all parsed
    arguments of this file. Entries that are missing take the parser's
    defaults; unknown ones raise.
    """
    recipe_args = vars(args)
    args = build_parser().parse_args(["--config", ""])
    apply_recipe_args_override(args, recipe_args)

    slot_dim, num_slots, token_dim = args.slot_dim, args.num_slots, args.token_dim
    enc_channels, dec_channels = list(args.enc_channels), list(args.dec_channels)
    n_enc, n_dec = len(enc_channels), len(dec_channels)

    encoder = FrameEncoder(
        backbone=SimpleCnn(
            in_channel=3,
            channels=enc_channels,
            kernels=[5] * n_enc,
            strides=[2] + [1] * (n_enc - 1),   # 128 px frame -> 64x64 tokens
            transposes=[0] * n_enc,
        ),
        pos_embed=PositionEmbedding2d(enc_channels[-1]),
        project=MLP(enc_channels[-1], [token_dim * 2], token_dim, norm="pre"),
    )

    slot_attn = SlotAttention(
        num_iter=args.num_iter,
        qi_dim=slot_dim,
        kvi_dim=token_dim,
        qko_dim=slot_dim,
        vo_dim=slot_dim,
        num_head=args.slot_attn_heads,
    )

    # legacy_rng_order: build the position embedding BEFORE the backbone (as
    # SpatialBroadcastDecoder arguments), the order the T-Pushing and Mug
    # Grasping models were trained with. The order sets both modules' random
    # initialisation; the default keeps the other order.
    decoder_pos_embed = PositionEmbedding2d(slot_dim) if args.legacy_rng_order else None
    decoder_backbone = SimpleCnn(
        in_channel=slot_dim,
        channels=dec_channels,
        kernels=[5] * n_dec,
        strides=[2] * n_dec,        # each stride-2 transpose doubles spatial res
        transposes=[1] * n_dec,
    )

    if decoder_pos_embed is None:
        decoder_pos_embed = PositionEmbedding2d(slot_dim)
    decoder = SpatialBroadcastDecoder(
        resolution=_spatial_pair(args.decoder_broadcast_size, "decoder_broadcast_size"),
        pos_embed=decoder_pos_embed,
        backbone=decoder_backbone,
        image_head=pt.nn.Conv2d(dec_channels[-1], 3, 1),
        alpha_head=pt.nn.Conv2d(dec_channels[-1], 1, 1),
        output_resolution=(
            None if args.decoder_output_size is None
            else _spatial_pair(args.decoder_output_size, "decoder_output_size")
        ),
    )

    dynamics = SlotDynamicsTransformer(
        slot_dim=slot_dim,
        d_model=args.dynamics_d_model or slot_dim,
        num_layers=args.dynamics_num_layers,
        num_heads=args.dynamics_num_heads,
        ffn_dim=args.dynamics_ffn_dim or slot_dim * 4,
        dropout=args.dynamics_dropout,
        max_history=args.dynamics_history_len,
        action_dim=args.action_dim,
        num_slots=num_slots,
    )

    return SA(
        encoder=encoder,
        slot_attn=slot_attn,
        decoder=decoder,
        dynamics=dynamics,
        # Only the learned initializer is used.  The other three are built so
        # that released checkpoints (which contain them) load strictly and the
        # parameter-init RNG stream is unchanged.
        initializer_bbox=BboxEmbedding(256, slot_dim),
        initializer_gaussian=GaussianSlotInitializer(num_slots, slot_dim),
        initializer_learned=LearnedSlotInitializer(num_slots, slot_dim),
        initializer_seg=SegMaskEmbedding(token_dim, slot_dim),
        dynamics_history_len=args.dynamics_history_len,
        dynamics_min_history_len=args.dynamics_min_history_len,
        dynamics_pred_len=args.dynamics_pred_len,
        slot_noise_scale=args.slot_noise_scale,
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def build_dataset(cfg, data_dir: str, dataset_type: str, split: str,
                  action_dim: int, skip_invalid_files: bool = False):
    """The ``"train"`` or ``"val"`` split of a dataset, with the settings of
    ``cfg.dataset_train`` or ``cfg.dataset_val``."""
    ds_cfg = cfg.dataset_train if split == "train" else cfg.dataset_val
    if dataset_type == "mujoco":
        return MuJoCoHDF5Dataset(
            data_dir=data_dir, split=split,
            seq_len=ds_cfg.seq_len,
            img_size=ds_cfg.img_size,
            camera_key=ds_cfg.camera_key,
            skip_idx=ds_cfg.skip_idx,
            action_primitive=ds_cfg.action_primitive,
            expected_action_dim=action_dim,
            skip_invalid_files=skip_invalid_files,
        )
    if dataset_type == "languagetable":
        return LanguageTableH5Dataset(
            data_dir=data_dir, split=split,
            seq_len=ds_cfg.seq_len,
            img_size=ds_cfg.img_size,
            crop_box=ds_cfg.get("crop_box"),
            window_stride=ds_cfg.get("window_stride", 1),
            include_last_window=ds_cfg.get("include_last_window", False),
            expected_action_dim=action_dim,
        )
    if dataset_type in ("lewm_pusht", "lewm_cube", "patch_policy"):
        from lib.lewm_pusht_dataset import LeWMPushTDataset
        return LeWMPushTDataset(
            data_dir=data_dir, split=split,
            seq_len=ds_cfg.seq_len,
            img_size=ds_cfg.img_size,
            frameskip=ds_cfg.frameskip,
            window_stride=ds_cfg.get("window_stride", 1),
            expected_action_dim=action_dim,
        )
    raise ValueError(f"Unknown dataset {dataset_type!r}")


def build_dataloaders(cfg, data_dir: str, dataset_type: str, action_dim: int,
                      rank: int = 0, world_size: int = 1):
    """Train and validation DataLoaders, and the train sampler (None: plain shuffling)."""
    import torch.utils.data as tud

    ds_train = build_dataset(cfg, data_dir, dataset_type, "train", action_dim)
    ds_val = build_dataset(cfg, data_dir, dataset_type, "val", action_dim)
    collate_fn = ds_train.collate_fn

    # Optional budgets for large datasets: a random part of the train split
    # per epoch, and a fixed subset of the validation split.
    val_samples = cfg.get("val_samples", 0)
    if 0 < val_samples < len(ds_val):
        generator = pt.Generator().manual_seed(42)
        indices = pt.randperm(len(ds_val), generator=generator)[:val_samples].tolist()
        ds_val = tud.Subset(ds_val, indices)
    epoch_samples = cfg.get("train_samples_per_epoch", 0)
    if epoch_samples and world_size > 1:
        train_sampler = DistributedWindowSampler(
            ds_train, epoch_samples, world_size, rank, seed=cfg.get("sampler_seed", 42))
    elif epoch_samples:
        train_sampler = tud.RandomSampler(ds_train, replacement=True, num_samples=epoch_samples)
    elif world_size > 1:
        train_sampler = DistributedSampler(ds_train, num_replicas=world_size, rank=rank, shuffle=True)
    else:
        train_sampler = None

    def loader(dataset, batch_size, num_workers, **kwargs):
        return tud.DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
            persistent_workers=cfg.persistent_workers and num_workers > 0,
            prefetch_factor=cfg.prefetch_factor if num_workers > 0 else None,
            pin_memory=True,
            **kwargs,
        )

    dl_train = loader(ds_train, cfg.batch_size_train, cfg.num_worker_train,
                      shuffle=(train_sampler is None), sampler=train_sampler)
    dl_val = loader(ds_val, cfg.batch_size_val, cfg.num_worker_val, shuffle=False)
    return dl_train, dl_val, train_sampler


# ---------------------------------------------------------------------------
# Batch → model adapter
# ---------------------------------------------------------------------------


class ModelAdapter(pt.nn.Module):
    """Wrap SA so it can be called with a raw batch dict.

    Handles:
    - Permuting video from channels-last (B, T, H, W, C) to channels-first.
    - Moving tensors to the target device.
    """

    def __init__(self, model: SA, device: str = "cuda"):
        super().__init__()
        self.model = model
        self.device = device

    def forward(self, batch: dict) -> dict:
        frames = batch["video"].to(self.device, non_blocking=True)
        # Datasets yield channels-last tensors; convert to channels-first
        if frames.ndim == 5 and frames.shape[-1] in (1, 2, 3):
            frames = frames.permute(0, 1, 4, 2, 3).contiguous()

        actions = None
        if "action" in batch:
            actions = batch["action"].to(self.device, non_blocking=True).float()

        return self.model(frames=frames, actions=actions)


# ---------------------------------------------------------------------------
# LR schedule helper
# ---------------------------------------------------------------------------


def _linear_cosine_lambda(warmup_steps: int, total_steps: int):
    """Linear warm-up followed by cosine annealing to zero."""
    def fn(step: int) -> float:
        budget = max(total_steps, 1)
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        t = (step - warmup_steps) / max(budget - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * t))
    return fn


def _distributed_mean_log(metrics: dict, device: str) -> dict:
    """Average scalar logs across DDP ranks while tolerating sparse metric keys."""

    if not (dist.is_available() and dist.is_initialized()):
        return metrics

    local = {}
    for key, value in metrics.items():
        local[str(key)] = float(value.item() if hasattr(value, "item") else value)

    world_size = dist.get_world_size()
    gathered_keys = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_keys, sorted(local.keys()))
    keys = sorted({key for rank_keys in gathered_keys for key in rank_keys})
    if not keys:
        return {}

    values = pt.zeros(len(keys), dtype=pt.float64, device=device)
    counts = pt.zeros(len(keys), dtype=pt.float64, device=device)
    for idx, key in enumerate(keys):
        if key in local:
            values[idx] = local[key]
            counts[idx] = 1.0

    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    counts.clamp_min_(1.0)
    return {key: float((values[idx] / counts[idx]).item()) for idx, key in enumerate(keys)}


def _ddp_sync_timeout_s() -> float:
    """Timeout for filesystem rendezvous points used around long rank-0 work."""

    raw = os.environ.get("SA_DDP_SYNC_TIMEOUT", "14400")
    try:
        return float(raw)
    except ValueError:
        return 14400.0


def _ddp_filesystem_rendezvous(
    root: pathlib.Path,
    token: Optional[str],
    tag: str,
    rank: int,
    world_size: int,
    timeout_s: Optional[float] = None,
) -> None:
    """Synchronize ranks without an outstanding NCCL collective.

    NCCL barriers are unsafe around long rank-0-only work such as validation,
    checkpointing on slow storage, or first-run LPIPS/VGG cache creation: the
    waiting ranks enter a one-scalar all-reduce and can hit NCCL's watchdog
    timeout.  This rendezvous uses the shared checkpoint directory instead, so
    no process has an active NCCL operation while another rank is busy.
    """

    if world_size <= 1:
        return
    if not token:
        raise RuntimeError("DDP filesystem rendezvous requires a sync token")

    timeout_s = _ddp_sync_timeout_s() if timeout_s is None else timeout_s
    safe_tag = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in tag)
    sync_dir = root / ".ddp_sync" / token / safe_tag
    sync_dir.mkdir(parents=True, exist_ok=True)
    (sync_dir / f"rank_{rank}.ready").write_text("ready\n", encoding="utf-8")

    deadline = time.monotonic() + timeout_s
    while True:
        missing = [
            r for r in range(world_size)
            if not (sync_dir / f"rank_{r}.ready").exists()
        ]
        if not missing:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for DDP ranks at sync '{tag}'. "
                f"Missing ranks: {missing}"
            )
        time.sleep(1.0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(args):
    # ---- DDP init (must happen before any CUDA operation) ----
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank       = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if args.ddp:
        dist.init_process_group(backend="nccl")
        pt.cuda.set_device(local_rank)
    else:
        local_rank = rank = 0
        world_size = 1
    is_main = (rank == 0)

    cfg = Config.fromfile(args.config)
    if args.recipe:
        # An explicit CLI --data_dir points the recipe at another copy of its data.
        cli_data_dir = args.data_dir
        apply_recipe_args_override(args, apply_recipe_override(cfg, args.recipe))
        args.data_dir = cli_data_dir or args.data_dir
    if is_main:
        print(args)

    # ---- wandb ---- (must be after recipe args are applied so wandb_project is set)
    _wb = None
    if is_main and args.wandb_project:
        if _wandb is None:
            raise RuntimeError(
                "wandb is not installed. Run `pip install wandb` or omit --wandb_project."
            )
        _wb = _wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            name=args.wandb_run_name or None,
            config=vars(args),
            resume="allow",
        )

    if not args.data_dir:
        raise ValueError("--data_dir is required (or set data_dir in recipe.yaml)")
    if not args.dataset:
        raise ValueError("--dataset is required (or set dataset in recipe.yaml)")

    seed_everything(args.seed)

    save_dir = pathlib.Path(args.save_dir)
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = prepare_checkpoint_dir(save_dir, args.ckpt_dir_name)
        save_recipe_into_ckpt_dir(args.recipe, ckpt_dir)
        _ckpt_broadcast = [str(ckpt_dir)]
    else:
        _ckpt_broadcast = [""]
    if args.ddp:
        dist.broadcast_object_list(_ckpt_broadcast, src=0)
    ckpt_dir = pathlib.Path(_ckpt_broadcast[0])
    if args.ddp:
        dist.barrier()  # Ensure rank 0 finishes directory setup before training starts
        _ddp_sync_broadcast = [
            f"{int(time.time() * 1000)}_{os.getpid()}" if is_main else ""
        ]
        dist.broadcast_object_list(_ddp_sync_broadcast, src=0)
        ddp_sync_token = _ddp_sync_broadcast[0]
    else:
        ddp_sync_token = None

    # ---- data ----
    dl_train, dl_val, train_sampler = build_dataloaders(
        cfg, args.data_dir, args.dataset, args.action_dim,
        rank=rank, world_size=world_size,
    )

    # ---- model ----
    sa_model = build_model(args).to(local_rank)
    if is_main:
        print(sa_model)
    adapter = ModelAdapter(sa_model, device=f"cuda:{local_rank}")
    model = DDP(adapter, device_ids=[local_rank], static_graph=True) if args.ddp else adapter
    model_to_save = model.module if args.ddp else model  # unwrapped ModelAdapter for checkpointing

    # ---- losses ----
    loss_fn = TotalLoss(
        recon_weight=args.recon_weight,
        consistency_weight=args.consistency_weight,
        recon_loss_type=args.recon_loss_type,
        lpips_weight=args.lpips_weight,
    ).to(f"cuda:{local_rank}")

    # ---- optimiser + schedule ----
    optimizer = pt.optim.AdamW(sa_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = pt.optim.lr_scheduler.LambdaLR(
        optimizer, _linear_cosine_lambda(args.warmup_steps, len(dl_train) * cfg.num_epoch)
    )

    # ---- resume from checkpoint (if requested) ----
    start_epoch = 0
    if args.resume:
        resume_path = ckpt_dir / "last.pth" if args.resume == "last" else pathlib.Path(args.resume)
        ckpt = pt.load(resume_path, map_location="cpu", weights_only=False)
        adapter.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        print(f"[ckpt] resumed from {resume_path} at epoch {start_epoch}")

    # ---- metrics ----
    val_metric_fn = None
    if is_main and args.val_image_metrics:
        # Building LPIPS constructs a VGG whose layers are randomly
        # initialised before the pretrained weights load. With
        # legacy_rng_order, fork the CPU RNG so that does not shift the
        # training shuffle, which is how the T-Pushing and Mug Grasping runs
        # drew their batches. Off by default so the other recipes keep their
        # data order.
        with pt.random.fork_rng(devices=[], enabled=args.legacy_rng_order):
            val_metric_fn = ReconstructionImageMetrics(
                metrics=args.val_image_metrics,
                target_key="video",
                lpips_module=loss_fn.recon.lpips,
            ).to(f"cuda:{local_rank}")
    if args.ddp:
        # The first run downloads the VGG weights here, which can outlast NCCL's timeout.
        _ddp_filesystem_rendezvous(
            root=ckpt_dir, token=ddp_sync_token, tag="setup",
            rank=rank, world_size=world_size,
        )

    # ---- logging / checkpointing (rank-0 only) ----
    log_file = ckpt_dir / "log.txt"
    last_ckpt_path = ckpt_dir / "last.pth"
    if is_main:
        save_best_loss = SaveBestModel(ckpt_dir / "best_loss")

    # ---- training loop ----
    _grad_norm_ema: Optional[float] = None  # persisted across epochs for stable spike detection
    for epoch in range(start_epoch, cfg.num_epoch):
        if args.ddp and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_log, _grad_norm_ema = train_epoch(
            epoch, model, dl_train, loss_fn, optimizer, scheduler,
            grad_norm_ema=_grad_norm_ema,
            grad_guard=args.grad_guard,
        )
        train_log = _distributed_mean_log(train_log, device=f"cuda:{local_rank}")

        if is_main:
            _lrs = scheduler.get_last_lr()
            train_summary = append_log(log_file, epoch, {**train_log, "lr": _lrs[0]})
            print(f"{'#' * 10} epoch {epoch:04d} {train_summary}")

            if _wb is not None:
                _wb.log(
                    {f"train/{k}": v for k, v in train_log.items()} |
                    {"train/lr": _lrs[0]},
                    step=epoch,
                )

            # Always save last checkpoint (full training state for seamless resume)
            pt.save(
                {
                    "model_state":     model_to_save.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "epoch":           epoch,
                },
                last_ckpt_path,
            )

            # Periodic checkpoint every K epochs (weights-only, for archival)
            if args.ckpt_every_k > 0 and (epoch + 1) % args.ckpt_every_k == 0:
                periodic_path = ckpt_dir / f"epoch_{epoch + 1:04d}.pth"
                pt.save({"model_state": model_to_save.state_dict(), "epoch": epoch}, periodic_path)
                print(f"[ckpt] periodic  → {periodic_path}")

        if args.ddp:
            _ddp_filesystem_rendezvous(
                root=ckpt_dir,
                token=ddp_sync_token,
                tag=f"epoch_{epoch:06d}_after_rank0_log",
                rank=rank,
                world_size=world_size,
            )

        if is_main and (epoch + 1) % cfg.val_num_epoch == 0:
            val_log = eval_epoch(epoch, model_to_save, dl_val, loss_fn, metric_fn=val_metric_fn)
            val_summary = append_log(log_file, f"{epoch}/val", val_log)
            save_best_loss.save(epoch, val_log["recon"] + val_log["consistency"], model_to_save)

            print(f"{' #' * 5} epoch {epoch:04d} {val_summary}")

            if _wb is not None:
                _wb.log(
                    {f"val/{k}": v for k, v in val_log.items()},
                    step=epoch,
                )

                # Use the standard, clearly-labelled slot visualizer for
                # validation: GT, perception reconstruction, open-loop
                # dynamics, and the perception/dynamics slot decompositions.
                # Never let visualisation take down a training run.
                if args.val_video_samples > 0:
                    try:
                        # Training leaves a large CUDA allocator cache behind.
                        # The visualizer is a subprocess with its own model, so
                        # release only unused cached blocks before it starts.
                        # Live model/optimizer tensors stay resident.
                        if pt.cuda.is_available():
                            pt.cuda.empty_cache()
                        viz_dir = ckpt_dir / "val_slots" / f"epoch_{epoch:04d}"
                        viz_dir.mkdir(parents=True, exist_ok=True)
                        config_path = pathlib.Path(args.config)
                        if not config_path.is_absolute():
                            config_path = _SA_DIR / config_path

                        videos = {}
                        for sample_idx in range(args.val_video_samples):
                            out_file = viz_dir / f"sample_{sample_idx:04d}.png"
                            cmd = [
                                sys.executable,
                                str(_SA_DIR / "visualize_slots.py"),
                                "--run_dir", str(ckpt_dir),
                                "--config", str(config_path),
                                "--checkpoint", str(last_ckpt_path),
                                "--data_dir", args.data_dir,
                                "--split", "val",
                                "--sample_idx", str(sample_idx),
                                "--video_fps", str(args.val_video_fps),
                                "--device", "cuda",
                                "--out_file", str(out_file),
                            ]
                            if args.val_video_frames > 0:
                                cmd += [
                                    "--full_episode",
                                    "--episode_frames", str(args.val_video_frames),
                                ]
                            print(f"[viz] running: {' '.join(cmd)}")
                            subprocess.run(cmd, cwd=_SA_DIR, check=True)

                            # visualize_slots.py derives this name from
                            # --out_file and writes the complete temporal
                            # sequence, including the conditioning frame.
                            vid_path = pathlib.Path(
                                str(out_file).replace(".png", "_openloop.mp4")
                            )
                            if not vid_path.is_file():
                                raise FileNotFoundError(
                                    f"visualize_slots.py did not write {vid_path}")
                            key = ("val/slots_rollout" if args.val_video_samples == 1
                                   else f"val/slots_rollout_{sample_idx}")
                            videos[key] = _wandb.Video(
                                str(vid_path), fps=args.val_video_fps, format="mp4")
                            print(f"[viz] val slots rollout → {vid_path}")
                        if videos:
                            _wb.log(videos, step=epoch)
                    except Exception as e:  # noqa: BLE001
                        print(f"[viz] val slot visualization skipped "
                              f"({type(e).__name__}: {e})")
                    finally:
                        if pt.cuda.is_available():
                            pt.cuda.empty_cache()

        if args.ddp and (epoch + 1) % cfg.val_num_epoch == 0:
            _ddp_filesystem_rendezvous(
                root=ckpt_dir,
                token=ddp_sync_token,
                tag=f"epoch_{epoch:06d}_after_validation",
                rank=rank,
                world_size=world_size,
            )

    if args.ddp:
        dist.barrier()
    if _wb is not None:
        _wb.finish()
    if args.ddp:
        dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train SlotWorld: per-frame Slot Attention + latent slot dynamics"
    )
    # Infrastructure
    parser.add_argument("--config", required=True, help="Config .py file path")
    parser.add_argument("--recipe", default=None, help="Recipe .yaml overrides")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data_dir",
        default=None,
        help="Dataset root; overrides the recipe's data_dir. For air hockey "
             "(dataset 'languagetable', the historical name of its HDF5 "
             "format) use the HDF5 root containing h5_manifest.json",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        choices=["mujoco", "languagetable", "lewm_pusht", "lewm_cube", "patch_policy"],
        help="Dataset type (normally set by the recipe): 'mujoco' (HDF5 "
             "episodes: T-pushing, rope, grasp, sweep), 'languagetable' "
             "(manifest-backed HDF5 shards: air hockey), 'lewm_pusht' (LeWM "
             "PushT / Reacher / Granular), 'lewm_cube' (LeWM OGBench-Cube) or "
             "'patch_policy' (Patch Policy demonstrations)",
    )
    parser.add_argument("--save_dir", default="./output")
    parser.add_argument("--ckpt_dir_name", default="slotworld_run")
    parser.add_argument(
        "--resume", default=None, metavar="CKPT",
        help="Continue a run with its optimizer and scheduler state: 'last' "
             "(last.pth of this run) or the path of a last.pth",
    )

    # Model
    parser.add_argument("--num_slots", type=int, default=11)
    parser.add_argument("--slot_dim", type=int, default=128)
    parser.add_argument("--token_dim", type=int, default=32)
    parser.add_argument("--num_iter", type=int, default=3,
                        help="Slot attention iterations per frame")
    parser.add_argument("--slot_attn_heads", type=int, default=1,
                        help="Number of attention heads in SlotAttention")
    parser.add_argument("--enc_channels", type=int, nargs="+", default=[32, 32, 32, 32],
                        help="CNN channel widths for the frame encoder backbone")
    parser.add_argument("--dec_channels", type=int, nargs="+", default=[64, 64, 64],
                        help="CNN channel widths for the spatial-broadcast decoder backbone")
    parser.add_argument(
        "--decoder_broadcast_size",
        type=int,
        nargs="+",
        default=8,
        help="Spatial size used before decoder upsampling: scalar or H W. Output "
             "size is roughly broadcast size * 2 ** len(dec_channels).",
    )
    parser.add_argument(
        "--decoder_output_size",
        type=int,
        nargs=2,
        default=None,
        metavar=("H", "W"),
        help="Optional final decoder H W. Larger native outputs are centre-cropped; "
             "smaller outputs are bilinearly resized.",
    )
    parser.add_argument("--dynamics_d_model", type=int, default=None,
                        help="Inner width of the dynamics Transformer (defaults to slot_dim)")
    parser.add_argument("--dynamics_num_layers", type=int, default=4,
                        help="Number of Transformer layers in dynamics")
    parser.add_argument("--dynamics_num_heads", type=int, default=8,
                        help="Number of attention heads in each dynamics Transformer layer")
    parser.add_argument("--dynamics_ffn_dim", type=int, default=None,
                        help="FFN inner dim in dynamics Transformer (defaults to slot_dim * 4)")
    parser.add_argument("--action_dim", type=int, default=0,
                        help="Action feature dimension for conditioning dynamics. "
                             "0 = no action conditioning (default).")
    parser.add_argument("--dynamics_history_len", type=int, default=4,
                        help="Max causal history fed to the dynamics module")
    parser.add_argument(
        "--dynamics_min_history_len", type=int, default=1,
        help="Exclude dynamics targets with fewer than this many "
             "observed history frames. Set equal to dynamics_history_len to "
             "train only on full-context anchors.",
    )
    parser.add_argument("--dynamics_pred_len", type=int, default=1,
                        help="Steps to predict per autoregressive rollout from each "
                             "anchor (1 = single-step).")
    parser.add_argument(
        "--dynamics_cond_len", type=int, default=1,
        help="Ground-truth conditioning frames for open-loop evaluation "
             "(read from recipe.yaml by evaluate_image_metrics.py and "
             "visualize_slots.py; not used by training)."
    )
    parser.add_argument("--dynamics_dropout", type=float, default=0.0,
                        help="Dropout rate inside the dynamics Transformer (attention + FFN). "
                             "0 = off. Try 0.1 to regularise dynamics generalisation.")

    # Losses
    parser.add_argument("--recon_weight", type=float, default=1.0)
    parser.add_argument(
        "--recon_loss_type", default="mse", choices=["mse", "mse_lpips"],
        help="RGB reconstruction criterion. mse_lpips uses MSE + lpips_weight * LPIPS.",
    )
    parser.add_argument("--lpips_weight", type=float, default=0.1,
                        help="Perceptual weight in mse_lpips mode (LPWM uses 0.1).")
    parser.add_argument(
        "--val_image_metrics", nargs="*", default=["psnr", "ssim", "lpips"],
        choices=["psnr", "ssim", "lpips"],
        help="Validation image metrics; pass the flag with no values to disable them.",
    )
    parser.add_argument("--consistency_weight", type=float, default=1.0)
    parser.add_argument("--slot_noise_scale", type=float, default=0.0,
                        help="Noise scale added to GT slot history during dynamics "
                             "training (as in IWS). 0 = off.")

    # Weights & Biases
    parser.add_argument("--wandb_project", default=None,
                        help="W&B project name. If omitted, wandb is disabled.")
    parser.add_argument("--wandb_entity", default=None,
                        help="W&B entity (team / username). Defaults to your default entity.")
    parser.add_argument("--wandb_run_name", default=None,
                        help="Human-readable W&B run name. Auto-generated if omitted.")
    parser.add_argument(
        "--val_video_samples", type=int, default=0,
        help="Run visualize_slots.py at each validation for this many val "
             "episodes and log its labelled open-loop MP4s to W&B. "
             "0 (default) disables it.")
    parser.add_argument(
        "--val_video_fps", type=int, default=60,
        help="Playback fps for validation MP4s (default: 60).")
    parser.add_argument(
        "--val_video_frames", type=int, default=0,
        help="Full-episode prefix length passed to visualize_slots.py. "
             "For example, 1200 frames at 60 FPS is a 20-second video. "
             "0 keeps the configured validation-window length.")

    # Checkpointing
    parser.add_argument("--ckpt_every_k", type=int, default=0,
                        help="Save periodic checkpoint every K epochs (0 = disabled)")

    # Optimiser / schedule
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_steps", type=int, default=2500)
    parser.add_argument("--weight_decay", type=float, default=0.0,
                        help="Weight decay for AdamW. "
                             "Typical values: 0.01 to 0.1.")
    parser.add_argument("--grad_guard", default="adaptive", choices=["legacy", "adaptive"],
                        help="Gradient clip/skip rule (lib/train.py). 'adaptive' (default) = "
                             "clip at min(1, 2*EMA), skip above 10*EMA, force a step after 20 "
                             "skips. 'legacy' = the rule of the T-Pushing and Mug Grasping models: "
                             "clip at 1.0, skip steps above max(10*EMA, 10).")
    parser.add_argument("--legacy_rng_order", action="store_true", default=False,
                        help="Draw random numbers in the order the T-Pushing and Mug Grasping "
                             "models were trained with: decoder position embedding before its "
                             "backbone, and validation LPIPS built under a forked RNG. With "
                             "grad_guard=legacy this reproduces those runs exactly. Off by default.")
    parser.add_argument(
        "--ddp", action="store_true", default=False,
        help="Enable DistributedDataParallel multi-GPU/multi-node training. "
             "Single machine: torchrun --nproc_per_node=N main.py --ddp [...] "
             "Multi-node: torchrun --nnodes=M --nproc_per_node=N --rdzv_backend=c10d "
             "--rdzv_endpoint=HOST:PORT main.py --ddp [...]",
    )
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
