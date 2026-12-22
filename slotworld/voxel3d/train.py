"""Train the 3D model (voxel reconstruction, latent consistency and, with ``render_weight`` > 0, the image head).

    cd slotworld
    python -m voxel3d.train --recipe configs/voxel3d/cloth.yaml --out output/voxel3d/cloth
    torchrun --nproc_per_node 2 -m voxel3d.train --recipe configs/voxel3d/cloth.yaml --out output/voxel3d/cloth --ddp

The recipe's ``cfg`` batch size is per GPU (the paper: 4 per GPU on 2 GPUs). The run folder receives the resolved
recipe (``recipe.yaml``), ``last.pth`` after every epoch, ``epoch_<n>.pth`` every ``ckpt_every_k`` epochs and
``log.jsonl``. A continuation recipe starts from a finished run with ``init_model``; ``--resume`` continues an
interrupted run from its ``last.pth``.
"""

import argparse
import json
import os
import pathlib
import time
from types import SimpleNamespace

import voxel3d  # noqa: F401  (import paths)

import torch as pt
import torch.distributed as dist
import torch.utils.data as tud
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from lib import eval_epoch
from lib.distributed_window_sampler import DistributedWindowSampler
from main import _ddp_filesystem_rendezvous, _distributed_mean_log, _linear_cosine_lambda
from tools.runtime_tools import seed_everything
from voxel3d.data import VoxelEpisodeDataset, VoxelRenderDataset, collate
from voxel3d.loss import VoxelTotalLoss
from voxel3d.model import build_model, check_args, data_meta
from voxel3d.render import ImageHead
from voxel3d.train_loop import train_epoch


class VoxelAdapter(pt.nn.Module):
    """The model called with a batch dict: uint8 grids to [0, 1], actions, and the image head's losses."""

    def __init__(self, model, device="cuda"):
        super().__init__()
        self.model = model
        self.device = device

    def forward(self, batch: dict) -> dict:
        frames = batch["video"].to(self.device, non_blocking=True)
        if frames.dtype == pt.uint8:
            frames = frames.float().div_(255.0)
        actions = batch["action"].to(self.device, non_blocking=True).float() if "action" in batch else None
        out = self.model(frames=frames, actions=actions)
        render = getattr(self.model, "render", None)
        if render is not None:
            out.update(render(self.model, out, batch))
        return out


def build_dataloaders(args, cfg, rank, world_size):
    def split(ds_cfg, name):
        kwargs = dict(data_dir=args.data_dir, split=name, seq_len=ds_cfg["seq_len"], window_stride=ds_cfg["window_stride"],
                      expected_action_dim=args.action_dim)
        if args.render_weight > 0:
            return VoxelRenderDataset(**kwargs, render_dir=ds_cfg["render_dir"], render_depth_dir=ds_cfg["render_depth_dir"],
                                      render_cameras=ds_cfg["render_cameras"],
                                      render_cams_per_clip=ds_cfg.get("render_cams_per_clip", 1))
        return VoxelEpisodeDataset(**kwargs)

    ds_train, ds_val = split(cfg.dataset_train, "train"), split(cfg.dataset_val, "val")
    if 0 < cfg.val_samples < len(ds_val):
        ds_val = tud.Subset(ds_val, pt.randperm(len(ds_val), generator=pt.Generator().manual_seed(42))[:cfg.val_samples].tolist())
    if world_size > 1:
        sampler = DistributedWindowSampler(ds_train, cfg.train_samples_per_epoch, world_size, rank, seed=42)
    else:
        sampler = tud.RandomSampler(ds_train, replacement=True, num_samples=cfg.train_samples_per_epoch)
    loader = lambda ds, bs, workers, smp: tud.DataLoader(                              # noqa: E731
        ds, batch_size=bs, shuffle=False, sampler=smp, num_workers=workers, collate_fn=collate,
        persistent_workers=workers > 0, prefetch_factor=cfg.prefetch_factor if workers > 0 else None, pin_memory=True)
    return (loader(ds_train, cfg.batch_size_train, cfg.num_worker_train, sampler),
            loader(ds_val, cfg.batch_size_val, cfg.num_worker_val, None), sampler)


def render_mode(args, epoch):
    """Image-loss phase of an epoch: none, then the head alone on detached decoder outputs, then joint."""
    return ("off" if epoch < args.render_start_epoch else "head" if epoch < args.render_joint_epoch else "joint")


def main(cli):
    local_rank, rank, world_size = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if cli.ddp:
        dist.init_process_group(backend="nccl")
        pt.cuda.set_device(local_rank)
    else:
        local_rank = rank = 0
        world_size = 1
    is_main = rank == 0
    device = f"cuda:{local_rank}"

    recipe = yaml.safe_load(pathlib.Path(cli.recipe).read_text())
    for key in ("data_dir", "init_model"):
        if getattr(cli, key):
            recipe["args"][key] = getattr(cli, key)
    args, cfg = SimpleNamespace(**recipe["args"]), SimpleNamespace(**recipe["cfg"])
    check_args(args)
    out = pathlib.Path(cli.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "recipe.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    sync = f"{int(time.time())}" if is_main else ""
    if cli.ddp:
        box = [sync]
        dist.broadcast_object_list(box, src=0)
        sync = box[0]

    wb = None
    if is_main and cli.wandb_project:
        import wandb
        wb = wandb.init(project=cli.wandb_project, name=out.name, config=recipe, resume="allow")

    seed_everything(args.seed)
    dl_train, dl_val, sampler = build_dataloaders(args, cfg, rank, world_size)

    model = build_model(args).to(local_rank)
    if args.render_weight > 0:
        model.render = ImageHead.from_recipe(args, data_meta(args.data_dir)).to(local_rank)
    if getattr(args, "init_model", "") and not cli.resume:
        # A continuation: model, image head and room from a finished run (keys of VoxelAdapter.state_dict).
        state = pt.load(args.init_model, map_location="cpu", weights_only=False)["model_state"]
        inc = model.load_state_dict({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}, strict=False)
        missing = [k for k in inc.missing_keys if not k.startswith("render.")]
        assert not missing and not inc.unexpected_keys, (missing[:5], inc.unexpected_keys[:5])
        if is_main:
            print(f"[init] weights from {args.init_model}", flush=True)
    adapter = VoxelAdapter(model, device=device)
    net = DDP(adapter, device_ids=[local_rank], static_graph=True) if cli.ddp else adapter

    loss_fn = VoxelTotalLoss(args.recon_weight, args.consistency_weight, args.render_weight, args.voxel_pos_weight,
                             args.voxel_color_weight, args.voxel_object_weight, args.voxel_class_dilate).to(device)

    # AdamW; the image head and the room's colours have their own learning rates. Every group: linear warm-up, cosine.
    total_steps = len(dl_train) * cfg.num_epoch
    render = getattr(model, "render", None)
    render_ids = {id(p) for p in render.parameters()} if render is not None else set()
    groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in render_ids], "lr": args.lr}]
    if render is not None:
        groups += [{"params": list(render.head.parameters()), "lr": args.render_lr},
                   {"params": list(render.room.parameters()), "lr": args.render_bg_lr, "weight_decay": 0.0}]
    optimizer = pt.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = pt.optim.lr_scheduler.LambdaLR(optimizer, [_linear_cosine_lambda(args.warmup_steps, total_steps)] * len(groups))

    start_epoch = 0
    if cli.resume:
        ck = pt.load(out / "last.pth", map_location="cpu", weights_only=False)
        adapter.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        start_epoch = int(ck["epoch"]) + 1

    ema = None
    for epoch in range(start_epoch, cfg.num_epoch):
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        if render is not None:
            mode = render_mode(args, epoch)
            if render.mode != mode and is_main:
                print(f"[render] epoch {epoch}: image loss mode = {mode}", flush=True)
            render.mode = mode

        log, ema = train_epoch(epoch, net, dl_train, loss_fn, optimizer, scheduler, grad_norm_ema=ema)
        log = _distributed_mean_log(log, device=device)
        if is_main:
            log = {"epoch": epoch, "lr": scheduler.get_last_lr()[0], **log}
            print(f"{'#' * 10} epoch {epoch:04d} " + " ".join(f"{k}={v:.4g}" for k, v in log.items() if k != "epoch"))
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(log) + "\n")
            if wb is not None:
                wb.log({f"train/{k}": v for k, v in log.items()}, step=epoch)
            tmp = out / "last.tmp.pth"
            pt.save({"model_state": adapter.state_dict(), "optimizer_state": optimizer.state_dict(),
                     "scheduler_state": scheduler.state_dict(), "epoch": epoch}, tmp)
            tmp.replace(out / "last.pth")
            if cfg.ckpt_every_k > 0 and (epoch + 1) % cfg.ckpt_every_k == 0:
                pt.save({"model_state": adapter.state_dict(), "epoch": epoch}, out / f"epoch_{epoch + 1:04d}.pth")
        if cli.ddp:
            _ddp_filesystem_rendezvous(out, sync, f"epoch_{epoch:06d}", rank, world_size)

        if is_main and (epoch + 1) % cfg.val_num_epoch == 0:
            val = eval_epoch(epoch, adapter, dl_val, loss_fn)
            print(f"{' #' * 5} epoch {epoch:04d} val " + " ".join(f"{k}={v:.4g}" for k, v in val.items()))
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps({"epoch": epoch, "split": "val", **val}) + "\n")
            if wb is not None:
                wb.log({f"val/{k}": v for k, v in val.items()}, step=epoch)
        if cli.ddp:
            _ddp_filesystem_rendezvous(out, sync, f"epoch_{epoch:06d}_val", rank, world_size)

    if cli.ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recipe", required=True, help="configs/voxel3d/<task>.yaml")
    p.add_argument("--out", required=True, help="Run folder.")
    p.add_argument("--data_dir", default="", help="Override the recipe's voxel data folder.")
    p.add_argument("--init_model", default="", help="Override the recipe's starting checkpoint (continuations).")
    p.add_argument("--resume", action="store_true", help="Continue the run in --out from its last.pth.")
    p.add_argument("--ddp", action="store_true", help="Data-parallel training (launch with torchrun).")
    p.add_argument("--wandb_project", default="", help="Log to this W&B project (off by default).")
    main(p.parse_args())
