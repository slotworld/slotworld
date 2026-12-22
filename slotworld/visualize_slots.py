"""Visualize slot decompositions and open-loop rollouts of a trained SlotWorld model.

Usage:
    python visualize_slots.py \\
        --run_dir  output/slotworld_rope \\
        --config   configs/sa-mujoco.py \\
        --split    val \\
        --sample_idx 0

Writes <out_file> (input, reconstruction, segmentation and the pixels each slot
owns), <out_file>_openloop.png (ground truth, reconstruction and open-loop
prediction) and <out_file>_openloop.mp4 (the same as a video, with per-slot rows).
"""

import argparse
import pathlib as pl
import sys
import types

import matplotlib
matplotlib.use("Agg", force=True)      # this script only writes files
import matplotlib.pyplot as plt
import numpy as np
import torch as pt
import yaml

# ---------------------------------------------------------------------------
# Path setup (mirrors main.py)
# ---------------------------------------------------------------------------
_SA_DIR = pl.Path(__file__).resolve().parent
if str(_SA_DIR) in sys.path:
    sys.path.remove(str(_SA_DIR))
sys.path.insert(0, str(_SA_DIR))

from tools.utils import Config                           # noqa: E402
from tools.config_tools import apply_recipe_override     # noqa: E402
# ModelAdapter must be importable from here: best_loss/ checkpoints pickle it.
from main import ModelAdapter, build_dataset, build_model  # noqa: E402,F401


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Visualize SlotWorld slot decompositions")
    p.add_argument("--run_dir", required=True,
                   help="Run dir containing recipe.yaml and *.pth checkpoints")
    p.add_argument("--config", default="configs/sa-mujoco.py",
                   help="Base Python config file")
    p.add_argument("--checkpoint", default=None,
                   help="Checkpoint path (default: run_dir/last.pth, else the newest .pth in run_dir)")
    p.add_argument("--data_dir", default=None,
                   help="Dataset root (default: data_dir of recipe.yaml)")
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--sample_idx", type=int, default=0,
                   help="Index of the training window to show; with --full_episode on the "
                        "bimanual datasets, index of the episode")
    p.add_argument("--full_episode", action="store_true", default=False,
                   help="Show the entire episode instead of one seq_len window")
    p.add_argument("--episode_frames", type=int, default=0,
                   help="With --full_episode, only the first N frames (0 = all)")
    p.add_argument("--cond_len", type=int, default=0,
                   help="Ground-truth frames before the open-loop rollout "
                        "(0 = dynamics_cond_len of the recipe, default 1)")
    p.add_argument("--num_frames", type=int, default=0,
                   help="Rows of the slot figure, evenly spaced (0 = all frames, or 8 for "
                        "more than 32)")
    p.add_argument("--open_loop_figure_frames", type=int, default=16,
                   help="Maximum number of frames in the static open-loop figure")
    p.add_argument("--video_fps", type=int, default=60)
    p.add_argument("--out_file", default=None,
                   help="Output PNG path (default: auto inside run_dir)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _resolve_checkpoint(run_dir: pl.Path, checkpoint=None) -> pl.Path:
    if checkpoint is not None:
        return pl.Path(checkpoint)
    if (run_dir / "last.pth").is_file():
        return run_dir / "last.pth"
    ckpts = sorted(run_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError(f"No .pth checkpoint found in {run_dir}")
    return ckpts[-1]


def _load_recipe(recipe_file: pl.Path) -> dict:
    return yaml.safe_load(recipe_file.read_text())


def _find_recipe_file(run_dir: pl.Path) -> pl.Path:
    """recipe.yaml of run_dir, or of its parent when run_dir is a run's best_loss/."""
    for candidate in (run_dir / "recipe.yaml", run_dir.resolve().parent / "recipe.yaml"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"recipe.yaml not found in {run_dir} or its parent directory")


def _load_model(ckpt_file: pl.Path, recipe_args: dict, device: pt.device) -> pt.nn.Module:
    """The model of a recipe with the weights of a checkpoint (last.pth, epoch_*.pth
    or best_loss/*.pth), loaded strictly, in eval mode."""
    ckpt = pt.load(ckpt_file, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt["model"]
    if isinstance(state, pt.nn.Module):          # best_loss/ holds the pickled ModelAdapter
        state = state.state_dict()
    model = build_model(types.SimpleNamespace(**recipe_args))
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@pt.no_grad()
def _perceive_and_decode(model, video: pt.Tensor, device, chunk_size: int):
    """Slots, reconstructions and slot masks of a video, ``chunk_size`` frames at a time.

    Args:
        video: (T, C, H, W) in [0, 1].

    Returns:
        slots (T, N, D) on the device, recon (T, C, H, W) and masks (T, N, H, W) on the CPU.
    """
    slots, recon, masks = [], [], []
    for chunk in video.split(chunk_size):
        s, _ = model._perceive(model._encode(chunk[None].to(device)))
        s = model._apply_slot_norm(s)
        r, m, _ = model._decode(s)
        slots.append(s[0])
        recon.append(r[0].float().cpu())
        masks.append(m[0, :, :, 0].float().cpu())
    return pt.cat(slots), pt.cat(recon), pt.cat(masks)


@pt.no_grad()
def _stream_autoregressive_rollout(
    model,
    history: pt.Tensor,
    rollout_len: int,
    actions: pt.Tensor,
    device,
    *,
    decode_chunk_frames: int = 16,
):
    """Roll out the dynamics open loop from ``history`` (1, cond_len, N, D) and decode it.

    ``actions`` is (1, at least cond_len + rollout_len - 1, A). Decoded frames are
    moved to the CPU in small batches, so GPU memory does not grow with the rollout.

    Returns:
        recon (1, rollout_len, C, H, W) and masks (rollout_len, N, H, W).
    """
    cond_len = history.size(1)
    max_history = model.dynamics.max_history
    rolling = history.to(device).clone()
    if actions is not None:
        actions = actions.to(device)

    pending_slots = []
    recon_chunks = []
    mask_chunks = []

    for step in range(rollout_len):
        history_len = min(rolling.size(1), max_history)
        window = rolling[:, -history_len:]
        action_window = None
        if actions is not None:
            # Match SlotDynamicsTransformer.forward(pred_len=L): actions in
            # the current causal history end with the transition that creates
            # this next predicted frame.
            h_total = cond_len + step
            action_start = max(0, h_total - history_len)
            action_window = actions[:, action_start:h_total]

        pred = model.dynamics(window, pred_len=1, actions=action_window)
        pending_slots.append(pred)
        rolling = pt.cat([window, pred.unsqueeze(1)], dim=1)[:, -max_history:]

        if len(pending_slots) == decode_chunk_frames or step + 1 == rollout_len:
            slots_batch = pt.stack(pending_slots, dim=1)  # (1, K, N, D)
            recon_batch, mask_batch, _ = model._decode(slots_batch)
            recon_chunks.append(recon_batch[0].cpu().float())        # (K, C, H, W)
            mask_chunks.append(mask_batch[0, :, :, 0].cpu().float())  # (K, N, H, W)
            pending_slots.clear()

    return (
        pt.cat(recon_chunks, dim=0).unsqueeze(0),
        pt.cat(mask_chunks, dim=0),
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _to_hwc(x) -> np.ndarray:
    """CHW image -> HWC float array clipped to [0, 1]."""
    return np.clip(np.asarray(x, dtype=np.float32).transpose(1, 2, 0), 0.0, 1.0)


def _slot_pixels(image_hwc, masks_nhw, slot: int) -> np.ndarray:
    """The image where ``slot`` has the largest mask, darkened elsewhere."""
    owned = (np.asarray(masks_nhw).argmax(axis=0) == slot)[:, :, None]
    return np.where(owned, image_hwc, image_hwc * 0.15)


def _evenly_spaced(length: int, count: int):
    count = max(1, min(length, count))
    return np.unique(np.linspace(0, length - 1, count).astype(np.int64)).tolist()


def _rank_slots(masks: pt.Tensor) -> list:
    """Slot indices, most object-like first: mean mask x (peak - mean)."""
    mean = masks.mean(dim=(0, 2, 3))
    peak = masks.amax(dim=(0, 2, 3))
    return pt.argsort(-(mean * (peak - mean))).tolist()


def _slot_figure(video, recon, masks, frame_idx, slot_order, title, out_file):
    """One row per frame: input | recon | segment | one column per slot."""
    n_cols = 3 + len(slot_order)
    fig, axes = plt.subplots(len(frame_idx), n_cols, squeeze=False,
                             figsize=(2.4 * n_cols, 2.2 * len(frame_idx)))
    for row, t in zip(axes, frame_idx):
        image = _to_hwc(video[t])
        owner = masks[t].argmax(dim=0).numpy()
        row[0].imshow(image)
        row[0].set_ylabel(f"t={t}", fontsize=8)
        row[1].imshow(_to_hwc(recon[t]))
        row[2].imshow(owner, cmap="tab20", vmin=0, vmax=max(len(slot_order) - 1, 1),
                      interpolation="nearest")
        for ax, slot in zip(row[3:], slot_order):
            ax.imshow(_slot_pixels(image, masks[t], slot))
    for ax, name in zip(axes[0], ["input", "recon", "segment"] + [f"slot {s}" for s in slot_order]):
        ax.set_title(name)
    for ax in axes.flatten():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    print(f"[viz] saved → {out_file}")


def _open_loop_figure(video, recon, pred, cond_len, title, out_file, max_frames):
    """Three rows, GT / reconstruction / open-loop prediction, over evenly spaced frames.
    All conditioning frames are kept if they fit."""
    total = len(video)
    n_cond = min(cond_len, max_frames - 1)
    if total <= max_frames:
        frame_ids = list(range(total))
    else:
        frame_ids = list(range(n_cond)) + np.linspace(
            cond_len, total - 1, max_frames - n_cond, dtype=np.int64).tolist()

    fig, axes = plt.subplots(3, len(frame_ids), figsize=(2.2 * len(frame_ids), 7), squeeze=False)
    for col, t in enumerate(frame_ids):
        axes[0, col].set_title(f"t={t}", fontsize=7)
        axes[0, col].imshow(_to_hwc(video[t]))
        axes[1, col].imshow(_to_hwc(recon[t]))
        axes[2, col].imshow(_to_hwc(pred[t - cond_len]) if t >= cond_len
                            else np.full((*video.shape[-2:], 3), 0.75))
    for ax, label in zip(axes[:, 0], ["GT input", "perception recon",
                                      f"dynamics rollout\n(open-loop from t={cond_len})"]):
        ax.set_ylabel(label, fontsize=8)
    for ax in axes.flatten():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_file, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] open-loop figure saved → {out_file}")


def _open_loop_mp4(video, recon, masks, pred, pred_masks, cond_len, slot_order, out_file,
                   fps: int, scale: int = 4):
    """MP4 with three image rows for every timestep.

    Row 1:  GT input | perception reconstruction | open-loop prediction
    Row 2:  the pixels of the reconstruction owned by each slot
    Row 3:  the pixels of the open-loop prediction owned by each slot
            (the reconstruction during the conditioning frames)
    """
    import imageio
    from PIL import Image, ImageDraw, ImageFont

    H, W = video.shape[-2:]
    gap = 2 * scale
    panel_w, panel_h = W * scale, H * scale
    row_w = 3 * panel_w + 2 * gap
    k = len(slot_order)
    slot_w = (row_w - (k - 1) * gap) // k
    slot_h = H * slot_w // W
    font = ImageFont.load_default(size=max(12, panel_h // 18))
    text_h = font.size + 8

    # Aligned to 16 so that ffmpeg does not resize the frames.
    width = (row_w + 15) // 16 * 16
    height = (4 * text_h + panel_h + 2 * slot_h + 15) // 16 * 16
    y_main = 2 * text_h
    y_perc = y_main + panel_h + text_h
    y_dyn = y_perc + slot_h + text_h

    def text(draw, x_centre, y, string, color):
        draw.text((x_centre - draw.textlength(string, font=font) / 2, y + 3), string,
                  fill=color, font=font)

    background = Image.new("RGB", (width, height), (30, 30, 30))
    draw = ImageDraw.Draw(background)
    for i, (label, color) in enumerate([("GT input", (80, 190, 80)),
                                        ("perception recon", (60, 160, 220)),
                                        ("dynamics (open-loop)", (220, 100, 60))]):
        text(draw, i * (panel_w + gap) + panel_w / 2, 0, label, color)
    text(draw, row_w / 2, y_perc - text_h, "perception slots", (60, 160, 220))
    text(draw, row_w / 2, y_dyn - text_h, "dynamics slots (open-loop)", (220, 100, 60))

    def paste(canvas, image_hwc, x, y, size):
        panel = Image.fromarray((np.clip(image_hwc, 0, 1) * 255).astype(np.uint8))
        canvas.paste(panel.resize(size, Image.BICUBIC), (x, y))

    grey = np.full((H, W, 3), 0.7)
    with imageio.get_writer(str(out_file), fps=fps, codec="libx264",
                            output_params=["-crf", "18"]) as writer:
        for t in range(len(video)):
            canvas = background.copy()
            phase = "conditioning" if t < cond_len else f"prediction +{t - cond_len + 1}"
            text(ImageDraw.Draw(canvas), row_w / 2, text_h, f"t={t}  [{phase}]", (200, 200, 200))

            perc = _to_hwc(recon[t])
            dyn = perc if t < cond_len else _to_hwc(pred[t - cond_len])
            dyn_masks = masks[t] if t < cond_len else pred_masks[t - cond_len]
            for i, image in enumerate([_to_hwc(video[t]), perc, grey if t < cond_len else dyn]):
                paste(canvas, image, i * (panel_w + gap), y_main, (panel_w, panel_h))
            for i, slot in enumerate(slot_order):
                x = i * (slot_w + gap)
                paste(canvas, _slot_pixels(perc, masks[t], slot), x, y_perc, (slot_w, slot_h))
                paste(canvas, _slot_pixels(dyn, dyn_masks, slot), x, y_dyn, (slot_w, slot_h))
            writer.append_data(np.array(canvas))
    print(f"[viz] open-loop MP4 saved → {out_file}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    run_dir = pl.Path(args.run_dir)
    recipe_file = _find_recipe_file(run_dir)
    recipe_args = _load_recipe(recipe_file)["args"]
    cfg = Config.fromfile(args.config)
    apply_recipe_override(cfg, recipe_file)

    device = pt.device(args.device if args.device != "auto"
                       else "cuda" if pt.cuda.is_available() else "cpu")
    ckpt_file = _resolve_checkpoint(run_dir, args.checkpoint)
    print(f"[viz] loading checkpoint: {ckpt_file}")
    model = _load_model(ckpt_file, recipe_args, device)

    dataset = build_dataset(cfg, args.data_dir or recipe_args["data_dir"],
                            recipe_args["dataset"], args.split, recipe_args["action_dim"])
    if args.full_episode:
        sample = dataset.get_full_episode(args.sample_idx)
        if args.episode_frames > 0:
            sample = {k: v[:args.episode_frames] for k, v in sample.items() if v.ndim}
    else:
        sample = dataset[args.sample_idx]
    video = sample["video"].permute(0, 3, 1, 2)            # (T, C, H, W)
    actions = sample["action"][None]                       # (1, T, A)
    T = len(video)

    slots, recon, masks = _perceive_and_decode(model, video, device, cfg.dataset_val.seq_len)
    cond_len = min(args.cond_len or recipe_args.get("dynamics_cond_len", 1), T - 1)
    pred, pred_masks = _stream_autoregressive_rollout(
        model, slots[None, :cond_len], T - cond_len, actions, device)
    pred = pred[0]

    out_file = pl.Path(args.out_file or run_dir / f"{ckpt_file.stem}_slots_s{args.sample_idx}.png")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    slot_order = _rank_slots(masks)
    title = f"{ckpt_file.name}  |  sample {args.sample_idx}"
    _slot_figure(video, recon, masks, _evenly_spaced(T, args.num_frames or (8 if T > 32 else T)),
                 slot_order, f"SlotWorld slot decomposition  |  {title}", out_file)
    _open_loop_figure(video, recon, pred, cond_len, f"Open-loop rollout  |  cond={cond_len}  |  {title}",
                      out_file.with_name(f"{out_file.stem}_openloop.png"), args.open_loop_figure_frames)
    _open_loop_mp4(video, recon, masks, pred, pred_masks, cond_len, slot_order,
                   out_file.with_name(f"{out_file.stem}_openloop.mp4"), args.video_fps)


if __name__ == "__main__":
    main()
