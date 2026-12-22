"""The real camera's look, measured from the recordings, for rendering MuJoCo states as camera crops (the simulator judge).

    python -m airhockey.sim.build_look --h5 "data/airhockey_real_h5_128/train/shard_*.h5" --slot-cache data/airhockey_slots \
        --out checkpoints/airhockey/sim/look.pt

From frames of the real training recordings (128 x 72 crop, rows 28:100 of the stored 128 x 128 images):
  background  per-pixel median over frames of many rallies (puck, mallets and arms move, so they drop out);
  arms        each mallet's arm rod leaves the frame at its own end; its edge crossing is regressed on the mallet
              position, its colour and width measured along the rod; the rod's cross-section (dark core and soft band
              above it) was fitted on real frames 10-20 px from the mallet and is stored as constants;
  sprites     puck, left mallet, right mallet: patches sampled bilinearly around the labelled centres (detector puck
              labels of the slot cache; mallet telemetry through the table calibration) on frames where the object
              stands still (--still-px) and the other objects are far, matted against the table with the rods drawn:
              per pixel the least-squares colour C and coverage A of patch = A C + (1 - A) background.
The result is about 140 KB; it is not part of the repository (see airhockey/README.md).
"""
import argparse
import glob
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from airhockey.sim.look import CameraLook
from airhockey.world import SLOT_CACHE, calibration

CAL = calibration()
ROWS = slice(28, 100)


def to_px(m):
    """Table metres [..., 2] -> crop pixels."""
    return np.stack([m[..., 0] * CAL["pixel_per_metre_x"] + CAL["pixel_offset_x"],
                     m[..., 1] * CAL["pixel_per_metre_y"] + CAL["pixel_offset_y"]], -1)


def load_frames(h5, labels, per_episode, max_episodes, rng):
    """Frames with puck labels, mallet pixels and each object's speed (px per frame, max over +-3 frames)."""
    images, puck, mallets, valid, speed = [], [], [], [], []
    files = sorted(glob.glob(h5))
    count = 0
    for path in files:
        with h5py.File(path, "r") as f:
            for key in f["episodes"]:
                if count >= max_episodes:
                    break
                lab = labels / f"{key}.npz"
                if not lab.exists():
                    continue
                e = f["episodes"][key]
                n = e["images"].shape[0]
                t = np.sort(rng.choice(np.arange(3, n - 3), size=min(per_episode, n - 6), replace=False))
                with np.load(lab) as z:
                    images.append(e["images"][t][:, ROWS])
                    puck.append(z["xy"][t]); valid.append(z["xy_valid"][t] & (z["confidence"][t] > 0.9))
                    allm = to_px(e["actions"][:].reshape(-1, 2, 2))
                    mallets.append(allm[t])
                    near = np.stack([t + d for d in range(-3, 4)], 1)                    # [k, 7]
                    ms = np.linalg.norm(np.diff(allm[near], axis=1), axis=-1).max(1)    # [k, 2]
                    ps = np.linalg.norm(np.diff(z["xy"][near], axis=1), axis=-1).max(1)  # [k]
                    speed.append(np.concatenate([ps[:, None], ms], 1))
                count += 1
    return (np.concatenate(images), np.concatenate(puck).astype(np.float32), np.concatenate(mallets).astype(np.float32),
            np.concatenate(valid), np.concatenate(speed).astype(np.float32))


def patches(img, centres, half):
    """Bilinear patches [N, 3, 2h+1, 2h+1] of img [N, 3, H, W] centred on centres [N, 2] (x, y pixels)."""
    N, _, H, W = img.shape
    k = torch.arange(-half, half + 1, dtype=torch.float32, device=img.device)
    gx = (centres[:, 0, None, None] + k[None, None, :]).expand(N, k.numel(), k.numel())
    gy = (centres[:, 1, None, None] + k[None, :, None]).expand(N, k.numel(), k.numel())
    grid = torch.stack([2 * gx / (W - 1) - 1, 2 * gy / (H - 1) - 1], -1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def matte(p, b):
    """Per-pixel least squares for coverage A and colour C in p = A C + (1 - A) b; p, b [N, 3, h, w]."""
    # p - b = u - A b with u = A C: unknowns (u_r, u_g, u_b, A) per pixel, 3N equations.
    N = p.shape[0]
    y = (p - b).permute(2, 3, 0, 1).reshape(-1, N * 3)                      # [hw, 3N]
    eye = torch.eye(3, device=p.device).repeat(N, 1)                          # [3N, 3]
    X = torch.cat([eye[None].expand(y.shape[0], -1, -1),
                   -b.permute(2, 3, 0, 1).reshape(-1, N * 3, 1)], -1)        # [hw, 3N, 4]
    sol = torch.linalg.lstsq(X, y[..., None]).solution[..., 0]               # [hw, 4]
    A = sol[:, 3].clamp(0, 1)
    C = (sol[:, :3] / A.clamp_min(1e-3)[:, None]).clamp(0, 1)
    h, w = p.shape[2:]
    return C.T.reshape(3, h, w), A.reshape(h, w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", default="data/airhockey_real_h5_128/train/shard_*.h5", help="glob of the training shards")
    ap.add_argument("--slot-cache", type=Path, default=SLOT_CACHE, help="the puck labels (airhockey/prepare_slots.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-episode", type=int, default=24)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--still-px", type=float, default=0.3, help="max object speed (px/frame) for sprite frames")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    dev = torch.device("cuda")
    imgs, puck, mallets, valid, speed = load_frames(args.h5, args.slot_cache, args.per_episode, args.episodes, rng)
    print(f"{len(imgs)} frames from the recordings")
    img = torch.tensor(imgs, device=dev).permute(0, 3, 1, 2).float() / 255          # [N, 3, 72, 128]
    background = img.median(0).values                                                 # [3, 72, 128]
    bg = background[None].expand(len(img), -1, -1, -1)
    puck_t, mal_t = torch.tensor(puck, device=dev), torch.tensor(mallets, device=dev)
    valid_t = torch.tensor(valid, device=dev)
    # Sprites from frames where the object stands still (moving objects smear, and the telemetry is not exactly in step
    # with the camera).
    still = torch.tensor(speed, device=dev) < args.still_px
    d = lambda a, b: (a - b).norm(dim=-1)
    out = dict(background=background.cpu(), size=(72, 128), calibration=CAL)
    # Arm rods: darkness (background minus frame, summed over channels) in the edge column, per side.
    dark = (bg - img).clamp_min(0).sum(1)                                            # [N, 72, 128]
    for name, col, k in (("left", 1, 0), ("right", 126, 1)):
        prof = dark[:, :, col]                                                        # [N, 72]
        ys = torch.arange(72, device=dev, dtype=torch.float32)
        w = (prof - 0.15).clamp_min(0)
        has = w.sum(1) > 0.3
        y_edge = (w * ys).sum(1) / w.sum(1).clamp_min(1e-6)
        mx, my = mal_t[:, k, 0], mal_t[:, k, 1]
        sel = has & (mx - col).abs().gt(15)
        X = torch.stack([my[sel], torch.ones_like(my[sel])], 1)
        coef = torch.linalg.lstsq(X, y_edge[sel][:, None]).solution[:, 0]
        # Width: darkness-weighted spread around the edge crossing; colour: frame colour at the crossing.
        spread = ((w[sel] * (ys - y_edge[sel, None]) ** 2).sum(1) / w[sel].sum(1)).sqrt().median()
        yi = y_edge[sel].round().long().clamp(0, 71)
        colour = img[sel.nonzero()[:, 0], :, yi, col].median(0).values
        resid = (y_edge[sel] - X @ coef).abs().median()
        out[f"{name}_arm"] = dict(edge_x=float(col), slope=float(coef[0]), intercept=float(coef[1]),
                                 width=float(2.4 * spread), colour=colour.cpu(), samples=int(sel.sum()),
                                 median_residual_px=float(resid))
        print(f"{name} arm: edge y = {float(coef[0]):.3f} * mallet y + {float(coef[1]):.2f} (median residual "
              f"{float(resid):.2f} px, {int(sel.sum())} frames), width {float(2.4 * spread):.2f} px, colour {colour.tolist()}")
    # Rod cross-section, fitted on real frames 10-20 px from the mallet: a dark core of about 2.2 px and, above it, a
    # soft Gaussian band (the upper arm link or its shadow). The right core is a little lighter than the left.
    out["rod"] = dict(left=dict(width=2.2, core_offset=0.4, core_alpha=1.0, band_offset=-7.7, band_sigma=3.65, band_alpha=0.25),
                      right=dict(width=2.1, core_offset=-0.1, core_alpha=0.93, band_offset=-6.45, band_sigma=3.94, band_alpha=0.25))
    # Only the sprite square's corners are faded (beyond the inscribed circle): a fade from 9 px cut the mallet's dark
    # rim, which the mallet probe reads.
    out["sprite_fade"] = (11.0, 12.5)
    # Sprites are matted over the table with the rods already drawn, so they hold only what the rods do not explain.
    rods = CameraLook(out, dev)
    far = 16.0
    specs = (("puck", puck_t, valid_t & still[:, 0] & (d(puck_t, mal_t[:, 0]) > far) & (d(puck_t, mal_t[:, 1]) > far), 9),
             ("left", mal_t[:, 0], still[:, 1] & (~valid_t | (d(puck_t, mal_t[:, 0]) > far)), 11),
             ("right", mal_t[:, 1], still[:, 2] & (~valid_t | (d(puck_t, mal_t[:, 1]) > far)), 11))
    for name, centre, keep, half in specs:
        inside = (centre[:, 0] > half) & (centre[:, 0] < 127 - half) & (centre[:, 1] > half) & (centre[:, 1] < 71 - half)
        sel = (keep & inside).nonzero()[:, 0]
        sel = sel[torch.randperm(len(sel), device=dev)[:3000]]
        c = centre[sel].clone()
        under = rods.render_rods(mal_t[sel])                                         # table + rods at these frames
        p = patches(img[sel], c, half)
        b = patches(under, c, half)
        C, A = matte(p, b)
        offset = torch.zeros(2, device=dev)
        out[name] = dict(colour=C.cpu(), alpha=A.cpu(), half=half, samples=len(sel), offset=offset.cpu())
        print(f"{name}: {len(sel)} patches, alpha max {float(A.max()):.2f}, mean colour at centre {C[:, half, half].tolist()}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
