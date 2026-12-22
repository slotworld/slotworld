"""Air-hockey evaluation on the 10 real validation rallies (paper Table 1 and the
supplementary puck-tracking table). Run from slotworld/.

1. Open-loop SlotWorld rollouts: 10 conditioning frames, then to the end of each
   rally (1,190 predicted frames), on the 72x128 table region (rows 28:100):

       python scripts/eval_airhockey.py rollout \
           --checkpoint output/slotworld_airhockey/last.pth \
           --recipe configs/paper/airhockey.yaml \
           --data_dir data/airhockey_real_h5_128 --out output/airhockey_rollouts/slotworld

   Each rally is saved as ep<i>.npz with ``pred`` (T, 72, 128, 3) uint8, the
   prediction for frames 10, 11, ... of the rally.

2. Video-prediction metrics (PSNR, SSIM, LPIPS-VGG per frame, averaged over all
   frames of all rallies) of any rollout folders in that format, for example
   IWS or LPWM rollouts cropped to the table region and aligned to frame 10:

       python scripts/eval_airhockey.py metrics --data_dir data/airhockey_real_h5_128 \
           --rollouts SlotWorld=output/airhockey_rollouts/slotworld

3. Puck tracking of the same rollout folders:

       python scripts/eval_airhockey.py puck --data_dir data/airhockey_real_h5_128 \
           --rollouts SlotWorld=output/airhockey_rollouts/slotworld IWS=path/to/iws_rollouts

   A colour detector locates the puck in every real and predicted frame. Frames
   whose real image has no detected puck are skipped for all models. A predicted
   frame is correct if its puck is within 8 px of the real one; a frame without a
   detected puck counts as a miss. Reported per time window: share of correct
   frames, median error, and share of frames with a detected puck; and per rally
   the time until the prediction loses the puck.

The paper's rollouts were made on a GPU. Over 1,190 autoregressive steps small
numerical differences between devices grow, so rollouts made on another device
match the paper closely in the first seconds and drift later.
"""
import argparse
import json
import pathlib
import sys

import h5py
import numpy as np
from scipy import ndimage

FPS = 60
COND = 10
CROP = (28, 100)   # rows of the 72x128 table region in the 128x128 frame
WITHIN_PX = 8.0


def detect_puck(img):
    """Centroid (y, x) of the puck in a 72x128 RGB uint8 frame, or None.

    The puck is a dark, unsaturated disc about 9 px wide. Mallets are dark too but
    carry a saturated orange or blue cap, and the arms are thin dark structures.
    """
    f = img.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    dark = (r + g + b < 300) & (r < 95)
    dark = ndimage.binary_opening(dark, structure=np.ones((3, 3)), iterations=1)   # removes the arms
    cap = ((b - r > 95) & (b > 140) & (g < 150)) | ((r - b > 70) & (r > 170))     # blue or orange cap
    near_cap = ndimage.binary_dilation(cap, iterations=5)
    lab, n = ndimage.label(dark)
    best = None
    for k in range(1, n + 1):
        m = lab == k
        s = m.sum()
        if s < 22 or s > 130:
            continue
        if (m & near_cap).sum() > 0.25 * s:      # part of a mallet
            continue
        ys, xs = np.where(m)
        h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        if max(h, w) > 15 or min(h, w) < 4:
            continue
        fill = s / (h * w)
        if fill < 0.55:
            continue
        score = s * fill
        if best is None or score > best[0]:
            best = (score, (ys.mean(), xs.mean()))
    return None if best is None else best[1]


def _val_episodes(data_dir):
    manifest = json.loads((data_dir / "h5_manifest.json").read_text())
    return manifest["splits"]["valid"]


def _load_episode(data_dir, entry):
    with h5py.File(data_dir / entry["shard"], "r") as f:
        g = f["episodes"][entry["key"]]
        return g["images"][:], g["actions"][:]


def rollout(args):
    import torch as pt
    import yaml

    here = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(here))
    sys.argv = sys.argv[:1]
    import visualize_slots as V

    data_dir = pathlib.Path(args.data_dir)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recipe = yaml.safe_load(open(args.recipe))["args"]
    dev = pt.device(args.device)
    model = V._load_model(pathlib.Path(args.checkpoint), recipe, dev)
    for i, entry in enumerate(_val_episodes(data_dir)):
        img, act = _load_episode(data_dir, entry)
        img = img[:, CROP[0]:CROP[1]]
        vid = pt.from_numpy(img.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        with pt.no_grad():
            slots, _ = model._perceive(model._encode(vid[None, :COND].to(dev)))
            slots = model._apply_slot_norm(slots)
            pred, _ = V._stream_autoregressive_rollout(
                model, slots, len(vid) - COND, pt.from_numpy(act[None]).float(), dev)
        pred = pred[0].float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        np.savez_compressed(out / f"ep{i}.npz", pred=(pred * 255).round().astype(np.uint8),
                            cond_len=COND, key=entry["key"])
        print(f"ep{i} {entry['key']} {len(pred)} frames", flush=True)


def _rollout_folders(args):
    return dict(x.split("=", 1) for x in args.rollouts)


def metrics(args):
    import torch as pt

    here = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(here))
    from lib.metrics import ReconstructionImageMetrics

    dev = pt.device(args.device)
    metric = ReconstructionImageMetrics(metrics=("psnr", "ssim", "lpips")).to(dev)
    data_dir = pathlib.Path(args.data_dir)
    folders = _rollout_folders(args)
    names = ("psnr", "ssim", "lpips")
    total = {k: {m: [] for m in names} for k in folders}

    def to_t(x):
        return pt.from_numpy(np.ascontiguousarray(x)).to(dev).permute(0, 3, 1, 2).float() / 255

    for i, entry in enumerate(_val_episodes(data_dir)):
        gt = _load_episode(data_dir, entry)[0][COND:, CROP[0]:CROP[1]]
        for k, d in folders.items():
            p = np.load(pathlib.Path(d) / f"ep{i}.npz")["pred"]
            n = min(len(p), len(gt))
            for s in range(0, n, 256):
                e = min(s + 256, n)
                with pt.no_grad():
                    v = metric.per_image({metric.pred_key: to_t(p[s:e])}, {metric.target_key: to_t(gt[s:e])})
                for m in names:
                    total[k][m].append(v[m].float().cpu())
        print(f"ep{i} {entry['key']} " + " ".join(f"{k} {pt.cat(total[k]['psnr']).mean():.2f}" for k in folders),
              flush=True)
    out = {k: {m: float(pt.cat(v).mean()) for m, v in d.items()} for k, d in total.items()}
    print(json.dumps(out, indent=1))
    if args.output:
        pathlib.Path(args.output).write_text(json.dumps(out, indent=1))


def puck(args):
    data_dir = pathlib.Path(args.data_dir)
    folders = _rollout_folders(args)
    episodes = _val_episodes(data_dir)
    rows = {k: [] for k in folders}
    lost_at = {k: [] for k in folders}
    for i, entry in enumerate(episodes):
        gt = _load_episode(data_dir, entry)[0][COND:, CROP[0]:CROP[1]]
        preds = {k: np.load(pathlib.Path(d) / f"ep{i}.npz")["pred"] for k, d in folders.items()}
        n = min(len(gt), *(len(p) for p in preds.values()))
        real = [detect_puck(gt[t]) for t in range(n)]

        def err(p, t):
            q = detect_puck(p[t])
            return np.nan if q is None else float(np.hypot(real[t][0] - q[0], real[t][1] - q[1]))

        for k, p in preds.items():
            errs = {t: err(p, t) for t in range(n) if real[t] is not None}
            rows[k] += [(t, e) for t, e in errs.items()]
            # Lost: the first miss after which at least 8 of the next 12 valid frames also miss.
            lost = n
            valid = sorted(errs)
            for j, t in enumerate(valid):
                if not errs[t] <= WITHIN_PX:
                    window = [u for u in valid[j:] if u < t + 12]
                    if sum(not errs[u] <= WITHIN_PX for u in window) >= 8:
                        lost = t
                        break
            lost_at[k].append(lost)

    windows = {"0-1s": (0, 1), "1-2s": (1, 2), "2-5s": (2, 5), "5s-end": (5, 1e9), "all": (0, 1e9)}
    out = {}
    for k, r in rows.items():
        t = np.array([x[0] for x in r]) / FPS
        e = np.array([x[1] for x in r])
        res = {}
        for name, (lo, hi) in windows.items():
            x = e[(t >= lo) & (t < hi)]
            res[name] = dict(within_8px=float(np.mean(np.nan_to_num(x, nan=np.inf) <= WITHIN_PX)),
                             median_error_px=float(np.nanmedian(x)) if np.any(~np.isnan(x)) else None,
                             puck_present=float(np.mean(~np.isnan(x))))
        res["tracked_s"] = [round(v / FPS, 2) for v in lost_at[k]]
        out[k] = res
        print(k)
        for name in windows:
            d = res[name]
            med = "n/a" if d["median_error_px"] is None else f"{d['median_error_px']:.1f}"
            print(f"  {name:7s} within 8 px {100 * d['within_8px']:5.1f}%  median error {med:>6s} px"
                  f"  puck present {100 * d['puck_present']:5.1f}%")
        print("  tracked for (s):", res["tracked_s"])
    if args.output:
        pathlib.Path(args.output).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rollout")
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--recipe", default="configs/paper/airhockey.yaml")
    a.add_argument("--data_dir", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="cuda")
    for name in ("metrics", "puck"):
        b = sub.add_parser(name)
        b.add_argument("--data_dir", required=True)
        b.add_argument("--rollouts", nargs="+", required=True, help="name=folder of ep<i>.npz")
        b.add_argument("--output", default=None)
        if name == "metrics":
            b.add_argument("--device", default="cuda")
    args = ap.parse_args()
    {"rollout": rollout, "metrics": metrics, "puck": puck}[args.cmd](args)
