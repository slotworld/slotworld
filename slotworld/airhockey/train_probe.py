"""Train the puck or the mallet probe on frozen SlotWorld latents (airhockey/heads.py), or evaluate a trained one.

    python -m airhockey.train_probe --probe puck   --out output/airhockey/probes/puck
    python -m airhockey.train_probe --probe mallet --out output/airhockey/probes/mallet
    python -m airhockey.train_probe --probe puck --eval checkpoints/airhockey/probes/puck.pth [--split test]

Data: the slot cache of airhockey/prepare_slots.py. Each target frame reads the ten-frame slot history ending at it,
never across a rally boundary. Seed 42, batch 512, AdamW (lr 3e-4, weight decay 1e-4), gradient norm clipped at 1,
20,000 steps, validation every 500; the slot (and mallet target) normalization is fitted on training data only.

puck    targets are the detector labels: Smooth L1 (beta 0.05) on the normalized position where the label is confident,
        times 10, plus binary cross entropy on presence; batches are half present, half confirmed-absent frames.
        Selected by mean position error / 10 + presence cross entropy on val. Reported: position error in crop pixels
        against the detector, and presence precision / recall.
mallet  targets are the recorded mallet telemetry (metres): Smooth L1 (beta 0.05) on standardized targets, uniform
        frames. Selected by mean planar error on val. Reported: planar error per mallet in millimetres.

After training the best checkpoint is evaluated on the test rallies (test_metrics.json); world.py reads it from
checkpoints/airhockey/probes/{puck,mallet}.pth (copy best.pth there as puck.pth or mallet.pth).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from airhockey.heads import TemporalMalletHead, TemporalPuckHead
from airhockey.world import SLOT_CACHE

PIXELS = (127., 71.)


class CachedSplit:
    """All rallies of one split, concatenated on the device, with the indices of the frames that have a full
    ten-frame history (and, for the puck, a label)."""

    def __init__(self, cache, metadata, split, probe, device):
        fields = ["slots", "actions"] if probe == "mallet" else ["slots", "xy", "xy_valid", "visibility", "visibility_valid"]
        values = {k: [] for k in fields}
        self.device = device
        entries = [e for e in metadata["episodes"] if e["split"] == split]
        eligible, offset = [], 0
        for e in entries:
            with np.load(Path(cache) / (e["key"] + ".npz")) as data:
                n = len(data["slots"])
                for k in values:
                    values[k].append(data[k].copy())
                eligible.extend(range(offset + 9, offset + n))
                offset += n
        for k, v in values.items():
            setattr(self, k, torch.from_numpy(np.concatenate(v)).to(device))
        eligible = torch.tensor(eligible, device=device)
        if probe == "mallet":
            self.targets, self.indices = self.actions, eligible
            print(split, "rallies", len(entries), "frames", len(self.indices), flush=True)
            return
        self.indices = eligible[self.visibility_valid[eligible] | self.xy_valid[eligible]]
        labelled = self.indices[self.visibility_valid[self.indices]]
        self.positive = labelled[self.visibility[labelled] > 0]
        self.negative = labelled[self.visibility[labelled] == 0]
        if not len(self.positive) or not len(self.negative):
            raise ValueError(f"{split} lacks present or absent labels")
        print(split, "rallies", len(entries), "present", len(self.positive), "absent", len(self.negative), flush=True)

    def windows(self, indices):
        return self.slots[indices[:, None] + torch.arange(-9, 1, device=self.device)]

    def sample(self, batch):
        if not hasattr(self, "positive"):
            return self.indices[torch.randint(len(self.indices), (batch,), device=self.device)]
        half = batch // 2
        return torch.cat([self.positive[torch.randint(len(self.positive), (half,), device=self.device)],
                          self.negative[torch.randint(len(self.negative), (batch - half,), device=self.device)]])


@torch.inference_mode()
def evaluate_puck(head, data):
    head.eval()
    errors, tp, tn, fp, fn, bce, nvis = [], 0, 0, 0, 0, 0., 0
    for idx in data.indices.split(1024):
        output = head(data.windows(idx))
        mask = data.xy_valid[idx]
        if mask.any():
            xy = (output[:, :2] + 1) * output.new_tensor(PIXELS) / 2
            errors.append((xy[mask] - data.xy[idx][mask]).norm(dim=-1))
        mask = data.visibility_valid[idx]
        pred, true = output[:, 2][mask] > 0, data.visibility[idx][mask] > 0
        tp += int((pred & true).sum()); tn += int((~pred & ~true).sum())
        fp += int((pred & ~true).sum()); fn += int((~pred & true).sum())
        bce += float(F.binary_cross_entropy_with_logits(output[:, 2][mask], true.float(), reduction="sum"))
        nvis += len(true)
    e = torch.cat(errors)
    head.train()
    return dict(coordinate_mean_px=float(e.mean()), coordinate_median_px=float(e.median()),
                coordinate_p95_px=float(torch.quantile(e, .95)), visibility_bce=bce / nvis,
                visibility_precision=tp / max(1, tp + fp), visibility_recall=tp / max(1, tp + fn),
                absent_false_positive_rate=fp / max(1, fp + tn), tp=tp, tn=tn, fp=fp, fn=fn,
                coordinate_samples=len(e), visibility_samples=nvis)


@torch.inference_mode()
def evaluate_mallet(head, data):
    head.eval()
    errors = [(head.predict(data.windows(idx)) - data.targets[idx]).abs()
              for idx in data.indices.split(2048)]
    e = torch.cat(errors) * 1000.0                      # millimetres
    d1, d2 = e[:, :2].square().sum(-1).sqrt(), e[:, 2:].square().sum(-1).sqrt()
    head.train()
    return dict(left_mean_mm=float(d1.mean()), left_median_mm=float(d1.median()), left_p95_mm=float(torch.quantile(d1, .95)),
                right_mean_mm=float(d2.mean()), right_median_mm=float(d2.median()),
                right_p95_mm=float(torch.quantile(d2, .95)), both_mean_mm=float((d1.mean() + d2.mean()) / 2),
                samples=len(e))


def loss_puck(head, output, data, idx):
    xy_target = data.xy[idx] / output.new_tensor(PIXELS) * 2 - 1
    mask = data.xy_valid[idx]
    xy_loss = F.smooth_l1_loss(output[:, :2][mask], xy_target[mask], beta=.05)
    vis_loss = F.binary_cross_entropy_with_logits(output[:, 2], data.visibility[idx])
    return 10 * xy_loss + vis_loss, dict(xy_loss=xy_loss, visibility_loss=vis_loss)


def loss_mallet(head, output, data, idx):
    target = (data.targets[idx] - head.target_mean) / head.target_std
    return F.smooth_l1_loss(output, target, beta=.05), {}


PROBES = dict(puck=(TemporalPuckHead, evaluate_puck, loss_puck, lambda m: m["coordinate_mean_px"] / 10 + m["visibility_bce"]),
              mallet=(TemporalMalletHead, evaluate_mallet, loss_mallet, lambda m: m["both_mean_mm"]))


def save(path, head, optimizer, step, best):
    tmp = path.with_suffix(".tmp.pth")
    torch.save(dict(model_state=head.state_dict(), optimizer_state=optimizer.state_dict(), step=step, best_score=best,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None), tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--probe", choices=tuple(PROBES), required=True)
    p.add_argument("--slot-cache", type=Path, default=SLOT_CACHE)
    p.add_argument("--out", type=Path, help="run directory (best.pth, last.pth, metrics.jsonl, test_metrics.json)")
    p.add_argument("--eval", type=Path, help="only evaluate this checkpoint")
    p.add_argument("--split", default="test", help="split for --eval")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    Head, evaluate, loss_fn, score_fn = PROBES[a.probe]
    meta = json.loads((a.slot_cache / "metadata.json").read_text())
    dev = a.device
    if a.eval is not None:
        head = Head().to(dev)
        head.load_state_dict(torch.load(a.eval, map_location="cpu", weights_only=False)["model_state"])
        result = evaluate(head, CachedSplit(a.slot_cache, meta, a.split, a.probe, dev))
        print(json.dumps(result, indent=2))
        return
    if a.out is None:
        raise SystemExit("--out is required for training")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    missing = [e["key"] for e in meta["episodes"] if not (a.slot_cache / (e["key"] + ".npz")).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} rallies are not prepared yet, e.g. {missing[0]}")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    train = CachedSplit(a.slot_cache, meta, "train", a.probe, dev)
    val = CachedSplit(a.slot_cache, meta, "val", a.probe, dev)
    head = Head().to(dev)
    sample = train.slots[::16].flatten(1)
    head.slot_mean.copy_(sample.mean(0))
    head.slot_std.copy_(sample.std(0).clamp_min(1e-3))
    del sample
    if a.probe == "mallet":
        head.target_mean.copy_(train.targets.mean(0))
        head.target_std.copy_(train.targets.std(0).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    config = dict(probe=a.probe, width=256, seed=42, lr=3e-4, batch=a.batch, steps=a.steps,
                  world_model_sha256=meta["checkpoint_sha256"], parameter_count=sum(q.numel() for q in head.parameters()))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best, start = float("inf"), 0
    if (out / "last.pth").exists():
        c = torch.load(out / "last.pth", map_location=dev, weights_only=False)
        head.load_state_dict(c["model_state"])
        optimizer.load_state_dict(c["optimizer_state"])
        start, best = c["step"], c["best_score"]
        torch.set_rng_state(c["torch_rng"].cpu())
        if c["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(c["cuda_rng"].cpu())
    print("INITIAL", json.dumps(evaluate(head, val)), flush=True)
    elapsed = time.monotonic()
    for step in range(start + 1, a.steps + 1):
        idx = train.sample(a.batch)
        output = head(train.windows(idx))
        loss, parts = loss_fn(head, output, train, idx)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite probe loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        optimizer.step()
        if step % 50 == 0:
            print(json.dumps(dict(step=step, loss=float(loss.detach()), **{k: float(v.detach()) for k, v in parts.items()},
                                  seconds=time.monotonic() - elapsed)), flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            metrics = evaluate(head, val)
            score = score_fn(metrics)
            if score < best:
                best = score
                save(out / "best.pth", head, optimizer, step, best)
            save(out / "last.pth", head, optimizer, step, best)
            record = dict(step=step, validation=metrics, best_score=best, elapsed_seconds=time.monotonic() - elapsed)
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
            print("VALIDATION", json.dumps(record), flush=True)
    head.load_state_dict(torch.load(out / "best.pth", map_location=dev, weights_only=False)["model_state"])
    del train, val
    result = evaluate(head, CachedSplit(a.slot_cache, meta, "test", a.probe, dev))
    (out / "test_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print("TEST", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
