"""Encode the air hockey rallies with the frozen SlotWorld model and label the puck with the image detector.

    python -m airhockey.prepare_slots [--data-dir data/airhockey_real_h5_128] [--rank 0 --world-size 2]

Writes <slot-cache>/metadata.json and one <rally>.npz per rally:

    slots [T, 4, 256]   float32 slots of the 72x128 table crop (rows 28-100), fp32 on the GPU
    actions [T, 4]      the recorded mallet positions (metres)
    xy [T, 2], confidence [T], xy_valid [T]    detector puck centre (crop pixels); valid at confidence >= 0.92
    visibility [T], visibility_valid [T]       presence label: 1 where xy_valid; 0 on the confirmed empty suffix
    goal_frame, goal_side                      after a goal (see label_episode), else -1 and 0

Split: the 500 recorded training rallies are shuffled with seed 42 into 400 train, 50 val and 50 test rallies; the 10
recorded validation rallies (used to develop the detector) are "detector_dev". The probes train on train, select on
val and report test; RL resets from train and evaluates on val. Several ranks can encode disjoint shares in parallel
(each rank encodes the rallies i with i % world_size == rank; the detector runs in --workers CPU processes).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np
import torch

from airhockey.world import SLOT_CACHE, WORLD_DIR, load_world_model, sha256

DATA = Path("data/airhockey_real_h5_128")
LABEL_CONFIDENCE = 0.92
CONFIRMATION_FRAMES = 30
CROP = (28, 100)


def label_episode(data_dir, entry):
    """Detector labels of one rally. Missing or uncertain detections get no coordinate target. A rally holds at most
    one goal and the puck is not put back afterwards, so when the last detection is within 16 px of an end and at
    least 30 empty frames follow, the frames from 30 after it on are labelled absent (goal_frame, goal_side)."""
    from airhockey.puck_detector import PuckDetector
    with h5py.File(Path(data_dir) / entry["shard"]) as f:
        frames = f["episodes"][entry["key"]]["images"][:]
    detector, n = PuckDetector(), len(frames)
    xy = np.zeros((n, 2), np.float32)
    confidence = np.zeros(n, np.float32)
    detected = np.zeros(n, bool)
    for t, frame in enumerate(frames):
        d = detector.detect(frame)
        if d.xy is not None:
            detected[t] = True
            xy[t] = d.xy
            confidence[t] = d.confidence
    xy_valid = detected & (confidence >= LABEL_CONFIDENCE)
    visibility = np.zeros(n, np.float32)
    visibility[xy_valid] = 1
    visibility_valid = xy_valid.copy()
    indices = np.flatnonzero(detected)
    goal_frame, goal_side = -1, 0
    if len(indices):
        last = int(indices[-1])
        x = float(xy[last, 0])
        if n - last - 1 >= CONFIRMATION_FRAMES and (x <= 16 or x >= 111):
            goal_frame, goal_side = last + CONFIRMATION_FRAMES, -1 if x <= 16 else 1
            visibility_valid[goal_frame:] = True
    return entry, dict(xy=xy, xy_valid=xy_valid, confidence=confidence, visibility=visibility,
                       visibility_valid=visibility_valid, goal_frame=np.array(goal_frame), goal_side=np.array(goal_side))


def metadata(data_dir, world_dir):
    manifest = json.loads((Path(data_dir) / "h5_manifest.json").read_text())
    entries = manifest["splits"]["train"]
    perm = np.random.default_rng(42).permutation(len(entries)).tolist()
    split = {i: ("train" if k < 400 else "val" if k < 450 else "test") for k, i in enumerate(perm)}
    episodes = [dict(e, split=split[i]) for i, e in enumerate(entries)]
    episodes += [dict(e, split="detector_dev") for e in manifest["splits"]["valid"]]
    return dict(checkpoint_sha256=sha256(Path(world_dir) / "last.pth"),
                recipe_sha256=sha256(Path(world_dir) / "recipe.yaml"), seed=42, crop=[0, CROP[0], 128, CROP[1]],
                label_confidence=LABEL_CONFIDENCE, absence_confirmation_frames=CONFIRMATION_FRAMES, episodes=episodes)


@torch.inference_mode()
def encode(model, frames, device):
    """uint8 crops [T, 72, 128, 3] -> slots [T, 4, 256] (float32)."""
    slots = []
    for start in range(0, len(frames), 32):
        video = torch.from_numpy(frames[start:start + 32]).permute(0, 3, 1, 2).float().to(device) / 255
        s, _ = model._perceive(model._encode(video[:, None]))
        slots.append(model._apply_slot_norm(s)[:, 0].float().cpu().numpy())
    return np.concatenate(slots)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--world-dir", type=Path, default=WORLD_DIR)
    p.add_argument("--slot-cache", type=Path, default=SLOT_CACHE)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=8, help="detector processes")
    p.add_argument("--episodes", nargs="*", help="only these rally keys")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(2)
    cache = a.slot_cache
    cache.mkdir(parents=True, exist_ok=True)
    meta = metadata(a.data_dir, a.world_dir)
    target = cache / "metadata.json"
    if target.exists():
        if json.loads(target.read_text()) != meta:
            raise RuntimeError(f"{target} was written for other data or another world model; use a new --slot-cache")
    elif a.rank == 0:
        target.write_text(json.dumps(meta, indent=2) + "\n")
    model = load_world_model(a.world_dir, a.device)
    entries = [e for i, e in enumerate(meta["episodes"]) if i % a.world_size == a.rank]
    if a.episodes:
        entries = [e for e in meta["episodes"] if e["key"] in a.episodes]
    pending = [e for e in entries if not (cache / (e["key"] + ".npz")).exists()]
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(pending))), mp_context=get_context("spawn")) as pool:
        for index, (entry, labels) in enumerate(pool.map(label_episode, [a.data_dir] * len(pending), pending)):
            with h5py.File(a.data_dir / entry["shard"]) as f:
                group = f["episodes"][entry["key"]]
                frames, actions = group["images"][:, CROP[0]:CROP[1]], group["actions"][:]
            out, tmp = cache / (entry["key"] + ".npz"), cache / (entry["key"] + ".tmp.npz")
            np.savez(tmp, slots=encode(model, frames, a.device), actions=actions, **labels)
            os.replace(tmp, out)
            print(json.dumps(dict(rank=a.rank, prepared=index + 1, total=len(pending), episode=entry["key"],
                                  coordinate_labels=int(labels["xy_valid"].sum()), goal_frame=int(labels["goal_frame"]))),
                  flush=True)


if __name__ == "__main__":
    main()
