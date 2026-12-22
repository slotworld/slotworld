"""Validate a downloaded LeWM HDF5 and save an episode split and training-only scaling.

PushT is the default. `--dataset cube` prepares the OGBench-Cube release
(quentinll/lewm-cube, cube_single_expert.h5), which uses the same flat layout
(pixels/action/ep_len/ep_offset) with 5-D actions.

    python scripts/prepare_lewm_pusht.py --root data/lewm_pusht
    python scripts/prepare_lewm_pusht.py --dataset cube --root data/lewm_cube
"""
import argparse
import json
import os
from pathlib import Path
import h5py
import hdf5plugin  # noqa: F401
import numpy as np


PRESETS = {
    "pusht": dict(source="quentinll/lewm-pusht",
                  revision="655cd446b9929369d7d406001da85c15d1457850",
                  hdf5_path="raw/pusht_expert_train.h5", raw_action_dim=2),
    "cube": dict(source="quentinll/lewm-cube",
                 revision="02a19a67a0dc8c9d6215f89c19e0a597691e152a",
                 hdf5_path="cube_single_expert.h5", raw_action_dim=5),
}


def prepare(root, seed=42, val_fraction=0.05, dataset="pusht"):
    preset = PRESETS[dataset]
    root = Path(root)
    path = root / preset["hdf5_path"]
    raw_action_dim = preset["raw_action_dim"]
    with h5py.File(path, "r") as f:
        print({k: (v.shape, str(v.dtype)) for k, v in f.items()}, flush=True)
        lengths = np.asarray(f["ep_len"][:], dtype=np.int64).reshape(-1)
        offsets = np.asarray(f["ep_offset"][:], dtype=np.int64).reshape(-1)
        if len(lengths) < 2 or len(lengths) != len(offsets):
            raise ValueError("Invalid episode metadata")
        if (lengths < 1).any() or (offsets < 0).any():
            raise ValueError("Invalid lengths/offsets")
        if (offsets[1:] < offsets[:-1] + lengths[:-1]).any():
            raise ValueError("Overlapping or unordered episodes")
        for key in ("pixels", "action"):
            if (offsets + lengths > len(f[key])).any():
                raise ValueError(f"Episode extends past {key}")
        if f["action"].ndim != 2 or f["action"].shape[1] != raw_action_dim:
            raise ValueError(f"Expected {raw_action_dim}-D {dataset} actions")
        order = np.random.default_rng(seed).permutation(len(lengths))
        nval = max(1, round(len(lengths) * val_fraction))
        if nval >= len(lengths):
            raise ValueError("Validation split leaves no training episodes")
        val = set(order[:nval].tolist())
        splits = {"train": [], "valid": []}
        total = np.zeros(raw_action_dim, dtype=np.float64)
        squares = total.copy()
        count = 0
        terminal_padding = 0
        for i, (offset, length) in enumerate(zip(offsets, lengths)):
            split = "valid" if i in val else "train"
            actions = None
            if dataset == "cube":
                # The released Cube episodes end with an observation without
                # an outgoing action (all-NaN row). Exclude only that padding;
                # interior/partial nonfinite actions still indicate bad data.
                actions = np.asarray(f["action"][offset:offset + length], dtype=np.float64)
                if np.isnan(actions[-1]).all():
                    actions = actions[:-1]
                    length -= 1
                    terminal_padding += 1
                if not len(actions) or not np.isfinite(actions).all():
                    raise ValueError(f"Nonfinite or empty usable actions in episode {i}")
            splits[split].append({"episode_id": i, "offset": int(offset), "length": int(length)})
            if split == "train":
                if actions is None:
                    actions = np.asarray(f["action"][offset:offset + length], dtype=np.float64)
                if not np.isfinite(actions).all():
                    raise ValueError(f"Nonfinite action in episode {i}")
                total += actions.sum(axis=0)
                squares += (actions ** 2).sum(axis=0)
                count += len(actions)
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - mean ** 2, 1e-12))
        # Exercise actual image decompression, including any nonstandard HDF5 filters.
        for entries in splits.values():
            sample = f["pixels"][entries[0]["offset"]]
            if sample.dtype != np.uint8 or sample.ndim != 3:
                raise ValueError(f"Unexpected image format {sample.shape} {sample.dtype}")
    metadata = dict(source=preset["source"], revision=preset["revision"],
                    hdf5_path=preset["hdf5_path"], split_seed=seed,
                    validation_fraction=val_fraction, raw_action_dim=raw_action_dim,
                    action_mean=mean.tolist(), action_std=std.tolist(),
                    action_scaling="training episodes only, population mean/std",
                    splits=splits)
    if dataset == "cube":
        metadata["terminal_action_padding"] = dict(
            policy="exclude one final all-NaN action row; reject other nonfinite actions",
            trimmed_episodes=terminal_padding)
    target = root / "metadata.json"
    if target.exists() and json.loads(target.read_text()) != metadata:
        raise RuntimeError("Existing metadata differs; use a new dataset directory")
    temp = target.with_suffix(".json.partial")
    temp.write_text(json.dumps(metadata, indent=2) + "\n")
    temp.replace(target)
    print(f"Prepared {len(splits['train'])} train / {len(splits['valid'])} valid episodes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(os.environ.get("PLANNING_DATA", Path(__file__).resolve().parents[1] / "data")) / "lewm_pusht")
    p.add_argument("--dataset", choices=sorted(PRESETS), default="pusht")
    a = p.parse_args()
    prepare(a.root, dataset=a.dataset)
