"""Prepare Patch Policy's two-cube demonstrations for training the two-cube SlotWorld encoder (dataset `patch_policy`).

Writes <out>/two_cube.h5 (pixels uint8 [N, 224, 224, 3], action float32 [N, 5], episodes in order; about 12 GB) and
<out>/metadata.json (episode split and training-only action scaling), the layout lib/lewm_pusht_dataset.py reads.

    python scripts/prepare_patch_policy_cube.py --src data/patch_policy/cube_dataset.zip --out data/patch_policy/two_cube_wm
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc.two_cube import Episodes  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/patch_policy/cube_dataset.zip", help="cube_dataset.zip or its unpacked folder")
    ap.add_argument("--splits", type=Path, default=Path("configs/bc/two_cube_splits.json"))
    ap.add_argument("--out", type=Path, default=Path("data/patch_policy/two_cube_wm"))
    a = ap.parse_args()
    episodes = Episodes(a.src)
    lengths = episodes.lengths()
    splits = json.loads(a.splits.read_text())
    if sorted(splits["train"] + splits["valid"]) != list(range(len(lengths))):
        raise ValueError("the splits do not cover every episode exactly once")
    actions = episodes.actions().numpy().astype(np.float32)
    actions = [actions[i, :n] for i, n in enumerate(lengths)]  # without the padding past each episode
    offsets = np.cumsum([0] + lengths)

    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / "two_cube.h5.part"
    with h5py.File(tmp, "w") as f:
        f.create_dataset("action", data=np.concatenate(actions))
        pixels = f.create_dataset("pixels", (sum(lengths), 224, 224, 3), dtype=np.uint8, chunks=(1, 224, 224, 3))
        for i, n in enumerate(lengths):
            frames = np.asarray(episodes.frames(i))  # float32 holding integers in 0-255
            if frames.shape != (n, 224, 224, 3):
                raise ValueError(f"episode {i}: {frames.shape}")
            pixels[offsets[i]:offsets[i + 1]] = frames.astype(np.uint8)
            if i % 50 == 0:
                print(f"episode {i}/{len(lengths)}", flush=True)
    tmp.replace(a.out / "two_cube.h5")

    train = np.concatenate([actions[i] for i in splits["train"]])
    metadata = dict(source="gaoyuezhou/patch-policy-datasets", revision=splits["dataset_revision"],
                    hdf5_path="two_cube.h5", raw_action_dim=5,
                    action_mean=train.mean(0).tolist(), action_std=train.std(0).tolist(),
                    splits={k: [dict(episode_id=i, offset=int(offsets[i]), length=lengths[i]) for i in splits[k]]
                            for k in ("train", "valid")})
    (a.out / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")


if __name__ == "__main__":
    main()
