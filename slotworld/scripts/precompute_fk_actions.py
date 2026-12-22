"""Precompute the forward-kinematics actions of the bimanual episodes and cache them on disk.

Training and evaluation read the cache, so only this script needs SAPIEN, which
needs a working Vulkan driver, and the other forward-kinematics packages (see
"Data" in the top-level README).

Usage (from slotworld/):
    python scripts/precompute_fk_actions.py \
        --data_dir data/iws/bimanual_rope \
        --action_primitive bimanual_rope \
        --splits train val
"""
import argparse
import glob
import os
import sys

import h5py
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SA_ROOT = os.path.dirname(_HERE)
if _SA_ROOT not in sys.path:
    sys.path.insert(0, _SA_ROOT)

from lib.fk_action import ACTION_PRIMITIVE_DIMS, _get_kin_helper  # noqa: E402
from lib.mujoco_dataset import compute_fk_actions, fk_cache_file  # noqa: E402


def precompute_split(
    split_dir: str,
    overwrite: bool,
    action_primitive: str,
) -> int:
    episode_files = sorted(glob.glob(os.path.join(split_dir, "*.hdf5")))
    if not episode_files:
        print(f"[precompute] no episodes in {split_dir}, skipping")
        return 0
    n_done = 0
    for path in episode_files:
        cache_file = fk_cache_file(path, action_primitive)
        if os.path.exists(cache_file) and not overwrite:
            n_done += 1
            continue
        with h5py.File(path, "r") as f:
            action = compute_fk_actions(f, action_primitive)
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        np.save(cache_file, action)
        n_done += 1
        if n_done % 50 == 0:
            print(f"[precompute] {split_dir}: {n_done}/{len(episode_files)}")
    print(f"[precompute] {split_dir}: cached {n_done}/{len(episode_files)} episodes")
    return n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_dir",
        required=True,
        help="IWS task directory, e.g. data/iws/pusht",
    )
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument(
        "--action_primitive",
        choices=sorted(ACTION_PRIMITIVE_DIMS),
        default="bimanual_push",
    )
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    _get_kin_helper()  # build SAPIEN/KinHelper once up front (fails fast if Vulkan is down)
    total = 0
    for split in args.splits:
        total += precompute_split(
            os.path.join(args.data_dir, split),
            args.overwrite,
            args.action_primitive,
        )
    print(f"[precompute] DONE: {total} episode action arrays cached.", flush=True)
    os._exit(0)  # avoid SAPIEN teardown segfault noise


if __name__ == "__main__":
    main()
