"""HDF5 dataset loader for the real bimanual episodes (dataset type "mujoco").

The type name is historical: these are the real robot datasets of Interactive
World Simulator (IWS; T-Pushing, Rope, Mug Grasping, Pile Sweeping), stored one
HDF5 file per episode in ``train/`` and ``val/``:

    action:                    (T, A)       raw robot control commands
    obs/images/<camera>:       (T, H, W, 3) uint8 RGB
    obs/joint_pos:             (T, 14)      recorded joint state
    obs/world_t_robot_base:    robot base poses

The action the model sees is the *next* end-effector target,
``action[t] = FK(joint_pos[t+1])`` (last frame repeated), so ``action[t]`` drives
the transition from frame ``t`` to ``t+1``. The forward kinematics are those of
IWS (lib/fk_action.py) and are read from an on-disk cache written by
scripts/precompute_fk_actions.py.
"""

import glob
import os
from typing import List, Tuple

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .fk_action import action_primitive_dim, episode_joint_pos_to_iws_action

# Per-worker HDF5 file handle cache: each DataLoader worker is its own process,
# and keeping the files open avoids an open/close per sample.
_worker_open_files: dict = {}


def _open_cached(path: str) -> h5py.File:
    """Return an open (read-only) HDF5 file handle, reusing the previous one."""
    if path not in _worker_open_files:
        _worker_open_files[path] = h5py.File(path, "r")
    return _worker_open_files[path]


def fk_cache_file(episode_path: str, action_primitive: str) -> str:
    """On-disk cache path of an episode's forward-kinematics actions."""
    cache_dir = os.path.join(os.path.dirname(episode_path), "_fk_action_cache")
    if action_primitive != "bimanual_push":
        cache_dir = os.path.join(cache_dir, action_primitive)
    return os.path.join(cache_dir, os.path.basename(episode_path) + ".npy")


def compute_fk_actions(episode: h5py.File, action_primitive: str) -> np.ndarray:
    """The IWS end-effector action of every frame, (T, A). Needs the forward-kinematics packages."""
    base_key = "obs/world_t_robot_base" if "obs/world_t_robot_base" in episode else "robot_bases"
    return episode_joint_pos_to_iws_action(
        episode["obs/joint_pos"][:].astype(np.float64),
        episode[base_key][:].astype(np.float64),
        action_primitive=action_primitive,
        stored_action_seq=episode["action"][:].astype(np.float64),
    )


class MuJoCoHDF5Dataset(Dataset):
    """Sliding windows over the episodes of one split.

    A sample is ``video`` (seq_len, img_size, img_size, 3) float32 in [0, 1],
    channels last, and ``action`` (seq_len, A) float32, range-normalized to
    [-1, 1] per dimension with the min/max of the *training* episodes (computed
    on first use and cached in ``train/``).

    Args:
        data_dir:         Task folder containing ``train/`` and ``val/``.
        split:            ``"train"`` or ``"val"``.
        seq_len:          Number of consecutive frames per sample.
        img_size:         Frames are centre-cropped to a square and resized to this.
        camera_key:       Name of the camera dataset inside ``obs/images/``.
        skip_idx:         Stride between the starts of consecutive windows.
        action_primitive: IWS action primitive of the task: ``bimanual_push``,
                          ``bimanual_rope``, ``single_grasp`` or ``bimanual_sweep``.
        expected_action_dim: Action dimension of the model; a mismatch raises.
        skip_invalid_files: Skip unreadable or too-short episodes (used by the
                          evaluation; training raises on them).
    """

    def __init__(
        self,
        data_dir: str,
        split: str,
        seq_len: int,
        img_size: int,
        camera_key: str,
        skip_idx: int,
        action_primitive: str,
        expected_action_dim: int,
        skip_invalid_files: bool = False,
    ):
        self.seq_len          = seq_len
        self.img_size         = img_size
        self.action_primitive = action_primitive
        self.action_dim       = action_primitive_dim(action_primitive)
        self._image_path      = f"obs/images/{camera_key}"
        if expected_action_dim != self.action_dim:
            raise ValueError(
                f"Action primitive {action_primitive!r} has action_dim={self.action_dim}, "
                f"but the model expects action_dim={expected_action_dim}"
            )

        split_dir = os.path.join(data_dir, split)
        self.episode_files = sorted(glob.glob(os.path.join(split_dir, "*.hdf5")))
        if skip_invalid_files:
            self.episode_files = [path for path in self.episode_files if self._is_valid(path)]
        if not self.episode_files:
            raise FileNotFoundError(f"No HDF5 episodes found in {split_dir}")

        # FK-derived actions of each episode, computed or read once per process.
        self._fk_action_cache: dict = {}

        # Window index: (episode, first frame) for every skip_idx-th window.
        self._ep_lengths: List[int] = []
        self._index: List[Tuple[int, int]] = []
        for ep_idx, path in enumerate(self.episode_files):
            with h5py.File(path, "r") as f:
                if self._image_path not in f:
                    raise KeyError(
                        f"Camera {self._image_path!r} is missing from {path}; "
                        f"available: {sorted(f['obs/images'].keys())}"
                    )
                length = int(f["action"].shape[0])
            self._ep_lengths.append(length)
            self._index += [(ep_idx, start) for start in range(0, length - seq_len + 1, skip_idx)]
        print(
            f"[MuJoCoHDF5Dataset] {split}: {len(self.episode_files)} episodes, "
            f"{len(self._index)} windows, camera={camera_key}, "
            f"action_primitive={action_primitive}, action_dim={self.action_dim}"
        )

        self._action_min, self._action_max = self._training_action_range(os.path.join(data_dir, "train"))

    def _is_valid(self, path: str) -> bool:
        try:
            with h5py.File(path, "r") as f:
                images, action = f[self._image_path], f["action"]
                n = min(len(images), len(action))
                if n < self.seq_len:
                    raise ValueError(f"only {n} frames; need at least seq_len={self.seq_len}")
                # Touch both ends, so that a truncated file is rejected here.
                _ = action[0], action[-1], images[0, 0, 0, 0], images[-1, 0, 0, 0]
            return True
        except (OSError, KeyError, ValueError) as exc:
            print(f"[MuJoCoHDF5Dataset] skipping invalid episode {path}: {exc}")
            return False

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #

    def _raw_action(self, path: str) -> np.ndarray:
        """(T, action_dim) actions of an episode before normalization: the FK pose one step ahead."""
        if path not in self._fk_action_cache:
            cache_file = fk_cache_file(path, self.action_primitive)
            if os.path.exists(cache_file):
                fk = np.load(cache_file).astype(np.float32)
            else:
                fk = compute_fk_actions(_open_cached(path), self.action_primitive)
            self._fk_action_cache[path] = np.concatenate([fk[1:], fk[-1:]])
        return self._fk_action_cache[path]

    def _training_action_range(self, train_dir: str) -> Tuple[np.ndarray, np.ndarray]:
        """Per-dimension min/max of the training actions, cached in ``train_dir``."""
        name = "" if self.action_primitive == "bimanual_push" else f"{self.action_primitive}_"
        cache_file = os.path.join(train_dir, f"action_stats_{name}fk_next.npz")
        if not os.path.exists(cache_file):
            print(f"[MuJoCoHDF5Dataset] computing {cache_file}")
            actions = [self._raw_action(p) for p in sorted(glob.glob(os.path.join(train_dir, "*.hdf5")))]
            tmp = f"{cache_file}.{os.getpid()}.npz"      # several DDP ranks may write it at once
            np.savez(tmp, min=np.min([a.min(axis=0) for a in actions], axis=0),
                     max=np.max([a.max(axis=0) for a in actions], axis=0))
            os.replace(tmp, cache_file)
        stats = np.load(cache_file)
        return stats["min"].astype(np.float32), stats["max"].astype(np.float32)

    # ------------------------------------------------------------------ #
    # Samples
    # ------------------------------------------------------------------ #

    def _load(self, ep_idx: int, frames: slice) -> dict:
        path   = self.episode_files[ep_idx]
        images = _open_cached(path)[self._image_path][frames].astype(np.float32) / 255.0
        if images.shape[1] != self.img_size:
            images = _resize_nhwc(images, self.img_size)
        rng = self._action_max - self._action_min
        rng = np.where(rng < 1e-8, 1.0, rng)   # avoid division by zero
        action = (self._raw_action(path)[frames] - self._action_min) / rng * 2.0 - 1.0
        return {"video": torch.from_numpy(images), "action": torch.from_numpy(action)}

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        ep_idx, start = self._index[idx]
        return self._load(ep_idx, slice(start, start + self.seq_len))

    def get_full_episode(self, ep_idx: int) -> dict:
        """Every frame of an episode. The argument is an episode index, not a window index."""
        return self._load(ep_idx, slice(None))

    @staticmethod
    def collate_fn(batch: list) -> dict:
        return {key: torch.stack([b[key] for b in batch]) for key in ("video", "action")}


def _center_crop_nhwc(images: np.ndarray) -> np.ndarray:
    """Center-crop a (N, H, W, C) array to square (N, min(H,W), min(H,W), C)."""
    H, W = images.shape[1], images.shape[2]
    s = min(H, W)
    top  = (H - s) // 2
    left = (W - s) // 2
    return images[:, top:top + s, left:left + s, :]


def _resize_nhwc(images: np.ndarray, size: int) -> np.ndarray:
    """Center-crop to square then INTER_AREA resize to (N, size, size, C), as IWS does."""
    images = _center_crop_nhwc(images)
    out = np.empty((images.shape[0], size, size, images.shape[3]), dtype=images.dtype)
    for i, img in enumerate(images):
        out[i] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return out
