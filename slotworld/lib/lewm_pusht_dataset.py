"""Official LeWM flat HDF5, with episode-disjoint splits and action blocks.

With frame skip k, observation i is pixels[t+i*k] and action i is the
concatenation of actions[t+i*k:t+(i+1)*k], in time order. The last block
is returned for the batch contract but is not a prediction target.
"""
import json
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .langtable_h5_dataset import LanguageTableH5Dataset


class LeWMPushTDataset(Dataset):
    collate_fn = staticmethod(LanguageTableH5Dataset.collate_fn)

    def __init__(self, data_dir, split, seq_len=4, img_size=224, frameskip=5,
                 window_stride=1, expected_action_dim=10):
        self.root = Path(data_dir)
        self.metadata = json.loads((self.root / "metadata.json").read_text())
        self.path = self.root / self.metadata["hdf5_path"]
        self.seq_len, self.frameskip = int(seq_len), int(frameskip)
        self.stride, self.img_size = int(window_stride), int(img_size)
        if min(self.seq_len, self.frameskip, self.stride) < 1:
            raise ValueError("seq_len, frameskip, window_stride must be positive")
        self.action_dim = self.frameskip * self.metadata["raw_action_dim"]
        if expected_action_dim != self.action_dim:
            raise ValueError(f"Expected action_dim {self.action_dim}, got {expected_action_dim}")
        split = "valid" if split == "val" else split
        self.episodes = self.metadata["splits"][split]
        self.mean = np.asarray(self.metadata["action_mean"], dtype=np.float32)
        self.std = np.asarray(self.metadata["action_std"], dtype=np.float32)
        span = self.seq_len * self.frameskip
        self.counts = np.array([max(0, (e["length"] - span) // self.stride + 1)
                                for e in self.episodes], dtype=np.int64)
        self.cumulative = self.counts.cumsum()
        self._file = None
        if not len(self.cumulative) or self.cumulative[-1] == 0:
            raise ValueError("No complete temporal windows in this split")
        print(f"[LeWMPushT] {split}: {len(self.episodes)} episodes, {len(self)} windows, "
              f"{self.seq_len} frames, frameskip={self.frameskip}, action_dim={self.action_dim}")

    def __len__(self):
        return int(self.cumulative[-1])

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def get_full_episode(self, index):
        """Every frameskip-th frame of the episode containing window `index`.

        Same format and normalization as __getitem__; used by the slot
        visualizer for full-episode open-loop rollouts.
        """
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = int(np.searchsorted(self.cumulative, index, side="right"))
        episode = self.episodes[ep]
        steps = int(episode["length"]) // self.frameskip
        if steps < 1:
            raise ValueError("Episode is shorter than one action block")
        offset = int(episode["offset"])
        end = offset + steps * self.frameskip
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        frames = self._file["pixels"][offset:end:self.frameskip]
        if frames.shape[-1] != 3 and frames.shape[1] == 3:
            frames = frames.transpose(0, 2, 3, 1)
        if frames.shape[1:3] != (self.img_size, self.img_size):
            frames = np.stack([np.asarray(Image.fromarray(f).resize(
                (self.img_size, self.img_size), Image.Resampling.BILINEAR)) for f in frames])
        action = np.asarray(self._file["action"][offset:end], dtype=np.float32)
        action = ((action - self.mean) / self.std).reshape(steps, self.action_dim)
        return {"video": torch.from_numpy(frames.astype(np.float32) / 255.),
                "action": torch.from_numpy(action)}

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = int(np.searchsorted(self.cumulative, index, side="right"))
        previous = int(self.cumulative[ep - 1]) if ep else 0
        start = (index - previous) * self.stride
        offset = self.episodes[ep]["offset"] + start
        end = offset + self.seq_len * self.frameskip
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        frames = self._file["pixels"][offset:end:self.frameskip]
        if frames.ndim != 4:
            raise ValueError(f"Expected rank-4 RGB pixels, got {frames.shape}")
        if frames.shape[-1] != 3 and frames.shape[1] == 3:
            frames = frames.transpose(0, 2, 3, 1)
        if frames.dtype != np.uint8 or frames.shape[-1] != 3:
            raise ValueError(f"Expected uint8 RGB pixels, got {frames.dtype}, {frames.shape}")
        if frames.shape[1:3] != (self.img_size, self.img_size):
            frames = np.stack([np.asarray(Image.fromarray(f).resize(
                (self.img_size, self.img_size), Image.Resampling.BILINEAR)) for f in frames])
        action = np.asarray(self._file["action"][offset:end], dtype=np.float32)
        action = ((action - self.mean) / self.std).reshape(self.seq_len, self.action_dim)
        return {"video": torch.from_numpy(frames.astype(np.float32) / 255.),
                "action": torch.from_numpy(action)}
