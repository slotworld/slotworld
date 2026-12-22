"""Manifest-backed HDF5 dataset (dataset type "languagetable").

Used for the real air hockey data.  The type name is historical: the format
was first written for LanguageTable and the air hockey data reuse it.  The
root contains one ``h5_manifest.json`` plus HDF5 shards under ``train/``,
``valid/``, and ``test/``.  The manifest is the source of truth: this loader
never globs ``*.h5`` files.

Returned samples match the batch contract of the training loop:

    video:  (T, H, W, 3) float32 in [0, 1]
    action: (T, A)       float32
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

_FORMAT = "langtable_action_h5_v1"


class LanguageTableH5Dataset(Dataset):
    """Sliding windows over the episodes of one manifest split.

    Args:
        data_dir: Root containing ``h5_manifest.json`` and split shard dirs.
        split: Dataset split. ``val`` resolves to manifest split ``valid``.
        seq_len: Consecutive frames/actions returned per sample.
        img_size: Resize frames to this resolution if needed. An integer means
            a square; ``[height, width]`` preserves a rectangular aspect ratio.
        crop_box: Optional fixed PIL-style crop ``[left, top, right, bottom]``
            applied before resizing.
        window_stride: Stride between the starts of consecutive windows.
        include_last_window: Append the final valid start when the stride would
            otherwise omit the episode tail.
        expected_action_dim: Action dimension of the model; a mismatch raises.
    """

    def __init__(
        self,
        data_dir: str,
        split: str,
        seq_len: int,
        img_size: int | tuple[int, int] | list[int],
        expected_action_dim: int,
        crop_box: tuple[int, int, int, int] | list[int] | None = None,
        window_stride: int = 1,
        include_last_window: bool = False,
    ):
        super().__init__()
        self.root_dir = Path(data_dir)
        self.split = "valid" if split == "val" else split
        self.seq_len = int(seq_len)
        self.image_hw = (
            tuple(int(v) for v in img_size)
            if isinstance(img_size, (tuple, list)) else (int(img_size),) * 2
        )
        self.crop_box = crop_box
        self._h5_files: dict[str, h5py.File] = {}

        manifest = json.loads((self.root_dir / "h5_manifest.json").read_text())
        if manifest.get("format") != _FORMAT:
            raise ValueError(
                f"Unsupported manifest format {manifest.get('format')!r} in {self.root_dir}; "
                f"expected {_FORMAT!r}"
            )
        self.action_dim = int(manifest["action_dim"])
        if self.action_dim != expected_action_dim:
            raise ValueError(
                f"The data have action_dim={self.action_dim}, "
                f"but the model expects action_dim={expected_action_dim}"
            )

        entries = manifest["splits"][self.split]
        self.episodes = [e for e in entries if int(e["length"]) >= self.seq_len]
        if not self.episodes:
            raise FileNotFoundError(
                f"No episodes with at least {self.seq_len} frames in split "
                f"{self.split!r} of {self.root_dir}"
            )

        self._index: list[tuple[int, int]] = []
        for ep_idx, episode in enumerate(self.episodes):
            last_start = int(episode["length"]) - self.seq_len
            starts = list(range(0, last_start + 1, window_stride))
            if include_last_window and starts[-1] != last_start:
                starts.append(last_start)
            self._index.extend((ep_idx, start) for start in starts)

        print(
            f"[LanguageTableH5Dataset] {self.split}: {len(self.episodes)} episodes "
            f"({len(entries) - len(self.episodes)} shorter than {self.seq_len} frames skipped), "
            f"{len(self._index)} windows, action_dim={self.action_dim}"
        )

    def _open_shard(self, shard: str) -> h5py.File:
        """Return an open HDF5 file handle, opened once per DataLoader worker."""
        if shard not in self._h5_files:
            self._h5_files[shard] = h5py.File(self.root_dir / shard, "r")
        return self._h5_files[shard]

    def __getstate__(self):
        return {**self.__dict__, "_h5_files": {}}

    def _load(self, episode: dict, frames: slice) -> dict[str, torch.Tensor]:
        group = self._open_shard(episode["shard"])["episodes"][episode["key"]]
        images = group["images"][frames]
        if self.crop_box is not None:
            left, top, right, bottom = self.crop_box
            images = images[:, top:bottom, left:right]
        if images.shape[1:3] != self.image_hw:
            size = self.image_hw[::-1]
            images = np.stack([
                np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR))
                for frame in images
            ])
        return {
            "video": torch.from_numpy(images.astype(np.float32) / 255.0),
            "action": torch.from_numpy(group["actions"][frames].astype(np.float32)),
        }

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, start = self._index[idx]
        return self._load(self.episodes[ep_idx], slice(start, start + self.seq_len))

    def get_full_episode(self, sample_idx: int) -> dict[str, torch.Tensor]:
        """Return the full underlying episode for a dataset sample index."""
        episode = self.episodes[self._index[sample_idx][0]]
        return self._load(episode, slice(0, int(episode["length"])))

    @staticmethod
    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {key: torch.stack([item[key] for item in batch]) for key in ("video", "action")}
