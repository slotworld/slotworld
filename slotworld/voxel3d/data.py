"""Voxel-grid clips of the 3D World Simulator tasks (written by ``voxel3d.prepare_voxels``, format voxel_csr_v1).

A sample is one clip of an episode:
    video   (T, 4, D, H, W) uint8     channel 0 occupancy in {0, 255}, channels 1-3 the mean colour of occupied voxels
    cls     (T, D, H, W) uint8        0 other, 1 object, 2 robot arm, 3 gripper, 255 empty
    action  (T, 14) float32           action[t] drives frame t -> t+1, standardized with the train statistics; constant
                                      dimensions are zero, and the last step of a clip is zero
The grid axes are (z, y, x) of the workspace; metadata.json has the bounds.

``VoxelRenderDataset`` adds the image-loss targets of one frame per clip: the recorded camera images, calibration and
masks (``render/camera_<c>`` of the dataset's packed episodes) and the depth targets of ``voxel3d.prepare_render_depth``.
"""
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from voxel3d.render import read_cameras

EMPTY = 255


class VoxelEpisodeDataset(Dataset):

    def __init__(self, data_dir, split, seq_len=20, window_stride=5, expected_action_dim=None):
        self.root = Path(data_dir).expanduser()
        self.meta = json.loads((self.root / "metadata.json").read_text())
        if self.meta.get("format") != "voxel_csr_v1" or not self.meta.get("complete"):
            raise ValueError(f"{self.root}: voxel preparation is incomplete")
        split = "val" if split in ("valid", "validation") else split
        self.episodes = [int(e) for e in self.meta["splits"][split]]
        self.frames = [int(self.meta["episodes"][str(e)]["frames"]) for e in self.episodes]
        self.grid = tuple(int(v) for v in self.meta["grid_zyx"])
        self.seq_len, self.stride = int(seq_len), int(window_stride)
        self.mean = np.asarray(self.meta["action_mean"], np.float32)
        std = np.asarray(self.meta["action_std"], np.float32)
        self.live = std > 1e-6                                   # constant dimensions carry nothing
        self.std = np.where(self.live, std, 1.0).astype(np.float32)
        self.action_dim = len(self.mean)
        if expected_action_dim is not None and expected_action_dim != self.action_dim:
            raise ValueError(f"Expected action_dim {expected_action_dim}, the data has {self.action_dim}")
        self.counts = np.asarray([max(0, (n - self.seq_len) // self.stride + 1) for n in self.frames], np.int64)
        self.cumulative = self.counts.cumsum()
        if not len(self.cumulative) or self.cumulative[-1] == 0:
            raise ValueError(f"No complete windows in {split}")
        self.handles = {}

    def __len__(self):
        return int(self.cumulative[-1])

    def __getstate__(self):
        return {**self.__dict__, "handles": {}}

    def file(self, episode):
        if episode not in self.handles:
            if len(self.handles) > 64:
                self.handles.pop(next(iter(self.handles))).close()
            self.handles[episode] = h5py.File(self.root / f"episode_{self.episodes[episode]}.h5", "r")
        return self.handles[episode]

    def episode_at(self, index):
        """(episode position in the split, first frame) of window ``index``."""
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self.cumulative, index, side="right"))
        return episode, (index - (int(self.cumulative[episode - 1]) if episode else 0)) * self.stride

    def read(self, episode, start, steps):
        f = self.file(episode)
        off = f["offsets"][start:start + steps + 1]
        a, b = int(off[0]), int(off[-1])
        idx, rgb, cls = f["idx"][a:b], f["rgb"][a:b], f["cls"][a:b]
        nvox = int(np.prod(self.grid))
        flat = np.repeat(np.arange(steps), np.diff(off)) * nvox + idx
        video = np.zeros((4, steps * nvox), np.uint8)
        video[0, flat] = 255
        video[1:, flat] = rgb.T
        labels = np.full(steps * nvox, EMPTY, np.uint8)
        labels[flat] = cls
        action = (f["action"][start:start + steps] - self.mean) / self.std * self.live
        action[-1] = 0
        return dict(video=torch.from_numpy(video.reshape(4, steps, *self.grid).transpose(1, 0, 2, 3, 4).copy()),
                    cls=torch.from_numpy(labels.reshape(steps, *self.grid)),
                    action=torch.from_numpy(action.astype(np.float32)))

    def __getitem__(self, index):
        episode, start = self.episode_at(index)
        return self.read(episode, start, self.seq_len)

    def get_full_episode(self, episode):
        """Every frame of the episode at this position of the split."""
        return self.read(episode, 0, self.frames[episode])


class VoxelRenderDataset(VoxelEpisodeDataset):
    """Voxel clips with the image-loss targets of one random frame per clip (``render_frame``, ``render_cams``):
    ``render_cams_per_clip`` of the ``render_cameras`` recorded at that frame, each with its depth target."""

    def __init__(self, *args, render_dir, render_depth_dir, render_cameras=(0, 1, 2, 3), render_cams_per_clip=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.render_dir, self.render_cameras = Path(render_dir).expanduser(), list(render_cameras)
        self.render_depth_dir = Path(render_depth_dir).expanduser()
        self.render_k = int(render_cams_per_clip)
        self._packed, self._depth = {}, {}

    def __getstate__(self):
        return {**super().__getstate__(), "_packed": {}, "_depth": {}}

    def _open(self, cache, path):
        if path not in cache:
            if len(cache) > 32:
                cache.pop(next(iter(cache))).close()
            cache[path] = h5py.File(path, "r")
        return cache[path]

    def render_targets(self, episode, t, rng=None):
        """The cameras of frame t of the episode at this position of the split: list of dicts (numpy)."""
        import cv2
        cv2.setNumThreads(1)
        ep = self.episodes[episode]
        f = self._open(self._packed, self.render_dir / "packed" / f"episode_{ep}.hdf5")
        if int(f.attrs["num_frames"]) != self.frames[episode]:
            raise ValueError(f"episode {ep}: {f.attrs['num_frames']} packed frames, {self.frames[episode]} voxel frames")
        ids = [c for c in self.render_cameras if f"render/camera_{c}" in f and np.isfinite(f[f"render/camera_{c}/viewmat"][t]).all()]
        if rng is not None and self.render_k and len(ids) > self.render_k:
            ids = sorted(rng.choice(ids, self.render_k, replace=False).tolist())
        cams = read_cameras(f, t, ids)
        depth = self._open(self._depth, self.render_depth_dir / f"episode_{ep}.hdf5")
        for cam in cams:
            d = cv2.imdecode(np.asarray(depth[f"camera_{cam['cid']}"][t], np.uint8), cv2.IMREAD_UNCHANGED)
            assert d.shape == cam["rgb"].shape[:2], (ep, t, cam["cid"], d.shape)
            cam["depth"] = d.astype(np.float32) / 1000.0                 # metres, 0 where no depth point lands
        return cams

    def __getitem__(self, index):
        episode, start = self.episode_at(index)
        item = self.read(episode, start, self.seq_len)
        rng = np.random.default_rng([index, int(time.time_ns() % 2 ** 31)])
        r = int(rng.integers(min(1, self.seq_len - 1), self.seq_len))
        item["render_frame"] = torch.tensor(r, dtype=torch.long)
        item["render_cams"] = self.render_targets(episode, start + r, rng)
        return item


def collate(items):
    """The default collate, with ``render_cams`` kept as a list per clip (the camera crops differ in size)."""
    cams = [it.pop("render_cams") for it in items] if "render_cams" in items[0] else None
    batch = default_collate(items)
    if cams is not None:
        batch["render_cams"] = cams
    return batch
