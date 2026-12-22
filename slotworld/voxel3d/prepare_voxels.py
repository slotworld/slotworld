"""Voxel episodes of the 3D World Simulator dataset (https://huggingface.co/datasets/jwang771/3d-world-simulator).

    python -m voxel3d.prepare_voxels --task cloth --src data/3dws/hub/data/processed/cloth --out data/3dws/cloth_vox128 --workers 32

Each frame's depth maps (all cameras, the dataset's outlier-filtered pixel mask) are lifted to world points as the
dataset's own loader does (pinhole K_ir, E_cam2world) and binned on the task's grid: the authors' workspace box at their
finest occupancy level (cloth 128 x 64 x 128 voxels, x y z), or at twice their bottleneck grid (T-pushing 128 x 128 x
32, assembly 128 x 32 x 128, box packing 128 x 128 x 64), so that their robot and gripper labels exist at the same size.
A voxel is labelled object when most of its points carry the camera's object mask. The files are read with h5py, PyAV
and OpenCV only.

Output, one HDF5 per episode (sparse, CSR over frames; flat voxel index = (iz * ny + iy) * nx + ix):
    offsets (T+1,) int64        rows of frame t are offsets[t]:offsets[t+1]
    idx (N,) int32, rgb (N, 3) uint8 (mean colour of the points), count (N,) uint8 (points, clipped at 255)
    cls (N,) uint8              0 other (table, background), 1 object, 2 robot arm, 3 gripper
    action (T, 14) float32      commanded Cartesian pose and gripper of both arms (raw)
    joint_pos (T, 14) float32
    cams/<c>/K (3, 3), E_cam2world (4, 4), hw (2,)       the fixed cameras at frame 0
and metadata.json: grid, bounds, splits, per-episode lengths, action mean/std over the train episodes.
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker process

import av
import cv2
import h5py
import numpy as np

cv2.setNumThreads(1)

# The authors' workspace boxes (their tasks.py). Class 1 is the dataset's object mask (cloth: the cloth; T-pushing: the T;
# assembly: the plug, the socket and the third object together).
GRIDS = {"cloth": dict(grid=(128, 64, 128), x=(-0.35, 0.35), y=(-0.16, 0.26), z=(-0.09, 0.28), fixed_cams=(0, 1, 2),
                       classes=["other", "cloth", "robot", "gripper"]),
         "pusht": dict(grid=(128, 128, 32), x=(-0.48, 0.38), y=(-0.37, 0.37), z=(-0.1, 0.2), fixed_cams=(0, 1, 2)),
         "assembly": dict(grid=(128, 32, 128), x=(-0.34, 0.24), y=(-0.095, 0.12), z=(-0.085, 0.295), fixed_cams=(0, 1, 2)),
         "box": dict(grid=(128, 128, 64), x=(-0.48, 0.39), y=(-0.35, 0.37), z=(-0.09, 0.3), fixed_cams=(0, 1, 2))}


class Ffv1:
    """Frames of an FFV1-per-frame dataset (attrs h5video='ffv1', shape, dtype, extradata), as the dataset stores depth."""

    def __init__(self, ds):
        self.ds = ds
        self.shape = tuple(int(v) for v in ds.attrs["shape"])
        self.dtype = np.dtype(str(ds.attrs["dtype"]))
        self.fmt = "gray16le" if self.dtype.itemsize == 2 else ("rgb24" if len(self.shape) == 4 else "gray")
        c = av.CodecContext.create("ffv1", "r")
        c.width, c.height = self.shape[2], self.shape[1]
        c.pix_fmt = {"gray16le": "gray16le", "rgb24": "bgr0", "gray": "gray"}[self.fmt]
        c.extradata = bytes(ds.attrs["extradata"])
        c.thread_count = 1
        c.open()
        self.dec = c

    def __getitem__(self, t):
        a = self.dec.decode(av.Packet(self.ds[t].tobytes()))[0].to_ndarray(format=self.fmt)
        return a.view(self.dtype) if self.fmt == "gray16le" else a


def frames_of(ds):
    return Ffv1(ds) if "h5video" in ds.attrs else ds


def unpack(row, n):
    return np.unpackbits(row)[:n].astype(bool)


def episode(job):
    src, dst, task = job
    g = GRIDS[task]
    nx, ny, nz = g["grid"]
    lo = np.array([g["x"][0], g["y"][0], g["z"][0]], np.float32)
    size = np.array([g["x"][1] - g["x"][0], g["y"][1] - g["y"][0], g["z"][1] - g["z"][0]], np.float32)
    dims = np.array([nx, ny, nz])
    nvox = nx * ny * nz
    with h5py.File(src, "r") as f:
        T, H, W = int(f.attrs["num_frames"]), int(f.attrs["H"]), int(f.attrs["W"])
        cams = [int(c) for c in f.attrs["cam_ids"]]
        mask_key = "filter_mask" if "filter_kind" in f.attrs else "valid_mask"
        depth = {c: frames_of(f[f"img/camera_{c}/depth"]) for c in cams}
        labels = {}
        for name in ("robot", "gripper"):
            lv = f[f"labels/{name}"]
            match = [k for k in lv if tuple(int(v) for v in lv[k].attrs["shape"]) == (nz, ny, nx)]
            assert len(match) == 1, (name, {k: tuple(lv[k].attrs["shape"]) for k in lv})   # the level on this grid
            labels[name] = lv[match[0]]
        if "bounds" in f["labels"].attrs:
            b = np.asarray(f["labels"].attrs["bounds"], np.float32).reshape(2, 3)
            assert np.allclose(b[0], lo, atol=1e-4) and np.allclose(b[1], lo + size, atol=1e-4), b
        offsets, idx_all, rgb_all, cnt_all, cls_all = [0], [], [], [], []
        for t in range(T):
            pts, cols, obj = [], [], []
            for c in cams:
                d = np.asarray(depth[c][t], np.float32)
                valid = unpack(f[f"img/camera_{c}/{mask_key}"][t], H * W).reshape(H, W)
                bgr = cv2.imdecode(np.asarray(f[f"img/camera_{c}/rgb_in_ir"][t]), cv2.IMREAD_COLOR)
                vy, vx = np.nonzero(valid)
                if not len(vy):
                    continue
                z = d[vy, vx]
                K = f[f"cam/camera_{c}/K_ir"][t]
                E = f[f"cam/camera_{c}/E_cam2world"][t]
                p = np.stack([(vx - K[0, 2]) * z / K[0, 0], (vy - K[1, 2]) * z / K[1, 1], z], -1).astype(np.float32)
                pts.append(p @ E[:3, :3].T.astype(np.float32) + E[:3, 3].astype(np.float32))
                cols.append(bgr[vy, vx, ::-1])
                obj.append(f[f"img/camera_{c}/obj_mask"][t][vy, vx] > 0)
            if pts:
                pts, cols, obj = np.concatenate(pts), np.concatenate(cols), np.concatenate(obj)
                ijk = np.floor((pts - lo) / size * dims).astype(np.int64)
                ok = np.isfinite(pts).all(1) & (ijk >= 0).all(1) & (ijk < dims).all(1)
                ijk, cols, obj = ijk[ok], cols[ok], obj[ok]
                flat = (ijk[:, 2] * ny + ijk[:, 1]) * nx + ijk[:, 0]
                vox, inv, cnt = np.unique(flat, return_inverse=True, return_counts=True)
                rgb = np.stack([np.bincount(inv, cols[:, k].astype(np.float64), len(vox)) for k in range(3)], 1) / cnt[:, None]
                is_obj = np.bincount(inv, obj.astype(np.float64), len(vox)) / cnt > 0.5
                cls = is_obj.astype(np.uint8)
                cls[unpack(labels["robot"][t], nvox)[vox]] = 2
                cls[unpack(labels["gripper"][t], nvox)[vox]] = 3
            else:
                vox, rgb, cnt, cls = np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, np.uint8)
            idx_all.append(vox.astype(np.int32)); rgb_all.append(np.round(rgb).astype(np.uint8))
            cnt_all.append(np.minimum(cnt, 255).astype(np.uint8)); cls_all.append(cls)
            offsets.append(offsets[-1] + len(vox))
        action = f["action/cartesian_action"][:].astype(np.float32)
        joint = f["robot/joint_pos"][:].astype(np.float32)
        camera = {c: (f[f"cam/camera_{c}/K_ir"][0], f[f"cam/camera_{c}/E_cam2world"][0]) for c in g["fixed_cams"]}
    tmp = Path(str(dst) + ".tmp")
    with h5py.File(tmp, "w") as o:
        o["offsets"] = np.asarray(offsets, np.int64)
        for name, parts in (("idx", idx_all), ("rgb", rgb_all), ("count", cnt_all), ("cls", cls_all)):
            o.create_dataset(name, data=np.concatenate(parts), compression="lzf")
        o["action"], o["joint_pos"] = action, joint
        for c, (K, E) in camera.items():
            o[f"cams/{c}/K"], o[f"cams/{c}/E_cam2world"], o[f"cams/{c}/hw"] = K, E, np.array([H, W])
        o.attrs.update(frames=T, grid_zyx=(nz, ny, nx), source=str(src))
    tmp.replace(dst)
    occ = np.diff(offsets)
    return dict(file=Path(dst).name, frames=T, voxels_mean=float(occ.mean()), voxels_max=int(occ.max()),
                cls_frac=[float(np.mean(np.concatenate(cls_all) == k)) for k in range(4)],
                action_sum=action.sum(0).tolist(), action_sq=(action ** 2).sum(0).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="data/processed/<task> of the dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", required=True, choices=sorted(GRIDS))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--episodes", type=int, nargs="*", default=None, help="only these episode numbers (a test)")
    a = ap.parse_args()
    src, out = Path(a.src).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    splits = json.loads((src / "splits.json").read_text())
    todo = sorted(splits["train"] + splits["val"]) if a.episodes is None else a.episodes
    jobs = [(src / "packed" / f"episode_{e}.hdf5", out / f"episode_{e}.h5", a.task) for e in todo
            if not (out / f"episode_{e}.h5").exists()]
    print(f"{len(jobs)} of {len(todo)} episodes to do", flush=True)
    with Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(episode, jobs)):
            (out / (r["file"] + ".json")).write_text(json.dumps(r))
            if n % 10 == 0:
                print(n, r["file"], r["frames"], "frames", round(r["voxels_mean"]), "voxels/frame", flush=True)
    def summary(e):
        """The episode's statistics: the worker's record, or read back from its file (a run that was interrupted)."""
        record = out / f"episode_{e}.h5.json"
        if record.exists():
            return json.loads(record.read_text())
        with h5py.File(out / f"episode_{e}.h5", "r") as f:
            occ, action, cls = np.diff(f["offsets"][:]), f["action"][:], f["cls"][:]
        r = dict(file=f"episode_{e}.h5", frames=len(action), voxels_mean=float(occ.mean()), voxels_max=int(occ.max()),
                 cls_frac=[float(np.mean(cls == k)) for k in range(4)],
                 action_sum=action.sum(0).tolist(), action_sq=(action ** 2).sum(0).tolist())
        record.write_text(json.dumps(r))
        return r

    rows = {e: summary(e) for e in todo}
    train = [e for e in splits["train"] if e in rows]
    if train:
        n = sum(rows[e]["frames"] for e in train)
        mean = np.sum([rows[e]["action_sum"] for e in train], 0) / n
        std = np.sqrt(np.maximum(np.sum([rows[e]["action_sq"] for e in train], 0) / n - mean ** 2, 0))
    else:
        mean, std = np.zeros(14), np.ones(14)
    g = GRIDS[a.task]
    meta = dict(format="voxel_csr_v1", task=a.task, grid_zyx=[g["grid"][2], g["grid"][1], g["grid"][0]],
                bounds=dict(x=g["x"], y=g["y"], z=g["z"]), fps=10, classes=g.get("classes", ["other", "object", "robot", "gripper"]),
                splits={k: [e for e in v if e in rows] for k, v in splits.items()},
                episodes={str(e): dict(frames=rows[e]["frames"], voxels_mean=rows[e]["voxels_mean"]) for e in todo},
                action_mean=mean.tolist(), action_std=std.tolist(),
                action_constant=[bool(s < 1e-6) for s in std], complete=a.episodes is None,
                source="https://huggingface.co/datasets/jwang771/3d-world-simulator data/processed/" + a.task)
    (out / "metadata.json").write_text(json.dumps(meta, indent=1))
    print("frames", sum(r["frames"] for r in rows.values()), "voxels/frame mean",
          round(float(np.mean([r["voxels_mean"] for r in rows.values()]))), "class fractions",
          np.round(np.mean([r["cls_frac"] for r in rows.values()], 0), 3).tolist(), "->", out)
