"""Depth targets of the image head's depth loss, in the render cameras.

The recorded depth of every depth camera of a frame (``img/camera_C/depth``, metres, up to 3 m) is lifted to the world
and projected into each render camera, keeping the nearest point per pixel (as the 3D World Simulator's
``datasets/frames.warp_depth``). Done once for every frame and render camera of a processed task:

    python -m voxel3d.prepare_render_depth --src data/3dws/hub/data/processed/cloth --out data/3dws/cloth_render_depth \
        --authors_src third_party/3d-world-simulator --workers 32

Output: <out>/episode_<id>.hdf5 with, per render camera C, ``camera_C`` = (T,) PNG bytes of a uint16 image in
millimetres at the render crop size (0: no depth point lands on that pixel), and metadata.json ("verified" once every
episode was written and read back against a fresh projection of two frames). The FFV1 depth is read with the
authors' ``h5video`` (``--authors_src``) and PyAV.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import cv2  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

MAX_DEPTH = 3.0          # as the authors' Frames.depth(max_depth=3.0)


def lift(f, t):
    """World points of every depth camera of frame t (the authors' warp_depth input), float32 (N, 3)."""
    pts = []
    for c in [int(x) for x in f.attrs["cam_ids"]]:
        d = np.asarray(f[f"img/camera_{c}/depth"][t], np.float32)
        d[~np.isfinite(d) | (d > MAX_DEPTH)] = 0
        vs, us = np.nonzero(d > 0)
        z = d[vs, us]
        K = np.asarray(f[f"cam/camera_{c}/K_ir"][t], np.float32)
        E = np.asarray(f[f"cam/camera_{c}/E_cam2world"][t], np.float32)
        if not np.isfinite(E).all() or len(z) == 0:
            continue
        pc = np.stack([(us - K[0, 2]) / K[0, 0] * z, (vs - K[1, 2]) / K[1, 1] * z, z], 1)
        pts.append(pc @ E[:3, :3].T + E[:3, 3])
    return torch.from_numpy(np.concatenate(pts).astype(np.float32)) if pts else torch.zeros(0, 3)


def project(pw, K, viewmat, h, w):
    """Nearest depth per pixel of a render camera (metres, 0 where nothing lands), as the authors' warp_depth."""
    K, vm = torch.from_numpy(K), torch.from_numpy(viewmat)
    pc = pw @ vm[:3, :3].T + vm[:3, 3]
    z = pc[:, 2]
    zs = z.clamp(min=1e-6)
    u = (K[0, 0] * pc[:, 0] / zs + K[0, 2]).long()
    v = (K[1, 1] * pc[:, 1] / zs + K[1, 2]).long()
    ok = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    D = torch.full((h * w,), float("inf"))
    D.scatter_reduce_(0, v[ok] * w + u[ok], z[ok], reduce="amin")
    D[torch.isinf(D)] = 0
    return D.view(h, w).numpy()


def encode(d):
    mm = np.clip(np.round(d * 1000), 0, 65535).astype(np.uint16)
    ok, buf = cv2.imencode(".png", mm, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    assert ok
    return np.frombuffer(buf.tobytes(), np.uint8)


def decode(b):
    return cv2.imdecode(np.asarray(b, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0


def one(job):
    src, dst = job
    import h5video
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if os.path.exists(dst):
        return dst, "exists"
    tmp = dst + ".tmp"
    with h5video.File(src, "r") as f, h5py.File(tmp, "w") as o:
        T = int(f.attrs["num_frames"])
        cams = [c for c in range(8) if f"render/camera_{c}" in f]
        vl = h5py.vlen_dtype(np.uint8)
        out = {c: o.create_dataset(f"camera_{c}", (T,), dtype=vl) for c in cams}
        crops = {}
        for t in range(T):
            pw = lift(f, t)
            for c in cams:
                g = f[f"render/camera_{c}"]
                if c not in crops:
                    jpg = cv2.imdecode(np.asarray(g["jpg"][0], np.uint8), cv2.IMREAD_COLOR)
                    crops[c] = jpg.shape[:2]
                vm = np.asarray(g["viewmat"][t], np.float32)
                h, w = crops[c]
                d = project(pw, np.asarray(g["K"][t], np.float32), vm, h, w) if np.isfinite(vm).all() and len(pw) else np.zeros((h, w), np.float32)
                out[c][t] = encode(d)
        o.attrs.update(num_frames=T, units="millimetres, uint16 PNG, 0 = no point", max_depth_m=MAX_DEPTH,
                       crops=json.dumps({str(c): list(crops[c]) for c in cams}))
        # read back: shapes, and two frames against a fresh projection
        for t in (0, T // 2):
            pw = lift(f, t)
            for c in cams:
                g = f[f"render/camera_{c}"]
                vm = np.asarray(g["viewmat"][t], np.float32)
                if not np.isfinite(vm).all():
                    continue
                ref = project(pw, np.asarray(g["K"][t], np.float32), vm, *crops[c])
                got = decode(out[c][t])
                assert got.shape == ref.shape and np.abs(got - ref).max() <= 0.0006, (src, t, c)
    os.replace(tmp, dst)
    return dst, "written"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="data/processed/<task> of the dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--authors_src", required=True, help="Checkout of the 3D World Simulator code (h5video; README: Dependencies)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only the first N episodes (a test)")
    a = ap.parse_args()
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(Path(a.authors_src).expanduser()), os.environ.get("PYTHONPATH", "")) if p)
    sys.path.insert(0, str(Path(a.authors_src).expanduser()))
    src, out = Path(a.src).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    eps = sorted((src / "packed").glob("episode_*.hdf5"), key=lambda p: int(p.stem.split("_")[1]))
    if a.limit:
        eps = eps[: a.limit]
    jobs = [(str(p), str(out / p.name)) for p in eps]
    with Pool(a.workers) as pool:
        for i, (dst, what) in enumerate(pool.imap_unordered(one, jobs)):
            print(f"[{i + 1}/{len(jobs)}] {what} {Path(dst).name}", flush=True)
    done = all((out / p.name).exists() for p in eps)
    (out / "metadata.json").write_text(json.dumps(dict(src=src.name, episodes=len(eps), verified=bool(done and not a.limit),
                                                       max_depth_m=MAX_DEPTH, units="mm uint16 PNG"), indent=1))


if __name__ == "__main__":
    sys.exit(main())
