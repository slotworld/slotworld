"""The 3D table of the paper (the 3D World Simulator's Table 1 protocol) for a trained run.

Per validation episode, the slots of the real frames before ``--first`` start one open-loop rollout of ``--long`` steps
driven by the recorded actions alone; every ``--every`` steps the predicted frame is decoded, turned into Gaussians by
the image head and scored, and the scores are averaged:
  PSNR, LPIPS (VGG)   the frame drawn over the trained room into each recorded camera, over its valid pixels
  Abs Rel, d < 1.25   our Gaussians alone rasterized into each recorded depth camera (expected depth where the
                      alpha exceeds 0.5), pooled over the valid pixels of the episode set
  CD (mm)             symmetric Chamfer distance between the Gaussian centres and the observed point cloud
                      (50,000 points of each, drawn per episode with a fixed seed)
  Obj. CD (mm)        the same for the Gaussians of the object slot (best voxel IoU with the object class on the
                      last real frame) against the observed points labelled object

    python -m voxel3d.eval_table1 --run output/voxel3d/cloth_continue --packed data/3dws/eval/cloth_val_packed \\
        --authors_src third_party/3d-world-simulator --out output/voxel3d/table1_cloth.json

``--packed``: the dataset's processed validation episodes with depth images (``img/``), read with the authors' loader.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import voxel3d  # noqa: F401  (import paths)

import h5py
import numpy as np
import torch

from voxel3d.model import load_run, occupancy_threshold
from voxel3d.render import gaussians, image_metrics, lpips_vgg, rasterization, read_cameras, render, to_device
from voxel3d.rollout import decode, encode, open_loop
from voxel3d.data import VoxelEpisodeDataset

OBJECT = 1                                                               # voxel class of the manipulated object


def sub(x, n, gen):
    return x if len(x) <= n else x[torch.randperm(len(x), device=x.device, generator=gen)[:n]]


def directed(a, b):
    """Mean distance (mm) from each point of a to its nearest point of b."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(torch.cat([torch.cdist(a[i:i + 4096], b).min(1).values for i in range(0, len(a), 4096)]).mean() * 1000)


def chamfer(a, b, n, gen):
    a, b = sub(a.float(), n, gen), sub(b.float(), n, gen)
    return 0.5 * (directed(a, b) + directed(b, a))


def depth_cameras(f, t, dev):
    """The recorded depth cameras of frame t of a packed episode (authors' h5video file)."""
    out = []
    for c in [int(x) for x in f.attrs["cam_ids"]]:
        depth = torch.from_numpy(np.asarray(f[f"img/camera_{c}/depth"][t], dtype=np.float32)).to(dev)
        H, W = depth.shape
        valid = torch.from_numpy(np.unpackbits(np.asarray(f[f"img/camera_{c}/valid_mask"][t]))[: H * W].reshape(H, W).astype(bool)).to(dev)
        E = torch.from_numpy(np.asarray(f[f"cam/camera_{c}/E_cam2world"][t], dtype=np.float32)).to(dev)
        if not torch.isfinite(E).all():
            continue
        K = torch.from_numpy(np.asarray(f[f"cam/camera_{c}/K_ir"][t], dtype=np.float32)).to(dev)
        out.append(dict(depth=depth, valid=valid & (depth > 0), K=K, viewmat=torch.linalg.inv(E), H=H, W=W))
    return out


def depth_errors(g, cams):
    """Sums of the absolute relative error and of the pixels with max ratio < 1.25, and the pixel count."""
    absrel = delta = n = 0.0
    for dc in cams:
        out, alpha, _ = rasterization(g["xyz"], g["quat"], g["scale"], g["opacity"], torch.zeros_like(g["xyz"]),
                                      dc["viewmat"][None], dc["K"][None], dc["W"], dc["H"], near_plane=0.05, far_plane=10.0,
                                      render_mode="ED", rasterize_mode="antialiased")
        d = torch.where(alpha[0, ..., 0] > 0.5, out[0, ..., 0], torch.zeros_like(out[0, ..., 0]))
        gt, pr = dc["depth"][dc["valid"]], d[dc["valid"]]
        if len(gt) == 0:
            continue
        absrel += float(((pr - gt).abs() / gt).sum())
        delta += float((torch.maximum(pr / gt, gt / pr.clamp(min=1e-6)) < 1.25).sum())
        n += float(len(gt))
    return absrel, delta, n


@torch.no_grad()
def main(cli):
    sys.path.insert(0, str(Path(cli.authors_src).expanduser()))
    import h5video
    from datasets.aloha_packed import AlohaPackedPCDataset

    torch.manual_seed(cli.seed)
    dev = "cuda"
    model, args, cfg, epochs = load_run(cli.run, cli.ckpt, data_dir=cli.data_dir or None, room=cli.room or None)
    model = model.to(dev)
    head = model.render
    render_dir = Path(cli.render_dir or cfg.dataset_val["render_dir"]).expanduser()
    ds = VoxelEpisodeDataset(args.data_dir, "val", seq_len=1, window_stride=1)
    b = ds.meta["bounds"]
    lo, hi = [b[k][0] for k in "xyz"], [b[k][1] for k in "xyz"]
    thr, hist = occupancy_threshold(args), int(args.dynamics_history_len)
    lp = lpips_vgg(dev)
    packed = AlohaPackedPCDataset(str(Path(cli.packed).expanduser()), n_points=None, point_bounds=[lo, hi])
    index = {(packed.ep_meta[ei]["ep_id"], t): gi for gi, (ei, t) in enumerate(packed.index)}
    feats = lambda s: head.features(model.decoder, s)                    # noqa: E731

    images, cd, obj_cd, obj_iou = [], [], [], []
    absrel = delta = npx = 0.0
    n_ep = len(ds.episodes) if cli.episodes <= 0 else min(cli.episodes, len(ds.episodes))
    t0 = time.time()
    for e in range(n_ep):
        ep_id = ds.episodes[e]
        item = ds.get_full_episode(e)
        video, actions, cls = item["video"].to(dev).float() / 255.0, item["action"].to(dev), item["cls"].to(dev)
        gt_occ, T = video[:, 0] > 0.5, len(video)
        start, steps = cli.first, min(cli.long, T - cli.first)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            slots = encode(model, video)
            o0, _, s0 = decode(model, slots[start - 1][None], chunk=2, threshold=thr)
        gen = torch.Generator(device=dev).manual_seed(cli.seed + int(ep_id))
        ob = gt_occ[start - 1] & (cls[start - 1] == OBJECT)
        ious = [float((o0[0] & (s0[0] == k) & ob).sum()) / max(float(((o0[0] & (s0[0] == k)) | ob).sum()), 1.0)
                for k in range(int(args.num_slots))]
        obj_slot = int(np.argmax(ious))
        obj_iou.append(max(ious))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rolled = open_loop(model, slots, actions, start, steps, hist)
        hf = h5video.File(str(Path(cli.packed).expanduser() / f"episode_{ep_id}.hdf5"), "r")
        rf = h5py.File(render_dir / "packed" / f"episode_{ep_id}.hdf5", "r")
        for n in range(cli.every, steps + 1, cli.every):
            t = start + n - 1
            sl = rolled[n - 1][None].to(slots.dtype)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                occ, _, seg = decode(model, sl, chunk=2, threshold=thr)
            g, rows = gaussians(head.head, feats, sl.float(), head.bmin, head.vs, head.cfg.max_seeds)
            for cam in (to_device(c, dev) for c in read_cameras(rf, t, range(5))):
                images.append(image_metrics(render(g, *rows[0], head.room, cam), cam, lp))
            obs = packed[index[(ep_id, t)]]
            gxyz, gobj = obs["xyz"].to(dev), obs["xyz"][obs["obj_label"] > 0].to(dev)
            a0, a1 = rows[0]
            go = {k: g[k][a0:a1].float() for k in ("xyz", "quat", "scale", "opacity")}
            vox_slot = seg[0][occ[0]]
            oxyz = go["xyz"][vox_slot.repeat_interleave(head.head.K) == obj_slot] if len(vox_slot) * head.head.K == a1 - a0 else go["xyz"][:0]
            cd.append(chamfer(go["xyz"], gxyz, cli.cd_points, gen))
            if len(oxyz) and len(gobj):
                obj_cd.append(chamfer(oxyz, gobj, cli.cd_points, gen))
            a, d, m = depth_errors(go, depth_cameras(hf, t, dev))
            absrel, delta, npx = absrel + a, delta + d, npx + m
            del g
        hf.close()
        rf.close()
        print(f"episode {ep_id}: {steps} steps, {time.time() - t0:.0f} s", flush=True)

    res = dict(task=ds.meta.get("task"), run=Path(cli.run).name, epoch=epochs, episodes=[int(x) for x in ds.episodes[:n_ep]],
               long=cli.long, every=cli.every,
               psnr=float(np.mean([m[0] for m in images])), lpips=float(np.mean([m[2] for m in images])),
               absrel=absrel / npx, delta125=delta / npx, cd_mm=float(np.mean(cd)),
               obj_cd_mm=float(np.mean(obj_cd)) if obj_cd else float("nan"), obj_slot_iou=float(np.mean(obj_iou)))
    if cli.out:
        Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
        Path(cli.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Run folder (recipe.yaml and the checkpoint).")
    ap.add_argument("--ckpt", default="last.pth")
    ap.add_argument("--packed", required=True, help="Folder of the validation episodes' packed files with depth (img/).")
    ap.add_argument("--authors_src", required=True, help="Checkout of the 3D World Simulator code (its point-cloud loader; README: Dependencies).")
    ap.add_argument("--data_dir", default="", help="Voxel data folder (default: the run's).")
    ap.add_argument("--render_dir", default="", help="Processed dataset with the camera images (default: the run's).")
    ap.add_argument("--room", default="", help="scan_room.pt (default: the run's).")
    ap.add_argument("--out", default="")
    ap.add_argument("--first", type=int, default=8, help="First predicted frame; the real frames before it are history.")
    ap.add_argument("--long", type=int, default=200, help="Rollout length.")
    ap.add_argument("--every", type=int, default=10, help="Score every this many steps.")
    ap.add_argument("--episodes", type=int, default=0, help="First N validation episodes (0: all).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cd-points", dest="cd_points", type=int, default=50000)
    main(ap.parse_args())
