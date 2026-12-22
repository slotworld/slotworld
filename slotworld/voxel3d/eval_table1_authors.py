"""The 3D table's row for the 3D World Simulator's released model, scored exactly as ``voxel3d.eval_table1`` scores ours.

Their dynamics starts from its history of real latents ending at frame ``--first`` - 1 (their encoder's latents, from
their ``scripts/export_latents.py``) and then sees only the recorded actions. Every ``--every`` steps their Gaussians
(all of them, with the colours their image head was trained with) are drawn over their room into each recorded
camera, with each camera's own learned scan colour map and display exposure 1, and scored with the same functions:
PSNR and LPIPS, depth Abs Rel and d < 1.25, CD and Obj. CD (their object-class Gaussians).

    python -m voxel3d.eval_table1_authors --authors data/3dws/hub/checkpoints/cloth --authors_src third_party/3d-world-simulator \\
        --latents data/3dws/eval/latents_cloth --packed data/3dws/eval/cloth_val_packed --out output/voxel3d/table1_authors_cloth.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import voxel3d  # noqa: F401  (import paths)

import numpy as np
import torch

from voxel3d.eval_table1 import chamfer, depth_cameras, depth_errors
from voxel3d.render import image_metrics, lpips_vgg, read_cameras, to_device


@torch.no_grad()
def main(cli):
    sys.path.insert(0, str(Path(cli.authors_src).expanduser()))
    import h5video
    from datasets.aloha_packed import AlohaPackedPCDataset
    from models.scan_background import ScanBackground
    from models.world_model import WorldModel

    torch.manual_seed(cli.seed)
    dev = "cuda"
    release = Path(cli.authors).expanduser()
    wm = WorldModel(release, background=True, arms=False)
    wm.exposure = 1.0                       # the frame as their image head was trained (the demo brightens it)
    lo, hi = wm.bmin.cpu().tolist(), wm.bmax.cpu().tolist()
    sc = torch.load(release / "vae.pth", map_location="cpu", weights_only=False)["scan_color"]
    scans = {c: ScanBackground(wm.dir / wm.cfg.get("background", "../background/scan_room.pt"), wm.bmin, wm.bmax, dev,
                               color_gain=sc["gain"][c], color_bias=sc["bias"][c], white_balance=wm.cfg.get("scan_white_balance"),
                               room_gain=wm.cfg.get("scan_room_gain", 1.0), wall_saturation=wm.cfg.get("scan_wall_saturation"),
                               table_gain=wm.cfg.get("scan_table_gain"))
             for c in range(len(sc["gain"]))}
    scan_cam0 = wm.scan
    pdir = Path(cli.packed).expanduser()
    lp = lpips_vgg(dev)
    packed = AlohaPackedPCDataset(str(pdir), n_points=None, point_bounds=[lo, hi])
    index = {(packed.ep_meta[ei]["ep_id"], t): gi for gi, (ei, t) in enumerate(packed.index)}
    episodes = sorted({packed.ep_meta[ei]["ep_id"] for ei, _ in packed.index})
    if cli.episodes > 0:
        episodes = episodes[:cli.episodes]

    images, cd, obj_cd = [], [], []
    absrel = delta = npx = 0.0
    empty = 0
    t0 = time.time()
    for ep_id in episodes:
        z, act = wm.load_episode(Path(cli.latents).expanduser() / f"episode_{ep_id}_latents.h5")
        T = len(z)
        hf = h5video.File(str(pdir / f"episode_{ep_id}.hdf5"), "r")
        assert int(hf.attrs["num_frames"]) == T, (ep_id, hf.attrs["num_frames"], T)
        start, steps = cli.first, min(cli.long, T - cli.first)
        gen = torch.Generator(device=dev).manual_seed(cli.seed + int(ep_id))
        scored = set(range(cli.every, steps + 1, cli.every))
        st = wm.seed(z, act, frame=start - wm.n_hist)
        assert st.t == start, (st.t, start)
        for i in range(steps):
            zp = wm.step(st, act[min(start + i, len(act) - 1)])
            if i + 1 not in scored:
                continue
            t = start + i
            raw, _ = wm.decode_raw(zp)
            if raw is None:
                empty += 1
                continue
            for cam in (to_device(c, dev) for c in read_cameras(hf, t, range(8))):
                wm.scan = scans.get(int(cam["cid"]), scan_cam0)
                frame = wm.render(dict(raw, rgb01=raw["rgb01_lock"]), cam["viewmat"], cam["K"], cam["W"], cam["H"], background=True)
                images.append(image_metrics(torch.from_numpy(frame).to(dev).float() / 255.0, cam, lp))
            obs = packed[index[(ep_id, t)]]
            gxyz, gobj = obs["xyz"].to(dev), obs["xyz"][obs["obj_label"] > 0].to(dev)
            g = {k: raw[k].float() for k in ("xyz", "quat", "scale", "opacity")}
            oxyz = g["xyz"][raw["cls"] == 0]
            cd.append(chamfer(g["xyz"], gxyz, cli.cd_points, gen))
            if len(oxyz) and len(gobj):
                obj_cd.append(chamfer(oxyz, gobj, cli.cd_points, gen))
            a, d, m = depth_errors(g, depth_cameras(hf, t, dev))
            absrel, delta, npx = absrel + a, delta + d, npx + m
        hf.close()
        print(f"episode {ep_id}: {steps} steps, {time.time() - t0:.0f} s", flush=True)

    res = dict(authors=str(cli.authors), episodes=[int(x) for x in episodes], long=cli.long, every=cli.every,
               psnr=float(np.mean([m[0] for m in images])), lpips=float(np.mean([m[2] for m in images])),
               absrel=absrel / npx, delta125=delta / npx, cd_mm=float(np.mean(cd)),
               obj_cd_mm=float(np.mean(obj_cd)) if obj_cd else float("nan"), empty_frames=empty)
    if cli.out:
        Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
        Path(cli.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--authors", required=True, help="Their released task folder (vae.pth, dynamics.pth, task.json).")
    ap.add_argument("--authors_src", required=True, help="Checkout of the 3D World Simulator code (README: Dependencies).")
    ap.add_argument("--latents", required=True, help="episode_<id>_latents.h5 of their export_latents.py.")
    ap.add_argument("--packed", required=True, help="Validation episodes' packed files (img/ depth, render/ cameras).")
    ap.add_argument("--out", default="")
    ap.add_argument("--first", type=int, default=8)
    ap.add_argument("--long", type=int, default=200)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=0, help="First N episodes in --packed (0: all).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cd-points", dest="cd_points", type=int, default=50000)
    main(ap.parse_args())
