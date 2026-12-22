"""The paper's figure of open-loop 3D predictions: per task, one validation episode rolled out open loop from frame
``--first`` with the recorded actions. At each chosen step: the observed scene (or the camera image without
``--elevate``), our prediction drawn by the image head over the room in the scan's own colours, and the same Gaussians
coloured by the slot that wins each voxel.

    python -m voxel3d.figure_slots --camera 1 1 3 --elevate 25 --out output/voxel3d/rollouts_3d.pdf \\
        --runs pusht=output/voxel3d/tpushing_continue assembly=output/voxel3d/assembly_continue box=output/voxel3d/box
"""
import argparse
import math
from pathlib import Path

import voxel3d  # noqa: F401  (import paths)

import h5py
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from voxel3d.data import VoxelEpisodeDataset  # noqa: E402
from voxel3d.model import load_run, occupancy_threshold  # noqa: E402
from voxel3d.render import Room, gaussians, rasterization, read_cameras, render, to_device  # noqa: E402
from voxel3d.rollout import decode, encode, open_loop  # noqa: E402

NAMES = dict(cloth="Cloth", pusht="T-Pushing", assembly="Assembly", box="Box packing")
PALETTE = [[0.90, 0.38, 0.13], [0.16, 0.47, 0.80], [0.20, 0.66, 0.33], [0.62, 0.36, 0.78], [0.85, 0.70, 0.10], [0.45, 0.45, 0.45]]


def per(values, i):
    return values[i] if len(values) > 1 else values[0]


def raise_camera(cam, deg, pivot, up):
    """Orbit a camera (OpenCV world-to-camera viewmat) by deg about its right axis through pivot, towards up."""
    V = cam["viewmat"]
    R0, t0 = V[:3, :3], V[:3, 3]
    C = -R0.T @ t0
    a = R0[0] / R0[0].norm()
    best = None
    for sgn in (1.0, -1.0):
        th = math.radians(deg) * sgn
        K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], device=V.device)
        Rot = torch.eye(3, device=V.device) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        C2 = pivot + Rot @ (C - pivot)
        if best is None or float(C2 @ up) > float(best[0] @ up):
            best = (C2, R0 @ Rot.T)
    C2, R2 = best
    out = torch.eye(4, device=V.device)
    out[:3, :3], out[:3, 3] = R2, -R2 @ C2
    return dict(cam, viewmat=out)


def voxel_gaussians(vid, vs, bmin):
    """Observed voxels (4, D, H, W) in [0, 1] -> one opaque Gaussian per occupied voxel in its colour."""
    z, y, x = (vid[0] > 0.5).nonzero().unbind(1)
    xyz = bmin + (torch.stack([x, y, z], 1).float() + 0.5) * vs
    n = len(xyz)
    return dict(xyz=xyz, quat=torch.tensor([1.0, 0, 0, 0], device=xyz.device).expand(n, 4).contiguous(),
                scale=(vs * 0.6).expand(n, 3).contiguous(), opacity=torch.ones(n, device=xyz.device),
                rgb=vid[1:, z, y, x].T.float())


@torch.no_grad()
def main(cli):
    dev = "cuda"
    palette = torch.tensor(PALETTE, device=dev)

    def down(x):
        x = x[: int(round(x.shape[0] * (1 - cli.crop_bottom)))]
        x = torch.nn.functional.interpolate(x.permute(2, 0, 1)[None], scale_factor=cli.scale, mode="area")[0]
        return x.permute(1, 2, 0).clamp(0, 1).cpu().numpy()

    rows = []
    for i, spec in enumerate(cli.runs):
        task, run = spec.split("=", 1)
        model, args, cfg, _ = load_run(run, cli.ckpt)
        model = model.to(dev)
        head = model.render
        ds = VoxelEpisodeDataset(args.data_dir, "val", seq_len=1, window_stride=1)
        b = ds.meta["bounds"]
        lo, hi = [b[k][0] for k in "xyz"], [b[k][1] for k in "xyz"]
        bmin, vs = head.bmin, head.vs
        bmax = torch.tensor(hi, device=dev)
        room = Room(args.render_room, lo, hi).to(dev)                        # the scan's own colours
        room.load_state_dict({k: v for k, v in head.room.state_dict().items() if k != "rgb"}, strict=False)
        thr, hist = occupancy_threshold(args), int(args.dynamics_history_len)
        feats = lambda s, h=head, m=model: h.features(m.decoder, s)          # noqa: E731

        e, cid = per(cli.episode, i), per(cli.camera, i)
        item = ds.get_full_episode(e)
        video, actions = item["video"].to(dev).float() / 255.0, item["action"].to(dev)
        rf = h5py.File(Path(cfg.dataset_val["render_dir"]).expanduser() / "packed" / f"episode_{ds.episodes[e]}.hdf5", "r")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            slots = encode(model, video)
            steps = [min(s, len(video) - cli.first) for s in cli.steps]
            rolled = open_loop(model, slots, actions, cli.first, max(steps), hist)
        cells = []
        for n in steps:
            t = cli.first + n - 1
            cams = read_cameras(rf, t, range(5))
            cam = next(to_device(c, dev) for c in cams if c["cid"] == cid)
            if cli.elevate:
                top = next((to_device(c, dev) for c in cams if c["cid"] == 0), None)     # camera 0 looks straight down
                up = -top["viewmat"][2, :3] if top is not None else torch.tensor([0.0, 0, 1], device=dev)
                cam = raise_camera(cam, cli.elevate, (bmin + bmax) / 2, up)
                ov = voxel_gaussians(video[t], vs, bmin)
                real = render(ov, 0, len(ov["xyz"]), room, cam)
            else:
                real = cam["rgb"]
            sl = rolled[n - 1][None].to(slots.dtype)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                occ, _, seg = decode(model, sl, chunk=2, threshold=thr)
            g, rr = gaussians(head.head, feats, sl.float(), bmin, vs, 10 ** 9)
            a0, a1 = rr[0]
            img = render(g, a0, a1, room, cam)
            gslot = seg[0][occ[0]].long().repeat_interleave(head.head.K)
            assert len(gslot) == a1 - a0, (len(gslot), a1 - a0)
            lum = g["rgb"][a0:a1].mean(1, keepdim=True)
            col = palette[gslot % len(palette)] * (0.55 + 0.45 * lum / lum.max().clamp(min=1e-6))
            out, alpha, _ = rasterization(g["xyz"][a0:a1], g["quat"][a0:a1], g["scale"][a0:a1], g["opacity"][a0:a1], col,
                                          cam["viewmat"][None], cam["K"][None], cam["W"], cam["H"], near_plane=0.05,
                                          far_plane=10.0, rasterize_mode="antialiased")
            cells.append((n, down(real), down(img), down(out[0] + 1 - alpha[0])))        # on white
            del g
        rf.close()
        rows.append((NAMES.get(task, task), cells))
        print(f"{task}: episode {ds.episodes[e]}, camera {cid}, steps {steps}", flush=True)
        del model, head

    ncol = 3 * len(cli.steps)
    ratios = [cells[0][1].shape[0] / cells[0][1].shape[1] for _, cells in rows]
    fig, axes = plt.subplots(len(rows), ncol, figsize=(ncol * 1.75, 1.75 * sum(ratios) * 1.04 + 0.3), squeeze=False,
                             gridspec_kw=dict(height_ratios=ratios))
    for r, (name, cells) in enumerate(rows):
        for c, (n, real, ours, slot) in enumerate(cells):
            for k, (im, lab) in enumerate(((real, "Observed" if cli.elevate else "Real"), (ours, "Ours"), (slot, "Slots"))):
                ax = axes[r, 3 * c + k]
                ax.imshow(im)
                ax.set_xticks([]), ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if r == 0:
                    ax.set_title(f"{lab}, step {n}", fontsize=8)
            if c == 0:
                axes[r, 0].set_ylabel(name, fontsize=9)
    plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0.03, right=1, top=1 - 0.3 / fig.get_figheight(), bottom=0)
    Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cli.out, dpi=300)
    fig.savefig(str(Path(cli.out).with_suffix(".png")), dpi=150)
    print("wrote", cli.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="task=run_folder")
    ap.add_argument("--ckpt", default="last.pth")
    ap.add_argument("--episode", type=int, nargs="+", default=[0], help="Validation episode index per task (one value: all).")
    ap.add_argument("--camera", type=int, nargs="+", default=[0], help="Camera id per task (one value: all).")
    ap.add_argument("--first", type=int, default=8)
    ap.add_argument("--steps", type=int, nargs="+", default=[50, 200])
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--elevate", type=float, default=0.0,
                    help="Degrees to orbit the camera upward around the workspace centre (a virtual view: the first "
                         "column then shows the observed voxels instead of the camera image).")
    ap.add_argument("--crop-bottom", dest="crop_bottom", type=float, default=0.0, help="Fraction of each image cut from the bottom.")
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
