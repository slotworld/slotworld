"""The image head: decoded voxels -> anisotropic Gaussians -> the recorded cameras, over the scanned room.

For every voxel the decoder calls occupied, an MLP reads the 3 x 3 x 3 neighbourhood of the decoder's full-resolution
features (the per-slot features blended with the slot masks, plus the decoded occupancy logit and colour) and places
K = 16 Gaussians in that voxel. They are rasterized with gsplat together with the Gaussians of the dataset's room scan
(outside the voxel bounds; fixed geometry, colours trained with the head) into the recorded cameras.

The image loss is that of the 3D World Simulator (their scripts/train_vae.py): L1 + 0.5 DSSIM + LPIPS (VGG), with the
object's pixels (grown by 10 px) weighted 10 times and the gripper's 20 times in L1 and DSSIM. The depth loss is an L1
between the rendered expected depth and the recorded depth projected into the camera (``prepare_render_depth``).

``ImageHead`` is attached to the model as ``model.render`` and trained with it (``voxel3d.train``); the evaluation
scripts use its pieces directly.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_LPIPS = {}               # device -> frozen LPIPS (VGG), kept out of the module so checkpoints stay small
FREE_SPACE_MARGIN = 0.03  # m: a Gaussian this far in front of the observed surface is in free space


def rasterization(*args, **kwargs):
    from gsplat import rasterization as _rasterization
    return _rasterization(*args, **kwargs)


class GaussianHead(nn.Module):
    """K anisotropic Gaussians per occupied voxel from the 27-neighbourhood of the feature grid (14 numbers each:
    offset 3, log scale 3, quaternion 4, opacity 1, colour 3). The last layer starts at zero: every Gaussian starts
    at its child position with the decoded voxel colour."""

    def __init__(self, cin, K=16, hidden=1024):
        super().__init__()
        self.K = K
        self.norm = nn.LayerNorm(27 * cin)
        self.net = nn.Sequential(nn.Linear(27 * cin, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, K * 14))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.child = nn.Parameter((torch.rand(K, 3) * 2 - 1) * 0.4)       # where each child starts, in voxels
        offs = torch.tensor([(a, b, c) for a in (0, 1, 2) for b in (0, 1, 2) for c in (0, 1, 2)])
        self.register_buffer("offs", offs, persistent=False)

    def forward(self, grid, seeds, col, bmin, vs):
        """grid (F, C, D, H, W); seeds (S, 4) long rows (frame, z, y, x); col (S, 3) decoded colour of the seeds.
        Returns xyz (S K, 3), scale (S K, 3), quat (S K, 4), opacity (S K,), rgb (S K, 3); seed s owns rows [s K, (s + 1) K)."""
        f, z, y, x = seeds.unbind(1)
        gp = F.pad(grid, (1, 1, 1, 1, 1, 1))
        o = self.offs
        nb = gp[f[:, None], :, z[:, None] + o[:, 0], y[:, None] + o[:, 1], x[:, None] + o[:, 2]]      # (S, 27, C)
        raw = self.net(self.norm(nb.flatten(1))).view(-1, self.K, 14)
        centre = bmin + (torch.stack([x, y, z], 1).float() + 0.5) * vs
        s0 = math.log(0.25 * float(vs.mean()))
        one = torch.tensor([1.0, 0, 0, 0], device=raw.device)
        base = torch.logit(col.clamp(0.02, 0.98))[:, None]
        return dict(xyz=(centre[:, None] + (torch.tanh(raw[..., :3]) * 0.5 + self.child) * vs).reshape(-1, 3),
                    scale=torch.exp((raw[..., 3:6] + s0).clamp(s0 - 4.0, math.log(0.02))).reshape(-1, 3),
                    quat=F.normalize(raw[..., 6:10] + one, dim=-1).reshape(-1, 4),
                    opacity=torch.sigmoid(raw[..., 10] + 2.0).reshape(-1),
                    rgb=torch.sigmoid(raw[..., 11:14] + base).reshape(-1, 3))


class Room(nn.Module):
    """The scanned room of the dataset (``checkpoints/background/scan_room.pt``) outside the voxel bounds: fixed
    geometry, trained colours. Gaussians inside the bounds are dropped (the voxels describe that space), as are
    those with opacity at most 0.02."""

    def __init__(self, path, lo, hi):
        super().__init__()
        d = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
        x = d["xyz"].float()
        inside = ((x > torch.tensor(lo)) & (x < torch.tensor(hi))).all(1)
        keep = ~inside & (d["opacity"] > 0.02)
        for k in ("xyz", "scale", "quat", "opacity"):
            self.register_buffer(k, d[k].float()[keep])
        self.rgb = nn.Parameter(d["rgb01"].float()[keep].clone())


def render(g, a, b, room, cam):
    """Gaussians of rows [a, b) and the room from one camera -> (H, W, 3) in [0, 1]."""
    cat = lambda k: torch.cat([g[k][a:b], getattr(room, k)])      # noqa: E731
    out, _, _ = rasterization(cat("xyz"), cat("quat"), cat("scale"), cat("opacity"), torch.cat([g["rgb"][a:b], room.rgb.clamp(0, 1)]),
                              cam["viewmat"][None], cam["K"][None], cam["W"], cam["H"], near_plane=0.05, far_plane=10.0,
                              rasterize_mode="antialiased")
    return out[0].clamp(0, 1)


_win = {}


def dssim_map(a, b, ws=11, sigma=1.5):
    """(1 - SSIM) / 2 per pixel of two (H, W, 3) images."""
    key = (a.device, a.dtype)
    if key not in _win:
        c = torch.arange(ws, device=a.device, dtype=a.dtype) - ws // 2
        g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        _win[key] = (g[:, None] @ g[None]).view(1, 1, ws, ws).expand(3, 1, ws, ws).contiguous()
    w, pad = _win[key], ws // 2
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    mu = lambda t: F.conv2d(t, w, padding=pad, groups=3)        # noqa: E731
    mx, my = mu(x), mu(y)
    sx, sy, sxy = mu(x * x) - mx * mx, mu(y * y) - my * my, mu(x * y) - mx * my
    ssim = (2 * mx * my + 1e-4) * (2 * sxy + 9e-4) / ((mx * mx + my * my + 1e-4) * (sx + sy + 9e-4))
    return ((1 - ssim) * 0.5).mean(1)[0]


def lpips_masked(lp, img, tgt, valid):
    m = valid[..., None].to(img.dtype)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return lp((img * m).permute(2, 0, 1)[None] * 2 - 1, (tgt * m).permute(2, 0, 1)[None] * 2 - 1).float().mean()


def lpips_vgg(device):
    """The frozen LPIPS (VGG) network on ``device`` (one per device)."""
    key = str(device)
    if key not in _LPIPS:
        import lpips
        _LPIPS[key] = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)
    return _LPIPS[key]


def weight_map(cam, a):
    """Pixel weights: 1 on valid pixels, 1 + obj_alpha on the object (grown by obj_band_px), gripper_weight on the
    grippers."""
    valid = cam["valid"]
    w = valid.float()
    if cam["obj"] is not None and a.obj_alpha > 0:
        k = 2 * a.obj_band_px + 1
        obj = F.max_pool2d(cam["obj"].float()[None, None], k, 1, a.obj_band_px)[0, 0] if a.obj_band_px else cam["obj"].float()
        w = w * (1 + a.obj_alpha * obj)
    if cam["gripper"] is not None and a.gripper_weight > 1:
        w = torch.maximum(w, (cam["gripper"] & valid).float() * a.gripper_weight)
    return w


def image_loss(img, cam, lp, a):
    tgt, w = cam["rgb"], weight_map(cam, a)
    n = w.sum().clamp(min=1.0)
    l1 = ((img - tgt).abs().mean(-1) * w).sum() / n
    ds = (dssim_map(img, tgt) * w).sum() / n
    lpv = lpips_masked(lp, img, tgt, cam["valid"])
    return l1 + a.ssim_weight * ds + a.lpips_weight * lpv


@torch.no_grad()
def image_metrics(img, cam, lp):
    """PSNR, SSIM and LPIPS (VGG) over the valid pixels of one camera."""
    tgt, m = cam["rgb"], cam["valid"]
    mse = (((img - tgt) ** 2).mean(-1) * m).sum() / m.sum().clamp(min=1)
    ssim = 1 - 2 * (dssim_map(img, tgt) * m).sum() / m.sum().clamp(min=1)
    return float(-10 * torch.log10(mse.clamp(min=1e-10))), float(ssim), float(lpips_masked(lp, img, tgt, m))


def bits(data, h, w):
    return np.unpackbits(data)[: h * w].reshape(h, w).astype(bool)


def read_cameras(f, t, cameras=range(8)):
    """The recorded render cameras of frame t of a packed episode (h5py file; ``render/camera_<c>``), as numpy dicts:
    cid, rgb (H, W, 3) uint8, K, viewmat (world to camera), valid / obj / gripper masks (None when not stored)."""
    import cv2
    out = []
    for c in cameras:
        if f"render/camera_{c}" not in f or not np.isfinite(f[f"render/camera_{c}/viewmat"][t]).all():
            continue
        g = f[f"render/camera_{c}"]
        rgb = np.ascontiguousarray(cv2.imdecode(np.asarray(g["jpg"][t], dtype=np.uint8), cv2.IMREAD_COLOR)[..., ::-1])
        h, w = rgb.shape[:2]
        mask = lambda k: bits(g[k][t], h, w) if k in g else None      # noqa: E731
        valid = mask("valid_mask")
        out.append(dict(cid=c, rgb=rgb, K=g["K"][t].astype(np.float32), viewmat=g["viewmat"][t].astype(np.float32),
                        valid=np.ones((h, w), bool) if valid is None else valid, obj=mask("obj_mask"), gripper=mask("gripper_mask")))
    return out


def to_device(cam, dev):
    t = {k: torch.from_numpy(cam[k]).to(dev) for k in ("K", "viewmat", "valid")}
    t.update(rgb=torch.from_numpy(cam["rgb"]).to(dev).float() / 255.0, H=cam["rgb"].shape[0], W=cam["rgb"].shape[1], cid=cam["cid"],
             obj=None if cam["obj"] is None else torch.from_numpy(cam["obj"]).to(dev),
             gripper=None if cam["gripper"] is None else torch.from_numpy(cam["gripper"]).to(dev))
    return t


def gaussians(head, features, slots, bmin, vs, max_seeds):
    """Slots (F, N, S) -> Gaussians of the voxels the decoder calls occupied, and each frame's row range.
    ``features(slots)`` returns (occupancy logit, colour, head input grid). A frame with more than ``max_seeds``
    occupied voxels keeps a random subset."""
    logit, col, grid = features(slots)
    seeds = (logit > 0).nonzero()                                 # sorted by frame
    counts = torch.bincount(seeds[:, 0], minlength=len(slots))
    if int(counts.max()) > max_seeds:
        keep = torch.cat([(torch.randperm(int(n), device=seeds.device)[:max_seeds].sort().values + int(o))
                          for n, o in zip(counts, counts.cumsum(0) - counts)])
        seeds = seeds[keep]
        counts = torch.bincount(seeds[:, 0], minlength=len(slots))
    f, z, y, x = seeds.unbind(1)
    g = head(grid, seeds, col[f, :, z, y, x], bmin, vs)
    ends = (counts.cumsum(0) * head.K).tolist()
    return g, [(e - int(n) * head.K, e) for e, n in zip(ends, counts)]


def decoder_features(decoder, slots, log_w):
    """Slots (F, N, S) -> calibrated occupancy logit (F, D, H, W), colour (F, 3, D, H, W) in [0, 1] and the head's
    input grid (F, C + 4, D, H, W): the per-slot full-resolution features blended with the slot masks, the logit
    (clamped to [-8, 8], / 4) and the colour (in [-1, 1])."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        recon, masks, _, x = decoder(slots, return_features=True)
    feat = (masks * x.unflatten(0, slots.shape[:2])).sum(1).float()
    logit, col = recon[:, 0].float() - log_w, recon[:, 1:4].float().clamp(0, 1)
    return logit, col, torch.cat([feat, logit[:, None].clamp(-8, 8) / 4, col * 2 - 1], 1)


def _minpool_positive(d, k=3):
    """Per pixel the smallest positive value in a k x k window (0 where there is none)."""
    m = torch.where(d > 0, d, torch.full_like(d, float("inf")))
    m = -F.max_pool2d((-m)[None, None], k, 1, k // 2)[0, 0]
    return torch.where(torch.isfinite(m), m, torch.zeros_like(m))


def render_rgbd(g, a, b, room, cam, gt):
    """One camera with its depth target ``gt`` (H, W) in metres (0: none) -> (image, depth loss).

    The depth loss is the L1 between the rendered expected depth (frame Gaussians and room) and the observed depth
    min-pooled over 3 x 3, where it has a value and the render alpha exceeds 0.05. Gaussians lying more than
    FREE_SPACE_MARGIN in front of the observed surface (free space the depth camera sees through) get no image
    gradient on their colour, as in the 3D World Simulator."""
    xyz, opac = g["xyz"][a:b], g["opacity"][a:b]
    dmin = _minpool_positive(gt)
    vm, K = cam["viewmat"], cam["K"]
    with torch.no_grad():
        pc = xyz.detach() @ vm[:3, :3].T + vm[:3, 3]
        z = pc[:, 2]
        zs = z.clamp(min=1e-6)
        u, v = K[0, 0] * pc[:, 0] / zs + K[0, 2], K[1, 1] * pc[:, 1] / zs + K[1, 2]
        H, W = gt.shape
        inb = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        D = dmin[v.long().clamp(0, H - 1), u.long().clamp(0, W - 1)]
        free = inb & (D > 0) & (D - z > FREE_SPACE_MARGIN)
    rgb = torch.where(free[:, None], g["rgb"][a:b].detach(), g["rgb"][a:b])
    cat = lambda x, k: torch.cat([x, getattr(room, k)])      # noqa: E731
    out, alpha, _ = rasterization(cat(xyz, "xyz"), cat(g["quat"][a:b], "quat"), cat(g["scale"][a:b], "scale"), cat(opac, "opacity"),
                                  torch.cat([rgb, room.rgb.clamp(0, 1)]), vm[None], K[None], cam["W"], cam["H"],
                                  near_plane=0.05, far_plane=10.0, rasterize_mode="antialiased", render_mode="RGB+ED")
    img, depth, al = out[0, ..., :3].clamp(0, 1), out[0, ..., 3], alpha[0, ..., 0]
    m = (dmin > 0) & (al > 0.05)
    dloss = (depth - dmin).abs()[m].mean() if bool(m.any()) else depth.sum() * 0.0
    return img, dloss


class ImageHead(nn.Module):
    """The Gaussian head and the room, with the image and depth losses on one frame of every training clip.

    Per clip one frame (``render_frame``) is drawn from its encoded slots, or, for a ``pred_fraction`` share of the
    clips, from the slots the dynamics predicted for it. ``mode`` is set per epoch by the trainer: "off" (no image
    loss), "head" (head and room train on detached decoder outputs) or "joint" (the image loss also trains the model).
    """

    def __init__(self, cin, bounds, grid_zyx, room_path, children=16, hidden=1024, log_w=math.log(8.0), max_seeds=60000,
                 pred_fraction=0.0, depth_weight=0.0, obj_alpha=9.0, gripper_weight=20.0, lpips_weight=1.0):
        super().__init__()
        nz, ny, nx = grid_zyx
        lo, hi = [float(bounds[k][0]) for k in "xyz"], [float(bounds[k][1]) for k in "xyz"]
        self.register_buffer("bmin", torch.tensor(lo), persistent=False)
        self.register_buffer("vs", (torch.tensor(hi) - torch.tensor(lo)) / torch.tensor([nx, ny, nz], dtype=torch.float32), persistent=False)
        self.head = GaussianHead(cin, children, hidden)
        self.room = Room(room_path, lo, hi)
        self.log_w = float(log_w)
        self.cfg = SimpleNamespace(max_seeds=int(max_seeds), obj_alpha=float(obj_alpha), obj_band_px=10,
                                   gripper_weight=float(gripper_weight), ssim_weight=0.5, lpips_weight=float(lpips_weight))
        self.pred_fraction = float(pred_fraction)
        self.depth_weight = float(depth_weight)
        self.mode = "joint"

    @classmethod
    def from_recipe(cls, args, meta, room_path=None):
        from voxel3d.model import occupancy_threshold
        return cls(int(args.dec_channels[-1]) + 4, meta["bounds"], meta["grid_zyx"], room_path or args.render_room,
                   children=int(getattr(args, "render_children", 16)), hidden=int(getattr(args, "render_hidden", 1024)),
                   log_w=occupancy_threshold(args), max_seeds=int(getattr(args, "render_max_seeds", 60000)),
                   pred_fraction=float(getattr(args, "render_pred_fraction", 0.0)),
                   depth_weight=float(getattr(args, "render_depth_weight", 0.0)))

    def features(self, decoder, slots):
        return decoder_features(decoder, slots, self.log_w)

    def forward(self, model, out, batch):
        """{"render_loss", "render_frames"[, "render_depth_loss"]}. Every parameter of the head and of the decoder's
        last stage is part of the graph (a zero term when nothing is drawn), as DDP's static graph requires."""
        zero = (sum(p.sum() for p in self.parameters())
                + sum(p.sum() for p in model.decoder.feature_module().parameters())) * 0.0
        cams = batch.get("render_cams")
        if self.mode == "off" or cams is None:
            return {"render_loss": zero}
        slots, pred = out["slots"], out.get("pred_slots")
        dev = slots.device
        times = model.pred_target_times(slots.shape[1]) if pred is not None else []
        picked = []
        for b, r in enumerate(batch["render_frame"].tolist()):
            want_pred = (torch.rand(()).item() < self.pred_fraction) if self.training else (b % 2 == 1)
            cand = [j for j, t in enumerate(times) if t == r] if (want_pred and pred is not None) else []
            picked.append(pred[b, cand[0]] if cand else slots[b, r])       # cand[0]: the longest rollout ending on r
        sl = torch.stack(picked).float()
        lp = lpips_vgg(dev)
        # gsplat runs on the current CUDA device: under DDP make this rank's device current.
        with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
            if self.mode == "head":
                with torch.no_grad():
                    held = self.features(model.decoder, sl)
                feats = lambda s: held                                     # noqa: E731
            else:
                feats = lambda s: self.features(model.decoder, s)          # noqa: E731
            g, rows = gaussians(self.head, feats, sl, self.bmin, self.vs, self.cfg.max_seeds)
            total, n, dtot, nd = zero, 0, zero, 0
            for (r0, r1), clip_cams in zip(rows, cams):
                for cam in clip_cams:
                    has_d = self.depth_weight > 0 and "depth" in cam
                    gt_d = torch.from_numpy(cam["depth"]).to(dev) if has_d else None
                    cam = to_device(cam, dev)
                    if not has_d:
                        total, n = total + image_loss(render(g, r0, r1, self.room, cam), cam, lp, self.cfg), n + 1
                        continue
                    img, dloss = render_rgbd(g, r0, r1, self.room, cam, gt_d)
                    total, n = total + image_loss(img, cam, lp, self.cfg), n + 1
                    dtot, nd = dtot + dloss, nd + 1
        res = {"render_loss": total / max(n, 1), "render_frames": n}
        if self.depth_weight > 0:
            res["render_depth_loss"] = self.depth_weight * dtot / max(nd, 1)
        return res
