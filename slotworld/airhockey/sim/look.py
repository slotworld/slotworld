"""Batched camera-crop renderer with the real camera's look: MuJoCo states drawn as the 128 x 72 camera crop.

Frames are composed from what airhockey/sim/build_look.py measured on the recordings: the median empty-table
background, then each arm rod (an anti-aliased core and a soft band, from the mallet to where the rod leaves the
frame), the puck and both mallets, each sprite matted from real patches and placed at sub-pixel positions by bilinear
sampling. Positions are the crop pixels of the table calibration, the frame the world model's probes read out, so
MuJoCo states (table metres) go straight in.

    look = CameraLook("checkpoints/airhockey/sim/look.pt", device)
    frames = look.render_metres(puck_m [n, 2], mallets_m [n, 2, 2])      # float [n, 3, 72, 128] in [0, 1]
"""
from pathlib import Path

import torch
import torch.nn.functional as F


class CameraLook:
    def __init__(self, path, device):
        a = path if isinstance(path, dict) else torch.load(Path(path), map_location="cpu", weights_only=False)
        self.device = device
        self.H, self.W = a["size"]
        cal = a["calibration"]
        self.scale = torch.tensor([cal["pixel_per_metre_x"], cal["pixel_per_metre_y"]], device=device)
        self.offset = torch.tensor([cal["pixel_offset_x"], cal["pixel_offset_y"]], device=device)
        self.background = a["background"].to(device)                                  # [3, H, W]
        self.sprites, self.offsets = {}, {}
        # Arm rods: a dark core of about 2.2 px (left centred 0.4 px below the line through the mallet, right 0.1 px
        # above) and a faint band above it (the upper arm link or its shadow). The look file's "rod" entry overrides these.
        self.arms = [dict(a["left_arm"], width=2.2, core_offset=0.4), dict(a["right_arm"], width=2.1, core_offset=-0.1)]
        for arm in self.arms:
            arm.update(band_offset=-4.5, band_width=4.0, band_alpha=0.22)
        # The rod shape ("rod": a soft band fitted to the real cross-section, core opacity) and the mallet sprites' fade
        # between the sprite_fade radii (no square corners).
        for arm, side in zip(self.arms, ("left", "right")):
            arm.update(a.get("rod", {}).get(side, {}))
        fade = a.get("sprite_fade")
        for k, name in enumerate(("puck", "left", "right")):
            if name not in a:                     # build_look renders the rods alone before the sprites exist
                continue
            s = a[name]
            alpha = torch.where(s["alpha"] < 0.12, torch.zeros_like(s["alpha"]), s["alpha"])   # matting noise
            if fade and name != "puck":
                h = int(s["half"])
                yy, xx = torch.meshgrid(torch.arange(2 * h + 1.) - h, torch.arange(2 * h + 1.) - h, indexing="ij")
                alpha = alpha * ((fade[1] - (xx ** 2 + yy ** 2).sqrt()) / (fade[1] - fade[0])).clamp(0, 1)
            rgba = torch.cat([s["colour"] * alpha[None], alpha[None]], 0)                # premultiplied
            self.sprites[name] = (rgba.to(device), int(s["half"]))
            self.offsets[name] = s.get("offset", torch.zeros(2)).to(device)               # telemetry -> image centre
        ys, xs = torch.meshgrid(torch.arange(self.H, device=device, dtype=torch.float32),
                                torch.arange(self.W, device=device, dtype=torch.float32), indexing="ij")
        self.pix = torch.stack([xs, ys], -1)                                               # [H, W, 2]

    def to_px(self, metres):
        return metres * self.scale + self.offset

    def _sprite(self, frame, name, centre):
        """Composite one premultiplied sprite at centre [n, 2] (pixels) over frame [n, 3, H, W]."""
        rgba, half = self.sprites[name]
        centre = centre + self.offsets[name]
        n = centre.shape[0]
        size = 2 * half + 1
        # Sprite pixel (half, half) lands on the centre; grid_sample's align_corners=True maps -1/+1 to its edges.
        g = (self.pix[None] - centre[:, None, None, :] + half) / (size - 1) * 2 - 1     # [n, H, W, 2]
        s = F.grid_sample(rgba[None].expand(n, -1, -1, -1), g, mode="bilinear", padding_mode="zeros",
                          align_corners=True)
        return s[:, :3] + (1 - s[:, 3:4]) * frame

    def _bar(self, frame, a, b, width, colour, opacity, sigma=None):
        """Anti-aliased bar from a to b [n, 2] over frame; with sigma a soft (Gaussian) band of that sigma instead."""
        ab = b - a
        t = (((self.pix[None] - a[:, None, None]) * ab[:, None, None]).sum(-1)
             / (ab * ab).sum(-1).clamp_min(1e-6)[:, None, None]).clamp(0, 1)
        dist = (self.pix[None] - (a[:, None, None] + t[..., None] * ab[:, None, None])).norm(dim=-1)
        profile = torch.exp(-dist ** 2 / (2 * sigma ** 2)) if sigma else (width / 2 + 0.5 - dist).clamp(0, 1)
        cover = opacity * profile[:, None]                                                  # [n, 1, H, W]
        return cover * colour + (1 - cover) * frame

    def _arm(self, frame, k, mallet):
        """The arm rod from the mallet centre to where it leaves the frame (as measured), and its faint upper band."""
        arm = self.arms[k]
        edge_x = -3.0 if k == 0 else self.W + 2.0
        b = torch.stack([torch.full_like(mallet[:, 0], edge_x), arm["slope"] * mallet[:, 1] + arm["intercept"]], -1)
        colour = arm["colour"].to(frame.device)[None, :, None, None]
        up = torch.tensor([0.0, 1.0], device=frame.device)
        frame = self._bar(frame, mallet + arm["band_offset"] * up, b + arm["band_offset"] * up, arm["band_width"],
                          colour, arm["band_alpha"], arm.get("band_sigma"))
        return self._bar(frame, mallet + arm["core_offset"] * up, b + arm["core_offset"] * up, arm["width"], colour,
                         arm.get("core_alpha", 1.0))

    @torch.no_grad()
    def render_rods(self, mallets):
        """The empty table with both arm rods only, mallets [n, 2, 2] crop pixels -> [n, 3, H, W]."""
        frame = self.background[None].expand(mallets.shape[0], -1, -1, -1).clone()
        for k in range(2):
            frame = self._arm(frame, k, mallets[:, k])
        return frame

    @torch.no_grad()
    def render_px(self, puck, mallets, puck_visible=None):
        """puck [n, 2], mallets [n, 2, 2] crop pixels -> float frames [n, 3, H, W]."""
        frame = self.render_rods(mallets)
        with_puck = self._sprite(frame, "puck", puck)
        frame = with_puck if puck_visible is None else torch.where(puck_visible[:, None, None, None], with_puck, frame)
        frame = self._sprite(frame, "left", mallets[:, 0])
        frame = self._sprite(frame, "right", mallets[:, 1])
        return frame.clamp(0, 1)

    def render_metres(self, puck_m, mallets_m, puck_visible=None):
        return self.render_px(self.to_px(puck_m), self.to_px(mallets_m), puck_visible)
