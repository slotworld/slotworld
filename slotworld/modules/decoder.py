# Adapted from SAVi (https://github.com/google-research/slot-attention-video),
# Copyright 2022 Google LLC, Apache License 2.0; ported to PyTorch and modified.
# See THIRD_PARTY_NOTICES.md.
"""SpatialBroadcastDecoder: slots → reconstructed image + per-slot alpha masks."""

import torch as pt
import torch.nn as nn
import torch.nn.functional as F


class SpatialBroadcastDecoder(nn.Module):
    """Decode slot vectors into images via spatial broadcast + CNN.

    Each slot is broadcast (tiled) to a fixed spatial resolution, augmented
    with learned 2D position embeddings, and processed by a shared CNN
    backbone.  Two linear heads read out:

    image head  - per-slot pixel reconstructions (B, N_SLOTS, C_IMG, H, W).
    alpha head  - per-slot alpha logits (B, N_SLOTS, 1, H, W).  A softmax
                  over the slot dimension converts them to overlapping alpha
                  masks that sum to 1 per pixel.

    Args:
        resolution:  (H, W) spatial broadcast resolution fed into the CNN.
        pos_embed:   PositionEmbedding2d applied after broadcast, before the
                     CNN (channels-last format).
        backbone:    CNN mapping (B*N_SLOTS, D_SLOT, H, W) to
                     (B*N_SLOTS, D_FEAT, H_OUT, W_OUT).
        image_head:  Conv2d or nn.Module reading out RGB pixel values (C_IMG
                     output channels).
        alpha_head:  Conv2d or nn.Module reading out alpha logits.
        output_resolution: Optional final ``(H, W)``. Larger decoder outputs
                     are centre-cropped; smaller outputs are bilinearly resized.
    """

    def __init__(
        self,
        resolution: tuple,
        pos_embed: nn.Module,
        backbone: nn.Module,
        image_head: nn.Module,
        alpha_head: nn.Module,
        output_resolution: tuple = None,
    ):
        super().__init__()
        self.resolution  = tuple(resolution)
        self.pos_embed   = pos_embed
        self.backbone    = backbone
        self.image_head  = image_head
        self.alpha_head  = alpha_head
        self.output_resolution = (
            tuple(int(v) for v in output_resolution)
            if output_resolution is not None else None
        )
        if self.output_resolution is not None and (
            len(self.output_resolution) != 2 or min(self.output_resolution) <= 0
        ):
            raise ValueError(
                f"output_resolution must be positive (H, W), got {output_resolution!r}"
            )

    def _match_output_resolution(self, x: pt.Tensor) -> pt.Tensor:
        """Centre-crop decoder features to the target size, resizing if needed."""
        target = self.output_resolution
        if target is None or tuple(x.shape[-2:]) == target:
            return x
        target_h, target_w = target
        source_h, source_w = x.shape[-2:]
        if source_h >= target_h and source_w >= target_w:
            top = (source_h - target_h) // 2
            left = (source_w - target_w) // 2
            return x[..., top:top + target_h, left:left + target_w]
        return F.interpolate(x, size=target, mode="bilinear", align_corners=False)

    def forward(self, slots: pt.Tensor):
        """
        Args:
            slots: (B, N_SLOTS, D_SLOT)

        Returns:
            recon:        (B, C_IMG, H_OUT, W_OUT)  blended RGB image.
            masks:        (B, N_SLOTS, 1, H_OUT, W_OUT)  alpha masks after
                          softmax over slots (sum to 1 per pixel).
            alpha_logits: (B, N_SLOTS, 1, H_OUT, W_OUT)  raw alpha logits
                          before softmax.
        """
        b, n, d = slots.shape
        rh, rw = self.resolution

        # 1. Spatial broadcast: tile each slot vector to (rh, rw)
        x = slots[:, :, None, None, :].expand(b, n, rh, rw, d)  # (B, N, rh, rw, D)
        x = x.flatten(0, 1).contiguous()                         # (B*N, rh, rw, D)

        # 2. Position embedding (channels-last) then convert to NCHW for CNN
        x = self.pos_embed(x)                                    # (B*N, rh, rw, D)
        x = x.permute(0, 3, 1, 2).contiguous()                  # (B*N, D, rh, rw)

        # 3. CNN backbone
        x = self.backbone(x)                                     # (B*N, C', H, W)
        x = self._match_output_resolution(x)

        # 4. Readout heads
        images       = self.image_head(x).unflatten(0, (b, n))   # (B, N, C, H, W)
        alpha_logits = self.alpha_head(x).unflatten(0, (b, n))   # (B, N, 1, H, W)

        # 5. Normalize alpha over slots and blend
        masks = alpha_logits.softmax(dim=1)           # (B, N, 1, H, W)
        recon = (masks * images).sum(dim=1)           # (B, C, H, W)
        return recon, masks, alpha_logits
