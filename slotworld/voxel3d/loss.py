"""Losses of the 3D model: voxel reconstruction, latent consistency (``lib.loss.LatentConsistencyLoss``, unchanged)
and the image and depth losses of the image head (computed in ``voxel3d.render.ImageHead``)."""

from typing import Dict

import torch as pt
import torch.nn as nn
import torch.nn.functional as F

from lib.loss import LatentConsistencyLoss


def select_frames(output: dict, target: pt.Tensor) -> pt.Tensor:
    """The target frames of a frame-subsampled reconstruction (``output["recon_frame_idx"]``, (B, K))."""
    idx = output.get("recon_frame_idx")
    if idx is None or target.shape[1] == output["recon"].shape[1]:
        return target
    idx = idx.to(target.device)
    return target[pt.arange(target.shape[0], device=target.device)[:, None], idx]


class VoxelLoss(nn.Module):
    """Occupancy cross-entropy plus colour error on the occupied voxels.

    Occupied voxels weigh ``pos_weight`` in the cross-entropy. With ``object_weight`` > 0, every voxel of the object
    (class 1, grown by ``class_dilate`` voxels, without the gripper's) counts 1 + object_weight times in the
    cross-entropy (occupied and empty alike, so the calibration of the occupancy logit does not move) and in the colour
    term. Both terms keep their unweighted normalisers.
    """

    def __init__(self, pos_weight=8.0, color_weight=1.0, object_weight=0.0, class_dilate=1):
        super().__init__()
        self.pos_weight, self.color_weight = float(pos_weight), float(color_weight)
        self.object_weight, self.class_dilate = float(object_weight), int(class_dilate)

    def object_band(self, cls: pt.Tensor) -> pt.Tensor:
        shape = cls.shape
        flat = cls.reshape(-1, 1, *shape[-3:])
        obj = (flat == 1).float()
        if self.class_dilate > 0:
            r = self.class_dilate
            obj = F.max_pool3d(obj, 2 * r + 1, 1, r)
        return (obj * (flat != 3).float()).reshape(shape)

    def forward(self, output: dict, batch: dict) -> pt.Tensor:
        pred = output["recon"]
        target = select_frames(output, batch["video"])
        if target.dtype == pt.uint8:
            target = target.to(pred.device).float().div(255.0)
        target = target.to(pred)                # the prediction's dtype first (bfloat16 under autocast), as trained
        pred, target = pred.float(), target.float()
        occ = target.select(-4, 0)
        weight = 1.0 + (self.pos_weight - 1.0) * occ
        per_voxel = F.binary_cross_entropy_with_logits(pred.select(-4, 0), occ, reduction="none") * weight
        color_err = (pred.narrow(-4, 1, 3) - target.narrow(-4, 1, 3)).square().mean(dim=-4) * occ
        if self.object_weight > 0.0:
            obj = self.object_band(select_frames(output, batch["cls"]).to(pred.device))
            per_voxel = per_voxel * (1.0 + self.object_weight * obj)
            color_err = color_err * (1.0 + self.object_weight * obj)
        bce = per_voxel.sum() / weight.sum()
        color = color_err.sum() / occ.sum().clamp(min=1.0)
        return bce + self.color_weight * color


class VoxelTotalLoss(nn.Module):
    """{"recon", "consistency", "render", "render_depth"}: the voxel loss, the latent consistency loss and the image
    head's image and depth losses (the latter two when the model has an image head)."""

    def __init__(self, recon_weight=1.0, consistency_weight=1.0, render_weight=0.0, voxel_pos_weight=8.0,
                 voxel_color_weight=1.0, voxel_object_weight=0.0, voxel_class_dilate=1):
        super().__init__()
        self.recon_weight = float(recon_weight)
        self.recon = VoxelLoss(voxel_pos_weight, voxel_color_weight, voxel_object_weight, voxel_class_dilate)
        self.consistency = LatentConsistencyLoss(consistency_weight)
        self.render_weight = float(render_weight)

    def forward(self, output: dict, batch: dict) -> Dict[str, pt.Tensor]:
        losses = {"recon": self.recon_weight * self.recon(output, batch),
                  "consistency": self.consistency(output, batch)}
        if self.render_weight > 0.0 and output.get("render_loss") is not None:
            losses["render"] = self.render_weight * output["render_loss"]
            if output.get("render_depth_loss") is not None:
                losses["render_depth"] = self.render_weight * output["render_depth_loss"]
        return losses
