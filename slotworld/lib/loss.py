"""Training losses for SA: reconstruction + latent consistency."""

from typing import Dict

import torch as pt
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class ReconstructionLoss(nn.Module):
    """Frame-level RGB reconstruction loss.

    The target tensor is allowed to be in channels-last format
    (B, T, H, W, C); it will be permuted to channels-first automatically.

    ``loss_type`` is ``mse`` or ``mse_lpips`` (MSE + ``lpips_weight`` * LPIPS,
    both averaged over pixels and frames).

    Args:
        weight:     Scalar multiplier applied to the loss.
        pred_key:   Key in the model output dict that holds the prediction.
        target_key: Key in the batch dict that holds the target tensor.
    """

    def __init__(
        self,
        weight: float = 1.0,
        pred_key: str = "recon",
        target_key: str = "video",
        loss_type: str = "mse",
        lpips_weight: float = 0.1,
        lpips_chunk_size: int = 16,
    ):
        super().__init__()
        if loss_type not in {"mse", "mse_lpips"}:
            raise ValueError(f"Unknown reconstruction loss type: {loss_type}")
        if lpips_weight < 0:
            raise ValueError("lpips_weight must be non-negative")
        if lpips_chunk_size <= 0:
            raise ValueError("lpips_chunk_size must be positive")

        self.weight     = weight
        self.pred_key   = pred_key
        self.target_key = target_key
        self.loss_type = loss_type
        self.lpips_weight = lpips_weight
        self.lpips_chunk_size = lpips_chunk_size
        self.lpips = None

        if loss_type == "mse_lpips":
            from piqa import LPIPS

            self.lpips = LPIPS(network="vgg", reduction="none").eval()
            self.lpips.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.lpips is not None:
            self.lpips.eval()
        return self

    @staticmethod
    def _channels_first(value: pt.Tensor) -> pt.Tensor:
        if value.ndim == 5 and value.shape[-1] in (1, 3):
            return value.permute(0, 1, 4, 2, 3).contiguous()
        if value.ndim == 4 and value.shape[-1] in (1, 3):
            return value.permute(0, 3, 1, 2).contiguous()
        return value

    @staticmethod
    def _flatten_rgb(value: pt.Tensor) -> pt.Tensor:
        if value.ndim == 5:
            value = value.flatten(0, 1)
        if value.ndim != 4 or value.shape[1] != 3:
            raise ValueError(
                "LPIPS reconstruction requires RGB tensors shaped "
                f"(B,T,3,H,W) or (B,3,H,W), got {tuple(value.shape)}"
            )
        return value

    def _lpips_chunk_sum(self, pred: pt.Tensor, target: pt.Tensor) -> pt.Tensor:
        def score(p: pt.Tensor, t: pt.Tensor) -> pt.Tensor:
            # PIQA expects RGB in [0, 1] and performs LPIPS normalization
            # internally. MSE still uses the raw decoder output.
            with pt.autocast(device_type=p.device.type, enabled=False):
                return self.lpips(
                    p.float().clamp(0, 1), t.float().clamp(0, 1)
                ).sum()

        if pt.is_grad_enabled() and pred.requires_grad:
            # Return one scalar per chunk so VGG activations can be recomputed
            # in backward instead of retaining every frame's feature pyramid.
            return checkpoint(score, pred, target, use_reentrant=False)
        return score(pred, target)

    def _lpips_mean(self, pred: pt.Tensor, target: pt.Tensor) -> pt.Tensor:
        pred = self._flatten_rgb(pred)
        target = self._flatten_rgb(target)
        total = pred.new_zeros((), dtype=pt.float32)
        for start in range(0, pred.shape[0], self.lpips_chunk_size):
            end = start + self.lpips_chunk_size
            total = total + self._lpips_chunk_sum(pred[start:end], target[start:end])
        return total / max(pred.shape[0], 1)

    def compute(self, pred: pt.Tensor, target: pt.Tensor) -> pt.Tensor:
        """Return the unweighted selected reconstruction criterion."""
        target = self._channels_first(target.to(pred))
        pred = self._channels_first(pred)
        if pred.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ: {tuple(pred.shape)} vs {tuple(target.shape)}"
            )

        mse = F.mse_loss(pred, target)
        if self.loss_type == "mse":
            return mse
        return mse + self.lpips_weight * self._lpips_mean(pred, target)

    def forward(self, output: dict, batch: dict) -> pt.Tensor:
        """
        Args:
            output: model output dict; must contain pred_key with shape
                    (B, T, C, H, W).
            batch:  data batch dict.

        Returns:
            Scalar reconstruction MSE loss.
        """
        pred = output[self.pred_key]
        target = batch[self.target_key]
        return self.weight * self.compute(pred, target)


class LatentConsistencyLoss(nn.Module):
    """MSE between dynamics-predicted and attention-inferred slots.

    Trains the latent world model to predict future slot representations.

    Args:
        weight: Scalar multiplier applied to the loss.
    """

    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight

    def forward(self, output: dict, batch: dict = None) -> pt.Tensor:
        """
        Args:
            output: model output dict; uses 'pred_slots' and 'true_slots',
                    both (B, T, N_SLOTS, D_SLOT).

        Returns:
            Scalar consistency MSE loss (0 if pred_slots is None).
        """
        pred = output.get("pred_slots")
        true = output.get("true_slots")
        if pred is None or true is None:
            # Return a zero loss that is still part of the computation graph
            return next(p for p in output.values() if p is not None).sum() * 0.0
        return self.weight * F.mse_loss(pred, true.to(pred))


class TotalLoss(nn.Module):
    """Combines reconstruction and latent consistency losses.

    Calling forward returns a dict of individual scalar losses so
    that callers can log or weight them separately.

    Args:
        recon_weight:        Weight for the RGB reconstruction loss.
        consistency_weight:  Weight for the latent consistency MSE loss.
        recon_loss_type:     ``mse`` or ``mse_lpips``.
    """

    def __init__(
        self,
        recon_weight: float = 1.0,
        consistency_weight: float = 1.0,
        recon_loss_type: str = "mse",
        lpips_weight: float = 0.1,
    ):
        super().__init__()
        self.recon = ReconstructionLoss(
            recon_weight,
            "recon",
            "video",
            loss_type=recon_loss_type,
            lpips_weight=lpips_weight,
        )
        self.consistency = LatentConsistencyLoss(consistency_weight)

    def forward(self, output: dict, batch: dict) -> Dict[str, pt.Tensor]:
        """
        Returns:
            Dict with keys 'recon' and 'consistency'.
        """
        return {
            "recon"      : self.recon(output, batch),
            "consistency": self.consistency(output, batch),
        }
