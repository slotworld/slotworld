"""Image reconstruction metrics (PSNR, SSIM, LPIPS)."""

from typing import Dict, Iterable

import torch as pt


class ReconstructionImageMetrics(pt.nn.Module):
    """LPWM-compatible PSNR, SSIM, and LPIPS reconstruction metrics.

    PIQA is also used by LPWM's ``eval_gen_metrics.py``. Inputs are clamped to
    [0, 1], converted to channels-first, and flattened across batch and time.
    """

    def __init__(
        self,
        metrics: Iterable[str] = ("psnr", "ssim", "lpips"),
        pred_key: str = "recon",
        target_key: str = "video",
        lpips_module: pt.nn.Module = None,
    ):
        super().__init__()
        from piqa import LPIPS, PSNR, SSIM

        self.metrics = tuple(metrics)
        unknown = set(self.metrics) - {"psnr", "ssim", "lpips"}
        if unknown:
            raise ValueError(f"Unknown image metrics: {sorted(unknown)}")
        self.pred_key = pred_key
        self.target_key = target_key
        self.psnr = PSNR(reduction="none") if "psnr" in self.metrics else None
        self.ssim = SSIM(reduction="none") if "ssim" in self.metrics else None
        self.lpips = (
            lpips_module if lpips_module is not None
            else LPIPS(network="vgg", reduction="none")
        ) if "lpips" in self.metrics else None
        if self.lpips is not None:
            self.lpips.eval()
            self.lpips.requires_grad_(False)

    @staticmethod
    def _flatten_images(value: pt.Tensor) -> pt.Tensor:
        if value.ndim == 5:
            if value.shape[-1] in (1, 3):
                value = value.permute(0, 1, 4, 2, 3)
            if value.shape[2] not in (1, 3):
                raise ValueError(f"Expected channels-first/last video, got {tuple(value.shape)}")
            return value.reshape(-1, *value.shape[2:])
        if value.ndim == 4:
            if value.shape[-1] in (1, 3):
                value = value.permute(0, 3, 1, 2)
            if value.shape[1] not in (1, 3):
                raise ValueError(f"Expected channels-first/last images, got {tuple(value.shape)}")
            return value
        raise ValueError(f"Expected image tensor with 4 or 5 dims, got {tuple(value.shape)}")

    @pt.no_grad()
    def per_image(self, output: dict, batch: dict) -> Dict[str, pt.Tensor]:
        """Return one metric value per image, preserving batch/time samples.

        This matches LPWM's evaluation protocol: video tensors are flattened
        across batch and time, but the individual frame values are retained so
        a caller can compute an exact dataset-level mean and sample standard
        deviation across multiple inference batches.
        """
        pred = self._flatten_images(output[self.pred_key].float()).clamp(0, 1)
        target = self._flatten_images(batch[self.target_key].to(pred.device).float()).clamp(0, 1)
        if pred.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ: {tuple(pred.shape)} vs {tuple(target.shape)}"
            )

        results = {}
        for name in self.metrics:
            values = getattr(self, name)(pred, target)
            results[name] = values.reshape(-1)
        return results

    @pt.no_grad()
    def forward(self, output: dict, batch: dict) -> Dict[str, pt.Tensor]:
        """Return scalar means for the regular train/validation loop."""
        return {
            name: values.mean()
            for name, values in self.per_image(output, batch).items()
        }
