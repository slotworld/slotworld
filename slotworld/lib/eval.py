"""Evaluation loop utilities for SA."""

from typing import Callable, Dict, Optional

import torch as pt
import tqdm


@pt.no_grad()
def _collapse_diagnostics(output: dict, batch: dict) -> Dict[str, float]:
    """Latent-health probes that the loss and PSNR cannot see.

    A run can collapse by driving the encoder to emit a constant slot, which
    makes the consistency loss exactly zero while reconstruction and PSNR keep
    improving. What to watch:

      slot_std_batch  does the latent depend on the input at all? Its scale is
                      dataset-specific; a sustained decline is the warning.
      slot_std_time   same question across time within a clip.
      slot_dead_frac  fraction of latent dimensions that are constant across
                      the batch; 1.0 when the encoder is a constant function.
      recon_motion_ratio
                      recon temporal std / ground-truth temporal std: 1.0 is
                      healthy, ->0 means the decoder emits a still image.
      slot_norm       mean L2 norm per slot, 1.0 on the hypersphere.
    """
    out: Dict[str, float] = {}
    slots = output.get("slots")
    if isinstance(slots, pt.Tensor) and slots.ndim == 4:        # (B, T, N, D)
        s = slots.detach().float()
        out["slot_std_batch"] = s.std(dim=0).mean().item() if s.size(0) > 1 else float("nan")
        out["slot_std_time"] = s.std(dim=1).mean().item() if s.size(1) > 1 else float("nan")
        out["slot_norm"] = s.norm(dim=-1).mean().item()
        per_dim = s.std(dim=(0, 1)).mean(dim=0)                 # (D,)
        out["slot_dead_frac"] = (per_dim < 1e-6).float().mean().item()

    recon, video = output.get("recon"), batch.get("video")
    if isinstance(recon, pt.Tensor) and isinstance(video, pt.Tensor) \
            and recon.ndim == 5 and video.ndim == 5 and video.size(1) > 1:
        # Both are (B, T, ...) whatever the channel position, so dim 1 is time.
        r = recon.detach().float()
        v = video.detach().float()
        if v.max() > 1.5:                                        # uint8-valued
            v = v / 255.0
        rs = r.std(dim=1).mean().item()
        vs = v.std(dim=1).mean().item()
        out["recon_temporal_std"] = rs
        out["video_temporal_std"] = vs
        out["recon_motion_ratio"] = rs / vs if vs > 1e-12 else float("nan")
    return out


@pt.no_grad()
def eval_epoch(
    epoch: int,
    model: pt.nn.Module,
    dataloader,
    loss_fn: Callable,
    metric_fn: Optional[Callable] = None,
    device: str = "cuda",
) -> Dict[str, float]:
    """Run one full evaluation epoch under bfloat16 autocast, without gradients.

    Args:
        epoch:      0-based epoch index.
        model:      Model module (or wrapper) with an eval() method.
        dataloader: Iterable of batch dicts.
        loss_fn:    loss_fn(output, batch) -> dict[str, Tensor].
        metric_fn:  Optional metric_fn(output, batch) -> dict[str, Tensor|float].
        device:     Target device string.

    Returns:
        Dict of mean loss (and metric) values averaged over all batches.
    """
    model.eval()
    accum: Dict[str, float] = {}
    count = 0

    for batch in tqdm.tqdm(dataloader, desc=f"Eval  {epoch:04d}"):
        with pt.autocast(device_type=device, dtype=pt.bfloat16, enabled=(device == "cuda")):
            output = model(batch)
            losses = loss_fn(output, batch)

        for k, v in losses.items():
            accum[k] = accum.get(k, 0.0) + v.item()

        if metric_fn is not None:
            metrics = metric_fn(output, batch)
            for k, v in metrics.items():
                val = v.item() if isinstance(v, pt.Tensor) else float(v)
                accum[k] = accum.get(k, 0.0) + val

        for k, v in _collapse_diagnostics(output, batch).items():
            accum[k] = accum.get(k, 0.0) + v

        count += 1

    n = max(count, 1)
    return {k: v / n for k, v in accum.items()}
