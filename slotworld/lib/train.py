"""Training loop utilities for SA."""

from typing import Callable, Dict, Optional

import torch as pt
import torch.distributed as dist
import tqdm

from .eval import _collapse_diagnostics


def _grad_norm(parameters) -> pt.Tensor:
    """Read-only gradient norm helper.

    ``torch.nn.utils.clip_grad_norm_`` returns the pre-clip norm, but it is a
    mutating API even when called with ``max_norm=float("inf")``.  For logging
    and health checks we want a pure measurement so an overflow in a diagnostic
    path cannot touch the actual gradients.
    """
    grads = [
        p.grad.detach()
        for p in parameters
        if p.grad is not None
    ]
    if not grads:
        return pt.zeros(())
    norms = [pt.linalg.vector_norm(g.float()) for g in grads]
    return pt.linalg.vector_norm(pt.stack(norms))


def _any_rank(flag: bool, device) -> bool:
    """True if ``flag`` is set on any DDP rank: all ranks must skip a step together."""
    if not dist.is_initialized():
        return flag
    t = pt.tensor(int(flag), device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def train_epoch(
    epoch: int,
    model: pt.nn.Module,
    dataloader,
    loss_fn: Callable,
    optim: pt.optim.Optimizer,
    scheduler=None,
    device: str = "cuda",
    grad_norm_ema: Optional[float] = None,
    clip_max_norm: float = 1.0,
    clip_ratio: float = 2.0,
    skip_ratio: float = 10.0,
    max_consecutive_skips: int = 20,
    grad_guard: str = "adaptive",
) -> tuple:
    """Run one full training epoch under bfloat16 autocast.

    Args:
        epoch:      0-based epoch index (used only for the progress-bar label).
        model:      Model module (or wrapper) with a train() method.
        dataloader: Iterable of batch dicts.
        loss_fn:    loss_fn(output, batch) -> dict[str, Tensor].
        optim:      PyTorch optimiser.
        scheduler:  Optional LR scheduler stepped once per batch.
        device:     Target device string.
        grad_guard: "adaptive" (default) is the relative guard described by
                    `clip_ratio`, `skip_ratio` and `max_consecutive_skips`.
                    "legacy" is the rule the paper's T-Pushing and Mug Grasping
                    models were trained with: clip every step at
                    `clip_max_norm`, and skip a step when its norm exceeds
                    max(10 * EMA, 10); those three arguments are then ignored.
        clip_max_norm: Absolute ceiling on the clipped gradient norm.  With
                    "adaptive" it only binds before the EMA exists (the first
                    applied step) and as an upper bound afterwards;
                    `clip_ratio` normally governs.
        clip_ratio: Gradients are clipped to `clip_ratio * grad_norm_ema`: a
                    healthy norm of this model is ~0.012, far below any fixed
                    bound that is safe at the start of training.
        skip_ratio: Steps whose norm exceeds `skip_ratio * grad_norm_ema` are
                    dropped entirely.
        max_consecutive_skips: After this many skips in a row, apply one
                    clipped step anyway.  Without it the EMA (which advances
                    only on applied steps) pins the threshold to a scale the
                    model has already left, and training deadlocks forever.

    Returns:
        Tuple of (metrics_dict, grad_norm_ema) where grad_norm_ema should be
        passed back in on the next epoch call so protection persists across epochs.
    """
    if grad_guard not in ("legacy", "adaptive"):
        raise ValueError(f"grad_guard must be 'legacy' or 'adaptive', got {grad_guard!r}")
    model.train()
    optim.zero_grad()
    accum: Dict[str, float] = {}
    accum_counts: Dict[str, int] = {}  # per-key sample counts (some metrics sampled sparsely)
    accum_max: Dict[str, float] = {}   # per-epoch MAX; means hide heavy tails
    count = 0          # applied optimiser steps
    seen = 0           # attempted ones, including skipped ones
    n_skipped = 0      # steps dropped by the guard, for the reported skip rate
    _consec_skips = 0  # drives the livelock escape hatch
    _grad_norm_ema = grad_norm_ema  # carry EMA across epochs; resets only at run start

    # The SlotWorld model inside ModelAdapter (and DDP), for per-module gradient norms.
    _inner = getattr(model, "module", model).model
    _grad_modules = [
        ("encoder",     _inner.encoder),
        ("slot_attn",   _inner.slot_attn),
        ("decoder",     _inner.decoder),
        ("dynamics",    _inner.dynamics),
        ("initializer", _inner.initializer_learned),
    ]

    for batch in tqdm.tqdm(dataloader, desc=f"Train {epoch:04d}"):
        with pt.autocast(device_type=device, dtype=pt.bfloat16, enabled=(device == "cuda")):
            output = model(batch)
            losses = loss_fn(output, batch)

        total = sum(losses.values())

        # Skip the step entirely if any loss is non-finite (NaN/inf) to prevent
        # permanent weight corruption from bad batches.
        _bad_loss = _any_rank(not bool(total.isfinite().item()), device)
        if _bad_loss:
            optim.zero_grad()
            print(f"Warning: non-finite loss {total.item():.3e} at epoch {epoch}, batch {count}; skipping step")
            continue

        total.backward()

        for k, v in losses.items():
            # Averaged over every batch, also those whose step the guard skips.
            accum[k] = accum.get(k, 0.0) + v.item()
            accum_counts[k] = accum_counts.get(k, 0) + 1

        seen += 1

        # --- latent-health probes (every 50 steps; they need a forward pass) ---
        # A collapsing run can go from its best checkpoint to a constant encoder
        # between two validations, so these are logged per epoch.
        if seen % 50 == 0:
            for tag, val in _collapse_diagnostics(output, batch).items():
                if val == val:                      # skip NaN (degenerate shapes)
                    accum[tag] = accum.get(tag, 0.0) + val
                    accum_counts[tag] = accum_counts.get(tag, 0) + 1

        # Measure before clipping, and handle non-finite gradients before any
        # mutating clip operation can turn inf * 0 into NaN gradients.
        grad_norm_t = _grad_norm(model.parameters())
        _bad_grad = _any_rank(not bool(grad_norm_t.isfinite().item()), device)
        if _bad_grad:
            optim.zero_grad()
            n_skipped += 1
            # Deliberately does NOT feed the consecutive-skip escape hatch:
            # forcing a step on NaN/Inf gradients would corrupt the weights.
            print(f"Warning: non-finite gradient norm at epoch {epoch}, batch {count}; skipping step")
            continue

        grad_norm_total = grad_norm_t.item()
        accum["grad_norm"] = accum.get("grad_norm", 0.0) + grad_norm_total
        accum_max["grad_max"] = max(accum_max.get("grad_max", 0.0), grad_norm_total)

        # Per-module norms on EVERY step, over exactly the steps the total
        # covers, so the two are directly comparable.  The max shows a heavy
        # tail of large-norm batches that an epoch mean cannot show.
        for tag, module in _grad_modules:
            params_with_grad = [p for p in module.parameters() if p.grad is not None]
            if params_with_grad:
                norm = _grad_norm(params_with_grad).item()
                accum[f"grad_norm/{tag}"] = accum.get(f"grad_norm/{tag}", 0.0) + norm
                accum_counts[f"grad_norm/{tag}"] = accum_counts.get(f"grad_norm/{tag}", 0) + 1
                accum_max[f"grad_max/{tag}"] = max(accum_max.get(f"grad_max/{tag}", 0.0), norm)
        # Own counter: `count` advances only on applied steps, so it would give
        # a wrong mean for epochs with skipped steps.
        accum_counts["grad_norm"] = accum_counts.get("grad_norm", 0) + 1
        # ------------------------------------------------------------------

        # Gradient guard (see the docstring).
        if grad_guard == "legacy":
            # The paper's rule for T-Pushing and Mug Grasping: fixed clip, and
            # no skip before the EMA exists.
            _clip = clip_max_norm
            if _grad_norm_ema is not None:
                _threshold = max(_grad_norm_ema * 10.0, 10.0)
            else:
                _threshold = float("inf")
        elif _grad_norm_ema is None:
            # Nothing observed yet.  Fall back to the absolute ceiling for this
            # one step; the adaptive rule governs from the next one onward.
            _clip = clip_max_norm
            _threshold = float("inf")
        else:
            _clip = min(clip_max_norm, clip_ratio * _grad_norm_ema)
            _threshold = skip_ratio * _grad_norm_ema

        _bad = _any_rank(grad_norm_total > _threshold, device)

        if _bad and grad_guard == "adaptive" and _consec_skips >= max_consecutive_skips:
            # The EMA advances only on applied steps, so once the model moves into
            # a higher-gradient region every step would be skipped forever.
            print(f"Warning: {_consec_skips} consecutive skips at epoch {epoch}, "
                  f"batch {count}; applying one clipped step to break the "
                  f"deadlock (grad_norm={grad_norm_total:.3e}, clip={_clip:.3e})")
            _bad = False

        if _bad:
            optim.zero_grad()
            n_skipped += 1
            _consec_skips += 1
            # Throttled: print the first three skips in a row, then every 100th.
            if _consec_skips <= 3 or _consec_skips % 100 == 0:
                print(f"Warning: skipping step at epoch {epoch}, batch {count} "
                      f"(grad_norm={grad_norm_total:.3e}, "
                      f"ema={_grad_norm_ema if _grad_norm_ema is not None else 0.0:.3e}, "
                      f"threshold={_threshold:.3e}, consecutive={_consec_skips})")
            continue

        _consec_skips = 0
        pt.nn.utils.clip_grad_norm_(model.parameters(), max_norm=_clip)
        # Update the EMA only for steps that were actually applied.
        _norm = min(grad_norm_total, 1e6)
        _grad_norm_ema = _norm if _grad_norm_ema is None else 0.98 * _grad_norm_ema + 0.02 * _norm

        optim.step()
        optim.zero_grad()

        if scheduler is not None:
            scheduler.step()

        count += 1

    out = {k: v / accum_counts[k] for k, v in accum.items()}
    out.update(accum_max)
    # Makes a stalled run look stalled instead of looking like an explosion.
    out["grad_skip_rate"] = n_skipped / max(seen, 1)
    return out, _grad_norm_ema
