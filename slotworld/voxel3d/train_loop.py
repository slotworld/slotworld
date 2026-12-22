"""One training epoch of the 3D model.

``lib.train.train_epoch`` with one change: the gradient guard (clip at 2 x the EMA of the gradient norm, skip steps
above 10 x, force a clipped step after 20 skips in a row) watches the world model only. The image head's gradients
are 15 to 40 times larger and would otherwise set the guard's scale; the head and the room are clipped on their own
at norm 1.
"""

from typing import Callable, Dict, Optional

import torch as pt
import tqdm

from lib.eval import _collapse_diagnostics
from lib.train import _any_rank, _grad_norm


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
) -> tuple:
    """Returns (epoch-mean logs, grad_norm_ema); pass grad_norm_ema back in on the next epoch."""
    model.train()
    optim.zero_grad()
    accum: Dict[str, float] = {}
    accum_counts: Dict[str, int] = {}
    accum_max: Dict[str, float] = {}
    count = seen = n_skipped = consec_skips = 0
    ema = grad_norm_ema

    inner = getattr(model, "module", model).model
    render = getattr(inner, "render", None)
    render_params = list(render.parameters()) if render is not None else []
    render_ids = {id(p) for p in render_params}
    guard_params = [p for p in model.parameters() if id(p) not in render_ids]
    grad_modules = [(tag, getattr(inner, name)) for tag, name in (("encoder", "encoder"), ("slot_attn", "slot_attn"),
                    ("decoder", "decoder"), ("dynamics", "dynamics"), ("initializer", "initializer_learned"))]

    for batch in tqdm.tqdm(dataloader, desc=f"Train {epoch:04d}"):
        with pt.autocast(device_type=device, dtype=pt.bfloat16, enabled=(device == "cuda")):
            output = model(batch)
            losses = loss_fn(output, batch)
        total = sum(losses.values())

        if _any_rank(not bool(total.isfinite().item()), device):
            optim.zero_grad()
            print(f"Warning: non-finite loss {total.item():.3e} at epoch {epoch}, batch {count}; skipping step")
            continue
        total.backward()
        for k, v in losses.items():
            accum[k] = accum.get(k, 0.0) + v.item()
            accum_counts[k] = accum_counts.get(k, 0) + 1

        seen += 1
        if seen % 50 == 0:
            for tag, val in _collapse_diagnostics(output, batch).items():
                if val == val:
                    accum[tag] = accum.get(tag, 0.0) + val
                    accum_counts[tag] = accum_counts.get(tag, 0) + 1

        grad_norm_t = _grad_norm(guard_params)
        bad_grad = not bool(grad_norm_t.isfinite().item())
        if render_params:
            bad_grad = bad_grad or not bool(_grad_norm(render_params).isfinite().item())
        if _any_rank(bad_grad, device):
            optim.zero_grad()
            n_skipped += 1
            print(f"Warning: non-finite gradient norm at epoch {epoch}, batch {count}; skipping step")
            continue

        norm = grad_norm_t.item()
        accum["grad_norm"] = accum.get("grad_norm", 0.0) + norm
        accum_counts["grad_norm"] = accum_counts.get("grad_norm", 0) + 1
        accum_max["grad_max"] = max(accum_max.get("grad_max", 0.0), norm)
        for tag, module in grad_modules:
            with_grad = [p for p in module.parameters() if p.grad is not None]
            if with_grad:
                n = _grad_norm(with_grad).item()
                accum[f"grad_norm/{tag}"] = accum.get(f"grad_norm/{tag}", 0.0) + n
                accum_counts[f"grad_norm/{tag}"] = accum_counts.get(f"grad_norm/{tag}", 0) + 1
                accum_max[f"grad_max/{tag}"] = max(accum_max.get(f"grad_max/{tag}", 0.0), n)

        if ema is None:                      # first step: only the absolute ceiling
            clip, threshold = clip_max_norm, float("inf")
        else:
            clip, threshold = min(clip_max_norm, clip_ratio * ema), skip_ratio * ema
        bad = _any_rank(norm > threshold, device)
        if bad and consec_skips >= max_consecutive_skips:
            print(f"Warning: {consec_skips} consecutive skips at epoch {epoch}, batch {count}; applying one clipped "
                  f"step (grad_norm={norm:.3e}, clip={clip:.3e})")
            bad = False
        if bad:
            optim.zero_grad()
            n_skipped += 1
            consec_skips += 1
            if consec_skips <= 3 or consec_skips % 100 == 0:
                print(f"Warning: skipping step at epoch {epoch}, batch {count} (grad_norm={norm:.3e}, "
                      f"ema={ema if ema is not None else 0.0:.3e}, threshold={threshold:.3e}, consecutive={consec_skips})")
            continue

        consec_skips = 0
        pt.nn.utils.clip_grad_norm_(guard_params, max_norm=clip)
        if render_params:
            pt.nn.utils.clip_grad_norm_(render_params, max_norm=clip_max_norm)
        safe = norm if norm == norm else 1e6
        ema = min(safe, 1e6) if ema is None else 0.98 * ema + 0.02 * min(safe, 1e6)

        optim.step()
        optim.zero_grad()
        if scheduler is not None:
            scheduler.step()
        count += 1

    optim.zero_grad()
    n = max(count, 1)
    out = {k: v / accum_counts.get(k, n) for k, v in accum.items()}
    out.update(accum_max)
    out["grad_skip_rate"] = n_skipped / max(seen, 1)
    return out, ema
