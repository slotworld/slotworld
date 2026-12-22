"""Encode whole episodes, roll the dynamics out open loop and decode slots to voxel grids (evaluation helpers)."""

import torch


@torch.no_grad()
def encode(model, video, chunk=16):
    """Slots of every frame: (T, 4, D, H, W) (uint8 or in [0, 1]) -> (T, N, S)."""
    out = []
    for s in range(0, len(video), chunk):
        clip = video[None, s:s + chunk]
        tokens = model._encode(clip.float() / 255.0 if clip.dtype == torch.uint8 else clip)
        slots, _ = model._perceive(tokens)
        out.append(model._apply_slot_norm(slots)[0])
    return torch.cat(out)


@torch.no_grad()
def decode(model, slots, chunk=8, threshold=0.0):
    """(T, N, S) -> occupancy (T, D, H, W) bool, colour (T, 3, D, H, W) in [0, 1] (float16), winning slot (T, D, H, W)
    uint8. ``threshold`` is on the occupancy logit (``voxel3d.model.occupancy_threshold``)."""
    occ = col = seg = None
    for s in range(0, len(slots), chunk):
        recon, _, segment = model._decode(slots[None, s:s + chunk])
        if occ is None:
            grid = tuple(recon.shape[3:])
            occ = torch.zeros((len(slots), *grid), dtype=torch.bool, device=recon.device)
            col = torch.zeros((len(slots), 3, *grid), dtype=torch.float16, device=recon.device)
            seg = torch.zeros((len(slots), *grid), dtype=torch.uint8, device=recon.device)
        n = recon.shape[1]
        occ[s:s + n] = recon[0, :, 0] > threshold
        col[s:s + n] = recon[0, :, 1:4].float().clamp(0, 1)
        seg[s:s + n] = segment[0]
    return occ, col, seg


@torch.no_grad()
def open_loop(model, slots, actions, start, steps, history):
    """Real slots of frames [start - history, start), then ``steps`` predictions from the recorded actions only:
    (steps, N, S), row k predicts frame start + k."""
    rolling = slots[None, start - history:start].clone()
    max_h = model.dynamics.max_history
    preds = []
    for k in range(steps):
        rh = min(rolling.shape[1], max_h)
        t = start + k
        pred = model.dynamics(rolling[:, -rh:], pred_len=1, actions=actions[None, t - rh:t])
        preds.append(pred[0])
        rolling = torch.cat([rolling, pred[:, None]], 1)
    return torch.stack(preds)
