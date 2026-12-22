"""The frozen air hockey world: SlotWorld model, puck and mallet probes, cached slot histories, action mapping.

Paths are relative to slotworld/ and can be changed on every command line. Defaults:

    checkpoints/airhockey/world/{last.pth, recipe.yaml}   the SlotWorld air hockey model (configs/paper/airhockey.yaml)
    checkpoints/airhockey/probes/{puck,mallet}.pth        probes on its frozen latents (airhockey/train_probe.py)
    data/airhockey_slots/                                 per-rally slot cache (airhockey/prepare_slots.py)
"""
import json
from pathlib import Path

import numpy as np
import torch

from airhockey.heads import TemporalMalletHead, TemporalPuckHead
from fast.load import SLOT_CACHE, WORLD_DIR, load_world_model, sha256

PUCK_HEAD = Path("checkpoints/airhockey/probes/puck.pth")
MALLET_HEAD = Path("checkpoints/airhockey/probes/mallet.pth")
CALIBRATION = Path(__file__).resolve().parent / "table_calibration.json"


def calibration():
    """Crop pixels <-> table metres, measured from mallet telemetry against the mallets seen by the camera."""
    return json.loads(CALIBRATION.read_text())


def add_paths(parser):
    """The artifact arguments shared by every air hockey command."""
    parser.add_argument("--world-dir", type=Path, default=WORLD_DIR, help="SlotWorld run directory (last.pth, recipe.yaml)")
    parser.add_argument("--puck-head", type=Path, default=PUCK_HEAD)
    parser.add_argument("--mallet-head", type=Path, default=MALLET_HEAD)
    parser.add_argument("--slot-cache", type=Path, default=SLOT_CACHE)


def load_head(cls, path, device="cuda"):
    head = cls(history=10).to(device).eval().requires_grad_(False)
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state"], strict=True)
    return head


class SlotData:
    """Cached latents, recorded actions and puck labels of one split, on the device.

    Reset starts are frames with nine frames of history in the same rally whose puck label is present now and on
    the two frames before (no restart into a one-frame flicker of the detector).
    """

    def __init__(self, split, device, cache=SLOT_CACHE, world_sha=None):
        cache = Path(cache)
        self.device = torch.device(device)
        self.metadata = json.loads((cache / "metadata.json").read_text())
        if world_sha is not None and self.metadata["checkpoint_sha256"] != world_sha:
            raise RuntimeError(f"{cache} was encoded by another world model (cache {self.metadata['checkpoint_sha256'][:12]}, "
                               f"model {world_sha[:12]}); rebuild it with airhockey.prepare_slots into a new --slot-cache")
        self.keys = [e["key"] for e in self.metadata["episodes"] if e["split"] == split]
        slots, actions, visible, xy = [], [], [], []
        for key in self.keys:
            with np.load(cache / (key + ".npz")) as data:
                slots.append(data["slots"].copy())
                actions.append(data["actions"].copy())
                visible.append(data["xy_valid"].copy())
                xy.append(data["xy"].copy())
        self.slots = torch.from_numpy(np.stack(slots)).to(device)          # [E, T, 4, 256]
        self.actions = torch.from_numpy(np.stack(actions)).to(device)      # [E, T, 4] mallet positions (metres)
        self.visible = torch.from_numpy(np.stack(visible)).to(device)
        self.xy = torch.from_numpy(np.stack(xy)).to(device)
        valid = self.visible.clone()
        valid[:, 1:] &= self.visible[:, :-1]
        valid[:, 2:] &= self.visible[:, :-2]
        valid[:, :9] = False
        self.starts = torch.nonzero(valid, as_tuple=False)                 # [S, 2] (rally, frame)
        if not len(self.starts):
            raise ValueError("No puck-present reset histories")

    def sample(self, count, generator):
        """`count` random ten-frame slot histories, their nine past actions, and their (rally, frame)."""
        rows = self.starts[torch.randint(len(self.starts), (count,), device=self.device, generator=generator)]
        ep, t = rows.unbind(-1)
        idx = t[:, None] + torch.arange(-9, 1, device=self.device)
        return self.slots[ep[:, None], idx], self.actions[ep[:, None], idx[:, :-1]], rows


class XYActions:
    """Normalized [-1, 1] mallet targets <-> table metres, and the recorded per-frame speed cap of each mallet."""

    def __init__(self, low, high, max_step):
        self.low, self.high, self.max_step = low, high, max_step

    @classmethod
    def fit(cls, actions):
        """From recorded actions [E, T, 4]: the range of each channel and the 99.5th percentile of each mallet's
        per-frame displacement."""
        flat = actions.reshape(-1, 4)
        low, high = flat.amin(0), flat.amax(0)
        distance = torch.diff(actions, dim=1).reshape(-1, 2, 2).norm(dim=-1)
        speed = torch.stack([torch.quantile(distance[:, side][distance[:, side] > 1e-6], .995) for side in range(2)])
        return cls(low, high, speed)

    def normalize(self, actions):
        return 2 * (actions - self.low) / (self.high - self.low).clamp_min(1e-6) - 1

    def step(self, previous, unit_delta):
        """Move from `previous` (metres) by `unit_delta` in units of the speed cap (Euclidean per mallet)."""
        delta = unit_delta.reshape(-1, 2, 2)
        delta = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1)
        target = previous + (delta * self.max_step[None, :, None]).flatten(1)
        return torch.maximum(torch.minimum(target, self.high), self.low)

    def state_dict(self):
        return {k: getattr(self, k).clone() for k in ("low", "high", "max_step")}


def load_world(paths, device="cuda", precision="fp16"):
    """-> dict(model, dynamics, head, mallet, train, mapping, world_sha).

    The slot cache must have been encoded by this world model (its metadata.json records the checkpoint's SHA-256).

    precision "fp16": the RL path, fast.fast_dynamics.FastDynamics (fp16 GEMMs with fp16 accumulation, torch.compile),
    TF32 for the probes and the policy. "fp32": the model's own dynamics in fp32 (any device)."""
    model = load_world_model(paths.world_dir, device)
    head = load_head(TemporalPuckHead, paths.puck_head, device)
    mallet = load_head(TemporalMalletHead, paths.mallet_head, device)
    world_sha = sha256(Path(paths.world_dir) / "last.pth")
    train = SlotData("train", device, paths.slot_cache, world_sha)
    mapping = XYActions.fit(train.actions)
    dynamics = model
    if precision == "fp16":
        from fast.fast_dynamics import FastDynamics
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        dynamics = FastDynamics(model)
    elif precision != "fp32":
        raise ValueError(f"precision {precision!r}: fp16 or fp32")
    return dict(model=model, dynamics=dynamics, head=head, mallet=mallet, train=train, mapping=mapping,
                world_sha=world_sha)
