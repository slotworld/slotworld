"""Load a trained SlotWorld model from its run directory, and check that a dynamics module is the configuration the fast
paths reproduce.

Default paths, relative to slotworld/:

    checkpoints/airhockey/world/{last.pth, recipe.yaml}   the SlotWorld air hockey model (configs/paper/airhockey.yaml)
    data/airhockey_slots/<rally>.npz                      per-rally slot cache (slots [T, 4, 256], actions [T, 4])
"""
import hashlib
import types
from pathlib import Path

import torch
import yaml

WORLD_DIR = Path("checkpoints/airhockey/world")
SLOT_CACHE = Path("data/airhockey_slots")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_world_model(world_dir=WORLD_DIR, device="cuda"):
    """The SlotWorld model of world_dir/recipe.yaml with the weights of world_dir/last.pth, loaded strictly, in eval mode and
    without gradients. A recipe key that main.py does not know raises."""
    from main import build_model

    world_dir = Path(world_dir)
    args = yaml.safe_load((world_dir / "recipe.yaml").read_text())["args"]
    model = build_model(types.SimpleNamespace(**args)).to(device).eval().requires_grad_(False)
    state = torch.load(world_dir / "last.pth", map_location="cpu", weights_only=False)["model_state"]
    model.load_state_dict({k.removeprefix("module.").removeprefix("model."): v for k, v in state.items()}, strict=True)
    return model


def require_sm90(device, what):
    """The fused kernels (sw_bs1.py, sw_decode.py) use programmatic dependent launch (griddepcontrol), which exists only
    on NVIDIA GPUs of compute capability 9.0 or newer (Hopper, Blackwell). Fail with a readable message instead of a
    Triton compile error or tile configurations that all fail like an out-of-memory error."""
    device = torch.device(device)
    if device.type != "cuda":
        raise RuntimeError(f"{what} runs only on an NVIDIA GPU (got device {device})")
    major, minor = torch.cuda.get_device_capability(device)
    if major < 9:
        raise RuntimeError(
            f"{what} needs an NVIDIA GPU of compute capability 9.0 or newer (Hopper or Blackwell, e.g. H100, RTX 5090); "
            f"{torch.cuda.get_device_name(device)} is {major}.{minor}. The other settings (fp32, bf16, the fp16 RL path) "
            "run on older GPUs.")


def check_dynamics(dyn):
    """The fast paths reproduce the released dynamics: per-slot FiLM actions, block-causal pre-norm ReLU Transformer
    layers, no final norm, unit-normalised residual output."""
    if dyn.action_encoder is None:
        raise NotImplementedError("expects a dynamics module with actions")
    for layer in dyn.transformer.layers:
        if not (layer.norm_first and layer.activation_relu_or_gelu == 1 and layer.self_attn.batch_first):
            raise NotImplementedError("expects pre-norm ReLU batch-first layers")
