"""Pieces shared by the behavior-cloning experiments: the external Patch Policy code, the frozen SlotWorld slot
encoder, the VQ-BeT policy and small I/O helpers.

Patch Policy (https://github.com/gaoyuezhou/patch_policy, MIT license) provides the VQ-BeT policy, the trajectory
slicer and the PushT, BlockPush and two-cube simulators. It is not vendored: clone it at PATCH_POLICY_COMMIT into
third_party/patch_policy (relative to slotworld/) or point the PATCH_POLICY_DIR environment variable at a checkout.
"""
import json
import os
import sys
from pathlib import Path

import torch
import yaml

import main  # noqa: F401  (puts slotworld/ on sys.path)
from fast.load import load_world_model, sha256  # noqa: F401  (re-exported for the task scripts)

PATCH_POLICY_COMMIT = "674b09d9de0a7ea6226583c13078b4685b358485"
PATCH_POLICY_DIR = Path(os.environ.get("PATCH_POLICY_DIR", "third_party/patch_policy"))


def use_patch_policy():
    """Make Patch Policy's top-level packages (models, datasets, envs, utils) importable."""
    root = PATCH_POLICY_DIR.resolve()
    if not (root / "models/vq_behavior_transformer/bet.py").is_file():
        raise FileNotFoundError(f"Patch Policy not found at {root}; clone it at commit {PATCH_POLICY_COMMIT} "
                                "or set PATCH_POLICY_DIR (see bc/README.md)")
    if str(root) not in sys.path:
        # After slotworld/ (inserted by main.py), before site-packages.
        sys.path.insert(1, str(root))


def load_recipe(path):
    return yaml.safe_load(Path(path).read_text())


@torch.no_grad()
def encode_slots(model, images, bf16=False):
    """Slots of single frames: (N, 3, 224, 224) RGB in [0, 1] -> (N, num_slots, slot_dim), unit norm.

    bf16 runs the encoder under CUDA bf16 autocast (BlockPush and two-cube); PushT encodes in float32.
    """
    if bf16:
        with torch.autocast("cuda", torch.bfloat16):
            slots, _ = model._perceive(model._encode(images[:, None]))
            slots = model._apply_slot_norm(slots)
        return slots[:, 0].float()
    slots, _ = model._perceive(model._encode(images[:, None]))
    return model._apply_slot_norm(slots)[:, 0]


def use_sdpa():
    """Run Patch Policy's GPT attention through memory-efficient SDPA with the same block-causal mask."""
    import torch.nn.functional as F
    from models.vq_behavior_transformer import gpt

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        mask = self.bias[:, :, :T, :T] != 0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.attn_dropout.p if self.training else 0.0)
        return self.resid_dropout(self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C)))

    gpt.CausalSelfAttention.forward = forward


def make_vqbet(p, obs_dim, n_tokens, device):
    """Patch Policy's VQ-BeT (8 layers, 8 heads, width 512) on n_tokens tokens of size obs_dim per view and frame.
    p: the recipe's `policy` section."""
    from models.vq_behavior_transformer.bet import BehaviorTransformer
    return BehaviorTransformer(
        obs_dim=obs_dim, act_dim=p["act_dim"], goal_dim=0, views=p["views"],
        vqvae_latent_dim=512, vqvae_n_embed=16, vqvae_groups=2, vqvae_fit_steps=None,
        vqvae_iters=p["vq_iters"], n_patches=n_tokens, n_layer=8, n_head=8, n_embd=512,
        vqvae_batch_size=1024, act_scale=p["act_scale"], obs_window_size=p["history"],
        act_window_size=p["chunk"], offset_loss_multiplier=p["offset_loss_multiplier"]).to(device)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def fresh_dir(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} is not empty; use a fresh output directory")
    path.mkdir(parents=True, exist_ok=True)
    return path
