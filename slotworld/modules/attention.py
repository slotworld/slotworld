# Slot Attention as in SAVi (https://github.com/google-research/slot-attention-video), Copyright 2022 Google LLC,
# Apache License 2.0; written for PyTorch. See THIRD_PARTY_NOTICES.md.
"""Slot Attention (Locatello et al. 2020; SAVi, Kipf et al. 2022)."""

import torch
import torch.nn as nn

from .common import MLP, GRUCell


class SlotAttention(nn.Module):
    """Refine slots against tokens for ``num_iter`` iterations; the slots compete for every token.

    Widths: ``qi_dim`` slots, ``kvi_dim`` tokens, ``qko_dim`` queries and keys, ``vo_dim`` values (the last two default
    to ``qi_dim`` and are split over ``num_head`` heads).
    """

    def __init__(self, num_iter, qi_dim, kvi_dim, qko_dim=None, vo_dim=None, num_head=1):
        super().__init__()
        qko_dim, vo_dim = qko_dim or qi_dim, vo_dim or qi_dim
        if qko_dim % num_head or vo_dim % num_head:
            raise ValueError(f"widths {qko_dim} and {vo_dim} are not divisible by {num_head} heads")
        self.num_iter, self.num_head = num_iter, num_head
        self.norm_q = nn.LayerNorm(qi_dim)
        self.norm_kv = nn.LayerNorm(kvi_dim)
        self.proj_q = nn.Linear(qi_dim, qko_dim, bias=False)
        self.proj_k = nn.Linear(kvi_dim, qko_dim, bias=False)
        self.proj_v = nn.Linear(kvi_dim, vo_dim, bias=False)
        self.gru = GRUCell(vo_dim, qi_dim)
        self.norm_mlp = nn.LayerNorm(qi_dim)
        self.mlp = MLP(qi_dim, [4 * qi_dim])

    def forward(self, slots, tokens, return_attn=False):
        """slots (B, N, D), tokens (B, M, K) -> slots (B, N, D), and with ``return_attn`` the last iteration's
        attention (B, M, N): softmax over the slots, mean over the heads."""
        heads = (self.num_head, -1)
        tokens = self.norm_kv(tokens)
        k = self.proj_k(tokens).unflatten(-1, heads)                        # (B, M, heads, C)
        v = self.proj_v(tokens).unflatten(-1, heads)
        for _ in range(self.num_iter):
            q = self.proj_q(self.norm_q(slots)).unflatten(-1, heads)        # (B, N, heads, C)
            q = q / q.shape[-1] ** 0.5
            attn = torch.einsum("bnhc,bmhc->bnmh", q, k).softmax(dim=1)     # the slots compete for each token
            attn_map = attn.mean(dim=-1)            # taken here: it fixes the order in which gradients add up
            weights = attn / (attn.sum(dim=2, keepdim=True) + 1e-8)         # weighted mean over the tokens
            update = torch.einsum("bnmh,bmhc->bnhc", weights, v).flatten(2)
            slots = self.gru(update.flatten(0, 1), slots.flatten(0, 1)).view_as(slots)
        slots = slots + self.mlp(self.norm_mlp(slots))
        return (slots, attn_map.transpose(1, 2)) if return_attn else slots
