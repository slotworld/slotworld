"""Initial slots. Only ``LearnedSlotInitializer`` is used; the other modules hold parameters of the released
checkpoints, so that these load strictly and the random stream at initialisation is that of the trained models."""

import torch
import torch.nn as nn

from .common import MLP


class LearnedSlotInitializer(nn.Module):
    """One learned set of slots, shared by all samples."""

    def __init__(self, num_slots, slot_dim):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(1, num_slots, slot_dim))

    def forward(self, x):
        """Any (B, ...) tensor -> slots (B, num_slots, slot_dim) with its device and dtype."""
        return self.slots.expand(len(x), -1, -1).to(x)


class BboxEmbedding(nn.Module):
    """Unused; parameters only."""

    def __init__(self, mid_dim, slot_dim):
        super().__init__()
        self.embed = MLP(4, [mid_dim], slot_dim)


class GaussianSlotInitializer(nn.Module):
    """Unused; parameters only."""

    def __init__(self, num_slots, slot_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(1, num_slots, slot_dim))
        self.log_std = nn.Parameter(torch.zeros(1, num_slots, slot_dim))


class SegMaskEmbedding(nn.Module):
    """Unused; parameters only."""

    def __init__(self, feat_dim, slot_dim):
        super().__init__()
        self.proj = MLP(feat_dim, [slot_dim], slot_dim)
