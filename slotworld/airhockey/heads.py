"""Probes that read the puck and both mallets out of frozen SlotWorld latents.

Both read a ten-frame history of the four 256-d slots: a per-frame layer (normalise, Linear, LayerNorm, SiLU), a GRU
over the frames, and a readout of the GRU's last state and the newest frame's features. Neither decodes an image.
"""
import torch
from torch import nn


class TemporalPuckHead(nn.Module):
    """Puck position in crop pixels (128 x 72) and the probability that the puck is visible."""

    def __init__(self, history=10, width=256, num_slots=4, slot_dim=256):
        super().__init__()
        self.history = history
        features = num_slots * slot_dim
        self.register_buffer('slot_mean', torch.zeros(features))
        self.register_buffer('slot_std', torch.ones(features))
        self.frame = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width), nn.SiLU())
        self.temporal = nn.GRU(width, width, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 3))

    def forward(self, slots):
        if slots.ndim != 4 or slots.shape[1] != self.history:
            raise ValueError(f'Expected [B,{self.history},N,D] slot histories')
        x = (slots.float().flatten(2) - self.slot_mean) / self.slot_std.clamp_min(1e-3)
        frames = self.frame(x)
        _, hidden = self.temporal(frames)
        return self.readout(torch.cat([hidden[-1], frames[:, -1]], -1))

    def predict(self, slots):
        """-> xy [B, 2] in crop pixels, presence [B] in [0, 1]."""
        output = self(slots)
        scale = output.new_tensor([127., 71.])
        return (output[:, :2] + 1) * scale / 2, output[:, 2].sigmoid()


class TemporalMalletHead(nn.Module):
    """Both mallet positions [left x, left y, right x, right y] in table-centred metres (the recorded telemetry).

    The targets are standardized; there is no presence output, since the telemetry is measured on every frame.
    """

    def __init__(self, history=10, width=256, num_slots=4, slot_dim=256):
        super().__init__()
        self.history = history
        features = num_slots * slot_dim
        self.register_buffer('slot_mean', torch.zeros(features))
        self.register_buffer('slot_std', torch.ones(features))
        self.register_buffer('target_mean', torch.zeros(4))
        self.register_buffer('target_std', torch.ones(4))
        self.frame = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width), nn.SiLU())
        self.temporal = nn.GRU(width, width, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 4))

    def forward(self, slots):
        if slots.ndim != 4 or slots.shape[1] != self.history:
            raise ValueError(f'Expected [B,{self.history},N,D] slot histories')
        x = (slots.float().flatten(2) - self.slot_mean) / self.slot_std.clamp_min(1e-3)
        frames = self.frame(x)
        _, hidden = self.temporal(frames)
        return self.readout(torch.cat([hidden[-1], frames[:, -1]], -1))

    def predict(self, slots):
        """-> [B, 4] mallet positions in metres."""
        return self(slots) * self.target_std + self.target_mean
