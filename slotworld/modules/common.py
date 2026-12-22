"""Small building blocks: MLP, GRU cell, position embedding, CNN."""

import torch
import torch.nn as nn


class MLP(nn.Sequential):
    """Linear layers of widths ``mid_channels`` and ``out_channel`` (default ``in_channel``) with ReLU between them.
    ``norm="pre"`` puts a LayerNorm on the input."""

    def __init__(self, in_channel, mid_channels, out_channel=None, norm=None):
        if norm not in (None, "pre"):
            raise ValueError(f"norm must be None or 'pre', got {norm!r}")
        widths = [in_channel, *mid_channels, out_channel or in_channel]
        layers = [nn.LayerNorm(in_channel)] if norm else []
        for i, (c_in, c_out) in enumerate(zip(widths, widths[1:])):
            if i:
                layers.append(nn.ReLU())
            layers.append(nn.Linear(c_in, c_out))
        super().__init__(*layers)


class GRUCell(nn.Module):
    """GRU cell with Flax's equations (the candidate resets the projected state): (input, hidden) -> hidden."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.pir = nn.Linear(input_size, hidden_size)
        self.piz = nn.Linear(input_size, hidden_size)
        self.phr = nn.Linear(hidden_size, hidden_size, bias=False)
        self.phz = nn.Linear(hidden_size, hidden_size, bias=False)
        self.pin = nn.Linear(input_size, hidden_size)
        self.phn = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, h):
        r = torch.sigmoid(self.pir(x) + self.phr(h))
        z = torch.sigmoid(self.piz(x) + self.phz(h))
        n = torch.tanh(self.pin(x) + r * self.phn(h))
        return (1 - z) * n + z * h


class PositionEmbedding2d(nn.Module):
    """Adds a learned linear map of the (row, column) coordinates, each in [-1, 1], to a (B, H, W, C) grid."""

    def __init__(self, num_channel):
        super().__init__()
        self.project = nn.Linear(2, num_channel)

    def forward(self, x):
        axes = [torch.linspace(-1, 1, n, device=x.device, dtype=x.dtype) for n in x.shape[1:3]]
        return x + self.project(torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)[None])


class SimpleCnn(nn.Sequential):
    """Convolution + ReLU per entry of the lists; a true ``transposes[i]`` makes layer i a transposed convolution."""

    def __init__(self, in_channel, channels, kernels, strides, transposes):
        layers = []
        for c, k, s, up in zip(channels, kernels, strides, transposes):
            layers.append(nn.ConvTranspose2d(in_channel, c, k, s, padding=k // 2, output_padding=1) if up
                          else nn.Conv2d(in_channel, c, k, s, padding=k // 2))
            layers.append(nn.ReLU(inplace=True))
            in_channel = c
        super().__init__(*layers)
