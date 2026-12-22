# Adapted from SAVi (https://github.com/google-research/slot-attention-video),
# Copyright 2022 Google LLC, Apache License 2.0; ported to PyTorch and modified.
# See THIRD_PARTY_NOTICES.md.
"""FrameEncoder: image pixels → flat feature tokens."""

import torch as pt
import torch.nn as nn


class FrameEncoder(nn.Module):
    """Encode a single video frame into a set of spatial feature tokens.

    Pipeline:

        (B, C, H, W)
          -> backbone (CNN)   -> (B, C', H', W')
          -> channels-last    -> (B, H', W', C')
          -> pos_embed        -> (B, H', W', C')
          -> project (MLP)    -> (B, H', W', D)
          -> flatten spatial  -> (B, H'*W', D)

    Args:
        backbone:  CNN mapping (B, C, H, W) to (B, C', H', W').
        pos_embed: PositionEmbedding2d or compatible module that operates
                   on channels-last (B, H, W, C').
        project:   MLP that maps each spatial feature from C' to D.
    """

    def __init__(
        self,
        backbone: nn.Module,
        pos_embed: nn.Module,
        project: nn.Module,
    ):
        super().__init__()
        self.backbone = backbone
        self.pos_embed = pos_embed
        self.project = project

    def forward(self, frames: pt.Tensor) -> pt.Tensor:
        """
        Args:
            frames: (B, C, H, W)

        Returns:
            tokens: (B, N_TOKENS, D)  where N_TOKENS = H' * W'.
        """
        x = self.backbone(frames)           # (B, C', H', W')
        x = x.permute(0, 2, 3, 1)           # (B, H', W', C') channels-last
        x = self.pos_embed(x)               # (B, H', W', C')
        x = self.project(x)                 # (B, H', W', D)
        return x.flatten(1, 2)              # (B, N_TOKENS, D)
