"""SlotWorld library: losses, training, and evaluation utilities."""

from .loss import (
    ReconstructionLoss,
    LatentConsistencyLoss,
    TotalLoss,
)
from .train import train_epoch
from .eval import eval_epoch

__all__ = [
    "ReconstructionLoss",
    "LatentConsistencyLoss",
    "TotalLoss",
    "train_epoch",
    "eval_epoch",
]
