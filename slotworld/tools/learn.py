"""Training log and best-checkpoint saving."""

import json
import math
import pathlib

import torch


def append_log(path, key, metrics: dict) -> dict:
    """Append ``{key: metrics}`` to a JSON-lines file; returns the metrics as floats."""
    metrics = {name: float(value) for name, value in metrics.items()}
    with open(path, "a") as f:
        f.write(json.dumps({key: metrics}) + "\n")
    return metrics


class SaveBestModel:
    """Save ``{"model": model, "score": score}`` to ``<save_dir>/<epoch>.pth`` when the score is a new minimum."""

    def __init__(self, save_dir):
        self.save_dir = pathlib.Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.best_score = math.inf

    def save(self, epoch: int, score: float, model):
        if score < self.best_score:
            torch.save({"model": model, "score": score}, self.save_dir / f"{epoch:04d}.pth")
            self.best_score = score
