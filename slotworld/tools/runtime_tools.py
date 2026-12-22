"""Checkpoint directory, recipe copy and seeding."""
import pathlib as pl
import shutil

import numpy as np
import torch as pt


def prepare_checkpoint_dir(run_dir, ckpt_dir_name):
    """Create and return checkpoint directory under run directory."""
    ckpt_dir = pl.Path(run_dir) / ckpt_dir_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir


def save_recipe_into_ckpt_dir(recipe_file, ckpt_dir):
    """Copy recipe YAML into checkpoint directory for reproducibility."""
    if recipe_file is None:
        return
    dst = pl.Path(ckpt_dir) / "recipe.yaml"
    shutil.copy2(recipe_file, dst)
    print(f"[recipe] copied to {dst}")


def seed_everything(seed):
    """Seed all random number generators used in training."""
    pt.manual_seed(seed)
    pt.cuda.manual_seed_all(seed)
    np.random.seed(seed)
