"""Recipe (YAML) loading: ``cfg`` entries update the config, ``args`` entries the command-line arguments."""

import yaml


def _update_config(dst, src: dict):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _update_config(dst[key], value)
        else:
            dst[key] = value


def apply_recipe_override(cfg, recipe_path) -> dict:
    """Merge the recipe's ``cfg`` section into ``cfg`` and return its ``args`` section."""
    with open(recipe_path) as f:
        recipe = yaml.safe_load(f)
    _update_config(cfg, recipe["cfg"])
    print(f"[config] applied recipe: {recipe_path}")
    return recipe["args"]


def apply_recipe_args_override(args, recipe_args: dict):
    """Set the recipe's ``args`` entries on ``args``; an unknown key raises."""
    for key, value in recipe_args.items():
        if not hasattr(args, key):
            raise ValueError(f"Unknown recipe args key: {key}")
        setattr(args, key, value)
