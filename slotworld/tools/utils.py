"""The config object: a Python config file as a nested dict with attribute access."""

import runpy


class Config(dict):
    """A dict whose entries can also be read and set as attributes; nested dicts become ``Config``."""

    def __init__(self, values: dict):
        super().__init__()
        for key, value in values.items():
            self[key] = value

    def __setitem__(self, key, value):
        super().__setitem__(key, Config(value) if type(value) is dict else value)

    __setattr__ = __setitem__

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"config has no entry {name!r}") from None

    @staticmethod
    def fromfile(path) -> "Config":
        """The variables defined in a Python config file."""
        return Config({k: v for k, v in runpy.run_path(str(path)).items() if not k.startswith("__")})
