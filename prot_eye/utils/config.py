from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """
    Dictionary with attribute-style access.

    Example
    -------
    config.training.batch_size
    """

    def __init__(self, data: dict[str, Any]) -> None:
        super().__init__()

        for key, value in data.items():
            if isinstance(value, dict):
                value = Config(value)

            self[key] = value

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def load_config(path: str | Path) -> Config:
    """
    Load a YAML configuration file.

    Parameters
    ----------
    path : str | Path
        Path to YAML configuration.

    Returns
    -------
    Config
        Loaded configuration.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        data = {}

    return Config(data)