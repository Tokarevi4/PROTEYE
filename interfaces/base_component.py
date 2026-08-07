from __future__ import annotations

from abc import ABC
from typing import Any


class BaseComponent(ABC):
    """
    Root identity interface for ProtEye components.
    """

    @property
    def name(self) -> str:
        """Return the component name."""
        return self.__class__.__name__

    def get_config(self) -> dict[str, Any]:
        """Return component configuration."""
        return {}

    def summary(self) -> str:
        """Return a human-readable component description."""
        return self.name