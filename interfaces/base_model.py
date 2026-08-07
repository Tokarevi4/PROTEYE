from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class BaseModel(Protocol):
    """
    Protocol for all predictive ProtEye models.

    The primary computational interface follows the PyTorch
    forward() convention.
    """

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """
        Perform a forward pass.
        """
        ...

    def predict(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """
        Produce predictions from model inputs.
        """
        ...

    @property
    def name(self) -> str:
        """Return model name."""
        ...

    def get_config(self) -> dict[str, Any]:
        """Return model configuration."""
        ...