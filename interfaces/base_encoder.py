from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class BaseEncoder(Protocol):
    """
    Protocol for all ProtEye encoders.

    Implementations are expected to provide a PyTorch-style
    forward() method and expose the dimensionality of their
    latent representation.
    """

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """
        Encode input into a latent representation.
        """
        ...

    @property
    def embedding_dim(self) -> int:
        """Return the dimensionality of the output embedding."""
        ...