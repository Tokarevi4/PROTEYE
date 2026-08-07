from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class ProteinEncoder(Protocol):
    """
    Protocol for protein representation encoders.

    Implementations may operate on amino-acid sequences,
    protein structures, molecular graphs, geometric features,
    or combinations of these modalities.
    """

    def forward(
        self,
        inputs: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Encode protein information into a latent representation.
        """
        ...

    @property
    def embedding_dim(self) -> int:
        """Return the dimensionality of the protein embedding."""
        ...

    @property
    def name(self) -> str:
        """Return encoder name."""
        ...