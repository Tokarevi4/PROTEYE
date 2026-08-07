from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class MutationEncoder(Protocol):
    """
    Protocol for genetic mutation encoders.

    Mutation representations may include substitutions,
    insertions, deletions, positional information, functional
    annotations, and other molecular features.
    """

    def forward(
        self,
        inputs: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Encode mutation information into a latent representation.
        """
        ...

    @property
    def embedding_dim(self) -> int:
        """Return the dimensionality of the mutation embedding."""
        ...

    @property
    def name(self) -> str:
        """Return encoder name."""
        ...