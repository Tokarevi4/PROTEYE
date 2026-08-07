from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class DrugEncoder(Protocol):
    """
    Protocol for drug and chemical compound encoders.
    """

    def forward(
        self,
        inputs: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Encode a drug or chemical compound into a latent representation.
        """
        ...

    @property
    def embedding_dim(self) -> int:
        """Return the dimensionality of the drug embedding."""
        ...

    @property
    def name(self) -> str:
        """Return encoder name."""
        ...