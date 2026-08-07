from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class FusionModule(Protocol):
    """
    Protocol for multimodal representation fusion.

    Fusion modules combine representations originating from
    different biological and chemical modalities.
    """

    def forward(
        self,
        *inputs: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Fuse multiple latent representations.
        """
        ...

    @property
    def output_dim(self) -> int:
        """Return the dimensionality of the fused representation."""
        ...

    @property
    def name(self) -> str:
        """Return fusion module name."""
        ...