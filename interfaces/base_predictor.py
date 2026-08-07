from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class BasePredictor(Protocol):
    """
    Protocol for inference and prediction components.
    """

    def predict(
        self,
        model: Any,
        inputs: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Generate predictions using a model.
        """
        ...

    def predict_batch(
        self,
        model: Any,
        inputs: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Generate predictions for a batch of inputs.
        """
        ...

    @property
    def name(self) -> str:
        """Return predictor name."""
        ...