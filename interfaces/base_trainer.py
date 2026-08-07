from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class BaseTrainer(Protocol):
    """
    Protocol for all ProtEye training engines.
    """

    def fit(
        self,
        model: Any,
        train_data: Any,
        validation_data: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        Train a model.
        """
        ...

    def evaluate(
        self,
        model: Any,
        data: Any,
        **kwargs: Any,
    ) -> dict[str, float]:
        """
        Evaluate a model and return metrics.
        """
        ...

    def save_checkpoint(
        self,
        path: str,
        **kwargs: Any,
    ) -> None:
        """
        Save the current training state.
        """
        ...

    def load_checkpoint(
        self,
        path: str,
        **kwargs: Any,
    ) -> None:
        """
        Restore a training state from a checkpoint.
        """
        ...

    @property
    def name(self) -> str:
        """Return trainer name."""
        ...