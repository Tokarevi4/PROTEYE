from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class BaseExplainer(Protocol):
    """
    Protocol for explainability components.

    An explainer receives a model and an input sample and produces
    a model-specific explanation.
    """

    def explain(
        self,
        model: Any,
        sample: Any,
        **kwargs: Any,
    ) -> Any:
        """
        Generate an explanation for a model prediction.
        """
        ...

    def summarize(self, explanation: Any) -> dict[str, Any]:
        """
        Convert a raw explanation into a structured summary.
        """
        ...

    @property
    def name(self) -> str:
        """Return explainer name."""
        ...