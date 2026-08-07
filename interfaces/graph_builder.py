from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class GraphBuilder(Protocol):
    """
    Protocol for biological and molecular graph construction.
    """

    def build(
        self,
        data: Any,
        **kwargs: Any,
    ) -> Any:
        """
        Build a graph representation from input data.
        """
        ...

    def validate(self, graph: Any) -> bool:
        """
        Validate a constructed graph.
        """
        ...

    @property
    def name(self) -> str:
        """Return graph builder name."""
        ...