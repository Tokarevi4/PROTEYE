from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class BaseDataset(Protocol):
    """
    Protocol for all ProtEye datasets.
    """

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        ...

    def __getitem__(self, index: int) -> Any:
        """Return a single dataset sample."""
        ...

    def get_sample(self, index: int) -> Any:
        """Return a sample using an explicit semantic method."""
        ...

    def metadata(self) -> dict[str, Any]:
        """Return dataset metadata."""
        ...

    @property
    def name(self) -> str:
        """Return dataset name."""
        ...