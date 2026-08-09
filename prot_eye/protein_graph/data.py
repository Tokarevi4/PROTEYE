from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data


@dataclass
class ProteinGraphData:
    """
    Integrated representation of a protein residue-level graph.

    This class is the canonical internal graph representation
    used by PROTEYE.

    PyTorch Geometric objects are created explicitly through
    the ``to_pyg()`` method.
    """

    pos: torch.Tensor
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor

    residues: list[str]
    chains: list[str]
    residue_ids: list[int]

    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        """Validate the graph after initialization."""

        # ------------------------------------------------------
        # Tensor validation
        # ------------------------------------------------------

        if self.pos.ndim != 2 or self.pos.shape[1] != 3:
            raise ValueError(
                "pos must have shape [N, 3]."
            )

        if self.x.ndim != 2:
            raise ValueError(
                "x must have shape [N, F]."
            )

        if self.x.shape[0] != self.pos.shape[0]:
            raise ValueError(
                "x and pos must contain the same number of nodes."
            )

        if (
            self.edge_index.ndim != 2
            or self.edge_index.shape[0] != 2
        ):
            raise ValueError(
                "edge_index must have shape [2, E]."
            )

        if self.edge_features.ndim != 2:
            raise ValueError(
                "edge_features must have shape [E, D]."
            )

        if (
            self.edge_features.shape[0]
            != self.edge_index.shape[1]
        ):
            raise ValueError(
                "edge_features and edge_index "
                "must contain the same number of edges."
            )

        # ------------------------------------------------------
        # Metadata validation
        # ------------------------------------------------------

        num_nodes = self.pos.shape[0]

        if len(self.residues) != num_nodes:
            raise ValueError(
                "Number of residues must match number of nodes."
            )

        if len(self.chains) != num_nodes:
            raise ValueError(
                "Number of chains must match number of nodes."
            )

        if len(self.residue_ids) != num_nodes:
            raise ValueError(
                "Number of residue IDs must match number of nodes."
            )

        if self.metadata is None:
            self.metadata = {}

    # ==========================================================
    # Graph properties
    # ==========================================================

    @property
    def num_nodes(self) -> int:
        """Return the number of graph nodes."""

        return self.pos.shape[0]

    @property
    def num_edges(self) -> int:
        """Return the number of graph edges."""

        return self.edge_index.shape[1]

    @property
    def num_node_features(self) -> int:
        """Return the node feature dimension."""

        return self.x.shape[1]

    @property
    def num_edge_features(self) -> int:
        """Return the edge feature dimension."""

        return self.edge_features.shape[1]

    # ==========================================================
    # Device handling
    # ==========================================================

    def to(
        self,
        device: torch.device | str,
    ) -> ProteinGraphData:
        """
        Move tensor attributes to the specified device.

        Returns
        -------
        ProteinGraphData
            New graph object located on the requested device.
        """

        return ProteinGraphData(
            pos=self.pos.to(device),
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            edge_features=self.edge_features.to(device),
            residues=self.residues.copy(),
            chains=self.chains.copy(),
            residue_ids=self.residue_ids.copy(),
            metadata=self.metadata.copy(),
        )

    # ==========================================================
    # Validation
    # ==========================================================

    def validate(self) -> bool:
        """
        Validate the graph structure.

        Returns
        -------
        bool
            True if the graph is valid.
        """

        try:
            self.__post_init__()
        except (TypeError, ValueError):
            return False

        # ------------------------------------------------------
        # Edge index bounds
        # ------------------------------------------------------

        if self.edge_index.numel() > 0:
            if torch.any(self.edge_index < 0):
                return False

            if torch.any(
                self.edge_index >= self.num_nodes
            ):
                return False

        # ------------------------------------------------------
        # Finite values
        # ------------------------------------------------------

        if not torch.isfinite(self.pos).all():
            return False

        if not torch.isfinite(self.x).all():
            return False

        if not torch.isfinite(
            self.edge_features
        ).all():
            return False

        return True

    # ==========================================================
    # PyTorch Geometric conversion
    # ==========================================================

    def to_pyg(self) -> Data:
        """
        Convert the graph to a PyTorch Geometric ``Data`` object.

        ``ProteinGraphData`` intentionally does not inherit from
        ``torch_geometric.data.Data``. This keeps the PROTEYE
        domain model independent from PyG internals and avoids
        dataclass/Data initialization conflicts.

        Returns
        -------
        torch_geometric.data.Data
            PyTorch Geometric graph representation.
        """

        return Data(
            pos=self.pos,
            x=self.x,
            edge_index=self.edge_index,
            edge_features=self.edge_features,
            residues=self.residues.copy(),
            chains=self.chains.copy(),
            residue_ids=self.residue_ids.copy(),
            metadata=self.metadata.copy(),
        )

    # ==========================================================
    # NumPy conversion
    # ==========================================================

    @classmethod
    def from_numpy(
        cls,
        coords: np.ndarray,
        node_features: np.ndarray,
        edge_index: np.ndarray,
        edge_features: np.ndarray,
        residues: list[str],
        chains: list[str],
        residue_ids: list[int],
        metadata: dict[str, Any] | None = None,
    ) -> ProteinGraphData:
        """
        Construct ProteinGraphData from NumPy arrays.
        """

        return cls(
            pos=torch.as_tensor(
                coords,
                dtype=torch.float32,
            ),
            x=torch.as_tensor(
                node_features,
                dtype=torch.float32,
            ),
            edge_index=torch.as_tensor(
                edge_index,
                dtype=torch.long,
            ),
            edge_features=torch.as_tensor(
                edge_features,
                dtype=torch.float32,
            ),
            residues=list(residues),
            chains=list(chains),
            residue_ids=list(residue_ids),
            metadata=(
                {}
                if metadata is None
                else dict(metadata)
            ),
        )