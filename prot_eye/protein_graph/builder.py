"""
ProtEye protein graph builder.

Constructs a residue-level graph from protein 3D coordinates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from interfaces.graph_builder import GraphBuilder
from prot_eye.data.parsers.pdb_parser import extract_ca_atoms


class ProteinGraphBuilder:
    """
    Build a residue-level protein graph from a PDB structure.

    Nodes correspond to alpha-carbon atoms (CA), while edges are
    created between residues whose CA atoms are within the specified
    distance cutoff.
    """

    def __init__(
        self,
        cutoff: float = 10.0,
    ) -> None:
        if cutoff <= 0:
            raise ValueError(
                "cutoff must be greater than zero."
            )

        self.cutoff = float(cutoff)

    @property
    def name(self) -> str:
        """Return graph builder name."""
        return self.__class__.__name__

    def build(
        self,
        data: str | Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Build a protein graph from a PDB file.

        Parameters
        ----------
        data:
            Path to the PDB file.

        Returns
        -------
        dict[str, Any]
            Dictionary containing coordinates, edges and metadata.
        """

        atoms = extract_ca_atoms(data)

        coords = np.asarray(
            [atom.coord for atom in atoms],
            dtype=np.float32,
        )

        n_nodes = len(coords)

        edges: list[list[int]] = []

        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):

                distance = np.linalg.norm(
                    coords[i] - coords[j]
                )

                if distance < self.cutoff:
                    edges.append([i, j])
                    edges.append([j, i])

        if edges:
            edge_index = np.asarray(
                edges,
                dtype=np.int64,
            ).T
        else:
            edge_index = np.empty(
                (2, 0),
                dtype=np.int64,
            )

        edge_features = self._build_edge_features(
            coords,
            edge_index,
        )

        return {
            "coords": coords,
            "edge_index": edge_index,
            "edge_features": edge_features,
            "residues": [
                atom.residue
                for atom in atoms
            ],
            "chains": [
                atom.chain_id
                for atom in atoms
            ],
            "residue_ids": [
                atom.residue_id
                for atom in atoms
            ],
            "metadata": {
                "num_nodes": n_nodes,
                "num_edges": edge_index.shape[1],
                "cutoff": self.cutoff,
            },
        }

    @staticmethod
    def _build_edge_features(
        coords: np.ndarray,
        edge_index: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate Euclidean distances for graph edges.

        Returns
        -------
        np.ndarray
            Edge distances with shape [E, 1].
        """

        if edge_index.shape[1] == 0:
            return np.empty(
                (0, 1),
                dtype=np.float32,
            )

        source = edge_index[0]
        target = edge_index[1]

        distances = np.linalg.norm(
            coords[source] - coords[target],
            axis=1,
        )

        return distances.astype(
            np.float32
        ).reshape(-1, 1)

    def validate(
        self,
        graph: dict[str, Any],
    ) -> bool:
        """
        Validate a generated protein graph.
        """

        required_keys = {
            "coords",
            "edge_index",
            "edge_features",
            "residues",
            "chains",
            "residue_ids",
            "metadata",
        }

        if not required_keys.issubset(graph):
            return False

        coords = graph["coords"]
        edge_index = graph["edge_index"]
        edge_features = graph["edge_features"]

        if not isinstance(coords, np.ndarray):
            return False

        if coords.ndim != 2 or coords.shape[1] != 3:
            return False

        if not isinstance(edge_index, np.ndarray):
            return False

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            return False

        if not isinstance(edge_features, np.ndarray):
            return False

        if edge_features.shape != (
            edge_index.shape[1],
            1,
        ):
            return False

        if len(graph["residues"]) != coords.shape[0]:
            return False

        if len(graph["chains"]) != coords.shape[0]:
            return False

        if len(graph["residue_ids"]) != coords.shape[0]:
            return False

        return True


def pdb_to_graph(
    pdb_path: str | Path,
    cutoff: float = 10.0,
) -> dict[str, Any]:
    """
    Convenience function for converting a PDB file into a graph.
    """

    builder = ProteinGraphBuilder(
        cutoff=cutoff,
    )

    return builder.build(pdb_path)


if __name__ == "__main__":
    graph = pdb_to_graph(
        "data/sample/1AAR.pdb"
    )

    print(
        "Nodes:",
        graph["coords"].shape,
    )

    print(
        "Edges:",
        graph["edge_index"].shape,
    )