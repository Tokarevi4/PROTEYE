from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from interfaces.graph_builder import GraphBuilder
from prot_eye.data.parsers.pdb_parser import extract_ca_atoms
from prot_eye.protein_graph.data import ProteinGraphData
from prot_eye.protein_graph.features import build_node_features
from prot_eye.sequence.amino_acid_encoder import AminoAcidEncoder


class ProteinGraphBuilder(GraphBuilder):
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
        self.amino_acid_encoder = AminoAcidEncoder()

    @property
    def name(self) -> str:
        """Return graph builder name."""

        return self.__class__.__name__

    def build(
        self,
        data: str | Path,
        **kwargs: Any,
    ) -> ProteinGraphData:
        """
        Build an integrated protein graph from a PDB file.

        Returns
        -------
        ProteinGraphData
            Integrated residue-level protein graph.
        """

        atoms = extract_ca_atoms(data)

        # ------------------------------------------------------
        # Coordinates
        # ------------------------------------------------------

        coords = np.asarray(
            [atom.coord for atom in atoms],
            dtype=np.float32,
        )

        n_nodes = len(coords)

        if n_nodes == 0:
            raise ValueError(
                "No CA atoms were found in the PDB structure."
            )

        # ------------------------------------------------------
        # Graph connectivity
        # ------------------------------------------------------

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

        # ------------------------------------------------------
        # Edge features
        # ------------------------------------------------------

        edge_features = self._build_edge_features(
            coords=coords,
            edge_index=edge_index,
        )

        # ------------------------------------------------------
        # Residue metadata
        # ------------------------------------------------------

        residues = [
            atom.residue
            for atom in atoms
        ]

        chains = [
            atom.chain_id
            for atom in atoms
        ]

        residue_ids = [
            atom.residue_id
            for atom in atoms
        ]

        # ------------------------------------------------------
        # Node features
        # ------------------------------------------------------

        positions_tensor = torch.from_numpy(coords)
        edge_index_tensor = torch.from_numpy(edge_index)

        node_features = build_node_features(
            residues=residues,
            positions=positions_tensor,
            edge_index=edge_index_tensor,
            amino_acid_encoder=self.amino_acid_encoder,
        )

        # ------------------------------------------------------
        # Integrated graph
        # ------------------------------------------------------

        graph = ProteinGraphData.from_numpy(
            coords=coords,
            node_features=node_features,
            edge_index=edge_index,
            edge_features=edge_features,
            residues=residues,
            chains=chains,
            residue_ids=residue_ids,
            metadata={
                "num_nodes": n_nodes,
                "num_edges": edge_index.shape[1],
                "cutoff": self.cutoff,
                "num_node_features": node_features.shape[1],
            },
        )

        return graph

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
        graph: ProteinGraphData,
    ) -> bool:
        """
        Validate a generated protein graph.
        """

        if not isinstance(
            graph,
            ProteinGraphData,
        ):
            return False

        return graph.validate()


def pdb_to_graph(
    pdb_path: str | Path,
    cutoff: float = 10.0,
) -> ProteinGraphData:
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
        graph.pos.shape,
    )

    print(
        "Node features:",
        graph.x.shape,
    )

    print(
        "Edges:",
        graph.edge_index.shape,
    )