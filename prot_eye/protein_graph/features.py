from __future__ import annotations

from typing import Sequence

import torch

from prot_eye.sequence.amino_acid_encoder import AminoAcidEncoder

def compute_node_geometric_features(
    pos: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """
    Compute geometric features for every graph node.

    Features:
        0. node degree
        1. mean distance to neighboring nodes
        2. maximum distance to neighboring nodes

    Args:
        pos:
            Node coordinates with shape [N, 3].

        edge_index:
            Graph connectivity with shape [2, E].

    Returns:
        Tensor with shape [N, 3].

    Raises:
        ValueError:
            If input tensors have invalid shapes.
    """

    if pos.ndim != 2 or pos.size(-1) != 3:
        raise ValueError(
            "pos must have shape [N, 3]."
        )

    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError(
            "edge_index must have shape [2, E]."
        )

    num_nodes = pos.size(0)

    if edge_index.numel() > 0:
        if edge_index.min() < 0:
            raise ValueError(
                "edge_index contains negative node indices."
            )

        if edge_index.max() >= num_nodes:
            raise ValueError(
                "edge_index contains an invalid node index."
            )

    row = edge_index[0]

    if edge_index.size(1) == 0:
        return torch.zeros(
            (num_nodes, 3),
            dtype=pos.dtype,
            device=pos.device,
        )

    relative_pos = (
        pos[edge_index[0]]
        - pos[edge_index[1]]
    )

    edge_distances = torch.linalg.norm(
        relative_pos,
        dim=-1,
        keepdim=True,
    )

    node_degrees = torch.zeros(
        (num_nodes, 1),
        dtype=pos.dtype,
        device=pos.device,
    )

    sum_neighbor_distances = torch.zeros(
        (num_nodes, 1),
        dtype=pos.dtype,
        device=pos.device,
    )

    max_neighbor_distances = torch.zeros(
        (num_nodes, 1),
        dtype=pos.dtype,
        device=pos.device,
    )

    ones = torch.ones_like(
        edge_distances
    )

    node_degrees.scatter_add_(
        0,
        row.unsqueeze(-1),
        ones,
    )

    sum_neighbor_distances.scatter_add_(
        0,
        row.unsqueeze(-1),
        edge_distances,
    )

    mean_neighbor_distances = (
        sum_neighbor_distances
        / (node_degrees + 1e-8)
    )

    max_neighbor_distances.scatter_reduce_(
        0,
        row.unsqueeze(-1),
        edge_distances,
        reduce="amax",
        include_self=False,
    )

    features = torch.cat(
        [
            node_degrees,
            mean_neighbor_distances,
            max_neighbor_distances,
        ],
        dim=-1,
    )

    return features

def build_node_features(
    residues: Sequence[str],
    positions: torch.Tensor,
    edge_index: torch.Tensor,
    amino_acid_encoder: AminoAcidEncoder | None = None,
) -> torch.Tensor:
    """
    Build combined protein node features.

    Each node receives:
        - 20 amino-acid identity features;
        - 3 geometric features.

    Returns
    -------
    torch.Tensor
        Node features with shape [N, 23].
    """

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(
            "positions must have shape [N, 3]."
        )

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            "edge_index must have shape [2, E]."
        )

    if len(residues) != positions.shape[0]:
        raise ValueError(
            "Number of residues must match "
            "number of positions."
        )

    if amino_acid_encoder is None:
        amino_acid_encoder = AminoAcidEncoder()

    amino_features = (
        amino_acid_encoder.encode_many(
            residues
        ).to(
            device=positions.device,
            dtype=positions.dtype,
        )
    )

    geometric_features = (
        compute_node_geometric_features(
            positions,
            edge_index,
        )
    )

    return torch.cat(
        [
            amino_features,
            geometric_features,
        ],
        dim=-1,
    )