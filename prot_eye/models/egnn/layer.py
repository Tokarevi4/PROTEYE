"""
ProtEye EGNN layer.

Contains the basic equivariant message-passing layer used by
ProtEyeEGNN.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing


class EGNNLayer(MessagePassing):
    """
    Equivariant Graph Neural Network layer.

    The layer simultaneously updates:
        - node features;
        - 3D coordinates.

    Coordinate updates are constructed from relative directions between
    connected nodes, preserving the geometric nature of the model.
    """

    def __init__(
        self,
        feats_dim: int,
        m_dim: int,
    ) -> None:
        super().__init__(aggr="mean")

        if feats_dim <= 0:
            raise ValueError(
                "feats_dim must be greater than zero."
            )

        if m_dim <= 0:
            raise ValueError(
                "m_dim must be greater than zero."
            )

        self.feats_dim = feats_dim
        self.m_dim = m_dim

        self.edge_mlp = nn.Sequential(
            nn.Linear(
                feats_dim * 2 + 1,
                m_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                m_dim,
                m_dim,
            ),
            nn.SiLU(),
        )

        self.coor_mlp = nn.Sequential(
            nn.Linear(
                m_dim,
                m_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                m_dim,
                1,
            ),
        )

        self.node_mlp = nn.Sequential(
            nn.Linear(
                feats_dim + m_dim,
                m_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                m_dim,
                feats_dim,
            ),
        )

    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Perform one equivariant message-passing step.

        Parameters
        ----------
        h:
            Node features with shape [N, F].

        pos:
            Node coordinates with shape [N, 3].

        edge_index:
            Graph connectivity with shape [2, E].

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Updated node features and coordinates.
        """

        if h.ndim != 2:
            raise ValueError(
                "h must have shape [N, F]."
            )

        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(
                "pos must have shape [N, 3]."
            )

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(
                "edge_index must have shape [2, E]."
            )

        if h.shape[0] != pos.shape[0]:
            raise ValueError(
                "h and pos must contain the same number of nodes."
            )

        m_i, pos_delta = self.propagate(
            edge_index,
            h=h,
            pos=pos,
        )

        node_input = torch.cat(
            [h, m_i],
            dim=-1,
        )

        new_h = h + self.node_mlp(
            node_input
        )

        new_pos = pos + pos_delta

        return new_h, new_pos

    def message(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        pos_i: torch.Tensor,
        pos_j: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Construct messages and coordinate updates for each edge.
        """

        rel_pos = pos_i - pos_j

        dist_sq = (
            torch.sum(
                rel_pos ** 2,
                dim=-1,
                keepdim=True,
            )
            + 1e-8
        )

        edge_input = torch.cat(
            [
                h_i,
                h_j,
                dist_sq,
            ],
            dim=-1,
        )

        m_ij = self.edge_mlp(
            edge_input
        )

        coor_weight = self.coor_mlp(
            m_ij
        )

        rel_dir = (
            rel_pos
            / (
                torch.sqrt(dist_sq)
                + 1e-6
            )
        )

        coor_msg = (
            rel_dir * coor_weight
        )

        return m_ij, coor_msg

    def aggregate(
        self,
        inputs: tuple[torch.Tensor, torch.Tensor],
        index: torch.Tensor,
        ptr: torch.Tensor | None = None,
        dim_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Aggregate feature and coordinate messages separately.
        """

        m_ij, coor_msg = inputs

        m_i = super().aggregate(
            m_ij,
            index,
            ptr,
            dim_size,
        )

        pos_delta = super().aggregate(
            coor_msg,
            index,
            ptr,
            dim_size,
        )

        return m_i, pos_delta