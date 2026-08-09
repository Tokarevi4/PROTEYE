"""
ProtEye EGNN model.

Contains the original ProtEye geometric denoising architecture,
adapted to the current modular project structure.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from prot_eye.models.egnn.layer import EGNNLayer


class ProtEyeEGNN(nn.Module):
    """
    EGNN-based protein coordinate denoiser.

    The model receives:
        - node features;
        - 3D coordinates;
        - graph connectivity;
        - optional graph identifiers for batched proteins.

    It predicts the coordinate displacement produced by the final
    EGNN layer.
    """

    def __init__(
        self,
        input_feats_dim: int = 24,
        hidden_dim: int = 64,
        num_layers: int = 3,
    ) -> None:
        super().__init__()

        if input_feats_dim <= 0:
            raise ValueError(
                "input_feats_dim must be greater than zero."
            )

        if hidden_dim <= 0:
            raise ValueError(
                "hidden_dim must be greater than zero."
            )

        if num_layers <= 0:
            raise ValueError(
                "num_layers must be greater than zero."
            )

        self.input_feats_dim = input_feats_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Linear(
            input_feats_dim + 3,
            hidden_dim,
        )

        self.egnn_layers = nn.ModuleList(
            [
                EGNNLayer(
                    feats_dim=hidden_dim,
                    m_dim=hidden_dim,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        batch_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Predict coordinate displacement.

        Parameters
        ----------
        x:
            Node features with shape [N, F].

        pos:
            Node coordinates with shape [N, 3].

        edge_index:
            Graph connectivity with shape [2, E].

        batch_idx:
            Optional graph identifier for each node with shape [N].

        Returns
        -------
        torch.Tensor
            Predicted coordinate displacement with shape [N, 3].
        """

        self._validate_inputs(
            x,
            pos,
            edge_index,
            batch_idx,
        )

        num_nodes = pos.size(0)

        # --------------------------------------------------------------
        # Calculate invariant node-level geometric features.
        # --------------------------------------------------------------

        row = edge_index[0].unsqueeze(-1)

        rel_pos = (
            pos[edge_index[0]]
            - pos[edge_index[1]]
        )

        edge_dists = torch.sqrt(
            torch.sum(
                rel_pos ** 2,
                dim=-1,
                keepdim=True,
            )
            + 1e-8
        )

        node_degrees = torch.zeros(
            (num_nodes, 1),
            dtype=pos.dtype,
            device=pos.device,
        )

        sum_neighbor_dist = torch.zeros(
            (num_nodes, 1),
            dtype=pos.dtype,
            device=pos.device,
        )

        max_neighbor_dist = torch.zeros(
            (num_nodes, 1),
            dtype=pos.dtype,
            device=pos.device,
        )

        ones = torch.ones_like(
            edge_dists
        )

        node_degrees.scatter_add_(
            0,
            row,
            ones,
        )

        sum_neighbor_dist.scatter_add_(
            0,
            row,
            edge_dists,
        )

        mean_neighbor_dist = (
            sum_neighbor_dist
            / (node_degrees + 1e-6)
        )

        if edge_index.shape[1] > 0:
            max_neighbor_dist.scatter_reduce_(
                0,
                row,
                edge_dists,
                reduce="amax",
                include_self=False,
            )

        h_dyn = torch.cat(
            [
                node_degrees,
                mean_neighbor_dist,
                max_neighbor_dist,
            ],
            dim=-1,
        )

        h_combined = torch.cat(
            [
                x,
                h_dyn,
            ],
            dim=-1,
        )

        h = self.embedding(
            h_combined
        )

        # --------------------------------------------------------------
        # Center coordinates.
        #
        # For batched proteins each graph is centered independently.
        # --------------------------------------------------------------

        if batch_idx is not None:
            num_graphs = (
                int(batch_idx.max().item())
                + 1
            )

            sum_pos = torch.zeros(
                (num_graphs, 3),
                dtype=pos.dtype,
                device=pos.device,
            )

            sum_pos.scatter_add_(
                0,
                batch_idx.unsqueeze(-1).expand(
                    -1,
                    3,
                ),
                pos,
            )

            node_counts = torch.zeros(
                (num_graphs, 1),
                dtype=pos.dtype,
                device=pos.device,
            )

            ones_nodes = torch.ones(
                (num_nodes, 1),
                dtype=pos.dtype,
                device=pos.device,
            )

            node_counts.scatter_add_(
                0,
                batch_idx.unsqueeze(-1),
                ones_nodes,
            )

            graph_means = (
                sum_pos
                / (node_counts + 1e-6)
            )

            pos = (
                pos
                - graph_means[batch_idx]
            )

        else:
            center = pos.mean(
                dim=0,
                keepdim=True,
            )

            pos = pos - center

        # --------------------------------------------------------------
        # EGNN forward pass.
        # --------------------------------------------------------------

        pos_before_last = None

        for layer_index, layer in enumerate(
            self.egnn_layers
        ):
            if layer_index == self.num_layers - 1:
                pos_before_last = pos.clone()

            h, pos = layer(
                h,
                pos,
                edge_index,
            )

        if pos_before_last is None:
            raise RuntimeError(
                "Final EGNN layer was not executed."
            )

        predicted_noise = (
            pos - pos_before_last
        )

        return predicted_noise

    def _validate_inputs(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        batch_idx: torch.Tensor | None,
    ) -> None:
        """Validate model inputs."""

        if x.ndim != 2:
            raise ValueError(
                "x must have shape [N, F]."
            )

        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(
                "pos must have shape [N, 3]."
            )

        if edge_index.ndim != 2:
            raise ValueError(
                "edge_index must have shape [2, E]."
            )

        if edge_index.shape[0] != 2:
            raise ValueError(
                "edge_index must have shape [2, E]."
            )

        if x.shape[0] != pos.shape[0]:
            raise ValueError(
                "x and pos must contain the same number of nodes."
            )

        if batch_idx is not None:
            if batch_idx.ndim != 1:
                raise ValueError(
                    "batch_idx must have shape [N]."
                )

            if batch_idx.shape[0] != pos.shape[0]:
                raise ValueError(
                    "batch_idx must contain one graph index per node."
                )

            if batch_idx.numel() == 0:
                raise ValueError(
                    "batch_idx cannot be empty."
                )

    @property
    def name(self) -> str:
        """Return model name."""

        return self.__class__.__name__

    def get_config(self) -> dict[str, int]:
        """Return model configuration."""

        return {
            "input_feats_dim": self.input_feats_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
        }