import torch
from torch_geometric.data import Batch, Data

from prot_eye.protein_graph.builder import ProteinGraphBuilder
from prot_eye.protein_graph.data import ProteinGraphData
from prot_eye.models.egnn.model import ProtEyeEGNN


PDB_PATH = "data/sample/1UBQ.pdb"


def _build_graph() -> ProteinGraphData:
    builder = ProteinGraphBuilder(
        cutoff=10.0,
    )

    return builder.build(PDB_PATH)


def _build_pyg_graph() -> Data:
    graph = _build_graph()

    return graph.to_pyg()


def _build_batch() -> Batch:
    graph_1 = _build_pyg_graph()
    graph_2 = _build_pyg_graph()

    return Batch.from_data_list(
        [graph_1, graph_2]
    )


def test_protein_graph_is_batchable() -> None:
    graph_1 = _build_pyg_graph()
    graph_2 = _build_pyg_graph()

    batch = Batch.from_data_list(
        [graph_1, graph_2]
    )

    assert isinstance(
        batch,
        Batch,
    )

    assert batch.pos.ndim == 2
    assert batch.pos.shape[1] == 3

    assert batch.x.ndim == 2

    assert batch.x.shape[0] == (
        graph_1.x.shape[0]
        + graph_2.x.shape[0]
    )

    assert batch.edge_index.ndim == 2
    assert batch.edge_index.shape[0] == 2


def test_batch_contains_two_graphs() -> None:
    batch = _build_batch()

    assert batch.num_graphs == 2

    assert batch.batch.ndim == 1

    assert batch.batch.shape[0] == (
        batch.pos.shape[0]
    )

    n1 = batch.pos.shape[0] // 2

    assert torch.all(
        batch.batch[:n1] == 0
    )

    assert torch.all(
        batch.batch[n1:] == 1
    )


def test_batch_edge_indices_are_correctly_offset() -> None:
    graph_1 = _build_pyg_graph()
    graph_2 = _build_pyg_graph()

    batch = Batch.from_data_list(
        [graph_1, graph_2]
    )

    n1 = graph_1.pos.shape[0]

    e1 = graph_1.edge_index.shape[1]

    first_graph_edges = batch.edge_index[
        :,
        :e1,
    ]

    second_graph_edges = batch.edge_index[
        :,
        e1:,
    ]

    assert torch.equal(
        first_graph_edges,
        graph_1.edge_index,
    )

    assert torch.equal(
        second_graph_edges,
        graph_2.edge_index + n1,
    )


def test_egnn_forward_on_batch() -> None:
    batch = _build_batch()

    model = ProtEyeEGNN(
        input_feats_dim=batch.x.shape[1],
        hidden_dim=64,
    )

    model.eval()

    with torch.no_grad():
        predicted_noise = model(
            x=batch.x,
            pos=batch.pos,
            edge_index=batch.edge_index,
            batch_idx=batch.batch,
        )

    assert predicted_noise.shape == batch.pos.shape

    assert predicted_noise.shape[0] == (
        batch.pos.shape[0]
    )

    assert predicted_noise.shape[1] == 3

    assert torch.isfinite(
        predicted_noise
    ).all()


def test_egnn_batch_preserves_graph_separation() -> None:
    batch = _build_batch()

    model = ProtEyeEGNN(
        input_feats_dim=batch.x.shape[1],
        hidden_dim=64,
    )

    model.eval()

    with torch.no_grad():
        predicted_noise = model(
            x=batch.x,
            pos=batch.pos,
            edge_index=batch.edge_index,
            batch_idx=batch.batch,
        )

    n1 = batch.pos.shape[0] // 2

    noise_1 = predicted_noise[:n1]
    noise_2 = predicted_noise[n1:]

    assert noise_1.shape == (
        batch.pos[:n1].shape
    )

    assert noise_2.shape == (
        batch.pos[n1:].shape
    )

    assert torch.isfinite(noise_1).all()
    assert torch.isfinite(noise_2).all()

    # No edge should connect the two individual graphs.
    first_edges = batch.edge_index[
        :,
        :batch.edge_index.shape[1] // 2,
    ]

    second_edges = batch.edge_index[
        :,
        batch.edge_index.shape[1] // 2:,
    ]

    assert torch.all(
        first_edges < n1
    )

    assert torch.all(
        second_edges >= n1
    )

def test_egnn_batch_preserves_graph_separation() -> None:
    graph_1 = _build_pyg_graph()
    graph_2 = _build_pyg_graph()

    batch = Batch.from_data_list(
        [graph_1, graph_2]
    )

    model = ProtEyeEGNN(
        input_feats_dim=batch.x.shape[1],
        hidden_dim=64,
    )

    model.eval()

    with torch.no_grad():
        predicted_noise = model(
            x=batch.x,
            pos=batch.pos,
            edge_index=batch.edge_index,
            batch_idx=batch.batch,
        )

    n1 = graph_1.pos.shape[0]

    noise_1 = predicted_noise[:n1]
    noise_2 = predicted_noise[n1:]

    assert noise_1.shape == graph_1.pos.shape
    assert noise_2.shape == graph_2.pos.shape

    assert torch.isfinite(noise_1).all()
    assert torch.isfinite(noise_2).all()

    e1 = graph_1.edge_index.shape[1]

    first_edges = batch.edge_index[:, :e1]
    second_edges = batch.edge_index[:, e1:]

    assert torch.equal(
        first_edges,
        graph_1.edge_index,
    )

    assert torch.equal(
        second_edges,
        graph_2.edge_index + n1,
    )