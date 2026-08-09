import torch

from prot_eye.models.egnn import (
    EGNNLayer,
    ProtEyeEGNN,
)


def create_test_graph(
    num_nodes: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a small synthetic protein-like graph."""

    x = torch.randn(
        num_nodes,
        21,
    )

    pos = torch.randn(
        num_nodes,
        3,
    )

    edges = []

    for i in range(num_nodes - 1):
        edges.append([i, i + 1])
        edges.append([i + 1, i])

    edge_index = torch.tensor(
        edges,
        dtype=torch.long,
    ).T

    return x, pos, edge_index


def test_egnn_layer_initialization() -> None:
    layer = EGNNLayer(
        feats_dim=64,
        m_dim=64,
    )

    assert layer.feats_dim == 64
    assert layer.m_dim == 64


def test_egnn_layer_forward() -> None:
    layer = EGNNLayer(
        feats_dim=64,
        m_dim=64,
    )

    num_nodes = 16

    h = torch.randn(
        num_nodes,
        64,
    )

    pos = torch.randn(
        num_nodes,
        3,
    )

    _, _, edge_index = create_test_graph(
        num_nodes
    )

    new_h, new_pos = layer(
        h,
        pos,
        edge_index,
    )

    assert new_h.shape == h.shape
    assert new_pos.shape == pos.shape

    assert torch.isfinite(new_h).all()
    assert torch.isfinite(new_pos).all()


def test_egnn_layer_changes_representation() -> None:
    layer = EGNNLayer(
        feats_dim=32,
        m_dim=32,
    )

    _, pos, edge_index = create_test_graph(
        num_nodes=10,
    )

    h = torch.randn(
        10,
        32,
    )

    new_h, new_pos = layer(
        h,
        pos,
        edge_index,
    )

    assert not torch.equal(
        h,
        new_h,
    )

    assert not torch.equal(
        pos,
        new_pos,
    )


def test_proteye_egnn_initialization() -> None:
    model = ProtEyeEGNN(
        input_feats_dim=24,
        hidden_dim=64,
    )

    assert model.input_feats_dim == 24
    assert model.hidden_dim == 64
    assert model.num_layers == 3

    assert len(model.egnn_layers) == 3


def test_proteye_egnn_forward() -> None:
    model = ProtEyeEGNN(
        input_feats_dim=24,
        hidden_dim=64,
    )

    num_nodes = 32

    x = torch.randn(
        num_nodes,
        24,
    )

    pos = torch.randn(
        num_nodes,
        3,
    )

    _, _, edge_index = create_test_graph(
        num_nodes
    )

    predicted_noise = model(
        x,
        pos,
        edge_index,
    )

    assert predicted_noise.shape == (
        num_nodes,
        3,
    )

    assert torch.isfinite(
        predicted_noise
    ).all()


def test_proteye_egnn_batched_forward() -> None:
    model = ProtEyeEGNN(
        input_feats_dim=24,
        hidden_dim=64,
    )

    nodes_graph_1 = 12
    nodes_graph_2 = 18

    total_nodes = (
        nodes_graph_1
        + nodes_graph_2
    )

    x = torch.randn(
        total_nodes,
        24,
    )

    pos = torch.randn(
        total_nodes,
        3,
    )

    edges = []

    for start, count in [
        (0, nodes_graph_1),
        (nodes_graph_1, nodes_graph_2),
    ]:
        for i in range(
            start,
            start + count - 1,
        ):
            edges.append([i, i + 1])
            edges.append([i + 1, i])

    edge_index = torch.tensor(
        edges,
        dtype=torch.long,
    ).T

    batch_idx = torch.cat(
        [
            torch.zeros(
                nodes_graph_1,
                dtype=torch.long,
            ),
            torch.ones(
                nodes_graph_2,
                dtype=torch.long,
            ),
        ]
    )

    predicted_noise = model(
        x,
        pos,
        edge_index,
        batch_idx=batch_idx,
    )

    assert predicted_noise.shape == (
        total_nodes,
        3,
    )

    assert torch.isfinite(
        predicted_noise
    ).all()


def test_proteye_egnn_config() -> None:
    model = ProtEyeEGNN(
        input_feats_dim=24,
        hidden_dim=128,
        num_layers=4,
    )

    config = model.get_config()

    assert config == {
        "input_feats_dim": 24,
        "hidden_dim": 128,
        "num_layers": 4,
    }


def test_proteye_egnn_name() -> None:
    model = ProtEyeEGNN()

    assert model.name == "ProtEyeEGNN"


def test_invalid_model_parameters() -> None:
    try:
        ProtEyeEGNN(
            input_feats_dim=0,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid input_feats_dim must raise ValueError."
        )

    try:
        ProtEyeEGNN(
            hidden_dim=0,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid hidden_dim must raise ValueError."
        )

    try:
        ProtEyeEGNN(
            num_layers=0,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid num_layers must raise ValueError."
        )