import pytest
import torch

from prot_eye.protein_graph.features import (
    compute_node_geometric_features,
)
from prot_eye.protein_graph.features import (
    build_node_features,
)


def create_test_graph():
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
        ],
        dtype=torch.float32,
    )

    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3],
            [1, 0, 2, 1, 3, 2],
        ],
        dtype=torch.long,
    )

    return pos, edge_index


def test_geometric_features_shape():
    pos, edge_index = create_test_graph()

    features = compute_node_geometric_features(
        pos,
        edge_index,
    )

    assert features.shape == (4, 3)


def test_geometric_features_dtype():
    pos, edge_index = create_test_graph()

    features = compute_node_geometric_features(
        pos,
        edge_index,
    )

    assert features.dtype == pos.dtype


def test_geometric_features_device():
    pos, edge_index = create_test_graph()

    features = compute_node_geometric_features(
        pos,
        edge_index,
    )

    assert features.device == pos.device


def test_node_degree():
    pos, edge_index = create_test_graph()

    features = compute_node_geometric_features(
        pos,
        edge_index,
    )

    expected_degree = torch.tensor(
        [
            1.0,
            2.0,
            2.0,
            1.0,
        ]
    )

    assert torch.allclose(
        features[:, 0],
        expected_degree,
    )


def test_mean_neighbor_distance():
    pos, edge_index = create_test_graph()

    features = compute_node_geometric_features(
        pos,
        edge_index,
    )

    expected_mean_distance = torch.tensor(
        [
            1.0,
            1.0,
            1.5,
            2.0,
        ]
    )

    assert torch.allclose(
        features[:, 1],
        expected_mean_distance,
    )


def test_max_neighbor_distance():
    pos, edge_index = create_test_graph()

    features = compute_node_geometric_features(
        pos,
        edge_index,
    )

    expected_max_distance = torch.tensor(
        [
            1.0,
            1.0,
            2.0,
            2.0,
        ]
    )

    assert torch.allclose(
        features[:, 2],
        expected_max_distance,
    )


def test_features_are_finite():
    pos, edge_index = create_test_graph()

    features = compute_node_geometric_features(
        pos,
        edge_index,
    )

    assert torch.isfinite(features).all()


def test_empty_graph():
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    edge_index = torch.empty(
        (2, 0),
        dtype=torch.long,
    )

    features = compute_node_geometric_features(
        pos,
        edge_index,
    )

    assert features.shape == (3, 3)
    assert torch.equal(
        features,
        torch.zeros(3, 3),
    )


def test_invalid_position_shape():
    pos = torch.randn(5, 2)

    edge_index = torch.tensor(
        [
            [0, 1],
            [1, 0],
        ],
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        compute_node_geometric_features(
            pos,
            edge_index,
        )


def test_invalid_edge_index_shape():
    pos = torch.randn(5, 3)

    edge_index = torch.tensor(
        [0, 1, 2],
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        compute_node_geometric_features(
            pos,
            edge_index,
        )


def test_negative_edge_index():
    pos = torch.randn(5, 3)

    edge_index = torch.tensor(
        [
            [-1, 0],
            [0, 1],
        ],
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        compute_node_geometric_features(
            pos,
            edge_index,
        )


def test_out_of_bounds_edge_index():
    pos = torch.randn(5, 3)

    edge_index = torch.tensor(
        [
            [0, 5],
            [1, 0],
        ],
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        compute_node_geometric_features(
            pos,
            edge_index,
        )

def test_build_node_features_shape():
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    edge_index = torch.tensor(
        [
            [0, 1, 1, 2],
            [1, 0, 2, 1],
        ],
        dtype=torch.long,
    )

    residues = [
        "ALA",
        "GLY",
        "VAL",
    ]

    features = build_node_features(
        residues,
        positions,
        edge_index,
    )

    assert features.shape == (3, 23)


def test_build_node_features_contains_amino_acid_features():
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    edge_index = torch.tensor(
        [
            [0, 1],
            [1, 0],
        ],
        dtype=torch.long,
    )

    residues = [
        "ALA",
        "GLY",
    ]

    features = build_node_features(
        residues,
        positions,
        edge_index,
    )

    assert features[0, :20].sum() == 1.0
    assert features[1, :20].sum() == 1.0

    assert not torch.equal(
        features[0, :20],
        features[1, :20],
    )


def test_build_node_features_contains_geometric_features():
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    edge_index = torch.tensor(
        [
            [0, 1],
            [1, 0],
        ],
        dtype=torch.long,
    )

    residues = [
        "ALA",
        "GLY",
    ]

    features = build_node_features(
        residues,
        positions,
        edge_index,
    )

    geometric = features[:, 20:]

    assert geometric.shape == (2, 3)

    assert torch.isfinite(
        geometric
    ).all()


def test_build_node_features_preserves_device():
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    edge_index = torch.tensor(
        [
            [0, 1],
            [1, 0],
        ],
        dtype=torch.long,
    )

    residues = [
        "ALA",
        "GLY",
    ]

    features = build_node_features(
        residues,
        positions,
        edge_index,
    )

    assert features.device == positions.device


def test_build_node_features_preserves_dtype():
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    edge_index = torch.tensor(
        [
            [0, 1],
            [1, 0],
        ],
        dtype=torch.long,
    )

    residues = [
        "ALA",
        "GLY",
    ]

    features = build_node_features(
        residues,
        positions,
        edge_index,
    )

    assert features.dtype == positions.dtype


def test_build_node_features_requires_matching_residue_count():
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    edge_index = torch.tensor(
        [
            [0, 1],
            [1, 0],
        ],
        dtype=torch.long,
    )

    residues = ["ALA"]

    with pytest.raises(ValueError):
        build_node_features(
            residues,
            positions,
            edge_index,
        )


def test_build_node_features_rejects_invalid_positions():
    positions = torch.randn(
        5,
        2,
    )

    edge_index = torch.tensor(
        [
            [0, 1],
            [1, 0],
        ],
        dtype=torch.long,
    )

    residues = [
        "ALA",
        "GLY",
        "VAL",
        "LYS",
        "SER",
    ]

    with pytest.raises(ValueError):
        build_node_features(
            residues,
            positions,
            edge_index,
        )


def test_build_node_features_rejects_invalid_edge_index():
    positions = torch.randn(
        3,
        3,
    )

    edge_index = torch.tensor(
        [
            [0, 1, 2],
        ],
        dtype=torch.long,
    )

    residues = [
        "ALA",
        "GLY",
        "VAL",
    ]

    with pytest.raises(ValueError):
        build_node_features(
            residues,
            positions,
            edge_index,
        )