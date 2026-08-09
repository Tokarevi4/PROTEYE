from pathlib import Path

import torch

from prot_eye.data.parsers.pdb_parser import extract_ca_atoms
from prot_eye.protein_graph.builder import ProteinGraphBuilder
from prot_eye.protein_graph.data import ProteinGraphData
from prot_eye.protein_graph.features import (
    compute_node_geometric_features,
)
from prot_eye.models.egnn import ProtEyeEGNN


PDB_PATH = Path("data/sample/1AAR.pdb")


def test_real_pdb_parser():
    atoms = extract_ca_atoms(PDB_PATH)

    assert isinstance(atoms, list)
    assert len(atoms) > 0

    for atom in atoms:
        assert hasattr(atom, "residue")
        assert hasattr(atom, "chain_id")
        assert hasattr(atom, "residue_id")
        assert hasattr(atom, "coord")

        assert isinstance(atom.residue, str)
        assert isinstance(atom.chain_id, str)
        assert isinstance(atom.residue_id, int)

        assert hasattr(atom.coord, "shape")
        assert atom.coord.shape == (3,)


def test_real_graph_construction():
    builder = ProteinGraphBuilder(
        cutoff=10.0,
    )

    graph = builder.build(PDB_PATH)

    assert isinstance(graph, ProteinGraphData)

    assert isinstance(graph.pos, torch.Tensor)
    assert graph.pos.ndim == 2
    assert graph.pos.shape[1] == 3

    assert isinstance(graph.edge_index, torch.Tensor)
    assert graph.edge_index.ndim == 2
    assert graph.edge_index.shape[0] == 2

    assert graph.pos.shape[0] > 0
    assert graph.edge_index.shape[1] > 0

    assert graph.x is not None
    assert isinstance(graph.x, torch.Tensor)

    assert graph.x.shape[0] == graph.pos.shape[0]

    assert graph.metadata["num_nodes"] == graph.pos.shape[0]
    assert graph.metadata["num_edges"] == graph.edge_index.shape[1]


def test_real_geometric_features():
    builder = ProteinGraphBuilder(
        cutoff=10.0,
    )

    graph = builder.build(PDB_PATH)

    features = compute_node_geometric_features(
        graph.pos,
        graph.edge_index,
    )

    assert isinstance(features, torch.Tensor)

    assert features.ndim == 2
    assert features.shape[0] == graph.pos.shape[0]
    assert features.shape[1] == 3

    assert torch.isfinite(features).all()


def test_real_graph_features_match_nodes():
    builder = ProteinGraphBuilder(
        cutoff=10.0,
    )

    graph = builder.build(PDB_PATH)

    geometric_features = compute_node_geometric_features(
        graph.pos,
        graph.edge_index,
    )

    assert geometric_features.shape[0] == graph.pos.shape[0]

    assert graph.x is not None
    assert graph.x.shape[0] == graph.pos.shape[0]

    # 20 amino-acid identity features
    # + 3 geometric features.
    assert graph.x.shape[1] == 23

    graph_geometric_features = graph.x[:, -3:]

    assert torch.allclose(
        graph_geometric_features,
        geometric_features,
        atol=1e-6,
    )


def test_real_egnn_forward():
    builder = ProteinGraphBuilder(
        cutoff=10.0,
    )

    graph = builder.build(PDB_PATH)

    assert graph.x is not None

    model = ProtEyeEGNN(
        input_feats_dim=graph.x.shape[1],
        hidden_dim=64,
        num_layers=3,
    )

    model.eval()

    with torch.no_grad():
        output = model(
            x=graph.x,
            pos=graph.pos,
            edge_index=graph.edge_index,
        )

    assert isinstance(output, torch.Tensor)

    assert output.shape == graph.pos.shape

    assert torch.isfinite(output).all()


def test_complete_protein_pipeline():
    builder = ProteinGraphBuilder(
        cutoff=10.0,
    )

    # ---------------------------------------------------------
    # 1. PDB → integrated graph
    # ---------------------------------------------------------

    graph = builder.build(PDB_PATH)

    assert isinstance(graph, ProteinGraphData)

    assert graph.pos.ndim == 2
    assert graph.pos.shape[1] == 3

    assert graph.edge_index.ndim == 2
    assert graph.edge_index.shape[0] == 2

    # ---------------------------------------------------------
    # 2. Node features
    # ---------------------------------------------------------

    assert graph.x is not None
    assert graph.x.ndim == 2

    assert graph.x.shape[0] == graph.pos.shape[0]

    # 20 amino-acid features + 3 geometric features.
    assert graph.x.shape[1] == 23

    # ---------------------------------------------------------
    # 3. Geometric features
    # ---------------------------------------------------------

    geometric_features = compute_node_geometric_features(
        graph.pos,
        graph.edge_index,
    )

    assert geometric_features.shape == (
        graph.pos.shape[0],
        3,
    )

    assert torch.isfinite(
        geometric_features
    ).all()

    # ---------------------------------------------------------
    # 4. Verify that geometric features are integrated
    # ---------------------------------------------------------

    assert torch.allclose(
        graph.x[:, -3:],
        geometric_features,
        atol=1e-6,
    )

    # ---------------------------------------------------------
    # 5. Integrated graph → EGNN
    # ---------------------------------------------------------

    model = ProtEyeEGNN(
        input_feats_dim=graph.x.shape[1],
        hidden_dim=64,
        num_layers=3,
    )

    model.eval()

    with torch.no_grad():
        predicted_noise = model(
            x=graph.x,
            pos=graph.pos,
            edge_index=graph.edge_index,
        )

    # ---------------------------------------------------------
    # 6. Validate EGNN output
    # ---------------------------------------------------------

    assert isinstance(
        predicted_noise,
        torch.Tensor,
    )

    assert predicted_noise.shape == graph.pos.shape

    assert torch.isfinite(
        predicted_noise
    ).all()