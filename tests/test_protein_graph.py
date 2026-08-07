from pathlib import Path

import numpy as np

from prot_eye.protein_graph.builder import (
    ProteinGraphBuilder,
    pdb_to_graph,
)


SAMPLE_PDB = Path("data/sample/1AAR.pdb")


def test_protein_graph_builder() -> None:
    builder = ProteinGraphBuilder()

    assert builder.name == "ProteinGraphBuilder"
    assert builder.cutoff == 10.0


def test_build_returns_graph() -> None:
    builder = ProteinGraphBuilder()

    graph = builder.build(SAMPLE_PDB)

    assert isinstance(graph, dict)

    required_keys = {
        "coords",
        "edge_index",
        "edge_features",
        "residues",
        "chains",
        "residue_ids",
        "metadata",
    }

    assert required_keys.issubset(graph.keys())


def test_graph_coordinates() -> None:
    builder = ProteinGraphBuilder()

    graph = builder.build(SAMPLE_PDB)

    coords = graph["coords"]

    assert isinstance(coords, np.ndarray)
    assert coords.ndim == 2
    assert coords.shape[1] == 3
    assert coords.shape[0] > 0
    assert coords.dtype == np.float32
    assert np.isfinite(coords).all()


def test_graph_edges() -> None:
    builder = ProteinGraphBuilder()

    graph = builder.build(SAMPLE_PDB)

    edge_index = graph["edge_index"]

    assert isinstance(edge_index, np.ndarray)
    assert edge_index.ndim == 2
    assert edge_index.shape[0] == 2
    assert edge_index.dtype == np.int64


def test_edge_features() -> None:
    builder = ProteinGraphBuilder()

    graph = builder.build(SAMPLE_PDB)

    edge_index = graph["edge_index"]
    edge_features = graph["edge_features"]

    assert edge_features.shape == (
        edge_index.shape[1],
        1,
    )

    assert edge_features.dtype == np.float32
    assert np.isfinite(edge_features).all()
    assert (edge_features >= 0).all()


def test_graph_metadata() -> None:
    builder = ProteinGraphBuilder(
        cutoff=8.0,
    )

    graph = builder.build(SAMPLE_PDB)

    metadata = graph["metadata"]

    assert metadata["num_nodes"] == graph["coords"].shape[0]
    assert metadata["num_edges"] == graph["edge_index"].shape[1]
    assert metadata["cutoff"] == 8.0


def test_graph_contains_residue_metadata() -> None:
    builder = ProteinGraphBuilder()

    graph = builder.build(SAMPLE_PDB)

    number_of_nodes = graph["coords"].shape[0]

    assert len(graph["residues"]) == number_of_nodes
    assert len(graph["chains"]) == number_of_nodes
    assert len(graph["residue_ids"]) == number_of_nodes


def test_graph_validation() -> None:
    builder = ProteinGraphBuilder()

    graph = builder.build(SAMPLE_PDB)

    assert builder.validate(graph)


def test_invalid_graph_fails_validation() -> None:
    builder = ProteinGraphBuilder()

    invalid_graph = {
        "coords": np.zeros((10, 3)),
    }

    assert not builder.validate(invalid_graph)


def test_cutoff_affects_graph() -> None:
    small_cutoff_builder = ProteinGraphBuilder(
        cutoff=4.0,
    )

    large_cutoff_builder = ProteinGraphBuilder(
        cutoff=10.0,
    )

    small_graph = small_cutoff_builder.build(SAMPLE_PDB)
    large_graph = large_cutoff_builder.build(SAMPLE_PDB)

    assert (
        large_graph["edge_index"].shape[1]
        >= small_graph["edge_index"].shape[1]
    )


def test_convenience_function() -> None:
    graph = pdb_to_graph(
        SAMPLE_PDB,
        cutoff=10.0,
    )

    assert isinstance(graph, dict)
    assert graph["coords"].shape[1] == 3