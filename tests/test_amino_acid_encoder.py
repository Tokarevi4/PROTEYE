import pytest
import torch

from prot_eye.sequence.amino_acid_encoder import (
    AminoAcidEncoder,
)


def test_encoder_initialization():
    encoder = AminoAcidEncoder()

    assert encoder.feature_dim == 20


def test_standard_amino_acids_are_supported():
    encoder = AminoAcidEncoder()

    assert len(
        encoder.AMINO_ACIDS
    ) == 20

    assert len(
        set(encoder.AMINO_ACIDS)
    ) == 20


def test_single_residue_encoding_shape():
    encoder = AminoAcidEncoder()

    features = encoder.encode("ALA")

    assert isinstance(
        features,
        torch.Tensor,
    )

    assert features.shape == (20,)


def test_single_residue_encoding_dtype():
    encoder = AminoAcidEncoder()

    features = encoder.encode("ALA")

    assert features.dtype == torch.float32


@pytest.mark.parametrize(
    "residue",
    [
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    ],
)
def test_standard_residue_produces_one_hot_vector(
    residue: str,
):
    encoder = AminoAcidEncoder()

    features = encoder.encode(residue)

    assert torch.sum(features) == 1.0
    assert torch.count_nonzero(features) == 1
    assert torch.all(
        (features == 0.0)
        | (features == 1.0)
    )


def test_unknown_residue():
    encoder = AminoAcidEncoder()

    features = encoder.encode("UNK")

    assert features.shape == (20,)
    assert torch.sum(features) == 0.0


def test_residue_encoding_is_case_insensitive():
    encoder = AminoAcidEncoder()

    upper = encoder.encode("ALA")
    lower = encoder.encode("ala")

    assert torch.equal(
        upper,
        lower,
    )


def test_residue_encoding_strips_whitespace():
    encoder = AminoAcidEncoder()

    clean = encoder.encode("ALA")
    padded = encoder.encode("  ALA  ")

    assert torch.equal(
        clean,
        padded,
    )


def test_encode_many_shape():
    encoder = AminoAcidEncoder()

    residues = [
        "ALA",
        "GLY",
        "VAL",
        "LYS",
    ]

    features = encoder.encode_many(
        residues
    )

    assert features.shape == (4, 20)


def test_encode_many_matches_single_encoding():
    encoder = AminoAcidEncoder()

    residues = [
        "ALA",
        "GLY",
        "VAL",
    ]

    batch = encoder.encode_many(
        residues
    )

    for index, residue in enumerate(
        residues
    ):
        single = encoder.encode(residue)

        assert torch.equal(
            batch[index],
            single,
        )


def test_encode_many_empty_sequence():
    encoder = AminoAcidEncoder()

    features = encoder.encode_many([])

    assert features.shape == (0, 20)
    assert features.dtype == torch.float32


def test_invalid_residue_type():
    encoder = AminoAcidEncoder()

    with pytest.raises(TypeError):
        encoder.encode(None)


def test_invalid_batch_type():
    encoder = AminoAcidEncoder()

    with pytest.raises(TypeError):
        encoder.encode_many(None)