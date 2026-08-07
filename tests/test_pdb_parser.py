from pathlib import Path

import numpy as np
import pytest

from prot_eye.data.parsers.pdb_parser import (
    CAAtom,
    extract_ca_atoms,
)


SAMPLE_PDB = Path("data/sample/1AAR.pdb")


def test_extract_ca_atoms_returns_list() -> None:
    atoms = extract_ca_atoms(SAMPLE_PDB)

    assert isinstance(atoms, list)
    assert len(atoms) > 0


def test_extract_ca_atoms_returns_ca_atom_objects() -> None:
    atoms = extract_ca_atoms(SAMPLE_PDB)

    assert all(
        isinstance(atom, CAAtom)
        for atom in atoms
    )


def test_ca_atom_contains_required_information() -> None:
    atoms = extract_ca_atoms(SAMPLE_PDB)

    atom = atoms[0]

    assert isinstance(atom.residue, str)
    assert isinstance(atom.chain_id, str)
    assert isinstance(atom.residue_id, int)

    assert isinstance(atom.coord, np.ndarray)
    assert atom.coord.shape == (3,)
    assert atom.coord.dtype == np.float32


def test_extract_ca_atoms_contains_valid_coordinates() -> None:
    atoms = extract_ca_atoms(SAMPLE_PDB)

    coordinates = np.asarray(
        [atom.coord for atom in atoms]
    )

    assert coordinates.shape[0] == len(atoms)
    assert coordinates.shape[1] == 3
    assert np.isfinite(coordinates).all()


def test_extract_ca_atoms_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        extract_ca_atoms(
            "data/sample/nonexistent.pdb"
        )


def test_extract_ca_atoms_invalid_structure(
    tmp_path: Path,
) -> None:
    invalid_pdb = tmp_path / "invalid.pdb"
    invalid_pdb.write_text(
        "THIS IS NOT A VALID PDB STRUCTURE\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        extract_ca_atoms(invalid_pdb)