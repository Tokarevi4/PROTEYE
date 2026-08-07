from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser


@dataclass(frozen=True)
class CAAtom:
    """Representation of an alpha-carbon atom."""

    residue: str
    chain_id: str
    residue_id: int
    coord: np.ndarray


def extract_ca_atoms(
    pdb_path: str | Path,
) -> list[CAAtom]:
    """
    Extract alpha-carbon (CA) atoms from a PDB structure.

    Parameters
    ----------
    pdb_path:
        Path to the PDB file.

    Returns
    -------
    list[CAAtom]
        Extracted alpha-carbon atoms.

    Raises
    ------
    FileNotFoundError
        If the PDB file does not exist.
    ValueError
        If no CA atoms are found.
    """

    pdb_path = Path(pdb_path)

    if not pdb_path.is_file():
        raise FileNotFoundError(
            f"PDB file not found: {pdb_path}"
        )

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        pdb_path.stem,
        str(pdb_path),
    )

    ca_atoms: list[CAAtom] = []

    for model in structure:
        for chain in model:
            for residue in chain:

                if "CA" not in residue:
                    continue

                atom = residue["CA"]

                ca_atoms.append(
                    CAAtom(
                        residue=residue.get_resname(),
                        chain_id=chain.id,
                        residue_id=residue.id[1],
                        coord=np.asarray(
                            atom.get_coord(),
                            dtype=np.float32,
                        ),
                    )
                )

    if not ca_atoms:
        raise ValueError(
            f"No CA atoms found in PDB structure: {pdb_path}"
        )

    return ca_atoms