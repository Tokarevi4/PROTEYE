from __future__ import annotations

from typing import Sequence

import torch


class AminoAcidEncoder:
    """
    Encode amino-acid residue names into one-hot vectors.

    The encoder supports the 20 standard amino acids.
    Unknown residues are represented by an all-zero vector.
    """

    AMINO_ACIDS = (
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
    )

    def __init__(self) -> None:
        self._index = {
            residue: index
            for index, residue in enumerate(
                self.AMINO_ACIDS
            )
        }

    @property
    def feature_dim(self) -> int:
        """Return the dimensionality of the encoding."""
        return len(self.AMINO_ACIDS)

    def encode(self, residue: str) -> torch.Tensor:
        """
        Encode a single residue.

        Parameters
        ----------
        residue:
            Three-letter amino-acid code.

        Returns
        -------
        torch.Tensor
            One-hot vector with shape [20].
        """

        if not isinstance(residue, str):
            raise TypeError(
                "residue must be a string."
            )

        residue = residue.strip().upper()

        features = torch.zeros(
            self.feature_dim,
            dtype=torch.float32,
        )

        index = self._index.get(residue)

        if index is not None:
            features[index] = 1.0

        return features

    def encode_many(
        self,
        residues: Sequence[str],
    ) -> torch.Tensor:
        """
        Encode multiple residues.

        Returns
        -------
        torch.Tensor
            Tensor with shape [N, 20].
        """

        if not isinstance(residues, Sequence):
            raise TypeError(
                "residues must be a sequence."
            )

        if len(residues) == 0:
            return torch.empty(
                (0, self.feature_dim),
                dtype=torch.float32,
            )

        return torch.stack(
            [
                self.encode(residue)
                for residue in residues
            ]
        )