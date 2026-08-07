"""
ProtEye structure parsers.
"""

from prot_eye.data.parsers.pdb_parser import (
    CAAtom,
    extract_ca_atoms,
)

__all__ = [
    "CAAtom",
    "extract_ca_atoms",
]