"""Validity oracle: checks whether a SMILES string is parseable by RDKit."""

from __future__ import annotations

from rdkit import Chem

from src.oracles.base import Oracle


class ValidityOracle(Oracle):
    """Returns 1.0 if RDKit can parse the SMILES, 0.0 otherwise."""

    def __call__(self, smiles: str) -> float:
        if not smiles or not isinstance(smiles, str):
            return 0.0
        try:
            mol = Chem.MolFromSmiles(smiles, sanitize=True)
            return 1.0 if mol is not None else 0.0
        except Exception:
            return 0.0

    def name(self) -> str:
        return "validity"

    @property
    def direction(self) -> str:
        return "maximize"
