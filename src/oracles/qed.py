"""QED (Quantitative Estimate of Drug-likeness) oracle."""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import QED

from src.oracles.base import Oracle


class QEDOracle(Oracle):
    """Computes the QED drug-likeness score (0-1) using RDKit."""

    def __call__(self, smiles: str) -> float:
        if not smiles or not isinstance(smiles, str):
            return 0.0
        try:
            mol = Chem.MolFromSmiles(smiles, sanitize=True)
            if mol is None:
                return 0.0
            return float(QED.qed(mol))
        except Exception:
            return 0.0

    def name(self) -> str:
        return "qed"

    @property
    def direction(self) -> str:
        return "maximize"
