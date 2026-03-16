"""Synthetic Accessibility (SA) score oracle."""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import RDConfig

import os
import sys

# RDKit ships sascorer.py under Contrib/SA_Score; add it to path if needed.
_sa_score_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _sa_score_dir not in sys.path:
    sys.path.insert(0, _sa_score_dir)

import sascorer  # type: ignore[import-untyped]

from src.oracles.base import Oracle


class SAScoreOracle(Oracle):
    """Synthetic accessibility oracle.

    SA score ranges from 1 (easy) to 10 (hard).  We normalise to [0, 1] via
    ``(10 - sa_score) / 9.0`` so that higher values mean *easier* synthesis.
    """

    def __call__(self, smiles: str) -> float:
        if not smiles or not isinstance(smiles, str):
            return 0.0
        try:
            mol = Chem.MolFromSmiles(smiles, sanitize=True)
            if mol is None:
                return 0.0
            sa_raw = sascorer.calculateScore(mol)
            # Clamp to valid range before normalising.
            sa_raw = max(1.0, min(10.0, sa_raw))
            return (10.0 - sa_raw) / 9.0
        except Exception:
            return 0.0

    def name(self) -> str:
        return "sa_score"

    @property
    def direction(self) -> str:
        return "maximize"
