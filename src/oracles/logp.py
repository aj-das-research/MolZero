"""Penalised LogP oracle using RDKit Crippen descriptors."""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import Crippen

from src.oracles.base import Oracle

# Clamping bounds for raw logP value.
_LOGP_MIN = -5.0
_LOGP_MAX = 10.0
_LOGP_RANGE = _LOGP_MAX - _LOGP_MIN


class LogPOracle(Oracle):
    """Computes Crippen logP, clamps to [-5, 10], and normalises to [0, 1]."""

    def __call__(self, smiles: str) -> float:
        if not smiles or not isinstance(smiles, str):
            return 0.0
        try:
            mol = Chem.MolFromSmiles(smiles, sanitize=True)
            if mol is None:
                return 0.0
            logp = Crippen.MolLogP(mol)
            clamped = max(_LOGP_MIN, min(_LOGP_MAX, logp))
            return (clamped - _LOGP_MIN) / _LOGP_RANGE
        except Exception:
            return 0.0

    def name(self) -> str:
        return "logp"

    @property
    def direction(self) -> str:
        return "maximize"
