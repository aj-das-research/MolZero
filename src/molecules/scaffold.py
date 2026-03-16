"""Murcko scaffold analysis utilities."""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold(smiles: str) -> str | None:
    """Extract the Murcko scaffold for a molecule given as SMILES.

    Returns ``None`` if *smiles* is empty or invalid.
    """
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(core)
    except Exception:  # noqa: BLE001
        return None


def generic_scaffold(smiles: str) -> str | None:
    """Extract the generic (framework) scaffold for a molecule.

    The generic scaffold replaces all heteroatoms with carbon and all
    bond orders with single bonds, leaving only the graph topology.

    Returns ``None`` if *smiles* is empty or invalid.
    """
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        framework = MurckoScaffold.MakeScaffoldGeneric(core)
        return Chem.MolToSmiles(framework)
    except Exception:  # noqa: BLE001
        return None


def scaffold_diversity(smiles_list: list[str]) -> float:
    """Fraction of unique Murcko scaffolds in a list of SMILES.

    Returns 0.0 for an empty list.  Invalid SMILES are silently skipped.
    """
    if not smiles_list:
        return 0.0
    scaffolds: list[str] = []
    for smi in smiles_list:
        s = murcko_scaffold(smi)
        if s is not None:
            scaffolds.append(s)
    if not scaffolds:
        return 0.0
    return len(set(scaffolds)) / len(scaffolds)
