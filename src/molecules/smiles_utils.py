"""SMILES string utilities built on RDKit."""

from __future__ import annotations

import re

from rdkit import Chem
from rdkit.Chem import Mol


def smiles_to_mol(smiles: str) -> Mol | None:
    """Convert a SMILES string to an RDKit Mol object.

    Returns ``None`` if *smiles* is empty or cannot be parsed.
    """
    if not smiles or not isinstance(smiles, str):
        return None
    return Chem.MolFromSmiles(smiles)


def is_valid(smiles: str) -> bool:
    """Return ``True`` when *smiles* encodes a valid molecule."""
    return smiles_to_mol(smiles) is not None


def canonicalize(smiles: str) -> str | None:
    """Return the canonical SMILES for *smiles*, or ``None`` if invalid."""
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def mol_to_smiles(mol: Mol) -> str:
    """Convert an RDKit Mol back to a canonical SMILES string.

    Returns an empty string if *mol* is ``None`` or conversion fails.
    """
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(mol)
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------
# Answer-tag extraction
# ---------------------------------------------------------------------------

_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


def extract_smiles_from_answer(text: str) -> str:
    """Extract a SMILES string from ``<answer>...</answer>`` tags.

    Behaviour for edge cases:
    * No ``<answer>`` tag found -> returns ``""``.
    * Multiple tags -> uses the **last** match (the model's final answer).
    * Empty ``<answer></answer>`` -> returns ``""``.
    * Leading/trailing whitespace inside the tag is stripped.
    """
    if not text or not isinstance(text, str):
        return ""
    matches = _ANSWER_RE.findall(text)
    if not matches:
        return ""
    # Take the last match as the final answer.
    candidate = matches[-1].strip()
    return candidate
