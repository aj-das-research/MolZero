"""Molecular fingerprint computation and similarity utilities."""

from __future__ import annotations

import numpy as np
from rdkit.Chem import MACCSkeys, MolFromSmiles
from rdkit.DataStructs import ConvertToNumpyArray, TanimotoSimilarity
from rdkit.Chem.AllChem import GetMorganFingerprintAsBitVect


def morgan_fingerprint(
    smiles: str,
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray | None:
    """Compute a Morgan (circular) fingerprint as a NumPy bit array.

    Returns ``None`` when *smiles* cannot be parsed.
    """
    mol = MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    bv = GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.int8)
    ConvertToNumpyArray(bv, arr)
    return arr


def maccs_fingerprint(smiles: str) -> np.ndarray | None:
    """Compute MACCS keys fingerprint as a NumPy bit array.

    Returns ``None`` when *smiles* cannot be parsed.
    """
    mol = MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    bv = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros(167, dtype=np.int8)
    ConvertToNumpyArray(bv, arr)
    return arr


def tanimoto_similarity(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Compute Tanimoto similarity between two fingerprint arrays.

    Both arrays must be of the same length.  Returns 0.0 if either
    fingerprint is all-zeros (no bits set).
    """
    intersection = np.sum(np.bitwise_and(fp1, fp2))
    union = np.sum(np.bitwise_or(fp1, fp2))
    if union == 0:
        return 0.0
    return float(intersection / union)


def _compute_fingerprint(smiles: str, fp_type: str) -> np.ndarray | None:
    """Compute a fingerprint of the requested type."""
    if fp_type == "morgan":
        return morgan_fingerprint(smiles)
    elif fp_type == "maccs":
        return maccs_fingerprint(smiles)
    else:
        raise ValueError(f"Unknown fingerprint type: {fp_type!r}. Use 'morgan' or 'maccs'.")


def batch_tanimoto_matrix(
    smiles_list: list[str],
    fp_type: str = "morgan",
) -> np.ndarray:
    """Compute a pairwise Tanimoto similarity matrix.

    Invalid SMILES are assigned a zero-vector fingerprint, yielding
    similarity 0.0 against all other molecules.

    Parameters
    ----------
    smiles_list:
        List of SMILES strings.
    fp_type:
        ``"morgan"`` (default) or ``"maccs"``.

    Returns
    -------
    np.ndarray:
        Symmetric (n x n) similarity matrix with 1.0 on the diagonal
        for valid molecules.
    """
    n = len(smiles_list)
    fps: list[np.ndarray | None] = [_compute_fingerprint(s, fp_type) for s in smiles_list]

    # Determine bit length from the first valid fingerprint or use a default.
    n_bits = 2048 if fp_type == "morgan" else 167
    zero_fp = np.zeros(n_bits, dtype=np.int8)

    resolved_fps = [fp if fp is not None else zero_fp for fp in fps]

    matrix = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        matrix[i, i] = 1.0 if fps[i] is not None else 0.0
        for j in range(i + 1, n):
            sim = tanimoto_similarity(resolved_fps[i], resolved_fps[j])
            matrix[i, j] = sim
            matrix[j, i] = sim
    return matrix


def internal_diversity(smiles_list: list[str], fp_type: str = "morgan") -> float:
    """Compute internal diversity: ``1 - mean(pairwise Tanimoto)``.

    A value of 1.0 means maximum diversity (no similarity); 0.0 means
    all molecules are identical.  Returns 0.0 for lists with fewer than
    2 molecules.
    """
    n = len(smiles_list)
    if n < 2:
        return 0.0
    sim_matrix = batch_tanimoto_matrix(smiles_list, fp_type=fp_type)
    # Extract upper triangle (excluding diagonal).
    upper = sim_matrix[np.triu_indices(n, k=1)]
    return float(1.0 - np.mean(upper))
