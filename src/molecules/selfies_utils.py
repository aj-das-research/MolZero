"""SELFIES encoding / decoding utilities."""

from __future__ import annotations

import selfies as sf


def smiles_to_selfies(smiles: str) -> str | None:
    """Encode a SMILES string into SELFIES representation.

    Returns ``None`` if *smiles* is empty or encoding fails.
    """
    if not smiles or not isinstance(smiles, str):
        return None
    try:
        encoded = sf.encoder(smiles)
        # sf.encoder returns None for invalid SMILES in some versions.
        return encoded if encoded is not None else None
    except Exception:  # noqa: BLE001
        return None


def selfies_to_smiles(selfies_str: str) -> str | None:
    """Decode a SELFIES string back to SMILES.

    Returns ``None`` if *selfies_str* is empty or decoding fails.
    """
    if not selfies_str or not isinstance(selfies_str, str):
        return None
    try:
        decoded = sf.decoder(selfies_str)
        return decoded if decoded is not None else None
    except Exception:  # noqa: BLE001
        return None


def is_valid_selfies(selfies_str: str) -> bool:
    """Return ``True`` when *selfies_str* can be decoded to a non-empty SMILES."""
    if not selfies_str or not isinstance(selfies_str, str):
        return False
    try:
        decoded = sf.decoder(selfies_str)
        return decoded is not None and len(decoded) > 0
    except Exception:  # noqa: BLE001
        return False
