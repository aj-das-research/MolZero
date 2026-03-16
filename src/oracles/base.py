"""Abstract Oracle interface and shared types for the MolZero oracle system."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PocketConfig:
    """Configuration for a protein binding pocket used in docking oracles.

    Attributes:
        pdb_id: PDB identifier (e.g. '6CM4').
        target_name: Human-readable target name (e.g. 'DRD2').
        pdbqt_path: Path to the prepared receptor PDBQT file.
        center: (x, y, z) centre of the docking box in Angstroms.
        size: (x, y, z) dimensions of the docking box in Angstroms.
        split: Dataset split this pocket belongs to ('train', 'val', 'test').
    """

    pdb_id: str
    target_name: str
    pdbqt_path: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    split: str = "train"


class Oracle(ABC):
    """Base class for all oracles. Each oracle maps SMILES -> float."""

    @abstractmethod
    def __call__(self, smiles: str) -> float:
        """Score a single molecule. Return float. Invalid SMILES -> 0.0."""
        ...

    @abstractmethod
    def name(self) -> str:
        """Oracle name, e.g. 'qed', 'docking_DRD2'."""
        ...

    @property
    def direction(self) -> str:
        """'maximize' or 'minimize'. Used by Pareto dominance logic."""
        return "maximize"

    def batch_call(self, smiles_list: list[str]) -> list[float]:
        """Score a batch. Default: sequential. Override for GPU-batched oracles."""
        return [self(s) for s in smiles_list]
