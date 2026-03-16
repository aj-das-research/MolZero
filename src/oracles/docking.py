"""AutoDock Vina docking oracle with SMILES-level caching."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
from typing import Optional

from rdkit import Chem
from rdkit.Chem import AllChem

from src.oracles.base import Oracle, PocketConfig

logger = logging.getLogger(__name__)

# Normalisation bounds for docking scores (kcal/mol).
_DOCK_MIN = -15.0
_DOCK_MAX = 0.0
_DOCK_RANGE = _DOCK_MAX - _DOCK_MIN

# Regex to extract the best affinity from Vina stdout.
# Vina prints a table like:
#    1     -8.3      0.000      0.000
_AFFINITY_RE = re.compile(r"^\s*1\s+([-\d.]+)", re.MULTILINE)


def _mol_to_pdbqt(mol: Chem.Mol) -> str:
    """Convert an RDKit Mol (with 3-D coords) to a PDBQT string via meeko."""
    import meeko  # type: ignore[import-untyped]

    preparator = meeko.MoleculePreparation()
    mol_setup_list = preparator.prepare(mol)
    if not mol_setup_list:
        raise ValueError("meeko MoleculePreparation returned no setups")
    # meeko >= 0.5 returns a list; take the first.
    mol_setup = mol_setup_list[0] if isinstance(mol_setup_list, list) else mol_setup_list
    pdbqt_string, is_ok, error_msg = meeko.PDBQTWriterLegacy.write_string(mol_setup)
    if not is_ok:
        raise ValueError(f"meeko PDBQT conversion failed: {error_msg}")
    return pdbqt_string


class VinaDockingOracle(Oracle):
    """Scores molecules by AutoDock Vina docking affinity.

    Parameters
    ----------
    pocket : PocketConfig
        Protein pocket configuration (receptor path, box centre/size, etc.).
    vina_binary : str
        Path or name of the ``vina`` executable.
    exhaustiveness : int
        Vina exhaustiveness parameter.
    num_modes : int
        Number of binding modes to generate.
    timeout : int
        Maximum wall-clock seconds for a single Vina run.
    """

    def __init__(
        self,
        pocket: PocketConfig,
        vina_binary: str = "vina",
        exhaustiveness: int = 8,
        num_modes: int = 9,
        timeout: int = 120,
    ) -> None:
        self._pocket = pocket
        self._vina_binary = vina_binary
        self._exhaustiveness = exhaustiveness
        self._num_modes = num_modes
        self._timeout = timeout
        # Cache: canonical SMILES -> normalised score
        self._cache: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Oracle interface
    # ------------------------------------------------------------------

    def __call__(self, smiles: str) -> float:
        if not smiles or not isinstance(smiles, str):
            return 0.0

        # Canonicalise for cache lookup.
        try:
            mol = Chem.MolFromSmiles(smiles, sanitize=True)
            if mol is None:
                return 0.0
            canon = Chem.MolToSmiles(mol)
        except Exception:
            return 0.0

        if canon in self._cache:
            return self._cache[canon]

        score = self._dock(mol, canon)
        self._cache[canon] = score
        return score

    def name(self) -> str:
        return f"docking_{self._pocket.target_name}"

    @property
    def direction(self) -> str:
        return "maximize"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _dock(self, mol: Chem.Mol, canon_smiles: str) -> float:
        """Run Vina on *mol* and return a normalised score in [0, 1]."""
        try:
            # Generate 3-D coordinates.
            mol = Chem.AddHs(mol)
            status = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            if status != 0:
                logger.warning("3-D embedding failed for %s", canon_smiles)
                return 0.0
            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)

            pdbqt_str = _mol_to_pdbqt(mol)
        except Exception:
            logger.debug("Ligand preparation failed for %s", canon_smiles, exc_info=True)
            return 0.0

        return self._run_vina(pdbqt_str, canon_smiles)

    def _run_vina(self, ligand_pdbqt: str, canon_smiles: str) -> float:
        """Write temp files, invoke Vina, parse output, and normalise."""
        cx, cy, cz = self._pocket.center
        sx, sy, sz = self._pocket.size

        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".pdbqt", delete=False
            ) as lig_f:
                lig_f.write(ligand_pdbqt)
                lig_path = lig_f.name

            with tempfile.NamedTemporaryFile(
                suffix=".pdbqt", delete=False
            ) as out_f:
                out_path = out_f.name

            cmd = [
                self._vina_binary,
                "--receptor", self._pocket.pdbqt_path,
                "--ligand", lig_path,
                "--center_x", str(cx),
                "--center_y", str(cy),
                "--center_z", str(cz),
                "--size_x", str(sx),
                "--size_y", str(sy),
                "--size_z", str(sz),
                "--exhaustiveness", str(self._exhaustiveness),
                "--num_modes", str(self._num_modes),
                "--out", out_path,
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )

            if result.returncode != 0:
                logger.warning(
                    "Vina returned non-zero exit code %d for %s: %s",
                    result.returncode,
                    canon_smiles,
                    result.stderr[:500],
                )
                return 0.0

            return self._parse_and_normalise(result.stdout, canon_smiles)

        except subprocess.TimeoutExpired:
            logger.warning("Vina timed out after %ds for %s", self._timeout, canon_smiles)
            return 0.0
        except Exception:
            logger.debug("Vina run failed for %s", canon_smiles, exc_info=True)
            return 0.0
        finally:
            # Clean up temp files.
            for path in (lig_path, out_path):  # type: ignore[possibly-undefined]
                try:
                    os.unlink(path)
                except (OSError, UnboundLocalError):
                    pass

    def _parse_and_normalise(self, stdout: str, canon_smiles: str) -> float:
        """Extract best affinity from Vina stdout and normalise to [0, 1]."""
        match = _AFFINITY_RE.search(stdout)
        if match is None:
            logger.warning("Could not parse Vina output for %s", canon_smiles)
            return 0.0

        raw_score = float(match.group(1))  # e.g. -8.3 kcal/mol

        # Clamp to [-15, 0] then map to [0, 1].
        clamped = max(_DOCK_MIN, min(_DOCK_MAX, raw_score))
        normalised = (clamped - _DOCK_MIN) / _DOCK_RANGE
        return normalised
