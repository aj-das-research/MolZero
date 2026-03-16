"""Oracle ensemble: combines K oracles into a vector-valued verifier."""

from __future__ import annotations

import logging
import math
from typing import Sequence

from src.oracles.base import Oracle

logger = logging.getLogger(__name__)


class OracleEnsemble:
    """Combines *K* :class:`Oracle` instances into a vector-valued scorer.

    Each oracle's raw output is normalised to [0, 1] using running min/max
    statistics tracked per oracle.

    Parameters
    ----------
    oracles : sequence of Oracle
        The individual oracles to combine.
    """

    def __init__(self, oracles: Sequence[Oracle]) -> None:
        if not oracles:
            raise ValueError("OracleEnsemble requires at least one oracle.")
        self._oracles: list[Oracle] = list(oracles)
        self._k: int = len(self._oracles)

        # Per-oracle running min/max for normalisation.
        self._running_min: list[float] = [float("inf")] * self._k
        self._running_max: list[float] = [float("-inf")] * self._k

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def k(self) -> int:
        """Number of oracles in the ensemble."""
        return self._k

    @property
    def oracle_names(self) -> list[str]:
        """Ordered list of oracle names."""
        return [o.name() for o in self._oracles]

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def __call__(self, smiles: str) -> list[float]:
        """Score *smiles* with every oracle and return a normalised reward vector."""
        raw_scores = self._raw_scores(smiles)
        return self._normalise_vector(raw_scores)

    def batch_call(self, smiles_list: list[str]) -> list[list[float]]:
        """Score a batch, returning a list of reward vectors (one per SMILES)."""
        # Collect raw scores per oracle (transposed for efficient batch_call).
        raw_per_oracle: list[list[float]] = []
        for oracle in self._oracles:
            try:
                raw_per_oracle.append(oracle.batch_call(smiles_list))
            except Exception:
                logger.warning(
                    "Oracle %s failed on batch; filling with 0.0",
                    oracle.name(),
                    exc_info=True,
                )
                raw_per_oracle.append([0.0] * len(smiles_list))

        # Transpose to per-molecule vectors and normalise.
        results: list[list[float]] = []
        for mol_idx in range(len(smiles_list)):
            raw_vec = [raw_per_oracle[k][mol_idx] for k in range(self._k)]
            results.append(self._normalise_vector(raw_vec))
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _raw_scores(self, smiles: str) -> list[float]:
        """Get raw (un-normalised) scores from each oracle, handling failures."""
        scores: list[float] = []
        for oracle in self._oracles:
            try:
                scores.append(oracle(smiles))
            except Exception:
                logger.warning(
                    "Oracle %s failed for SMILES %s; returning 0.0",
                    oracle.name(),
                    smiles,
                    exc_info=True,
                )
                scores.append(0.0)
        return scores

    def _normalise_vector(self, raw: list[float]) -> list[float]:
        """Update running statistics and normalise each element to [0, 1]."""
        normalised: list[float] = []
        for k, val in enumerate(raw):
            if not math.isfinite(val):
                normalised.append(0.0)
                continue

            # Update running statistics.
            if val < self._running_min[k]:
                self._running_min[k] = val
            if val > self._running_max[k]:
                self._running_max[k] = val

            span = self._running_max[k] - self._running_min[k]
            if span < 1e-12:
                # All values seen so far are (nearly) identical.
                normalised.append(0.5)
            else:
                normalised.append(
                    max(0.0, min(1.0, (val - self._running_min[k]) / span))
                )
        return normalised
