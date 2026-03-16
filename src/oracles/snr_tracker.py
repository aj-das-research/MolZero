"""Signal-to-noise ratio tracker for multi-objective oracle ensembles."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class SNRTracker:
    """Tracks per-oracle SNR, cross-oracle correlation, and composite SNR.

    At each iteration the caller provides a batch of reward vectors.  The
    tracker computes per-oracle advantage signals relative to a running
    baseline, derives per-oracle SNR, pairwise correlations, and a composite
    ``SNR_eff`` that accounts for redundancy among objectives.

    Parameters
    ----------
    oracle_names : sequence of str
        Ordered names matching the columns of the reward matrix.
    log_path : str or Path or None
        Path to a JSONL file where per-iteration statistics are appended.
        ``None`` disables file logging.
    baseline_momentum : float
        Exponential moving average coefficient for the per-oracle baseline.
        0.0 = no smoothing (per-batch mean), 1.0 = never update.
    """

    def __init__(
        self,
        oracle_names: Sequence[str],
        log_path: str | Path | None = "snr_log.jsonl",
        baseline_momentum: float = 0.9,
    ) -> None:
        self._oracle_names: list[str] = list(oracle_names)
        self._k: int = len(self._oracle_names)
        if self._k == 0:
            raise ValueError("SNRTracker requires at least one oracle.")

        self._log_path: Optional[Path] = Path(log_path) if log_path else None
        self._momentum: float = baseline_momentum

        # Running per-oracle baseline (EMA of mean reward).
        self._baselines: np.ndarray = np.zeros(self._k, dtype=np.float64)
        self._initialised: bool = False

        # History of per-iteration SNR values.
        self._snr_history: list[list[float]] = []
        # Latest correlation matrix.
        self._corr_matrix: np.ndarray = np.eye(self._k, dtype=np.float64)
        # Latest composite SNR.
        self._latest_snr_eff: float = 0.0
        # Iteration counter.
        self._iteration: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, reward_matrix: np.ndarray | list[list[float]]) -> dict:
        """Record a batch of reward vectors and compute SNR statistics.

        Parameters
        ----------
        reward_matrix : array-like of shape ``(N, K)``
            Each row is a reward vector for one molecule; columns correspond
            to ``oracle_names``.

        Returns
        -------
        dict
            Keys: ``iteration``, ``snr_per_oracle`` (dict name->float),
            ``correlation_matrix`` (list of lists), ``snr_eff`` (float).
        """
        R = np.asarray(reward_matrix, dtype=np.float64)
        if R.ndim == 1:
            R = R.reshape(1, -1)
        if R.shape[1] != self._k:
            raise ValueError(
                f"Expected {self._k} columns, got {R.shape[1]}."
            )

        n = R.shape[0]
        batch_means = R.mean(axis=0)

        # Update baselines.
        if not self._initialised:
            self._baselines = batch_means.copy()
            self._initialised = True
        else:
            self._baselines = (
                self._momentum * self._baselines
                + (1.0 - self._momentum) * batch_means
            )

        # Per-oracle advantage signals.
        advantages = R - self._baselines  # (N, K)

        # Per-oracle SNR_k = |mean(a_k)| / std(a_k).
        snr_per_oracle = np.zeros(self._k, dtype=np.float64)
        for k in range(self._k):
            a_k = advantages[:, k]
            std_k = float(np.std(a_k, ddof=0))
            mean_k = float(np.mean(a_k))
            if std_k > 1e-12 and n > 1:
                snr_per_oracle[k] = abs(mean_k) / std_k
            else:
                snr_per_oracle[k] = 0.0

        # Cross-oracle correlation matrix.
        corr = self._compute_correlation(advantages)
        self._corr_matrix = corr

        # Composite SNR_eff^2 = sum(SNR_i^2) - sum_{i!=j}(rho_ij * SNR_i * SNR_j).
        snr_eff_sq = 0.0
        for i in range(self._k):
            snr_eff_sq += snr_per_oracle[i] ** 2
        for i in range(self._k):
            for j in range(self._k):
                if i != j:
                    snr_eff_sq -= corr[i, j] * snr_per_oracle[i] * snr_per_oracle[j]

        snr_eff = math.sqrt(max(0.0, snr_eff_sq))
        self._latest_snr_eff = snr_eff

        snr_list = snr_per_oracle.tolist()
        self._snr_history.append(snr_list)
        self._iteration += 1

        record = {
            "iteration": self._iteration,
            "snr_per_oracle": {
                name: snr_list[k] for k, name in enumerate(self._oracle_names)
            },
            "correlation_matrix": corr.tolist(),
            "snr_eff": snr_eff,
        }

        self._log(record)
        return record

    def get_correlation_matrix(self) -> np.ndarray:
        """Return the latest cross-oracle correlation matrix (K x K)."""
        return self._corr_matrix.copy()

    def get_snr_history(self) -> list[list[float]]:
        """Return the full history of per-oracle SNR values.

        Returns a list of length ``T`` (number of ``update`` calls), each
        element being a list of ``K`` floats.
        """
        return [row[:] for row in self._snr_history]

    def get_latest_snr_eff(self) -> float:
        """Return the most recent composite SNR_eff."""
        return self._latest_snr_eff

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_correlation(advantages: np.ndarray) -> np.ndarray:
        """Compute the Pearson correlation matrix for K advantage signals."""
        k = advantages.shape[1]
        if advantages.shape[0] < 2:
            return np.eye(k, dtype=np.float64)

        # np.corrcoef expects variables in rows.
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(advantages, rowvar=False)

        # Replace NaN (constant columns) with 0 on off-diagonal, 1 on diagonal.
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        return corr

    def _log(self, record: dict) -> None:
        """Append a JSON record to the log file."""
        if self._log_path is None:
            return
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._log_path, "a") as f:
                f.write(json.dumps(record, default=_json_default) + "\n")
        except Exception:
            logger.warning("Failed to write SNR log to %s", self._log_path, exc_info=True)


def _json_default(obj: object) -> object:
    """JSON serialiser fallback for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
