"""ADMET property oracle wrapping PyTDC predictions."""

from __future__ import annotations

import logging
import math
from typing import Optional

from rdkit import Chem

from src.oracles.base import Oracle

logger = logging.getLogger(__name__)

# Default supported ADMET endpoints and their typical raw-score ranges
# used to seed the running normaliser so early predictions are reasonable.
_DEFAULT_RANGES: dict[str, tuple[float, float]] = {
    "herg": (-10.0, -3.0),
    "caco2": (-8.0, -4.0),
    "cyp3a4": (0.0, 1.0),
    "clearance": (0.0, 200.0),
}


def _sigmoid(x: float) -> float:
    """Numerically-stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


class ADMETOracle(Oracle):
    """ADMET property predictor backed by PyTDC.

    Parameters
    ----------
    model_name : str
        TDC Oracle name, e.g. ``'hERG'``, ``'Caco2_Wang'``,
        ``'CYP3A4_Veith'``, ``'Clearance_Microsome_AZ'``.
    normalize : str
        Normalisation strategy: ``'sigmoid'`` or ``'minmax'``.
    direction : str
        ``'maximize'`` or ``'minimize'``.
    """

    def __init__(
        self,
        model_name: str,
        normalize: str = "minmax",
        direction: str = "maximize",
    ) -> None:
        self._model_name = model_name
        self._normalize = normalize
        self._direction = direction

        # Lazy-load the TDC Oracle to avoid import overhead at module level.
        self._tdc_oracle: Optional[object] = None

        # Running min/max for minmax normalisation.
        key = model_name.lower().split("_")[0]
        lo, hi = _DEFAULT_RANGES.get(key, (0.0, 1.0))
        self._running_min: float = lo
        self._running_max: float = hi

    # ------------------------------------------------------------------
    # Lazy TDC initialisation
    # ------------------------------------------------------------------

    def _get_tdc_oracle(self) -> object:
        if self._tdc_oracle is None:
            from tdc import Oracle as TDCOracle  # type: ignore[import-untyped]

            self._tdc_oracle = TDCOracle(name=self._model_name)
        return self._tdc_oracle

    # ------------------------------------------------------------------
    # Oracle interface
    # ------------------------------------------------------------------

    def __call__(self, smiles: str) -> float:
        if not smiles or not isinstance(smiles, str):
            return 0.0
        try:
            mol = Chem.MolFromSmiles(smiles, sanitize=True)
            if mol is None:
                return 0.0
        except Exception:
            return 0.0

        try:
            tdc = self._get_tdc_oracle()
            raw: float = float(tdc(smiles))  # type: ignore[operator]
        except Exception:
            logger.debug(
                "TDC prediction failed for %s with model %s",
                smiles,
                self._model_name,
                exc_info=True,
            )
            return 0.0

        return self._normalise(raw)

    def name(self) -> str:
        return f"admet_{self._model_name}"

    @property
    def direction(self) -> str:
        return self._direction

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    def _normalise(self, raw: float) -> float:
        """Normalise a raw TDC score to [0, 1]."""
        if not math.isfinite(raw):
            return 0.0

        if self._normalize == "sigmoid":
            return _sigmoid(raw)

        # Running min/max normalisation.
        if raw < self._running_min:
            self._running_min = raw
        if raw > self._running_max:
            self._running_max = raw

        span = self._running_max - self._running_min
        if span < 1e-12:
            return 0.5
        return max(0.0, min(1.0, (raw - self._running_min) / span))
