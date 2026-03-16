"""MOSES benchmark evaluator for molecular generation quality."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

from ..molecules.smiles_utils import canonicalize, is_valid
from ..prompts.solver import parse_solver_answer

logger = logging.getLogger(__name__)


def _try_import_moses() -> Any:
    """Attempt to import the ``moses`` metrics package.

    Returns the ``moses.metrics`` module or ``None``.
    """
    try:
        from moses import metrics as moses_metrics  # type: ignore[import-untyped]

        return moses_metrics
    except ImportError:
        logger.warning(
            "MOSES is not installed. Install with: pip install molsets. "
            "MOSES evaluation will use built-in fallback metrics."
        )
        return None


def _try_import_fcd() -> Any:
    """Attempt to import the FCD (Frechet ChemNet Distance) package."""
    try:
        from fcd import get_fcd  # type: ignore[import-untyped]

        return get_fcd
    except ImportError:
        logger.debug("FCD package not available; FCD metric will be skipped.")
        return None


class MOSESEvaluator:
    """MOSES distributional metrics: validity, uniqueness, novelty, FCD, SNN.

    Generates N molecules from the model and computes standard distributional
    quality metrics against a reference set (typically the MOSES test set or
    a custom reference).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: torch.device | str,
        config: dict[str, Any],
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device) if isinstance(device, str) else device
        self.config = config
        self.moses_metrics = _try_import_moses()
        self.reference_smiles: list[str] | None = config.get("reference_smiles")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        checkpoint_path: str,
        n_molecules: int = 10_000,
    ) -> dict[str, Any]:
        """Generate molecules and compute MOSES metrics.

        Args:
            checkpoint_path: Path to the model checkpoint to load.
            n_molecules: Number of molecules to generate for evaluation.

        Returns:
            Dictionary mapping metric names to values.
        """
        if checkpoint_path is not None:
            state = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )
            self.model.load_state_dict(state.get("model_state_dict", state))
            logger.info("Loaded checkpoint from %s", checkpoint_path)

        self.model.to(self.device)
        self.model.eval()

        generated = self._generate_molecules(n_molecules)
        logger.info(
            "Generated %d molecules (requested %d)", len(generated), n_molecules
        )

        if self.moses_metrics is not None:
            return self._compute_moses_metrics(generated)
        return self._compute_fallback_metrics(generated)

    # ------------------------------------------------------------------
    # Molecule generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _generate_molecules(self, n: int) -> list[str]:
        """Generate *n* molecules via the model."""
        results: list[str] = []
        prompt = "Generate a valid drug-like molecule as a SMILES string.\n<answer>"
        max_attempts = n * 3
        attempts = 0
        batch_size = self.config.get("generation_batch_size", 1)

        while len(results) < n and attempts < max_attempts:
            attempts += 1
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.device)

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=1.0,
                num_return_sequences=min(batch_size, n - len(results)),
            )
            for seq in outputs:
                decoded = self.tokenizer.decode(seq, skip_special_tokens=True)
                answer = parse_solver_answer(decoded)
                if answer and is_valid(answer):
                    canon = canonicalize(answer)
                    if canon:
                        results.append(canon)

            if attempts % 500 == 0:
                logger.info(
                    "Generation progress: %d / %d (attempts: %d)",
                    len(results),
                    n,
                    attempts,
                )

        return results

    # ------------------------------------------------------------------
    # Metrics computation
    # ------------------------------------------------------------------

    def _compute_moses_metrics(self, generated: list[str]) -> dict[str, Any]:
        """Compute metrics using the ``moses`` library."""
        assert self.moses_metrics is not None

        try:
            metrics = self.moses_metrics.get_all_metrics(
                gen=generated,
                test=self.reference_smiles,
                k=1000,
            )
            return {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in metrics.items()}
        except Exception:
            logger.exception("moses.get_all_metrics failed; using fallback")
            return self._compute_fallback_metrics(generated)

    def _compute_fallback_metrics(self, generated: list[str]) -> dict[str, Any]:
        """Compute basic distributional metrics without the ``moses`` package."""
        total = len(generated)
        if total == 0:
            return {
                "validity": 0.0,
                "uniqueness": 0.0,
                "novelty": 0.0,
                "n_generated": 0,
            }

        # Validity: all generated have already been filtered, but re-check
        valid = [s for s in generated if is_valid(s)]
        validity = len(valid) / total

        # Uniqueness among valid
        unique = set(valid)
        uniqueness = len(unique) / max(len(valid), 1)

        # Novelty: fraction of unique molecules not in the reference set
        if self.reference_smiles:
            ref_set = set(self.reference_smiles)
            novel = [s for s in unique if s not in ref_set]
            novelty = len(novel) / max(len(unique), 1)
        else:
            novelty = float("nan")

        # Internal diversity (Tanimoto on Morgan fingerprints)
        internal_div = self._internal_diversity(list(unique)[:1000])

        return {
            "validity": validity,
            "uniqueness": uniqueness,
            "novelty": novelty,
            "internal_diversity": internal_div,
            "n_generated": total,
            "n_valid": len(valid),
            "n_unique": len(unique),
        }

    @staticmethod
    def _internal_diversity(smiles_list: list[str]) -> float:
        """Compute average pairwise Tanimoto distance for internal diversity."""
        if len(smiles_list) < 2:
            return 0.0

        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            from rdkit import DataStructs

            fps = []
            for smi in smiles_list:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))

            if len(fps) < 2:
                return 0.0

            # Sample pairs for efficiency
            n_pairs = min(len(fps) * (len(fps) - 1) // 2, 10_000)
            rng = np.random.default_rng(42)
            indices = rng.choice(len(fps), size=(n_pairs, 2), replace=True)
            sims = []
            for i, j in indices:
                if i != j:
                    sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))

            return 1.0 - float(np.mean(sims)) if sims else 0.0
        except ImportError:
            logger.debug("RDKit not available for internal diversity")
            return float("nan")
