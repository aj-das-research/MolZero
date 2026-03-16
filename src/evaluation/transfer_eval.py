"""Cross-target transfer evaluation for MolZero."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import torch

from ..molecules.smiles_utils import canonicalize, is_valid
from ..prompts.solver import format_solver_prompt, parse_solver_answer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Target splits
# ---------------------------------------------------------------------------

TRAIN_TARGETS: list[str] = [
    "DRD2",
    "GSK3B",
    "JNK3",
    "ACE",
    "EGFR",
    "BACE1",
    "HDAC2",
    "ESR1",
]

TEST_TARGETS: list[str] = [
    "CDK2",
    "ABL1",
    "PARP1",
    "DRD3",
]

_DEFAULT_ORACLE_BUDGET = 1_000


class TransferEvaluator:
    """Cross-target transfer evaluation: test on held-out targets.

    Train on: DRD2, GSK3B, JNK3, ACE, EGFR, BACE1, HDAC2, ESR1
    Test on: CDK2, ABL1, PARP1, DRD3

    Metrics: best docking score within 1,000 oracle calls per target.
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
        self.budget = config.get("transfer_oracle_budget", _DEFAULT_ORACLE_BUDGET)
        self.batch_size = config.get("batch_size", 16)
        self.test_targets = config.get("test_targets", TEST_TARGETS)
        self.oracle_factory = config.get("oracle_factory")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, checkpoint_path: str) -> dict[str, Any]:
        """Run cross-target transfer evaluation.

        Args:
            checkpoint_path: Path to the model checkpoint.

        Returns:
            Dictionary with per-target best scores and summary statistics.
        """
        if checkpoint_path is not None:
            state = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )
            self.model.load_state_dict(state.get("model_state_dict", state))
            logger.info("Loaded checkpoint from %s", checkpoint_path)

        self.model.to(self.device)
        self.model.eval()

        results: dict[str, Any] = {}
        best_scores: list[float] = []

        for target in self.test_targets:
            logger.info("Transfer evaluation: target=%s", target)
            try:
                oracle = self._get_oracle(target)
                target_result = self._run_target(target, oracle)
                results[target] = target_result
                best_scores.append(target_result["best_score"])
            except Exception:
                logger.exception("Transfer eval failed for target %s", target)
                results[target] = {"error": f"Failed for {target}"}

        results["summary"] = {
            "mean_best_score": float(np.mean(best_scores)) if best_scores else 0.0,
            "median_best_score": float(np.median(best_scores)) if best_scores else 0.0,
            "n_targets_completed": len(best_scores),
            "n_targets_total": len(self.test_targets),
            "train_targets": TRAIN_TARGETS,
            "test_targets": self.test_targets,
        }
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_oracle(self, target_name: str) -> Any:
        """Retrieve the docking oracle for *target_name*.

        Uses the ``oracle_factory`` callable from config if provided,
        otherwise attempts to construct a docking oracle from the
        ``src.oracles.docking`` module.
        """
        if self.oracle_factory is not None:
            return self.oracle_factory(target_name)

        try:
            from ..oracles.docking import DockingOracle

            return DockingOracle(target_name=target_name, config=self.config)
        except (ImportError, Exception) as exc:
            raise RuntimeError(
                f"No oracle available for target {target_name}. "
                "Either provide an 'oracle_factory' in config or ensure "
                "the DockingOracle is properly configured."
            ) from exc

    def _run_target(self, target_name: str, oracle: Any) -> dict[str, Any]:
        """Optimize for a single test target within the oracle budget."""
        all_scores: list[float] = []
        all_smiles: list[str] = []
        seen: set[str] = set()
        n_calls = 0
        start_time = time.time()

        while n_calls < self.budget:
            batch_smiles = self._generate_batch(target_name, seen)
            for smi in batch_smiles:
                if n_calls >= self.budget:
                    break
                canonical = canonicalize(smi)
                if canonical is None or canonical in seen:
                    continue
                seen.add(canonical)

                if callable(oracle):
                    score = float(oracle(canonical))
                else:
                    score = float(oracle.score(canonical))
                all_scores.append(score)
                all_smiles.append(canonical)
                n_calls += 1

        elapsed = time.time() - start_time
        sorted_scores = sorted(all_scores, reverse=True)

        return {
            "best_score": sorted_scores[0] if sorted_scores else 0.0,
            "top5_mean": float(np.mean(sorted_scores[:5])) if len(sorted_scores) >= 5 else float(np.mean(sorted_scores)) if sorted_scores else 0.0,
            "top10_mean": float(np.mean(sorted_scores[:10])) if len(sorted_scores) >= 10 else float(np.mean(sorted_scores)) if sorted_scores else 0.0,
            "n_oracle_calls": n_calls,
            "n_unique_molecules": len(seen),
            "elapsed_seconds": elapsed,
        }

    @torch.no_grad()
    def _generate_batch(
        self, target_name: str, seen: set[str]
    ) -> list[str]:
        """Generate a batch of candidate SMILES for the target."""
        property_targets = {"docking_score": [-12.0, -6.0], "qed": [0.5, 1.0]}
        system_prompt, user_prompt = format_solver_prompt(
            target_name=target_name,
            property_targets=property_targets,
            scaffold_smiles=None,
        )
        prompt = f"{system_prompt}\n\n{user_prompt}"

        generated: list[str] = []
        for _ in range(self.batch_size):
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024,
            ).to(self.device)

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
            )
            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = parse_solver_answer(decoded)
            if answer and is_valid(answer) and answer not in seen:
                generated.append(answer)

        return generated
