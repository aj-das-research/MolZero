"""PMO (Practical Molecular Optimization) benchmark evaluator."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import numpy as np
import torch

from ..molecules.smiles_utils import canonicalize, is_valid
from ..prompts.solver import format_solver_prompt, parse_solver_answer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PMO task definitions (the 23 standard tasks)
# ---------------------------------------------------------------------------

PMO_TASK_NAMES: list[str] = [
    "albuterol_similarity",
    "amlodipine_mpo",
    "celecoxib_rediscovery",
    "deco_hop",
    "drd2",
    "fexofenadine_mpo",
    "gsk3b",
    "isomers_c7h8n2o2",
    "isomers_c9h10n2o2pf2cl",
    "jnk3",
    "median1",
    "median2",
    "mestranol_similarity",
    "osimertinib_mpo",
    "perindopril_mpo",
    "qed",
    "ranolazine_mpo",
    "scaffold_hop",
    "sitagliptin_mpo",
    "thiothixene_rediscovery",
    "troglitazone_rediscovery",
    "valsartan_smarts",
    "zaleplon_mpo",
]

_ORACLE_BUDGET = 10_000


def _try_import_pmo() -> Any:
    """Attempt to import the ``tdc`` package for PMO oracle functions.

    Returns the ``tdc.Oracle`` class or ``None`` if unavailable.
    """
    try:
        from tdc import Oracle as TDCOracle  # type: ignore[import-untyped]

        return TDCOracle
    except ImportError:
        logger.warning(
            "TDC (Therapeutics Data Commons) is not installed. "
            "Install with: pip install PyTDC. PMO evaluation will be skipped."
        )
        return None


class PMOEvaluator:
    """Evaluator for the Practical Molecular Optimization benchmark.

    For each of 23 tasks:
    1. Initialize the PMO oracle function
    2. Use the trained MolZero model as the optimizer
    3. Track top-1, top-10, top-100 scores and AUC over oracle calls

    Reports: AUC Top-10 (the primary PMO metric), per-task scores.
    Budget: 10,000 oracle calls per task.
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
        self.budget = config.get("oracle_budget", _ORACLE_BUDGET)
        self.batch_size = config.get("batch_size", 32)
        self.task_names = config.get("pmo_tasks", PMO_TASK_NAMES)
        self.TDCOracle = _try_import_pmo()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, checkpoint_path: str) -> dict[str, Any]:
        """Run the full PMO benchmark.

        Args:
            checkpoint_path: Path to the model checkpoint to load before
                evaluation.  If ``None``, uses the model already in memory.

        Returns:
            Dictionary containing per-task results and aggregate AUC Top-10.
        """
        if self.TDCOracle is None:
            return {"error": "TDC not installed; PMO evaluation skipped."}

        if checkpoint_path is not None:
            state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state.get("model_state_dict", state))
            logger.info("Loaded checkpoint from %s", checkpoint_path)

        self.model.to(self.device)
        self.model.eval()

        results: dict[str, Any] = {}
        auc_top10_values: list[float] = []

        for task_name in self.task_names:
            logger.info("PMO task: %s", task_name)
            try:
                oracle = self.TDCOracle(name=task_name)
                task_result = self._run_single_task(task_name, oracle)
                results[task_name] = task_result
                auc_top10_values.append(task_result["auc_top10"])
            except Exception:
                logger.exception("Failed on PMO task %s", task_name)
                results[task_name] = {"error": f"Task {task_name} failed."}

        results["aggregate"] = {
            "mean_auc_top10": float(np.mean(auc_top10_values)) if auc_top10_values else 0.0,
            "n_tasks_completed": len(auc_top10_values),
            "n_tasks_total": len(self.task_names),
        }
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_single_task(
        self, task_name: str, oracle_func: Any
    ) -> dict[str, Any]:
        """Run optimization for a single PMO task.

        Args:
            task_name: Name of the PMO task.
            oracle_func: Callable TDC Oracle object.

        Returns:
            Dict with top-1, top-10, top-100, AUC top-10, and metadata.
        """
        all_scores: list[float] = []
        all_smiles: list[str] = []
        seen: set[str] = set()
        n_calls = 0
        top_k_history: list[float] = []  # top-10 avg at each call checkpoint

        start_time = time.time()

        while n_calls < self.budget:
            batch_smiles = self._generate_batch(task_name, seen)
            for smi in batch_smiles:
                if n_calls >= self.budget:
                    break
                canonical = canonicalize(smi)
                if canonical is None or canonical in seen:
                    continue
                seen.add(canonical)
                score = float(oracle_func(canonical))
                all_scores.append(score)
                all_smiles.append(canonical)
                n_calls += 1

                # Record top-10 average every 100 calls for AUC
                if n_calls % 100 == 0:
                    top10 = sorted(all_scores, reverse=True)[:10]
                    top_k_history.append(float(np.mean(top10)))

        elapsed = time.time() - start_time
        sorted_scores = sorted(all_scores, reverse=True)

        # AUC Top-10: area under the top-10-average curve, normalized
        auc_top10 = float(np.mean(top_k_history)) if top_k_history else 0.0

        return {
            "top1": sorted_scores[0] if sorted_scores else 0.0,
            "top10": float(np.mean(sorted_scores[:10])) if len(sorted_scores) >= 10 else float(np.mean(sorted_scores)) if sorted_scores else 0.0,
            "top100": float(np.mean(sorted_scores[:100])) if len(sorted_scores) >= 100 else float(np.mean(sorted_scores)) if sorted_scores else 0.0,
            "auc_top10": auc_top10,
            "n_oracle_calls": n_calls,
            "n_unique_molecules": len(seen),
            "elapsed_seconds": elapsed,
        }

    @torch.no_grad()
    def _generate_batch(
        self, task_name: str, seen: set[str]
    ) -> list[str]:
        """Generate a batch of candidate SMILES for the given task.

        Uses the solver prompt format and the loaded model to produce
        molecules via greedy/sampling decoding.
        """
        property_targets = {"score": [0.8, 1.0]}
        system_prompt, user_prompt = format_solver_prompt(
            target_name=task_name,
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
