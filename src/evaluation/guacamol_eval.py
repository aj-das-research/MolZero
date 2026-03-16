"""GuacaMol benchmark evaluator for goal-directed and distribution learning."""

from __future__ import annotations

import logging
from typing import Any

import torch

from ..molecules.smiles_utils import canonicalize, is_valid
from ..prompts.solver import format_solver_prompt, parse_solver_answer

logger = logging.getLogger(__name__)


def _try_import_guacamol() -> tuple[Any, ...] | None:
    """Attempt to import guacamol benchmark components.

    Returns a tuple of (GoalDirectedBenchmark, DistributionLearningBenchmark,
    GoalDirectedGenerator, DistributionMatchingGenerator) or ``None``.
    """
    try:
        from guacamol.goal_directed_benchmark import (  # type: ignore[import-untyped]
            GoalDirectedBenchmark,
        )
        from guacamol.distribution_learning_benchmark import (  # type: ignore[import-untyped]
            DistributionLearningBenchmark,
        )
        from guacamol.goal_directed_generator import (  # type: ignore[import-untyped]
            GoalDirectedGenerator,
        )
        from guacamol.distribution_matching_generator import (  # type: ignore[import-untyped]
            DistributionMatchingGenerator,
        )

        return (
            GoalDirectedBenchmark,
            DistributionLearningBenchmark,
            GoalDirectedGenerator,
            DistributionMatchingGenerator,
        )
    except ImportError:
        logger.warning(
            "guacamol is not installed. Install with: pip install guacamol. "
            "GuacaMol evaluation will be skipped."
        )
        return None


class _MolZeroGoalDirectedGenerator:
    """Adapter wrapping MolZero as a GuacaMol GoalDirectedGenerator."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: torch.device,
        config: dict[str, Any],
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.n_samples = config.get("n_samples_per_step", 64)
        self.max_iterations = config.get("max_goal_iterations", 200)

    @torch.no_grad()
    def generate_optimized_molecules(
        self,
        scoring_function: Any,
        number_molecules: int,
        starting_population: list[str] | None = None,
    ) -> list[str]:
        """Generate molecules optimized for the given scoring function."""
        all_molecules: dict[str, float] = {}

        for _iteration in range(self.max_iterations):
            if len(all_molecules) >= number_molecules * 5:
                break

            smiles_batch = self._sample_molecules(self.n_samples)
            for smi in smiles_batch:
                canonical = canonicalize(smi)
                if canonical and canonical not in all_molecules:
                    score = scoring_function.score(canonical)
                    all_molecules[canonical] = score

        # Return top-k by score
        sorted_mols = sorted(all_molecules.items(), key=lambda x: x[1], reverse=True)
        return [smi for smi, _ in sorted_mols[:number_molecules]]

    def _sample_molecules(self, n: int) -> list[str]:
        """Sample *n* molecules from the model."""
        results: list[str] = []
        prompt = "Generate a valid drug-like molecule as a SMILES string.\n<answer>"

        for _ in range(n):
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
                temperature=0.8,
                top_p=0.95,
            )
            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = parse_solver_answer(decoded)
            if answer and is_valid(answer):
                results.append(answer)

        return results


class _MolZeroDistributionGenerator:
    """Adapter wrapping MolZero as a GuacaMol DistributionMatchingGenerator."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: torch.device,
        config: dict[str, Any],
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    @torch.no_grad()
    def generate(self, number_samples: int) -> list[str]:
        """Generate *number_samples* molecules for distribution matching."""
        results: list[str] = []
        prompt = "Generate a valid drug-like molecule as a SMILES string.\n<answer>"
        attempts = 0
        max_attempts = number_samples * 3

        while len(results) < number_samples and attempts < max_attempts:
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
            )
            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = parse_solver_answer(decoded)
            if answer and is_valid(answer):
                results.append(answer)

        return results


class GuacaMolEvaluator:
    """GuacaMol goal-directed and distribution-learning evaluation.

    Uses the ``guacamol`` library's benchmark suite to score the model on
    the standard 20 goal-directed tasks and 5 distribution-learning metrics.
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
        self._guacamol = _try_import_guacamol()

    def evaluate(self, checkpoint_path: str) -> dict[str, Any]:
        """Run the full GuacaMol benchmark suite.

        Args:
            checkpoint_path: Path to the model checkpoint to load.

        Returns:
            Dictionary with goal-directed and distribution-learning results.
        """
        if self._guacamol is None:
            return {"error": "guacamol not installed; evaluation skipped."}

        (
            GoalDirectedBenchmark,
            DistributionLearningBenchmark,
            _GoalDirectedGen,
            _DistMatchGen,
        ) = self._guacamol

        if checkpoint_path is not None:
            state = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )
            self.model.load_state_dict(state.get("model_state_dict", state))
            logger.info("Loaded checkpoint from %s", checkpoint_path)

        self.model.to(self.device)
        self.model.eval()

        results: dict[str, Any] = {}

        # --- Goal-directed evaluation ---
        try:
            gd_generator = _MolZeroGoalDirectedGenerator(
                self.model, self.tokenizer, self.device, self.config
            )
            benchmarks = GoalDirectedBenchmark.from_v1()
            gd_results = []
            for benchmark in benchmarks:
                try:
                    result = benchmark.assess_model(gd_generator)
                    gd_results.append(
                        {"name": benchmark.name, "score": result.score}
                    )
                except Exception:
                    logger.exception("Goal-directed benchmark %s failed", benchmark.name)
                    gd_results.append(
                        {"name": benchmark.name, "score": 0.0, "error": "failed"}
                    )
            results["goal_directed"] = {
                "tasks": gd_results,
                "mean_score": float(
                    sum(r["score"] for r in gd_results) / max(len(gd_results), 1)
                ),
            }
        except Exception:
            logger.exception("Goal-directed evaluation failed")
            results["goal_directed"] = {"error": "evaluation failed"}

        # --- Distribution-learning evaluation ---
        try:
            dl_generator = _MolZeroDistributionGenerator(
                self.model, self.tokenizer, self.device, self.config
            )
            dl_benchmarks = DistributionLearningBenchmark.from_v1()
            dl_results = []
            for benchmark in dl_benchmarks:
                try:
                    result = benchmark.assess_model(dl_generator)
                    dl_results.append(
                        {"name": benchmark.name, "score": result.score}
                    )
                except Exception:
                    logger.exception(
                        "Distribution benchmark %s failed", benchmark.name
                    )
                    dl_results.append(
                        {"name": benchmark.name, "score": 0.0, "error": "failed"}
                    )
            results["distribution_learning"] = {
                "tasks": dl_results,
                "mean_score": float(
                    sum(r["score"] for r in dl_results) / max(len(dl_results), 1)
                ),
            }
        except Exception:
            logger.exception("Distribution-learning evaluation failed")
            results["distribution_learning"] = {"error": "evaluation failed"}

        return results
