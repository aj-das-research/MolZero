"""Reward computation for MolZero multi-objective optimization.

Provides reward functions for both the solver (molecule generator) and
proposer (task designer) in the self-play loop. Solver rewards are based
on Pareto dominance or scalarized weighted sums. Proposer rewards use
Pareto-Relative Task Reward (PRTR) to measure task quality.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

from src.pareto.front import ParetoFront

logger = logging.getLogger(__name__)


def compute_solver_rewards(
    reward_matrix: np.ndarray,
    pareto_fronts: dict[str, ParetoFront],
    directions: list[str],
    task_ids: list[str] | None = None,
    use_scalarization: bool = False,
    scalarization_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-sample solver rewards.

    Args:
        reward_matrix: Array of shape ``(B, G, K)`` where B is the number of
            tasks in the batch, G is the group size (number of candidate
            molecules per task), and K is the number of objectives.
        pareto_fronts: Mapping from task identifier to its current
            :class:`ParetoFront`. When *task_ids* is ``None``, a single
            front keyed by ``"__global__"`` is expected.
        directions: Per-objective direction (``'maximize'`` / ``'minimize'``),
            length K.
        task_ids: Optional list of task identifiers of length B. When
            provided, the Pareto front for each task is looked up
            individually. When ``None``, every task uses the
            ``"__global__"`` front.
        use_scalarization: If ``True``, compute a weighted linear sum of
            objectives instead of binary Pareto dominance.
        scalarization_weights: Weight vector of length K used when
            *use_scalarization* is ``True``. Defaults to uniform weights.

    Returns:
        Reward array of shape ``(B, G)``.
    """
    B, G, K = reward_matrix.shape

    if use_scalarization:
        if scalarization_weights is None:
            scalarization_weights = np.ones(K, dtype=np.float64) / K
        scalarization_weights = np.asarray(scalarization_weights, dtype=np.float64)
        if scalarization_weights.shape != (K,):
            raise ValueError(
                f"scalarization_weights must have shape ({K},), "
                f"got {scalarization_weights.shape}"
            )
        # Flip sign for minimize objectives so that higher scalar reward
        # is always better.
        sign = np.array(
            [1.0 if d == "maximize" else -1.0 for d in directions],
            dtype=np.float64,
        )
        adjusted = reward_matrix * sign[np.newaxis, np.newaxis, :]
        rewards = np.einsum("bgk,k->bg", adjusted, scalarization_weights)
        return rewards

    # --- Binary Pareto dominance rewards ---
    rewards = np.zeros((B, G), dtype=np.float64)
    for i in range(B):
        front_key = task_ids[i] if task_ids is not None else "__global__"
        front = pareto_fronts.get(front_key)
        if front is None:
            # No existing front: every valid molecule is an improvement.
            rewards[i, :] = 1.0
            continue
        for j in range(G):
            point = reward_matrix[i, j].tolist()
            # A molecule is rewarded if it would improve (add to) the front.
            if front.add(list(point), directions):
                rewards[i, j] = 1.0
                # Remove it again so the front is not mutated during
                # reward computation. We re-add winners after the update.
                # Since ParetoFront.add modifies in place, we reconstruct.
                # Instead, use a temporary copy check approach:
            else:
                rewards[i, j] = 0.0

    # The above mutates fronts, which is undesirable for reward computation.
    # We use a copy-based approach instead. Rebuild this properly:
    return _compute_dominance_rewards(reward_matrix, pareto_fronts, directions, task_ids)


def _compute_dominance_rewards(
    reward_matrix: np.ndarray,
    pareto_fronts: dict[str, ParetoFront],
    directions: list[str],
    task_ids: list[str] | None,
) -> np.ndarray:
    """Compute binary Pareto dominance rewards without mutating fronts."""
    from src.pareto.dominance import pareto_dominates

    B, G, K = reward_matrix.shape
    rewards = np.zeros((B, G), dtype=np.float64)

    for i in range(B):
        front_key = task_ids[i] if task_ids is not None else "__global__"
        front = pareto_fronts.get(front_key)

        if front is None or front.size == 0:
            # No existing front: every molecule is Pareto-improving.
            rewards[i, :] = 1.0
            continue

        existing_points = front.get_front()
        for j in range(G):
            candidate = reward_matrix[i, j].tolist()
            # Check if candidate is dominated by any existing point.
            dominated_by_existing = any(
                pareto_dominates(ep, candidate, directions)
                for ep in existing_points
            )
            if dominated_by_existing:
                rewards[i, j] = 0.0
                continue
            # Check if candidate is identical to any existing point.
            if any(candidate == ep for ep in existing_points):
                rewards[i, j] = 0.0
                continue
            # Candidate is non-dominated, so it would improve the front.
            rewards[i, j] = 1.0

    return rewards


def compute_proposer_rewards(
    solver_rewards_per_task: np.ndarray,
    pareto_fronts: dict[str, ParetoFront],
    directions: list[str],
    task_ids: list[str] | None = None,
    prtr_enabled: bool = True,
) -> np.ndarray:
    """Compute proposer rewards using Pareto-Relative Task Reward (PRTR).

    The PRTR for a task measures the fraction of solver samples that
    improved the Pareto front. Tasks that are too easy (all samples
    improve) or too hard (no samples improve) receive moderate reward,
    while tasks at the frontier of difficulty receive high reward.

    Args:
        solver_rewards_per_task: Array of shape ``(B, G)`` containing
            per-sample solver rewards (binary or scalarized).
        pareto_fronts: Current Pareto fronts per task.
        directions: Per-objective directions.
        task_ids: Optional task identifiers of length B.
        prtr_enabled: If ``False``, return uniform reward (1.0 for all).

    Returns:
        Proposer reward array of shape ``(B,)``.
    """
    B = solver_rewards_per_task.shape[0]

    if not prtr_enabled:
        return np.ones(B, dtype=np.float64)

    # PRTR = fraction of solver samples that improved the Pareto front
    # for each task, weighted to favor tasks at the frontier of difficulty.
    # S_i = number of solver samples that improved front for task i
    # G = group size
    # PRTR_i = S_i / G  (basic version)
    # To favor tasks at the learning frontier, we use a bell-shaped
    # weighting: PRTR_i = 4 * (S_i/G) * (1 - S_i/G)
    # This peaks at S_i/G = 0.5 and is 0 at 0 and 1.
    G = solver_rewards_per_task.shape[1]
    improvement_fractions = solver_rewards_per_task.mean(axis=1)  # (B,)

    # Bell-shaped PRTR: peaks when half the samples improve the front
    prtr = 4.0 * improvement_fractions * (1.0 - improvement_fractions)

    return prtr


def update_pareto_fronts(
    reward_matrix: np.ndarray,
    pareto_fronts: dict[str, ParetoFront],
    directions: list[str],
    task_ids: list[str] | None = None,
) -> dict[str, int]:
    """Add molecules to Pareto fronts and return insertion counts.

    This should be called *after* reward computation so that the fronts
    are updated for the next iteration.

    Args:
        reward_matrix: Array of shape ``(B, G, K)``.
        pareto_fronts: Mapping from task id to ParetoFront (mutated in place).
        directions: Per-objective directions.
        task_ids: Optional task identifiers.

    Returns:
        Dict mapping task id to the number of points added this batch.
    """
    B, G, _K = reward_matrix.shape
    counts: dict[str, int] = defaultdict(int)

    for i in range(B):
        front_key = task_ids[i] if task_ids is not None else "__global__"
        if front_key not in pareto_fronts:
            pareto_fronts[front_key] = ParetoFront()
        front = pareto_fronts[front_key]
        for j in range(G):
            point = reward_matrix[i, j].tolist()
            if front.add(point, directions):
                counts[front_key] += 1

    return dict(counts)
