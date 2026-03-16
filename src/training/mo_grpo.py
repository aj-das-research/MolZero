"""Multi-Objective Group Relative Policy Optimization (MO-GRPO).

Extends standard GRPO from scalar rewards to vector-valued rewards for
multi-objective molecular optimization. This is the core RL algorithm
used in MolZero's self-play training loop.

Key differences from scalar GRPO:
1. Advantage is binary (Pareto-dominates front or not), not continuous.
2. Group baseline is the fraction of Pareto-improving samples (S/G).
3. Task-Relative baselines (TRR++) are computed separately per task category.

The loss is the same clipped PPO-style objective::

    L = -E[min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)]

where A is computed via Pareto dominance for the solver, and PRTR for
the proposer.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import torch

from src.pareto.dominance import pareto_dominates
from src.pareto.front import ParetoFront

logger = logging.getLogger(__name__)


class MOGRPO:
    """Multi-Objective Group Relative Policy Optimization.

    Handles advantage computation and clipped policy gradient loss for
    both the solver (Pareto-dominance advantages) and proposer
    (task-relative normalized PRTR advantages).

    Args:
        clip_eps: Clipping epsilon for the PPO-style surrogate objective.
        kl_coeff: Coefficient for the KL divergence penalty term. Set to
            0 to disable the KL penalty.
    """

    def __init__(self, clip_eps: float = 0.2, kl_coeff: float = 0.01) -> None:
        self.clip_eps = clip_eps
        self.kl_coeff = kl_coeff

    # ------------------------------------------------------------------
    # Solver advantages
    # ------------------------------------------------------------------

    def compute_solver_advantages(
        self,
        reward_matrix: np.ndarray,
        pareto_fronts: dict[str, ParetoFront],
        directions: list[str],
        task_ids: list[str] | None = None,
    ) -> np.ndarray:
        """Compute binary Pareto-dominance advantages for solver samples.

        For each task *i* and candidate molecule *j*:

        * ``advantage[i, j] = 1.0`` if molecule *j* is non-dominated
          (would improve the Pareto front for task *i*);
        * ``advantage[i, j] = 0.0`` otherwise.

        A group baseline is then subtracted so that the advantages have
        approximately zero mean within each task group::

            advantage[i, j] -= mean_j(advantage[i, :])

        Args:
            reward_matrix: Objective values, shape ``(B, G, K)``.
            pareto_fronts: Current Pareto fronts keyed by task id.
            directions: Per-objective direction strings, length K.
            task_ids: Optional task identifiers of length B. Falls back
                to ``"__global__"`` when ``None``.

        Returns:
            Advantage array of shape ``(B, G)`` with zero-mean rows.
        """
        B, G, K = reward_matrix.shape
        raw_advantages = np.zeros((B, G), dtype=np.float64)

        for i in range(B):
            front_key = task_ids[i] if task_ids is not None else "__global__"
            front = pareto_fronts.get(front_key)

            if front is None or front.size == 0:
                # No front yet: every molecule is Pareto-improving.
                raw_advantages[i, :] = 1.0
                continue

            existing_points = front.get_front()
            for j in range(G):
                candidate = reward_matrix[i, j].tolist()
                dominated_by_existing = any(
                    pareto_dominates(ep, candidate, directions)
                    for ep in existing_points
                )
                if dominated_by_existing:
                    raw_advantages[i, j] = 0.0
                elif any(candidate == ep for ep in existing_points):
                    raw_advantages[i, j] = 0.0
                else:
                    raw_advantages[i, j] = 1.0

        # Subtract group baseline (mean within each task group).
        group_means = raw_advantages.mean(axis=1, keepdims=True)  # (B, 1)
        advantages = raw_advantages - group_means

        return advantages

    # ------------------------------------------------------------------
    # Proposer advantages
    # ------------------------------------------------------------------

    def compute_proposer_advantages(
        self,
        prtr_rewards: np.ndarray,
        task_categories: list[str],
    ) -> np.ndarray:
        """Compute Task-Relative normalized advantages (TRR++) for the proposer.

        For each task category *c*, the mean and standard deviation of
        PRTR rewards within that category are computed. Each task's
        advantage is then::

            advantage[i] = (prtr[i] - mu_c) / (sigma_c + eps)

        This ensures that tasks are compared only against similar tasks,
        preventing easy categories from dominating the gradient.

        Args:
            prtr_rewards: PRTR reward for each task, shape ``(B,)``.
            task_categories: Category label for each task, length B.

        Returns:
            Normalized advantage array of shape ``(B,)``.
        """
        B = len(prtr_rewards)
        if B == 0:
            return np.array([], dtype=np.float64)

        eps = 1e-8
        advantages = np.zeros(B, dtype=np.float64)

        # Group by category.
        category_indices: dict[str, list[int]] = defaultdict(list)
        for i, cat in enumerate(task_categories):
            category_indices[cat].append(i)

        for cat, indices in category_indices.items():
            cat_rewards = prtr_rewards[indices]
            mu_c = cat_rewards.mean()
            sigma_c = cat_rewards.std()
            for idx in indices:
                advantages[idx] = (prtr_rewards[idx] - mu_c) / (sigma_c + eps)

        return advantages

    # ------------------------------------------------------------------
    # Policy gradient loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        ref_log_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the clipped PPO-style policy gradient loss.

        The loss is::

            L = -E[min(r * A, clip(r, 1-eps, 1+eps) * A)]

        where ``r = exp(log_probs - old_log_probs)`` is the importance
        sampling ratio, and ``A`` is the advantage.

        An optional KL divergence penalty is added when *ref_log_probs*
        is provided::

            L += kl_coeff * E[exp(ref_log_probs) * (ref_log_probs - log_probs)]

        The approximate KL used is the unbiased estimator::

            KL_approx = E[(ratio - 1) - log(ratio)]

        where ``ratio = exp(log_probs - ref_log_probs)``.

        Args:
            log_probs: Log-probabilities under the current policy, shape ``(N,)``.
            old_log_probs: Log-probabilities under the behavior policy, shape ``(N,)``.
            advantages: Advantage estimates, shape ``(N,)``.
            ref_log_probs: Log-probabilities under the reference (SFT)
                policy for KL penalty. ``None`` disables the penalty.

        Returns:
            Scalar loss tensor.
        """
        # Importance sampling ratio.
        ratio = torch.exp(log_probs - old_log_probs)

        # Clipped surrogate objective.
        clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
        surr1 = ratio * advantages
        surr2 = clipped_ratio * advantages
        policy_loss = -torch.mean(torch.min(surr1, surr2))

        # Optional KL penalty against reference policy.
        kl_loss = torch.tensor(0.0, device=log_probs.device)
        if ref_log_probs is not None and self.kl_coeff > 0:
            # Approximate KL divergence: (ratio - 1) - log(ratio)
            kl_ratio = torch.exp(log_probs - ref_log_probs)
            approx_kl = (kl_ratio - 1.0) - torch.log(kl_ratio)
            kl_loss = self.kl_coeff * torch.mean(approx_kl)

        total_loss = policy_loss + kl_loss
        return total_loss

    # ------------------------------------------------------------------
    # Convenience: flatten advantages for loss computation
    # ------------------------------------------------------------------

    @staticmethod
    def flatten_advantages(
        advantages: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Flatten a ``(B, G)`` advantage matrix to ``(N,)`` for loss computation.

        Optionally masks out invalid samples (e.g., failed SMILES parses).

        Args:
            advantages: Shape ``(B, G)`` advantage matrix.
            valid_mask: Boolean mask of shape ``(B, G)``. Only entries
                where the mask is ``True`` are included.

        Returns:
            1-D ``torch.Tensor`` of valid advantages.
        """
        if valid_mask is not None:
            flat = advantages[valid_mask]
        else:
            flat = advantages.ravel()
        return torch.tensor(flat, dtype=torch.float32)
