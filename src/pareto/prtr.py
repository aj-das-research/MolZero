"""Pareto-Relative Task Reward (PRTR) for reinforcement learning.

The PRTR signal encourages the solver to produce rollouts that expand
the Pareto front without collapsing to a single region of objective
space.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .dominance import pareto_dominates

if TYPE_CHECKING:
    from .front import ParetoFront


def compute_prtr(
    solver_rewards: list[list[float]],
    current_front: "ParetoFront",
    directions: list[str],
) -> float:
    """Compute the Pareto-Relative Task Reward.

    The PRTR is defined as::

        prtr = 4 * (S / G) * (1 - S / G)

    where *G* is the total number of solver rollouts and *S* is the
    number of rollouts whose objective vector Pareto-dominates **at
    least one** point on the current front (or would be added to an
    empty front, i.e. is non-dominated by the front).

    The function is maximised when exactly half the rollouts improve
    upon the front (``S / G = 0.5  =>  PRTR = 1``), and equals zero
    when no rollout improves (``S = 0``) or every rollout improves
    (``S = G``).  This encourages the curriculum / task proposer to
    set challenges at the frontier of the solver's current ability.

    Args:
        solver_rewards: ``G`` objective vectors from solver rollouts.
        current_front: The current :class:`~.front.ParetoFront`.
        directions: Per-objective direction (``'maximize'`` / ``'minimize'``).

    Returns:
        PRTR value in ``[0, 1]``.  Returns ``0.0`` when there are no
        rollouts.
    """
    g = len(solver_rewards)
    if g == 0:
        return 0.0

    front_points = current_front.get_front()

    # If the front is empty, every rollout is "improving" (it would be
    # added to the front).  S = G => PRTR = 0.  This is the desired
    # behaviour: an empty front means the task is trivially easy.
    if not front_points:
        return 0.0

    s = 0
    for reward in solver_rewards:
        # A rollout "improves" the front if it Pareto-dominates at
        # least one current front member.
        for fp in front_points:
            if pareto_dominates(reward, fp, directions):
                s += 1
                break

    ratio = s / g
    return 4.0 * ratio * (1.0 - ratio)
