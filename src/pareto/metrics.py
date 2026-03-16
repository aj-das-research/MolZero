"""Quality metrics for Pareto fronts.

All metrics operate on lists of objective vectors (``list[list[float]]``).
"""

from __future__ import annotations

import math

from .dominance import pareto_dominates


def _euclidean(a: list[float], b: list[float]) -> float:
    """Euclidean distance between two vectors of equal length."""
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def spacing(front: list[list[float]]) -> float:
    """Compute the spacing metric (uniformity of distribution).

    For each point the minimum Euclidean distance to any other point on
    the front is computed.  The spacing metric is the standard deviation
    of these minimum distances.  A value of ``0`` indicates perfectly
    uniform spacing.

    Args:
        front: Non-dominated objective vectors.

    Returns:
        Spacing value (non-negative).  Returns ``0.0`` for fronts with
        fewer than 2 points.
    """
    n = len(front)
    if n < 2:
        return 0.0

    # Compute minimum distance for each point
    min_dists: list[float] = []
    for i in range(n):
        d_min = float("inf")
        for j in range(n):
            if i == j:
                continue
            d = _euclidean(front[i], front[j])
            if d < d_min:
                d_min = d
        min_dists.append(d_min)

    d_mean = sum(min_dists) / n
    variance = sum((d - d_mean) ** 2 for d in min_dists) / n
    return math.sqrt(variance)


def igd(
    front: list[list[float]],
    reference_front: list[list[float]],
) -> float:
    """Compute the Inverted Generational Distance (IGD).

    IGD measures convergence *and* diversity by averaging, for each point
    in the *reference_front*, the minimum Euclidean distance to the
    *front*.

    Args:
        front: The approximation front to evaluate.
        reference_front: The true (or best-known) Pareto front.

    Returns:
        IGD value (non-negative).  Lower is better.  Returns ``0.0`` if
        *reference_front* is empty.
    """
    if not reference_front:
        return 0.0
    if not front:
        return float("inf")

    total = 0.0
    for ref_pt in reference_front:
        d_min = min(_euclidean(ref_pt, p) for p in front)
        total += d_min
    return total / len(reference_front)


def pareto_cardinality(front: list[list[float]]) -> int:
    """Return the number of points on the front."""
    return len(front)


def coverage_ratio(
    front_a: list[list[float]],
    front_b: list[list[float]],
    directions: list[str],
) -> float:
    """Fraction of points in *front_b* dominated by at least one point in *front_a*.

    Also known as the *C-metric* or *coverage indicator*.

    Args:
        front_a: The dominating front.
        front_b: The front being evaluated for coverage.
        directions: Per-objective direction (``'maximize'`` / ``'minimize'``).

    Returns:
        A float in ``[0, 1]``.  ``1.0`` means every point in *front_b*
        is dominated by some point in *front_a*.  Returns ``0.0`` if
        *front_b* is empty.
    """
    if not front_b:
        return 0.0
    if not front_a:
        return 0.0

    dominated_count = 0
    for pb in front_b:
        for pa in front_a:
            if pareto_dominates(pa, pb, directions):
                dominated_count += 1
                break

    return dominated_count / len(front_b)
