"""Pareto dominance relation for multi-objective optimization."""

from __future__ import annotations


def _normalize(value: float, direction: str) -> float:
    """Normalize a value so that 'higher is better' for all objectives.

    For 'maximize' objectives the value is returned as-is.
    For 'minimize' objectives the sign is flipped so that the standard
    'higher is better' comparison can be used uniformly.
    """
    if direction == "maximize":
        return value
    if direction == "minimize":
        return -value
    raise ValueError(f"Unknown direction '{direction}'; expected 'maximize' or 'minimize'")


def pareto_dominates(
    a: list[float],
    b: list[float],
    directions: list[str],
) -> bool:
    """Check if objective vector *a* Pareto-dominates vector *b*.

    Args:
        a: Reward / objective vector of length K.
        b: Reward / objective vector of length K.
        directions: Per-objective direction, each either ``'maximize'`` or
            ``'minimize'``.

    Returns:
        ``True`` if *a* is **at least as good** as *b* on every objective
        **and strictly better** on at least one objective.

    Raises:
        ValueError: If the lengths of *a*, *b*, and *directions* do not match,
            or if a direction string is unrecognized.
    """
    if len(a) != len(b):
        raise ValueError(
            f"Objective vectors must have the same length; got {len(a)} and {len(b)}"
        )
    if len(a) != len(directions):
        raise ValueError(
            f"Length of directions ({len(directions)}) must match objective "
            f"vector length ({len(a)})"
        )
    if len(a) == 0:
        return False

    at_least_as_good = True
    strictly_better = False

    for ai, bi, d in zip(a, b, directions):
        na = _normalize(ai, d)
        nb = _normalize(bi, d)
        if na < nb:
            at_least_as_good = False
            break  # no need to continue
        if na > nb:
            strictly_better = True

    return at_least_as_good and strictly_better
