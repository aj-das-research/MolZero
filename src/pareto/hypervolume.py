"""Hypervolume indicator computation for Pareto fronts.

Supports exact computation via sweep-line (2-D) and recursive
slicing (arbitrary dimension).
"""

from __future__ import annotations

from .dominance import _normalize


def _normalize_front(
    front: list[list[float]],
    directions: list[str],
) -> list[list[float]]:
    """Flip signs so that all objectives are 'maximize'."""
    return [
        [_normalize(v, d) for v, d in zip(point, directions)]
        for point in front
    ]


def _normalize_ref(
    reference_point: list[float],
    directions: list[str],
) -> list[float]:
    """Normalize the reference point consistently with the front."""
    return [_normalize(v, d) for v, d in zip(reference_point, directions)]


def _filter_dominated_by_ref(
    front: list[list[float]],
    ref: list[float],
) -> list[list[float]]:
    """Keep only points that strictly dominate the reference in every objective."""
    dim = len(ref)
    return [p for p in front if all(p[i] > ref[i] for i in range(dim))]


def _non_dominated_2d(points: list[list[float]]) -> list[list[float]]:
    """Return the non-dominated subset of 2-D points (all maximize)."""
    # Sort by x descending, break ties by y descending
    pts = sorted(points, key=lambda p: (-p[0], -p[1]))
    nd: list[list[float]] = []
    max_y = float("-inf")
    for p in pts:
        if p[1] > max_y:
            nd.append(p)
            max_y = p[1]
    return nd


# ------------------------------------------------------------------
# 2-D exact sweep-line
# ------------------------------------------------------------------


def _hypervolume_2d(
    front: list[list[float]],
    ref: list[float],
) -> float:
    """Exact hypervolume for a 2-D normalized (all-maximize) front.

    Algorithm: extract the non-dominated subset, sort by first objective
    ascending (second objective is then automatically descending).  Sweep
    left-to-right accumulating rectangular strips against the reference.
    """
    filtered = _filter_dominated_by_ref(front, ref)
    if not filtered:
        return 0.0

    nd = _non_dominated_2d(filtered)
    # Sort by x ascending (y will be descending for a non-dominated 2D set)
    nd.sort(key=lambda p: p[0])

    volume = 0.0
    prev_x = ref[0]
    for p in nd:
        volume += (p[0] - prev_x) * (p[1] - ref[1])
        prev_x = p[0]
    return volume


# ------------------------------------------------------------------
# General dimension: recursive slicing (HSO / WFG-like)
# ------------------------------------------------------------------


def _hypervolume_nd(
    front: list[list[float]],
    ref: list[float],
) -> float:
    """Hypervolume for arbitrary dimension via recursive slicing.

    Slices along the last objective.  For practical problem sizes in
    molecular optimization (2-5 objectives, front sizes < 1000) this
    is efficient enough.
    """
    dim = len(ref)
    if dim == 0:
        return 0.0

    filtered = _filter_dominated_by_ref(front, ref)
    if not filtered:
        return 0.0

    if dim == 1:
        return max(p[0] for p in filtered) - ref[0]

    if dim == 2:
        return _hypervolume_2d(filtered, ref)

    # Recursive case: slice along the last objective.
    last = dim - 1

    # Sort by last objective ascending
    filtered.sort(key=lambda p: p[last])

    volume = 0.0
    prev_level = ref[last]

    for i, p in enumerate(filtered):
        height = p[last] - prev_level
        if height > 0:
            # All points from index i onward have last-obj >= p[last],
            # so they contribute to this slice.  Project them to dim-1.
            projected = [pt[:last] for pt in filtered[i:]]
            ref_proj = ref[:last]
            slice_vol = _hypervolume_nd(projected, ref_proj)
            volume += slice_vol * height
            prev_level = p[last]

    return volume


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def compute_hypervolume(
    front: list[list[float]],
    reference_point: list[float],
    directions: list[str],
) -> float:
    """Compute the hypervolume indicator of a Pareto front.

    The hypervolume (or S-metric) measures the volume of objective space
    that is dominated by the *front* and bounded by *reference_point*.

    Args:
        front: List of objective vectors, each of length K.
        reference_point: The reference (anti-ideal) point of length K.
            It should be dominated by every point on the front for a
            meaningful result.
        directions: Per-objective direction (``'maximize'`` / ``'minimize'``).

    Returns:
        The hypervolume indicator (non-negative float).  Returns ``0.0``
        for an empty front.

    Raises:
        ValueError: If dimensions are inconsistent.
    """
    if not front:
        return 0.0

    dim = len(reference_point)
    if dim == 0:
        return 0.0

    if len(directions) != dim:
        raise ValueError(
            f"Length of directions ({len(directions)}) must match "
            f"reference point dimension ({dim})"
        )
    for p in front:
        if len(p) != dim:
            raise ValueError(
                f"All objective vectors must have dimension {dim}; got {len(p)}"
            )

    # Normalize so that all objectives are 'maximize'.
    norm_front = _normalize_front(front, directions)
    norm_ref = _normalize_ref(reference_point, directions)

    return _hypervolume_nd(norm_front, norm_ref)
