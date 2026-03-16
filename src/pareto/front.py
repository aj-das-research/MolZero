"""Pareto front maintenance for multi-objective optimization."""

from __future__ import annotations

from typing import Any

from .dominance import pareto_dominates


class ParetoFront:
    """Maintains a set of non-dominated objective vectors.

    Points are stored as ``list[float]`` and compared using the Pareto
    dominance relation (see :func:`~.dominance.pareto_dominates`).
    """

    def __init__(self) -> None:
        self._points: list[list[float]] = []

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def add(self, point: list[float], directions: list[str]) -> bool:
        """Attempt to add *point* to the front.

        If *point* is dominated by any existing member the front is unchanged
        and ``False`` is returned.  Otherwise *point* is inserted and any
        members that are now dominated by *point* are removed.

        Args:
            point: Objective vector of length K.
            directions: Per-objective direction (``'maximize'`` / ``'minimize'``).

        Returns:
            ``True`` if the front was modified (i.e. *point* was added).
        """
        # Check if the new point is dominated by any existing point.
        for existing in self._points:
            if pareto_dominates(existing, point, directions):
                return False
            # If the point is identical to an existing one, it is not
            # dominated but should not be added again.
            if existing == point:
                return False

        # Remove any points that are now dominated by the new point.
        self._points = [
            p for p in self._points if not pareto_dominates(point, p, directions)
        ]
        self._points.append(list(point))  # store a copy
        return True

    def is_dominated_by(self, point: list[float], directions: list[str]) -> bool:
        """Check whether *point* dominates at least one member of the front.

        This answers the question *"would adding this point remove something
        from the current front?"* -- useful for cheap pre-screening.

        Args:
            point: Objective vector of length K.
            directions: Per-objective direction.

        Returns:
            ``True`` if *point* Pareto-dominates at least one current member.
        """
        return any(
            pareto_dominates(point, existing, directions)
            for existing in self._points
        )

    def get_front(self) -> list[list[float]]:
        """Return a copy of the current non-dominated set."""
        return [list(p) for p in self._points]

    @property
    def size(self) -> int:
        """Number of points currently on the front."""
        return len(self._points)

    def clear(self) -> None:
        """Remove all points from the front."""
        self._points.clear()

    # ------------------------------------------------------------------
    # Serialization helpers (for checkpointing)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the front to a plain dictionary."""
        return {"points": [list(p) for p in self._points]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParetoFront":
        """Reconstruct a :class:`ParetoFront` from a dictionary.

        Args:
            data: Dictionary previously produced by :meth:`to_dict`.
        """
        front = cls()
        front._points = [list(p) for p in data.get("points", [])]
        return front

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        return f"ParetoFront(size={self.size})"
