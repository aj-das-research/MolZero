"""Reproducibility utilities for seeding all random number generators."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int) -> None:
    """Set seeds for all relevant random number generators.

    Seeds Python's :mod:`random`, NumPy, and PyTorch (CPU + CUDA).  Also
    sets the ``PYTHONHASHSEED`` environment variable for hash
    reproducibility.

    Args:
        seed: The seed value to use everywhere.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
            torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]
    except ImportError:
        pass
