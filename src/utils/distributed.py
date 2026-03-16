"""Distributed training utilities."""

from __future__ import annotations

import os


def get_rank() -> int:
    """Return the rank of the current process.

    Falls back to ``0`` when not running in a distributed context.
    """
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            return dist.get_rank()
    except ImportError:
        pass
    # Fallback: check common env vars set by torchrun / deepspeed
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))


def get_world_size() -> int:
    """Return the total number of processes.

    Falls back to ``1`` when not running in a distributed context.
    """
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            return dist.get_world_size()
    except ImportError:
        pass
    return int(os.environ.get("WORLD_SIZE", 1))


def is_main_process() -> bool:
    """Return *True* if this is the main (rank-0) process."""
    return get_rank() == 0


def setup_distributed() -> None:
    """Initialize the distributed process group.

    Uses NCCL as the backend when CUDA is available, otherwise falls back
    to Gloo.  This is a no-op if the process group is already initialised
    or if the required environment variables (``RANK``, ``WORLD_SIZE``,
    ``MASTER_ADDR``, ``MASTER_PORT``) are not set.
    """
    import torch
    import torch.distributed as dist

    if dist.is_initialized():
        return

    # Only attempt init when launched via torchrun / deepspeed
    if "RANK" not in os.environ:
        return

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)


def cleanup_distributed() -> None:
    """Destroy the distributed process group if it is initialised."""
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()
    except ImportError:
        pass
