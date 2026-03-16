"""Structured logging utilities for MolZero."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[1] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        # Attach any extra fields passed via the `extra` kwarg
        for key in ("metrics", "iteration", "snr"):
            value = getattr(record, key, None)
            if value is not None:
                log_entry[key] = value
        return json.dumps(log_entry, default=str)


def setup_logging(config: Any | None = None) -> None:
    """Set up structured logging.

    Configures the root logger with a JSON-lines handler writing to stderr.
    Optionally initialises Weights & Biases if ``config.logging.wandb.enabled``
    is truthy.

    Args:
        config: An OmegaConf DictConfig (or any object supporting attribute
            access) with optional ``logging.level`` and ``logging.wandb``
            sections. If *None*, sensible defaults are used.
    """
    # Determine log level
    level_name = "INFO"
    if config is not None:
        try:
            level_name = config.logging.level  # type: ignore[union-attr]
        except (AttributeError, KeyError):
            pass
    level = getattr(logging, level_name.upper(), logging.INFO)

    # Configure root logger
    root = logging.getLogger()
    root.setLevel(level)

    # Avoid duplicate handlers on repeated calls
    if not any(isinstance(h, logging.StreamHandler) and h.stream is sys.stderr for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JSONFormatter())
        root.addHandler(handler)

    # Optional W&B initialisation
    if config is not None:
        try:
            wandb_cfg = config.logging.wandb  # type: ignore[union-attr]
            if getattr(wandb_cfg, "enabled", False):
                import wandb  # noqa: F811

                wandb.init(
                    project=getattr(wandb_cfg, "project", "molzero"),
                    name=getattr(wandb_cfg, "run_name", None),
                    config=dict(config) if hasattr(config, "items") else {},
                )
        except (AttributeError, KeyError):
            pass


def get_logger(name: str) -> logging.Logger:
    """Return a named logger.

    Args:
        name: Hierarchical logger name (e.g. ``"molzero.training"``).

    Returns:
        A :class:`logging.Logger` instance.
    """
    return logging.getLogger(name)


def log_metrics(metrics: dict[str, Any], iteration: int, log_dir: str) -> None:
    """Append a metrics record to ``metrics.jsonl``.

    Args:
        metrics: Dict of metric name to value.
        iteration: Current training / loop iteration.
        log_dir: Directory where the JSONL file will be written.
    """
    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "iteration": iteration,
        **metrics,
    }
    with open(path / "metrics.jsonl", "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def log_snr(snr_data: dict[str, Any], iteration: int, log_dir: str) -> None:
    """Append a signal-to-noise ratio record to ``snr_log.jsonl``.

    Args:
        snr_data: Dict of SNR-related values.
        iteration: Current training / loop iteration.
        log_dir: Directory where the JSONL file will be written.
    """
    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "iteration": iteration,
        **snr_data,
    }
    with open(path / "snr_log.jsonl", "a") as f:
        f.write(json.dumps(record, default=str) + "\n")
