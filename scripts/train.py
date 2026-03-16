#!/usr/bin/env python3
"""Main training entry point for MolZero.

Usage::

    python scripts/train.py --config configs/train_main.yaml
    python scripts/train.py --config configs/train_main.yaml training.lr=5e-7

The script loads the YAML configuration (with ``defaults`` merging), seeds
all RNGs, sets up structured logging and optional W&B tracking, constructs
the :class:`SelfPlayLoop`, and runs training for ``training.T`` iterations.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from omegaconf import OmegaConf

# ---------------------------------------------------------------------------
# Ensure the project root is importable.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.config import load_config, save_config
from src.utils.logging import setup_logging, get_logger
from src.utils.seed import seed_everything
from src.utils.distributed import setup_distributed, cleanup_distributed, is_main_process

logger = get_logger("molzero.train")


# ---------------------------------------------------------------------------
# Oracle factory
# ---------------------------------------------------------------------------

def _build_oracle_ensemble(cfg):
    """Instantiate the oracle ensemble from the config."""
    from src.oracles.ensemble import OracleEnsemble
    from src.oracles.validity import ValidityOracle
    from src.oracles.qed import QEDOracle
    from src.oracles.sa_score import SAScoreOracle
    from src.oracles.docking import DockingOracle
    from src.oracles.admet import ADMETOracle

    oracle_registry = {
        "validity": lambda: ValidityOracle(),
        "qed": lambda: QEDOracle(),
        "sa_score": lambda: SAScoreOracle(),
        "docking": lambda: DockingOracle(
            exhaustiveness=cfg.oracles.docking.exhaustiveness,
            timeout=cfg.oracles.docking.timeout,
        ),
        "admet_herg": lambda: ADMETOracle(model_name="herg"),
    }

    oracles = []
    for name in cfg.oracles.enabled:
        factory = oracle_registry.get(name)
        if factory is None:
            raise ValueError(f"Unknown oracle: {name!r}")
        oracles.append(factory())

    return OracleEnsemble(oracles)


# ---------------------------------------------------------------------------
# Self-play loop construction
# ---------------------------------------------------------------------------

def _build_self_play_loop(cfg, oracle_ensemble):
    """Construct the SelfPlayLoop from configuration.

    This is a lazy import so that heavy dependencies (torch, transformers)
    are only loaded when actually needed.
    """
    from src.training.self_play import SelfPlayLoop

    return SelfPlayLoop(
        model_name=cfg.model.name,
        model_dtype=cfg.model.dtype,
        max_length=cfg.model.max_length,
        oracle_ensemble=oracle_ensemble,
        T=cfg.training.T,
        B=cfg.training.B,
        G=cfg.training.G,
        lr=cfg.training.lr,
        clip_eps=cfg.training.clip_eps,
        kl_coeff=cfg.training.kl_coeff,
        warmup_steps=cfg.training.warmup_steps,
        eval_every=cfg.training.eval_every,
        save_every=cfg.training.save_every,
        save_cot_every=cfg.training.save_cot_every,
        proposer_history_k=cfg.training.proposer_history_k,
        fixed_task_distribution=cfg.training.get("fixed_task_distribution", False),
        prtr_enabled=cfg.prtr.enabled,
        reference_point=list(cfg.pareto.reference_point),
        use_scalarization=cfg.pareto.get("use_scalarization", False),
        scalarization_weights=cfg.pareto.get("scalarization_weights", None),
        representation=cfg.get("representation", "smiles"),
        train_targets=list(cfg.data.train_targets),
        test_targets=list(cfg.data.test_targets),
        pockets_dir=cfg.data.pockets_dir,
        log_dir=cfg.logging.log_dir,
        run_name=cfg.get("run_name", "molzero_run"),
        num_gpus=cfg.compute.num_gpus,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MolZero -- multi-objective molecular optimization via self-play",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a YAML configuration file (e.g. configs/train_main.yaml).",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional dot-list overrides, e.g. training.lr=5e-7",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ---- Load & merge configuration ----
    cfg = load_config(args.config, overrides=args.overrides or None)
    run_name = cfg.get("run_name", "molzero_run")

    # ---- Seed ----
    seed_everything(cfg.compute.seed)

    # ---- Distributed setup ----
    setup_distributed()

    # ---- Logging ----
    setup_logging(cfg)
    logger.info("Starting MolZero training run: %s", run_name)
    logger.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))

    # ---- Save resolved config alongside logs ----
    log_dir = Path(cfg.logging.log_dir) / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    if is_main_process():
        save_config(cfg, str(log_dir / "config.yaml"))

    # ---- Build oracle ensemble ----
    oracle_ensemble = _build_oracle_ensemble(cfg)
    logger.info(
        "Oracle ensemble (K=%d): %s",
        oracle_ensemble.k,
        oracle_ensemble.oracle_names,
    )

    # ---- Build and run self-play loop ----
    loop = _build_self_play_loop(cfg, oracle_ensemble)
    try:
        loop.run()
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user.")
    finally:
        cleanup_distributed()
        logger.info("Training complete for run: %s", run_name)


if __name__ == "__main__":
    main()
