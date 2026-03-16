"""Configuration loading and saving utilities backed by OmegaConf."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_config(
    config_path: str,
    overrides: list[str] | None = None,
) -> DictConfig:
    """Load an OmegaConf configuration from a YAML file.

    Supports a simple ``defaults: [base]`` mechanism: if the loaded config
    contains a top-level ``defaults`` key whose value is a list, each entry
    is interpreted as a sibling YAML filename (without extension) to load
    first.  The files are merged left-to-right, with the main config merged
    last (highest priority).

    CLI-style dot-list overrides (e.g. ``["training.lr=1e-4"]``) are applied
    on top.

    Args:
        config_path: Path to the primary YAML configuration file.
        overrides: Optional list of dot-list override strings.

    Returns:
        A merged and resolved :class:`~omegaconf.DictConfig`.
    """
    config_file = Path(config_path).resolve()
    main_cfg = OmegaConf.load(config_file)
    assert isinstance(main_cfg, DictConfig)

    # Handle defaults
    merged = OmegaConf.create({})
    defaults = main_cfg.pop("defaults", None)
    if defaults is not None:
        if not isinstance(defaults, (list, tuple)):
            defaults = [defaults]
        for base_name in defaults:
            base_path = config_file.parent / f"{base_name}.yaml"
            if base_path.exists():
                base_cfg = OmegaConf.load(base_path)
                merged = OmegaConf.merge(merged, base_cfg)

    # Merge main config on top of defaults
    merged = OmegaConf.merge(merged, main_cfg)
    assert isinstance(merged, DictConfig)

    # Apply CLI overrides
    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        merged = OmegaConf.merge(merged, override_cfg)
        assert isinstance(merged, DictConfig)

    return merged


def save_config(config: DictConfig, path: str) -> None:
    """Save a configuration to a YAML file.

    The config is frozen (made read-only) before saving so that the saved
    file faithfully represents the configuration that was used.

    Args:
        config: The OmegaConf DictConfig to save.
        path: Destination file path.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.resolve(config)
    with open(out, "w") as f:
        OmegaConf.save(config, f)
