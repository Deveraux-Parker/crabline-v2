"""Config loading: defaults.yaml merged with CLI overrides."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _PACKAGE_ROOT / "config" / "defaults.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override wins on conflicts."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    defaults_path: Path = DEFAULT_CONFIG_PATH,
    overrides: dict[str, Any] | None = None,
) -> dict:
    """Load config from defaults.yaml, then merge CLI overrides on top."""
    config: dict = {}
    if defaults_path.exists():
        try:
            with open(defaults_path) as f:
                config = yaml.safe_load(f) or {}
        except Exception as exc:
            logger.warning("Failed to load config from %s: %s", defaults_path, exc)
    if overrides:
        config = _deep_merge(config, overrides)
    return config
