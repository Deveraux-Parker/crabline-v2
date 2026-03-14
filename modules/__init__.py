"""Module auto-discovery and loading."""

from __future__ import annotations

import logging
from pathlib import Path

from .base import Module

logger = logging.getLogger(__name__)

_registry: dict[str, Module] | None = None


def _reset_registry() -> None:
    global _registry
    _registry = None


def discover_modules() -> list[Module]:
    """Scan modules/ and return one instance of each."""
    global _registry
    if _registry is not None:
        return list(_registry.values())

    from core.discovery import discover_plugins
    _registry = discover_plugins(Path(__file__).parent, __package__, Module)
    return list(_registry.values())


def get_module(name: str) -> Module:
    """Get a module by name. Raises ValueError if not found."""
    discover_modules()
    if _registry is None:
        raise RuntimeError("Discovery not initialized")
    if name not in _registry:
        available = ", ".join(sorted(_registry.keys()))
        raise ValueError(f"Unknown module: {name!r}. Available: {available}")
    return _registry[name]


def load_enabled_modules(config: dict) -> list[Module]:
    """Load only the modules listed in config."""
    enabled_names = config.get("modules", [])
    if not enabled_names:
        return []
    discover_modules()
    if _registry is None:
        raise RuntimeError("Discovery not initialized")
    loaded = []
    for name in enabled_names:
        if name in _registry:
            loaded.append(_registry[name])
            logger.info("Loaded module: %s", name)
        else:
            logger.warning("Module %r not found, skipping", name)
    return loaded
