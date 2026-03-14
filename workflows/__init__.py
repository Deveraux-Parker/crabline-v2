"""Workflow auto-discovery."""

from __future__ import annotations

from pathlib import Path

from .base import Workflow

_registry: dict[str, Workflow] | None = None


def _reset_registry() -> None:
    """Reset the discovery cache (for testing)."""
    global _registry
    _registry = None


def discover_workflows() -> list[Workflow]:
    """Scan workflows/ and return one instance of each."""
    global _registry
    if _registry is not None:
        return list(_registry.values())

    from core.discovery import discover_plugins
    _registry = discover_plugins(Path(__file__).parent, __package__, Workflow)
    return list(_registry.values())


def get_workflow(name: str) -> Workflow:
    """Get a workflow by name. Raises ValueError if not found."""
    discover_workflows()
    if _registry is None:
        raise RuntimeError("Discovery not initialized")
    if name not in _registry:
        available = ", ".join(sorted(_registry.keys()))
        raise ValueError(f"Unknown workflow: {name!r}. Available: {available}")
    return _registry[name]
