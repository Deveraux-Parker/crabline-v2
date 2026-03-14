"""Agent adapter auto-discovery."""

from __future__ import annotations

from pathlib import Path

from .base import AgentAdapter

_registry: dict[str, AgentAdapter] | None = None


def _reset_registry() -> None:
    """Reset the discovery cache (for testing)."""
    global _registry
    _registry = None


def discover_agents() -> list[AgentAdapter]:
    """Scan agents/ and return one instance of each adapter."""
    global _registry
    if _registry is not None:
        return list(_registry.values())

    from core.discovery import discover_plugins
    _registry = discover_plugins(Path(__file__).parent, __package__, AgentAdapter)
    return list(_registry.values())


def get_agent(name: str) -> AgentAdapter:
    """Get an agent adapter by name. Raises ValueError if not found."""
    discover_agents()
    if _registry is None:
        raise RuntimeError("Discovery not initialized")
    if name not in _registry:
        available = ", ".join(sorted(_registry.keys()))
        raise ValueError(f"Unknown agent: {name!r}. Available: {available}")
    return _registry[name]
