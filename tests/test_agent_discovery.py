from agents import discover_agents, get_agent, _reset_registry
from agents.base import AgentAdapter
import pytest


def setup_function():
    _reset_registry()


def test_discover_agents_finds_all_three():
    agents = discover_agents()
    names = {a.name for a in agents}
    assert "claude" in names
    assert "gemini" in names
    assert "codex" in names


def test_get_agent_by_name():
    _reset_registry()
    agent = get_agent("claude")
    assert isinstance(agent, AgentAdapter)
    assert agent.name == "claude"


def test_get_agent_unknown_raises():
    _reset_registry()
    with pytest.raises(ValueError, match="Unknown agent"):
        get_agent("nonexistent")
