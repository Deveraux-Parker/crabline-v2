"""Integration tests — verify all pieces connect."""

from unittest.mock import patch
from core.cli import build_parser
from agents import discover_agents
from workflows import discover_workflows, get_workflow
from modules import discover_modules


def test_cli_parser_builds():
    parser = build_parser()
    assert parser is not None


def test_all_agents_discovered():
    agents = discover_agents()
    names = {a.name for a in agents}
    assert names >= {"claude", "gemini", "codex"}


def test_autoresearch_workflow_discovered():
    workflows = discover_workflows()
    names = {w.name for w in workflows}
    assert "autoresearch" in names


def test_autoresearch_has_correct_roles():
    wf = get_workflow("autoresearch")
    assert set(wf.roles) == {"thinker", "builder"}


def test_all_stub_modules_discovered():
    modules = discover_modules()
    names = {m.name for m in modules}
    assert "github_hub" in names
    assert "dashboard" in names
    assert "bootstrap" in names


def test_runner_instantiation():
    with patch("core.runner.DockerExecutor"):
        from core.runner import Runner
        runner = Runner(
            workflow_name="autoresearch",
            role_overrides={"thinker": "gemini", "builder": "claude"},
            config={"state_dir": "/tmp/crabline-test", "modules": []},
        )
        assert runner.role_assignments["thinker"] == "gemini"
        assert runner.role_assignments["builder"] == "claude"


def test_agent_adapters_have_all_methods():
    """Verify each adapter implements the full interface."""
    for agent in discover_agents():
        assert hasattr(agent, "build_command")
        assert hasattr(agent, "parse_event")
        assert hasattr(agent, "extract_text")
        assert hasattr(agent, "credential_mounts")
        assert hasattr(agent, "credential_setup_script")
        assert hasattr(agent, "container_env")
