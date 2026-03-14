"""Tests for Runner — uses mocks to avoid Docker dependency."""

from unittest.mock import MagicMock, patch
from core.runner import Runner


def test_runner_resolves_roles():
    with patch("core.runner.get_workflow") as mock_wf, \
         patch("core.runner.get_agent") as mock_agent, \
         patch("core.runner.load_enabled_modules", return_value=[]), \
         patch("core.runner.DockerExecutor"):
        mock_wf.return_value = MagicMock(roles=["thinker", "builder"])
        mock_agent.side_effect = lambda name: MagicMock(name=name)

        runner = Runner(
            workflow_name="autoresearch",
            role_overrides={"thinker": "gemini"},
            config={"roles": {"builder": "claude"}, "state_dir": "/tmp/test"},
        )
        assert runner.role_assignments["thinker"] == "gemini"
        assert runner.role_assignments["builder"] == "claude"


def test_runner_fire_hook():
    with patch("core.runner.get_workflow") as mock_wf, \
         patch("core.runner.get_agent"), \
         patch("core.runner.load_enabled_modules") as mock_modules, \
         patch("core.runner.DockerExecutor"):
        mock_wf.return_value = MagicMock(roles=[])
        module = MagicMock()
        module.on_cycle_start = MagicMock()
        mock_modules.return_value = [module]

        runner = Runner("test", {}, {"state_dir": "/tmp/t"})
        runner.fire_hook("on_cycle_start", context={"test": True})
        module.on_cycle_start.assert_called_once_with(context={"test": True})


def test_runner_fire_hook_module_error_doesnt_crash():
    with patch("core.runner.get_workflow") as mock_wf, \
         patch("core.runner.get_agent"), \
         patch("core.runner.load_enabled_modules") as mock_modules, \
         patch("core.runner.DockerExecutor"):
        mock_wf.return_value = MagicMock(roles=[])
        module = MagicMock()
        module.on_cycle_start = MagicMock(side_effect=RuntimeError("boom"))
        mock_modules.return_value = [module]

        runner = Runner("test", {}, {"state_dir": "/tmp/t"})
        runner.fire_hook("on_cycle_start", context={})
