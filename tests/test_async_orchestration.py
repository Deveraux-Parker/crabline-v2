"""Async orchestration tests — mock Docker to test the full pipeline."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path

from core.docker import AgentResult, DockerExecutor
from core.runner import Runner


@pytest.mark.asyncio
async def test_invoke_agent_calls_docker_and_fires_hooks():
    """Runner.invoke_agent should call DockerExecutor.run and fire hooks."""
    mock_result = AgentResult(
        text="hello world",
        events=[{"type": "text", "text": "hello world"}],
        exit_code=0,
        changed_files=[],
        duration_seconds=1.0,
    )

    with patch("core.runner.get_workflow") as mock_wf, \
         patch("core.runner.get_agent") as mock_get_agent, \
         patch("core.runner.load_enabled_modules") as mock_modules, \
         patch("core.runner.DockerExecutor") as MockDocker:

        mock_wf.return_value = MagicMock(roles=["thinker"])
        # get_agent is called once per role in __init__
        mock_agent = MagicMock()
        mock_agent.name = "gemini"
        mock_get_agent.return_value = mock_agent

        mock_module = MagicMock()
        mock_modules.return_value = [mock_module]

        mock_docker_instance = MockDocker.return_value
        mock_docker_instance.run = AsyncMock(return_value=mock_result)

        runner = Runner("test", {"thinker": "gemini"}, {"state_dir": "/tmp/t", "modules": []})
        result = await runner.invoke_agent("thinker", "test prompt", system_prompt="be concise")

        assert result.text == "hello world"
        assert result.exit_code == 0
        mock_docker_instance.run.assert_called_once()
        mock_module.on_agent_invoke.assert_called_once()
        mock_module.on_agent_response.assert_called_once()


@pytest.mark.asyncio
async def test_runner_run_executes_workflow():
    """Runner.run should call ensure_image, fire hooks, and execute workflow."""
    with patch("core.runner.get_workflow") as mock_wf, \
         patch("core.runner.get_agent"), \
         patch("core.runner.load_enabled_modules", return_value=[]), \
         patch("core.runner.DockerExecutor") as MockDocker:

        mock_workflow = MagicMock()
        mock_workflow.roles = []
        mock_workflow.name = "test"
        mock_workflow.run = AsyncMock(return_value={"status": "completed"})
        mock_wf.return_value = mock_workflow

        mock_docker_instance = MockDocker.return_value
        mock_docker_instance.ensure_image = AsyncMock()

        runner = Runner("test", {}, {"state_dir": "/tmp/t"})
        result = await runner.run()

        assert result["status"] == "completed"
        mock_docker_instance.ensure_image.assert_called_once()
        mock_workflow.run.assert_called_once()


@pytest.mark.asyncio
async def test_runner_run_command_delegates_to_docker():
    """Runner.run_command should delegate to DockerExecutor.run_command."""
    with patch("core.runner.get_workflow") as mock_wf, \
         patch("core.runner.get_agent"), \
         patch("core.runner.load_enabled_modules", return_value=[]), \
         patch("core.runner.DockerExecutor") as MockDocker:

        mock_wf.return_value = MagicMock(roles=[])
        mock_docker_instance = MockDocker.return_value
        mock_docker_instance.run_command = AsyncMock(return_value={
            "stdout": "val_bpb=1.23", "stderr": "", "exit_code": 0, "duration": 5.0
        })

        runner = Runner("test", {}, {"state_dir": "/tmp/t"})
        result = await runner.run_command(Path("/tmp/ws"), "uv run train.py", gpu=True)

        assert result["exit_code"] == 0
        mock_docker_instance.run_command.assert_called_once_with(
            Path("/tmp/ws"), "uv run train.py", 600, True
        )


@pytest.mark.asyncio
async def test_docker_executor_timeout_returns_negative_exit_code():
    """DockerExecutor.run should return exit_code=-1 on timeout."""
    import asyncio

    config = {"docker": {"image": "test", "timeout": 1}}
    executor = DockerExecutor(config)

    # Mock create_subprocess_exec to simulate a hanging process
    mock_proc = MagicMock()
    mock_proc.stdout = MagicMock()
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock(return_value=-1)

    # Make readline hang forever (simulating timeout)
    async def hanging_readline():
        await asyncio.sleep(100)
        return b""

    mock_proc.stdout.readline = hanging_readline

    mock_agent = MagicMock()
    mock_agent.name = "test"
    mock_agent.build_command.return_value = ["echo", "hi"]
    mock_agent.credential_mounts.return_value = []
    mock_agent.credential_setup_script.return_value = ""
    mock_agent.container_env.return_value = {}
    mock_agent.parse_event.return_value = None

    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=mock_proc)):
        result = await executor.run(mock_agent, "test", None, Path("/tmp/ws"), timeout=1)

    assert result.exit_code == -1
    mock_proc.kill.assert_called_once()


@pytest.mark.asyncio
async def test_autoresearch_workflow_no_proposals():
    """AutoresearchWorkflow should return failed if no proposals parsed."""
    from workflows.autoresearch import AutoresearchWorkflow

    wf = AutoresearchWorkflow()

    mock_runner = MagicMock()
    mock_runner.state = MagicMock()
    mock_runner.state.list.return_value = []
    mock_runner.state.generate_id.return_value = "note-001"
    mock_runner.state.save = MagicMock()

    # Both thinker calls return unparseable text (no JSON proposals).
    # The first call is for the research note; the second for proposals.
    mock_runner.invoke_agent = AsyncMock(return_value=AgentResult(
        text="I think we should try something new but I won't format it as JSON",
        events=[], exit_code=0, changed_files=[], duration_seconds=1.0,
    ))
    mock_runner.fire_hook = MagicMock()

    result = await wf.run(
        mock_runner,
        {"thinker": "gemini", "builder": "claude"},
        {"autoresearch": {"source_repo": "/tmp", "track_id": "test"}},
    )
    assert result["status"] == "failed"
    assert result["reason"] == "no_proposals"
