"""Tests for DockerExecutor — unit tests that don't require Docker."""

from core.docker import AgentResult, DockerExecutor


def test_agent_result_fields():
    r = AgentResult(
        text="hello",
        events=[{"type": "test"}],
        exit_code=0,
        changed_files=["train.py"],
        duration_seconds=1.5,
    )
    assert r.text == "hello"
    assert r.exit_code == 0
    assert r.changed_files == ["train.py"]
    assert r.duration_seconds == 1.5


def test_agent_result_defaults():
    r = AgentResult()
    assert r.text == ""
    assert r.events == []
    assert r.exit_code == 0
    assert r.changed_files == []
    assert r.duration_seconds == 0.0


def test_docker_executor_build_docker_cmd():
    config = {
        "docker": {
            "image": "test-image",
            "memory_limit": "2g",
            "cpus": 1,
            "pids_limit": 128,
            "timeout": 60,
        }
    }
    executor = DockerExecutor(config)
    cmd = executor._build_docker_cmd(
        workspace_path="/tmp/ws",
        agent_name="claude",
        credential_volumes=[("/home/.claude", "/tmp/_creds_claude")],
        env_vars={"FOO": "bar"},
        startup_script='echo "hi"; ',
        agent_command=["claude", "-p", "hello"],
    )
    assert "docker" in cmd
    assert "run" in cmd
    assert "--rm" in cmd
    assert "test-image" in cmd
    assert any("2g" in c for c in cmd)
    assert any("FOO=bar" in c for c in cmd)
    assert any("/home/.claude" in c for c in cmd)


def test_docker_executor_build_docker_cmd_with_gpu():
    config = {"docker": {"image": "test-image"}}
    executor = DockerExecutor(config)
    cmd = executor._build_docker_cmd(
        workspace_path="/tmp/ws",
        agent_name="test",
        credential_volumes=[],
        env_vars={},
        startup_script="",
        agent_command=["echo", "hi"],
        gpu=True,
    )
    assert "--gpus" in cmd
    assert "all" in cmd
