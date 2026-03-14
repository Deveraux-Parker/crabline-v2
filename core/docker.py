"""Docker container lifecycle — run agents and commands in sandboxed containers."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from core.types import CommandResult

logger = logging.getLogger(__name__)

CONTAINER_HOME = "/tmp/agent-home"


@dataclass
class AgentResult:
    """Standard return type from all agent invocations."""

    text: str = ""
    events: list[dict] = field(default_factory=list)
    exit_code: int = 0
    changed_files: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0


class DockerExecutor:
    """Runs agent commands in sandboxed Docker containers.

    Manages the full container lifecycle: build command, mount volumes,
    stream output, parse events, enforce timeouts, detect changed files.
    """

    def __init__(self, config: dict) -> None:
        """Initialise executor from a config dict.

        Expected shape (all keys optional)::

            {
                "docker": {
                    "image": str,          # default "crabline-sandbox"
                    "memory_limit": str,   # default "4g"
                    "cpus": int | float,   # default 2
                    "pids_limit": int,     # default 256
                    "timeout": int,        # default 1800
                }
            }

        See ``core.types.DockerConfig`` / ``core.types.CrablineConfig`` for
        the full typed definition.
        """
        docker_cfg = config.get("docker", {})
        self.image: str = docker_cfg.get("image", "crabline-sandbox")
        self.memory_limit: str = docker_cfg.get("memory_limit", "4g")
        self.cpus: int | float = docker_cfg.get("cpus", 2)
        self.pids_limit: int = docker_cfg.get("pids_limit", 256)
        self.default_timeout: int = docker_cfg.get("timeout", 1800)

    def _base_docker_cmd(self, workspace: Path, gpu: bool = False) -> list[str]:
        """Build the common docker run prefix."""
        uid, gid = os.getuid(), os.getgid()
        cmd = [
            "docker", "run", "--rm",
            "-v", f"{workspace.resolve()}:/workspace",
            "-w", "/workspace",
            "--user", f"{uid}:{gid}",
            "-e", f"HOME={CONTAINER_HOME}",
            "-e", f"XDG_CONFIG_HOME={CONTAINER_HOME}/.config",
            "-e", "USER=agent",
            "-e", "LOGNAME=agent",
            "--memory", self.memory_limit,
            "--cpus", str(self.cpus),
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(self.pids_limit),
        ]
        if gpu:
            cmd.extend(["--gpus", "all"])
        return cmd

    def _build_docker_cmd(
        self,
        workspace_path: str,
        agent_name: str,
        credential_volumes: list[tuple[str, str]],
        env_vars: dict[str, str],
        startup_script: str,
        agent_command: list[str],
        gpu: bool = False,
    ) -> list[str]:
        """Build the full `docker run` command list."""
        cmd = self._base_docker_cmd(Path(workspace_path), gpu=gpu)
        for host_path, container_path in credential_volumes:
            cmd.extend(["-v", f"{host_path}:{container_path}:ro"])
        for key, value in env_vars.items():
            cmd.extend(["-e", f"{key}={value}"])
        cmd.append(self.image)

        git_init = (
            'git config --global --add safe.directory /workspace >/dev/null 2>&1 || true; '
            'if [ ! -d .git ]; then '
            'git init -q --initial-branch=main >/dev/null 2>&1 || git init -q >/dev/null 2>&1; '
            'git config user.email "agent@sandbox" >/dev/null 2>&1; '
            'git config user.name "agent" >/dev/null 2>&1; '
            'git add -A >/dev/null 2>&1; '
            'git commit -m "seed workspace" -q >/dev/null 2>&1 || true; '
            'fi; '
        )
        full_script = (
            f'mkdir -p "$HOME" "$HOME/.config"; '
            f'{startup_script}'
            f'{git_init}'
            'exec "$@"'
        )
        cmd.extend(["bash", "-c", full_script, "--"])
        cmd.extend(agent_command)
        return cmd

    async def ensure_image(self) -> None:
        """Check if Docker image exists; build it if not."""
        check = await asyncio.create_subprocess_exec(
            "docker", "image", "inspect", self.image,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        if await check.wait() != 0:
            logger.info("Docker image %s not found, building...", self.image)
            await self.build_image()

    async def build_image(self) -> None:
        """Build the sandbox Docker image from docker/Dockerfile."""
        dockerfile_dir = Path(__file__).resolve().parent.parent / "docker"
        proc = await asyncio.create_subprocess_exec(
            "docker", "build", "-t", self.image, str(dockerfile_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"Docker build failed:\n{stdout.decode(errors='replace')}"
            )
        logger.info("Built Docker image: %s", self.image)

    async def run(
        self,
        agent,
        prompt: str,
        system_prompt: str | None,
        workspace: Path | None,
        model: str = "default",
        timeout: int | None = None,
    ) -> AgentResult:
        """Run an agent in a Docker container and return the result."""
        timeout = timeout or self.default_timeout
        temp_workspace = None

        if workspace is None:
            temp_workspace = Path(tempfile.mkdtemp(prefix="crabline-tmp-"))
            workspace = temp_workspace

        try:
            command = agent.build_command(prompt, system_prompt, model)
            docker_cmd = self._build_docker_cmd(
                workspace_path=str(workspace.resolve()),
                agent_name=agent.name,
                credential_volumes=agent.credential_mounts(),
                env_vars=agent.container_env(),
                startup_script=agent.credential_setup_script(),
                agent_command=command,
            )

            start = time.monotonic()
            proc = await asyncio.create_subprocess_exec(
                *docker_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                limit=10 * 1024 * 1024,
            )

            events: list[dict] = []
            try:
                assert proc.stdout is not None
                while True:
                    try:
                        line = await asyncio.wait_for(
                            proc.stdout.readline(), timeout=timeout
                        )
                    except asyncio.TimeoutError:
                        logger.warning("Agent %s timed out after %ds", agent.name, timeout)
                        proc.kill()
                        await proc.wait()
                        return AgentResult(
                            exit_code=-1,
                            events=events,
                            duration_seconds=time.monotonic() - start,
                        )
                    if not line:
                        break
                    raw = line.decode("utf-8", errors="replace")
                    event = agent.parse_event(raw)
                    if event is not None:
                        events.append(event)
            except Exception:
                proc.kill()
                await proc.wait()
                raise

            exit_code = await proc.wait()
            duration = time.monotonic() - start
            text = agent.extract_text(events)

            changed = await self._detect_changes(workspace)

            return AgentResult(
                text=text,
                events=events,
                exit_code=exit_code,
                changed_files=changed,
                duration_seconds=duration,
            )
        finally:
            if temp_workspace is not None:
                shutil.rmtree(temp_workspace, ignore_errors=True)

    async def run_command(
        self,
        workspace: Path,
        command: str,
        timeout: int = 600,
        gpu: bool = False,
    ) -> CommandResult:
        """Run a bare shell command in a Docker container (no agent)."""
        docker_cmd = self._base_docker_cmd(workspace, gpu=gpu)
        docker_cmd.extend([self.image, "bash", "-c", command])

        start = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            *docker_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=10 * 1024 * 1024,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return {
                "stdout": "",
                "stderr": "timeout",
                "exit_code": -1,
                "duration": time.monotonic() - start,
            }

        return {
            "stdout": stdout.decode("utf-8", errors="replace"),
            "stderr": stderr.decode("utf-8", errors="replace"),
            "exit_code": proc.returncode or 0,
            "duration": time.monotonic() - start,
        }

    async def _detect_changes(self, workspace: Path) -> list[str]:
        """Use git diff to find files changed in the workspace."""
        proc = await asyncio.create_subprocess_exec(
            "git", "diff", "--name-only", "HEAD",
            cwd=str(workspace),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode != 0:
            return []
        return [
            line for line in stdout.decode().strip().split("\n") if line.strip()
        ]
