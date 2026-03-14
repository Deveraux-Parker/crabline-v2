"""Runner — the central orchestrator that connects workflows, agents, and modules."""

from __future__ import annotations

import logging
from pathlib import Path

from agents import get_agent
from core.docker import AgentResult, DockerExecutor
from core.types import CommandResult
from core.state import StateManager
from modules import load_enabled_modules
from workflows import get_workflow

logger = logging.getLogger(__name__)


class Runner:
    """Orchestrator: loads workflow, resolves roles, executes, fires hooks.

    The Runner is the main interface that workflows interact with.  It
    provides ``invoke_agent()`` and ``run_command()`` for workflows to call,
    and ``fire_hook()`` to notify modules of lifecycle events.
    """

    def __init__(
        self,
        workflow_name: str,
        role_overrides: dict[str, str],
        config: dict,
    ) -> None:
        self.workflow = get_workflow(workflow_name)
        self.agents = {}
        self.role_assignments = {}
        self.modules = load_enabled_modules(config)
        self.docker = DockerExecutor(config)
        self.state = StateManager(Path(config.get("state_dir", "./state")))
        self.config = config

        for role in self.workflow.roles:
            agent_name = (
                role_overrides.get(role)
                or config.get("roles", {}).get(role)
                or "claude"
            )
            self.agents[role] = get_agent(agent_name)
            self.role_assignments[role] = agent_name

        logger.info(
            "Runner initialized: workflow=%s roles=%s",
            workflow_name, self.role_assignments,
        )

    async def invoke_agent(
        self,
        role: str,
        prompt: str,
        system_prompt: str | None = None,
        workspace: Path | None = None,
        model: str = "default",
    ) -> AgentResult:
        """Invoke the agent assigned to a role.

        If workspace is None, a temporary empty directory is used
        (for thinker-style roles that don't edit files).
        """
        agent = self.agents[role]
        self.fire_hook(
            "on_agent_invoke",
            role=role, agent=agent.name,
            prompt_summary=prompt[:200],
        )
        result = await self.docker.run(
            agent, prompt, system_prompt, workspace, model,
        )
        self.fire_hook(
            "on_agent_response",
            role=role, agent=agent.name,
            response_summary=result.text[:200],
        )
        return result

    async def run_command(
        self,
        workspace: Path,
        command: str,
        timeout: int = 600,
        gpu: bool = False,
    ) -> CommandResult:
        """Run a shell command in a Docker container (no agent)."""
        return await self.docker.run_command(workspace, command, timeout, gpu)

    def fire_hook(self, event_name: str, **kwargs) -> None:
        """Fire a lifecycle hook on all enabled modules.

        Module errors are logged but never crash the runner.
        """
        for module in self.modules:
            handler = getattr(module, event_name, None)
            if handler:
                try:
                    handler(**kwargs)
                except Exception:
                    logger.exception(
                        "Module %s hook %s failed", module.name, event_name,
                    )

    async def run(self) -> dict:
        """Execute one cycle of the loaded workflow."""
        await self.docker.ensure_image()
        self.fire_hook(
            "on_cycle_start",
            context={
                "workflow": self.workflow.name,
                "roles": self.role_assignments,
            },
        )
        result = await self.workflow.run(
            self, self.role_assignments, self.config,
        )
        self.fire_hook("on_cycle_end", context=result)
        return result
