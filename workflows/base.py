"""Workflow base class — the interface all workflows implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.runner import Runner


class Workflow(ABC):
    """Base class for all workflows.

    A workflow declares the roles it needs and provides a ``run()`` method
    that orchestrates the pipeline.  Roles are assigned to agents via CLI
    flags or config.

    To add a new workflow, create a file in ``workflows/`` that subclasses
    this.  The harness auto-discovers it.
    """

    name: str
    description: str
    roles: list[str]

    @abstractmethod
    async def run(
        self,
        runner: Runner,
        role_assignments: dict[str, str],
        config: dict,
    ) -> dict:
        """Execute one cycle of this workflow.

        Args:
            runner: The harness runner — call ``await runner.invoke_agent()``
                    and ``await runner.run_command()`` from here.
            role_assignments: Maps role name to agent name (str).
            config: Merged config dict (defaults + CLI overrides).

        Returns:
            A result dict with at minimum ``{"status": "completed"|"failed"}``.
        """
