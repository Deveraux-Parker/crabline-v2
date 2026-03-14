"""Module base class — lifecycle hooks for optional capabilities."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class Module:
    """Base class for optional harness modules.

    Modules respond to lifecycle events but don't control flow.
    All hooks are optional — override only the ones you need.
    All hooks are synchronous.  Modules that need I/O should use
    fire-and-forget threads internally.

    To add a new module, create a file in ``modules/`` that subclasses
    this.  Enable it in config or via ``--modules`` CLI flag.
    """

    name: str = ""
    description: str = ""

    def on_cycle_start(self, **kwargs) -> None:
        """Called when a workflow cycle begins."""

    def on_cycle_end(self, **kwargs) -> None:
        """Called when a workflow cycle ends."""

    def on_experiment_complete(self, **kwargs) -> None:
        """Called after a measured experiment finishes."""

    def on_keep(self, **kwargs) -> None:
        """Called when a result is promoted/kept."""

    def on_discard(self, **kwargs) -> None:
        """Called when a result is discarded."""

    def on_agent_invoke(self, **kwargs) -> None:
        """Called before each agent invocation."""

    def on_agent_response(self, **kwargs) -> None:
        """Called after each agent responds."""
