"""AgentAdapter base class — the interface all agent adapters implement."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod


class AgentAdapter(ABC):
    """Base class for CLI agent adapters.

    Each adapter encapsulates one CLI agent's quirks: how to build its
    command, parse its output, mount its credentials, and set up its
    container environment.  The harness never contains agent-specific
    logic — it all lives here.

    To add a new agent, create a new file in ``agents/`` that subclasses
    this and implements all abstract methods.  The harness auto-discovers
    it by scanning the directory.
    """

    name: str

    def _parse_json_or_raw(self, raw_line: str) -> dict | None:
        """Parse a line of CLI stdout: decode JSON or fall back to raw_text.

        Returns None for empty/whitespace-only lines, a parsed dict for valid
        JSON, or ``{"type": "raw_text", "text": <stripped>}`` otherwise.
        Subclasses whose ``parse_event`` follows this exact pattern can simply
        delegate to this helper instead of duplicating the try/except block.
        """
        stripped = raw_line.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return {"type": "raw_text", "text": stripped}

    @abstractmethod
    def build_command(self, prompt: str, system_prompt: str | None = None, model: str = "default") -> list[str]:
        """Return the full CLI command to run inside the Docker container."""

    def parse_event(self, raw_line: str) -> dict | None:
        """Parse one line of CLI stdout into a structured event dict, or None to skip.

        Default implementation parses JSON or wraps as raw_text.
        Override in subclasses that need custom parsing.
        """
        return self._parse_json_or_raw(raw_line)

    @abstractmethod
    def extract_text(self, events: list[dict]) -> str:
        """Extract the final text response from collected events."""

    @abstractmethod
    def credential_mounts(self) -> list[tuple[str, str]]:
        """Return (host_path, container_path) pairs for credential volume mounts (read-only)."""

    @abstractmethod
    def credential_setup_script(self) -> str:
        """Return a shell snippet to copy credentials to writable paths inside the container."""

    @abstractmethod
    def container_env(self) -> dict[str, str]:
        """Return extra environment variables for this agent's container."""
