"""Claude Code CLI adapter.

Command: claude -p <prompt> --output-format stream-json --verbose
         --dangerously-skip-permissions --no-session-persistence
         [--model <model>] [--append-system-prompt <sp>]

Credentials: ~/.claude/ (.credentials.json, settings.json, settings.local.json, CLAUDE.md)
             ~/.claude.json (home-level config)
"""

from __future__ import annotations

import logging
from pathlib import Path

from .base import AgentAdapter

logger = logging.getLogger(__name__)


class ClaudeAdapter(AgentAdapter):
    """Adapter for Claude Code CLI."""

    name = "claude"

    def build_command(self, prompt: str, system_prompt: str | None = None, model: str = "default") -> list[str]:
        cmd = [
            "claude", "-p", prompt,
            "--output-format", "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
            "--no-session-persistence",
        ]
        if model and model != "default":
            cmd.extend(["--model", model])
        if system_prompt:
            cmd.extend(["--append-system-prompt", system_prompt])
        return cmd

    def extract_text(self, events: list[dict]) -> str:
        parts: list[str] = []
        for event in events:
            if event.get("type") == "assistant":
                for block in event.get("content", []):
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block.get("text", ""))
            elif event.get("type") == "result":
                result = event.get("result", "")
                if isinstance(result, str) and result:
                    parts.append(result)
        return "".join(parts)

    def credential_mounts(self) -> list[tuple[str, str]]:
        mounts = []
        claude_dir = Path.home() / ".claude"
        if claude_dir.exists():
            mounts.append((str(claude_dir), "/tmp/_creds_claude"))
        else:
            logger.debug("Claude credentials not found at %s", claude_dir)
        claude_json = Path.home() / ".claude.json"
        if claude_json.exists():
            mounts.append((str(claude_json), "/tmp/_home_claude_claude.json"))
        else:
            logger.debug("Claude JSON config not found at %s", claude_json)
        return mounts

    def credential_setup_script(self) -> str:
        return (
            'mkdir -p "$HOME/.claude"; '
            'for f in .credentials.json settings.json settings.local.json CLAUDE.md; do '
            'if [ -f /tmp/_creds_claude/"$f" ]; then '
            'cp /tmp/_creds_claude/"$f" "$HOME/.claude/$f"; fi; done; '
            'if [ -f /tmp/_home_claude_claude.json ]; then '
            'cp /tmp/_home_claude_claude.json "$HOME/.claude.json"; fi; '
        )

    def container_env(self) -> dict[str, str]:
        return {"CLAUDE_CODE_SKIP_FIRST_RUN": "1"}
