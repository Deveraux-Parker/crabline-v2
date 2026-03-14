"""Codex CLI adapter.

Command: codex exec --json --ephemeral --skip-git-repo-check
         --dangerously-bypass-approvals-and-sandbox [-m <model>] <prompt>
Note: Prompt is positional (last). No system prompt — prepended to prompt.
Note: Codex requires a git repo in the workspace (handled by container startup).

Credentials: ~/.codex/ (auth.json, config.toml, version.json, rules/ dir)
"""

from __future__ import annotations

import logging
from pathlib import Path

from .base import AgentAdapter

logger = logging.getLogger(__name__)


class CodexAdapter(AgentAdapter):
    """Adapter for Codex CLI."""

    name = "codex"

    def build_command(self, prompt: str, system_prompt: str | None = None, model: str = "default") -> list[str]:
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        cmd = [
            "codex", "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--dangerously-bypass-approvals-and-sandbox",
        ]
        if model and model != "default":
            cmd.extend(["-m", model])
        cmd.append(full_prompt)
        return cmd

    def extract_text(self, events: list[dict]) -> str:
        parts: list[str] = []
        for event in events:
            if event.get("type") == "item.completed":
                item = event.get("item", {})
                if item.get("type") == "agent_message":
                    for block in item.get("content", []):
                        if isinstance(block, dict) and block.get("type") == "text":
                            parts.append(block.get("text", ""))
        return "".join(parts)

    def credential_mounts(self) -> list[tuple[str, str]]:
        codex_dir = Path.home() / ".codex"
        if codex_dir.exists():
            return [(str(codex_dir), "/tmp/_creds_codex")]
        logger.debug("Codex credentials not found at %s", codex_dir)
        return []

    def credential_setup_script(self) -> str:
        return (
            'mkdir -p "$HOME/.codex" "$HOME/.codex/rules"; '
            'for f in auth.json config.toml version.json; do '
            'if [ -f /tmp/_creds_codex/"$f" ]; then '
            'cp /tmp/_creds_codex/"$f" "$HOME/.codex/$f"; fi; done; '
            'if [ -d /tmp/_creds_codex/rules ]; then '
            'cp -a /tmp/_creds_codex/rules/. "$HOME/.codex/rules/" 2>/dev/null; fi; '
        )

    def container_env(self) -> dict[str, str]:
        return {}
