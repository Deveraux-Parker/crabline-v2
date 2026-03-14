"""Gemini CLI adapter.

Command: gemini -y -p <prompt> --output-format stream-json [--model <model>]
Note: No system prompt flag — prepended to user prompt.

Credentials: ~/.gemini/ (oauth_creds.json, google_accounts.json, settings.json,
             state.json, installation_id, GEMINI.md)
"""

from __future__ import annotations

import logging
from pathlib import Path

from .base import AgentAdapter

logger = logging.getLogger(__name__)


class GeminiAdapter(AgentAdapter):
    """Adapter for Gemini CLI."""

    name = "gemini"

    def build_command(self, prompt: str, system_prompt: str | None = None, model: str = "default") -> list[str]:
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        cmd = [
            "gemini", "-y",
            "-p", full_prompt,
            "--output-format", "stream-json",
        ]
        if model and model != "default":
            cmd.extend(["--model", model])
        return cmd

    def extract_text(self, events: list[dict]) -> str:
        parts: list[str] = []
        for event in events:
            if event.get("type") == "message":
                delta = event.get("delta", "")
                if isinstance(delta, str):
                    parts.append(delta)
            elif event.get("type") == "result":
                result = event.get("result", "")
                if isinstance(result, str) and result:
                    parts.append(result)
        return "".join(parts)

    def credential_mounts(self) -> list[tuple[str, str]]:
        gemini_dir = Path.home() / ".gemini"
        if gemini_dir.exists():
            return [(str(gemini_dir), "/tmp/_creds_gemini")]
        logger.debug("Gemini credentials not found at %s", gemini_dir)
        return []

    def credential_setup_script(self) -> str:
        return (
            'mkdir -p "$HOME/.gemini"; '
            'for f in oauth_creds.json google_accounts.json settings.json '
            'state.json installation_id GEMINI.md; do '
            'if [ -f /tmp/_creds_gemini/"$f" ]; then '
            'cp /tmp/_creds_gemini/"$f" "$HOME/.gemini/$f"; fi; done; '
        )

    def container_env(self) -> dict[str, str]:
        return {}
