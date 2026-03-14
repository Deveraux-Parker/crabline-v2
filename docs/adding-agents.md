# Adding a New Agent Adapter

Crabline v2 discovers agent adapters automatically by scanning the `agents/` directory. To add support for a new CLI agent:

## 1. Create the adapter file

Create `agents/<name>.py` (e.g., `agents/cursor.py`).

## 2. Implement the AgentAdapter interface

Subclass `AgentAdapter` from `agents.base` and implement all 6 abstract methods:

```python
from __future__ import annotations
import json
from pathlib import Path
from .base import AgentAdapter

class CursorAdapter(AgentAdapter):
    name = "cursor"  # Used in CLI flags and config

    def build_command(self, prompt, system_prompt=None, model="default"):
        """Return the CLI command as a list of strings."""
        cmd = ["cursor", "--prompt", prompt]
        if model and model != "default":
            cmd.extend(["--model", model])
        return cmd

    def parse_event(self, raw_line):
        """Parse one stdout line into a dict, or None to skip."""
        stripped = raw_line.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return {"type": "raw_text", "text": stripped}

    def extract_text(self, events):
        """Pull the final text from accumulated events."""
        return "".join(
            e.get("text", "") for e in events if e.get("type") == "text"
        )

    def credential_mounts(self):
        """Return [(host_path, container_path)] for read-only mounts."""
        cred_dir = Path.home() / ".cursor"
        if cred_dir.exists():
            return [(str(cred_dir), "/tmp/_creds_cursor")]
        return []

    def credential_setup_script(self):
        """Shell snippet to copy credentials inside the container."""
        return 'mkdir -p "$HOME/.cursor"; cp -a /tmp/_creds_cursor/. "$HOME/.cursor/" 2>/dev/null; '

    def container_env(self):
        """Extra env vars for this agent's container."""
        return {}
```

## 3. That's it

No registration, no config change, no factory. The discovery system in `agents/__init__.py` scans for `AgentAdapter` subclasses automatically.

The new agent is immediately available via CLI: `crabline run autoresearch --builder cursor`

## Key details

- **`name`** must be unique across all adapters
- **`build_command`** returns the full command for `docker run ... bash -c '...; exec "$@"' -- <your command>`
- **Credentials** are mounted read-only, then your `credential_setup_script` copies them to writable paths
- **`parse_event`** is called on every stdout line — return None to skip empty/noise lines
- **`extract_text`** runs after streaming completes to get the agent's final text output

See `agents/claude.py`, `agents/gemini.py`, and `agents/codex.py` for working examples.
