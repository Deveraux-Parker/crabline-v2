# Crabline v2 Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a general-purpose multi-agent harness that runs AI agents in Docker containers, orchestrates them through configurable workflows, and evaluates results against measurable objectives.

**Architecture:** Three plugin axes (agents, workflows, modules) auto-discovered from directories. Core harness manages Docker containers directly (no server). Async throughout, with `asyncio.run()` at the CLI boundary. State is flat JSON files on disk.

**Tech Stack:** Python 3.11+, asyncio, argparse, PyYAML, Docker CLI (subprocess), no other external deps.

**Spec:** `docs/superpowers/specs/2026-03-14-crabline-v2-design.md`

---

## Chunk 1: Project Skeleton + State + Config

### Task 1: Project skeleton and pyproject.toml

**Files:**
- Create: `pyproject.toml`
- Create: `agents/__init__.py`
- Create: `agents/base.py`
- Create: `workflows/__init__.py`
- Create: `workflows/base.py`
- Create: `modules/__init__.py`
- Create: `modules/base.py`
- Create: `core/__init__.py`
- Create: `core/docker.py`
- Create: `core/workspace.py`
- Create: `core/runner.py`
- Create: `core/state.py`
- Create: `core/config.py`
- Create: `core/cli.py`
- Create: `config/defaults.yaml`
- Create: `docker/Dockerfile`
- Create: `.gitignore`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create pyproject.toml**

```toml
[project]
name = "crabline-v2"
version = "0.1.0"
description = "General-purpose multi-agent harness with Docker sandboxing"
requires-python = ">=3.11"
dependencies = ["pyyaml>=6.0"]

[project.scripts]
crabline = "core.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-asyncio>=0.23"]
```

- [ ] **Step 2: Create .gitignore**

```
state/
__pycache__/
*.pyc
.desloppify/
scorecard.png
```

- [ ] **Step 3: Create all empty `__init__.py` files and stub modules**

Every module file gets created as an empty file or minimal placeholder. The goal is a valid Python package structure that can be imported without errors.

`agents/__init__.py`, `workflows/__init__.py`, `modules/__init__.py`, `core/__init__.py`, `tests/__init__.py` — all empty.

`agents/base.py`, `workflows/base.py`, `modules/base.py`, `core/docker.py`, `core/workspace.py`, `core/runner.py`, `core/state.py`, `core/config.py`, `core/cli.py` — empty files for now (filled in subsequent tasks).

- [ ] **Step 4: Create config/defaults.yaml**

```yaml
docker:
  image: crabline-sandbox
  memory_limit: 4g
  cpus: 2
  pids_limit: 256
  timeout: 1800

roles:
  thinker: gemini
  builder: claude

workflow: autoresearch

# Modules to enable (empty for initial scope — dashboard/github_hub added later)
modules: []

state_dir: ./state

autoresearch:
  source_repo: ..
  train_command: "uv run train.py"
  time_budget: 300
  track_id: "4090-5min-build"
```

- [ ] **Step 5: Create docker/Dockerfile**

```dockerfile
# Crabline v2 sandbox — all three CLI agents in one image
FROM node:22-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl python3 python3-pip python3-venv ripgrep ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/local/bin/python

# Install CLI agents
RUN npm install -g @anthropic-ai/claude-code@latest
RUN npm install -g @google/gemini-cli@latest
RUN npm install -g @openai/codex@latest

RUN mkdir -p /root/.gemini /root/.claude /root/.codex /root/.config

WORKDIR /workspace

ENV CLAUDE_CODE_SKIP_FIRST_RUN=1
ENV CI=true

ENTRYPOINT []
```

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: crabline-v2 project skeleton"
```

---

### Task 2: State management (core/state.py)

**Files:**
- Create: `core/state.py`
- Create: `tests/test_state.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_state.py
import json
from pathlib import Path
from core.state import StateManager


def test_save_and_load(tmp_path):
    sm = StateManager(tmp_path)
    sm.save("experiments", "exp-001", {"val_bpb": 1.23, "kept": True})
    loaded = sm.load("experiments", "exp-001")
    assert loaded == {"val_bpb": 1.23, "kept": True}


def test_load_missing_returns_none(tmp_path):
    sm = StateManager(tmp_path)
    assert sm.load("experiments", "nonexistent") is None


def test_load_corrupt_json_returns_none(tmp_path):
    sm = StateManager(tmp_path)
    cat_dir = tmp_path / "experiments"
    cat_dir.mkdir()
    (cat_dir / "bad.json").write_text("not json{{{")
    assert sm.load("experiments", "bad") is None


def test_list_empty(tmp_path):
    sm = StateManager(tmp_path)
    assert sm.list("experiments") == []


def test_list_returns_all(tmp_path):
    sm = StateManager(tmp_path)
    sm.save("experiments", "a", {"n": 1})
    sm.save("experiments", "b", {"n": 2})
    results = sm.list("experiments")
    assert len(results) == 2


def test_list_with_filter(tmp_path):
    sm = StateManager(tmp_path)
    sm.save("experiments", "a", {"kept": True})
    sm.save("experiments", "b", {"kept": False})
    kept = sm.list("experiments", filter_fn=lambda r: r.get("kept"))
    assert len(kept) == 1
    assert kept[0]["kept"] is True


def test_generate_id_format(tmp_path):
    sm = StateManager(tmp_path)
    id_ = sm.generate_id("exp")
    assert id_.startswith("exp-")
    parts = id_.split("-")
    assert len(parts) >= 3  # prefix-timestamp-uuid
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/deveraux/Desktop/autotrain/autoresearch-master/crabline-v2 && python -m pytest tests/test_state.py -v`
Expected: FAIL — `StateManager` not implemented.

- [ ] **Step 3: Implement StateManager**

```python
# core/state.py
"""JSON file state management — flat files on disk, one per record."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)


class StateManager:
    """Simple JSON file CRUD.

    Records are stored as ``{state_dir}/{category}/{id}.json``.
    Categories are just subdirectories — no schema enforcement at this level.
    """

    def __init__(self, state_dir: Path) -> None:
        self.root = Path(state_dir)

    def save(self, category: str, id: str, payload: dict) -> None:
        """Save a JSON record. Creates the category directory if needed."""
        cat_dir = self.root / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        path = cat_dir / f"{id}.json"
        path.write_text(json.dumps(payload, indent=2, default=str))

    def load(self, category: str, id: str) -> dict | None:
        """Load a JSON record by ID. Returns None if missing or corrupt."""
        path = self.root / category / f"{id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load %s: %s", path, exc)
            return None

    def list(
        self,
        category: str,
        filter_fn: Callable[[dict], bool] | None = None,
    ) -> list[dict]:
        """List all records in a category, optionally filtered."""
        cat_dir = self.root / category
        if not cat_dir.is_dir():
            return []
        results = []
        for path in sorted(cat_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if filter_fn is None or filter_fn(record):
                results.append(record)
        return results

    def generate_id(self, prefix: str) -> str:
        """Generate a unique ID: {prefix}-{timestamp}-{uuid6}."""
        now = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        short_uuid = uuid.uuid4().hex[:6]
        return f"{prefix}-{now}-{short_uuid}"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/deveraux/Desktop/autotrain/autoresearch-master/crabline-v2 && python -m pytest tests/test_state.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add core/state.py tests/test_state.py
git commit -m "feat: StateManager — JSON file CRUD for experiment records"
```

---

### Task 3: Config loading (core/config.py)

**Files:**
- Create: `core/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_config.py
from pathlib import Path
from core.config import load_config


def test_load_defaults(tmp_path):
    defaults = tmp_path / "defaults.yaml"
    defaults.write_text("docker:\n  image: test-image\nroles:\n  thinker: gemini\n")
    cfg = load_config(defaults_path=defaults)
    assert cfg["docker"]["image"] == "test-image"
    assert cfg["roles"]["thinker"] == "gemini"


def test_cli_overrides_merge(tmp_path):
    defaults = tmp_path / "defaults.yaml"
    defaults.write_text("docker:\n  image: test-image\nroles:\n  thinker: gemini\n")
    cfg = load_config(defaults_path=defaults, overrides={"roles": {"thinker": "claude"}})
    assert cfg["roles"]["thinker"] == "claude"
    assert cfg["docker"]["image"] == "test-image"  # not clobbered


def test_missing_defaults_returns_empty():
    cfg = load_config(defaults_path=Path("/nonexistent/defaults.yaml"))
    assert isinstance(cfg, dict)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement config loading**

```python
# core/config.py
"""Config loading: defaults.yaml merged with CLI overrides."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _PACKAGE_ROOT / "config" / "defaults.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override wins on conflicts."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    defaults_path: Path = DEFAULT_CONFIG_PATH,
    overrides: dict[str, Any] | None = None,
) -> dict:
    """Load config from defaults.yaml, then merge CLI overrides on top.

    Args:
        defaults_path: Path to the YAML defaults file.
        overrides: Dict of CLI-provided overrides (nested keys ok).

    Returns:
        Merged config dict.
    """
    config: dict = {}
    if defaults_path.exists():
        try:
            with open(defaults_path) as f:
                config = yaml.safe_load(f) or {}
        except Exception as exc:
            logger.warning("Failed to load config from %s: %s", defaults_path, exc)
    if overrides:
        config = _deep_merge(config, overrides)
    return config
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_config.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add core/config.py tests/test_config.py
git commit -m "feat: config loader — YAML defaults with deep merge overrides"
```

---

## Chunk 2: Agent Adapters

### Task 4: AgentAdapter base class

**Files:**
- Create: `agents/base.py`

- [ ] **Step 1: Write the base class**

```python
# agents/base.py
"""AgentAdapter base class — the interface all agent adapters implement."""

from __future__ import annotations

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

    name: str  # "claude", "gemini", "codex" — set by each subclass

    @abstractmethod
    def build_command(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str = "default",
    ) -> list[str]:
        """Return the full CLI command to run inside the Docker container.

        Example return: ["claude", "-p", prompt, "--output-format", "stream-json"]
        """

    @abstractmethod
    def parse_event(self, raw_line: str) -> dict | None:
        """Parse one line of CLI stdout into a structured event dict.

        Returns a dict with at minimum a ``type`` key, or None to skip
        the line (empty, whitespace, non-JSON).
        """

    @abstractmethod
    def extract_text(self, events: list[dict]) -> str:
        """Extract the final text response from collected events.

        Called after streaming completes to get the agent's actual text
        output from the accumulated event list.
        """

    @abstractmethod
    def credential_mounts(self) -> list[tuple[str, str]]:
        """Return (host_path, container_path) pairs for credential volume mounts.

        These are mounted read-only.  The credential_setup_script copies
        them to writable locations inside the container.
        """

    @abstractmethod
    def credential_setup_script(self) -> str:
        """Return a shell snippet to run inside the container before the agent.

        Copies credentials from read-only mounts to writable paths,
        does any agent-specific init (e.g., Codex needs a git repo).
        """

    @abstractmethod
    def container_env(self) -> dict[str, str]:
        """Return extra environment variables for this agent's container."""
```

- [ ] **Step 2: Commit**

```bash
git add agents/base.py
git commit -m "feat: AgentAdapter ABC — interface for all agent adapters"
```

---

### Task 5: Claude adapter

**Files:**
- Create: `agents/claude.py`
- Create: `tests/test_agents.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_agents.py
"""Tests for agent adapters — command building, event parsing, credentials."""

import json
from agents.claude import ClaudeAdapter


def test_claude_build_command_basic():
    a = ClaudeAdapter()
    cmd = a.build_command("hello world")
    assert cmd[0] == "claude"
    assert "-p" in cmd
    assert "hello world" in cmd
    assert "--output-format" in cmd
    assert "--dangerously-skip-permissions" in cmd
    assert "--no-session-persistence" in cmd


def test_claude_build_command_with_model():
    a = ClaudeAdapter()
    cmd = a.build_command("test", model="opus")
    assert "--model" in cmd
    assert "opus" in cmd


def test_claude_build_command_with_system_prompt():
    a = ClaudeAdapter()
    cmd = a.build_command("test", system_prompt="be concise")
    assert "--append-system-prompt" in cmd
    assert "be concise" in cmd


def test_claude_build_command_default_model_omitted():
    a = ClaudeAdapter()
    cmd = a.build_command("test", model="default")
    assert "--model" not in cmd


def test_claude_parse_event_valid_json():
    a = ClaudeAdapter()
    line = json.dumps({"type": "assistant", "content": [{"text": "hi"}]})
    event = a.parse_event(line)
    assert event is not None
    assert event["type"] == "assistant"


def test_claude_parse_event_empty_line():
    a = ClaudeAdapter()
    assert a.parse_event("") is None
    assert a.parse_event("   ") is None


def test_claude_parse_event_non_json():
    a = ClaudeAdapter()
    event = a.parse_event("some raw text output")
    assert event is not None
    assert event["type"] == "raw_text"


def test_claude_extract_text():
    a = ClaudeAdapter()
    events = [
        {"type": "assistant", "content": [{"type": "text", "text": "hello "}]},
        {"type": "assistant", "content": [{"type": "text", "text": "world"}]},
        {"type": "result", "result": "done"},
    ]
    text = a.extract_text(events)
    assert "hello" in text
    assert "world" in text


def test_claude_credential_mounts():
    a = ClaudeAdapter()
    mounts = a.credential_mounts()
    assert any("/tmp/_creds_claude" in m[1] for m in mounts)


def test_claude_container_env():
    a = ClaudeAdapter()
    env = a.container_env()
    assert env.get("CLAUDE_CODE_SKIP_FIRST_RUN") == "1"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_agents.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement ClaudeAdapter**

```python
# agents/claude.py
"""Claude Code CLI adapter.

Command reference::

    claude -p <prompt>
        --output-format stream-json   # Structured JSON streaming
        --verbose                     # Required with stream-json
        --dangerously-skip-permissions # Non-interactive (Docker is sandbox)
        --no-session-persistence      # Don't persist session state
        [--model <model>]             # Optional model override
        [--append-system-prompt <sp>] # Optional system prompt

Credential files (from ~/.claude/)::

    .credentials.json, settings.json, settings.local.json, CLAUDE.md

Also mounts ~/.claude.json as a home-level config file.
"""

from __future__ import annotations

import json
from pathlib import Path

from .base import AgentAdapter


class ClaudeAdapter(AgentAdapter):
    """Adapter for Claude Code CLI."""

    name = "claude"

    def build_command(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str = "default",
    ) -> list[str]:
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

    def parse_event(self, raw_line: str) -> dict | None:
        stripped = raw_line.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return {"type": "raw_text", "text": stripped}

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
        claude_json = Path.home() / ".claude.json"
        if claude_json.exists():
            mounts.append((str(claude_json), "/tmp/_home_claude_claude.json"))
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_agents.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/claude.py tests/test_agents.py
git commit -m "feat: ClaudeAdapter — Claude Code CLI agent adapter"
```

---

### Task 6: Gemini adapter

**Files:**
- Create: `agents/gemini.py`
- Modify: `tests/test_agents.py` (append Gemini tests)

- [ ] **Step 1: Write failing tests — append to tests/test_agents.py**

```python
from agents.gemini import GeminiAdapter


def test_gemini_build_command_basic():
    a = GeminiAdapter()
    cmd = a.build_command("hello")
    assert cmd[0] == "gemini"
    assert "-y" in cmd
    assert "-p" in cmd
    assert "--output-format" in cmd


def test_gemini_system_prompt_ignored():
    """Gemini CLI does not support system prompts — they get folded into the prompt."""
    a = GeminiAdapter()
    cmd = a.build_command("hello", system_prompt="be concise")
    assert "--append-system-prompt" not in cmd
    # System prompt should be prepended to the user prompt
    prompt_idx = cmd.index("-p") + 1
    assert "be concise" in cmd[prompt_idx]


def test_gemini_credential_mounts():
    a = GeminiAdapter()
    mounts = a.credential_mounts()
    assert any("/tmp/_creds_gemini" in m[1] for m in mounts)


def test_gemini_extract_text():
    a = GeminiAdapter()
    events = [
        {"type": "message", "delta": "hello "},
        {"type": "message", "delta": "world"},
        {"type": "result", "result": "done"},
    ]
    text = a.extract_text(events)
    assert "hello" in text
    assert "world" in text


def test_gemini_parse_event_valid():
    a = GeminiAdapter()
    line = json.dumps({"type": "message", "delta": "hi"})
    event = a.parse_event(line)
    assert event is not None
    assert event["type"] == "message"
```

- [ ] **Step 2: Run tests to verify new ones fail**

Run: `python -m pytest tests/test_agents.py -v -k gemini`
Expected: FAIL.

- [ ] **Step 3: Implement GeminiAdapter**

```python
# agents/gemini.py
"""Gemini CLI adapter.

Command reference::

    gemini -y                         # Auto-accept (non-interactive)
        -p <prompt>
        --output-format stream-json   # Structured JSON streaming
        [--model <model>]             # Optional model override

Note: Gemini CLI does not support a separate system prompt flag.
System prompts are prepended to the user prompt.

Credential files (from ~/.gemini/)::

    oauth_creds.json, google_accounts.json, settings.json,
    state.json, installation_id, GEMINI.md
"""

from __future__ import annotations

import json
from pathlib import Path

from .base import AgentAdapter


class GeminiAdapter(AgentAdapter):
    """Adapter for Gemini CLI."""

    name = "gemini"

    def build_command(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str = "default",
    ) -> list[str]:
        # Gemini has no system prompt flag — prepend it to the prompt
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

    def parse_event(self, raw_line: str) -> dict | None:
        stripped = raw_line.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return {"type": "raw_text", "text": stripped}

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
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_agents.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/gemini.py tests/test_agents.py
git commit -m "feat: GeminiAdapter — Gemini CLI agent adapter"
```

---

### Task 7: Codex adapter

**Files:**
- Create: `agents/codex.py`
- Modify: `tests/test_agents.py` (append Codex tests)

- [ ] **Step 1: Write failing tests — append to tests/test_agents.py**

```python
from agents.codex import CodexAdapter


def test_codex_build_command_basic():
    a = CodexAdapter()
    cmd = a.build_command("hello")
    assert cmd[0] == "codex"
    assert cmd[1] == "exec"
    assert "--json" in cmd
    assert "--ephemeral" in cmd
    assert "--skip-git-repo-check" in cmd
    assert "--dangerously-bypass-approvals-and-sandbox" in cmd
    assert cmd[-1] == "hello"  # prompt is positional, last


def test_codex_build_command_model():
    a = CodexAdapter()
    cmd = a.build_command("test", model="o3")
    assert "-m" in cmd
    assert "o3" in cmd


def test_codex_extract_text():
    a = CodexAdapter()
    events = [
        {"type": "item.completed", "item": {
            "type": "agent_message",
            "content": [{"type": "text", "text": "hello world"}],
        }},
    ]
    text = a.extract_text(events)
    assert "hello world" in text


def test_codex_prompt_is_positional():
    """Codex takes prompt as positional arg, not -p flag."""
    a = CodexAdapter()
    cmd = a.build_command("fix the bug")
    assert "-p" not in cmd
    assert cmd[-1] == "fix the bug"
```

- [ ] **Step 2: Run tests to verify new ones fail**

Run: `python -m pytest tests/test_agents.py -v -k codex`
Expected: FAIL.

- [ ] **Step 3: Implement CodexAdapter**

```python
# agents/codex.py
"""Codex CLI adapter.

Command reference::

    codex exec                        # Non-interactive execution mode
        --json                        # JSONL output format
        --ephemeral                   # Don't save session
        --skip-git-repo-check         # Don't verify trusted repo
        --dangerously-bypass-approvals-and-sandbox
                                      # Docker IS the sandbox
        [-m <model>]                  # Optional model override
        <prompt>                      # Prompt as positional arg (last)

Note: Codex requires a git repo in the workspace.  The container
startup script handles git init.

Note: Codex does not support a separate system prompt.  System prompts
are prepended to the user prompt.

Credential files (from ~/.codex/)::

    auth.json, config.toml, version.json, rules/ directory
"""

from __future__ import annotations

import json
from pathlib import Path

from .base import AgentAdapter


class CodexAdapter(AgentAdapter):
    """Adapter for Codex CLI."""

    name = "codex"

    def build_command(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str = "default",
    ) -> list[str]:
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
        cmd.append(full_prompt)  # positional, must be last
        return cmd

    def parse_event(self, raw_line: str) -> dict | None:
        stripped = raw_line.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return {"type": "raw_text", "text": stripped}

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
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_agents.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/codex.py tests/test_agents.py
git commit -m "feat: CodexAdapter — Codex CLI agent adapter"
```

---

### Task 8: Agent auto-discovery

**Files:**
- Modify: `agents/__init__.py`
- Create: `tests/test_agent_discovery.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_agent_discovery.py
from agents import discover_agents, get_agent
from agents.base import AgentAdapter
import pytest


def test_discover_agents_finds_all_three():
    agents = discover_agents()
    names = {a.name for a in agents}
    assert "claude" in names
    assert "gemini" in names
    assert "codex" in names


def test_get_agent_by_name():
    agent = get_agent("claude")
    assert isinstance(agent, AgentAdapter)
    assert agent.name == "claude"


def test_get_agent_unknown_raises():
    with pytest.raises(ValueError, match="Unknown agent"):
        get_agent("nonexistent")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_agent_discovery.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement discovery**

```python
# agents/__init__.py
"""Agent adapter auto-discovery.

Scans this package for all AgentAdapter subclasses and provides
lookup by name.  Adding a new agent = adding a new file — no
registration needed.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from .base import AgentAdapter

_registry: dict[str, AgentAdapter] | None = None


def discover_agents() -> list[AgentAdapter]:
    """Scan the agents/ directory and return one instance of each adapter."""
    global _registry
    if _registry is not None:
        return list(_registry.values())

    _registry = {}
    package_dir = Path(__file__).parent
    for info in pkgutil.iter_modules([str(package_dir)]):
        if info.name == "base":
            continue
        module = importlib.import_module(f".{info.name}", package=__package__)
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, AgentAdapter)
                and attr is not AgentAdapter
                and hasattr(attr, "name")
            ):
                instance = attr()
                _registry[instance.name] = instance
    return list(_registry.values())


def get_agent(name: str) -> AgentAdapter:
    """Get an agent adapter by name. Raises ValueError if not found."""
    discover_agents()
    assert _registry is not None
    if name not in _registry:
        available = ", ".join(sorted(_registry.keys()))
        raise ValueError(f"Unknown agent: {name!r}. Available: {available}")
    return _registry[name]
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_agent_discovery.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/__init__.py tests/test_agent_discovery.py
git commit -m "feat: agent auto-discovery — scan agents/ dir for adapters"
```

---

## Chunk 3: Workflow + Module Base Classes + Discovery

### Task 9: Workflow base class and discovery

**Files:**
- Modify: `workflows/base.py`
- Modify: `workflows/__init__.py`
- Create: `tests/test_workflow_discovery.py`

- [ ] **Step 1: Write the Workflow base class**

```python
# workflows/base.py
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

    name: str           # "autoresearch", "prompt_engineer", etc.
    description: str    # Human-readable one-liner
    roles: list[str]    # ["thinker", "builder"] — roles this workflow needs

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
```

- [ ] **Step 2: Write workflow discovery**

```python
# workflows/__init__.py
"""Workflow auto-discovery — same pattern as agents/."""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from .base import Workflow

_registry: dict[str, Workflow] | None = None


def discover_workflows() -> list[Workflow]:
    """Scan workflows/ and return one instance of each."""
    global _registry
    if _registry is not None:
        return list(_registry.values())

    _registry = {}
    package_dir = Path(__file__).parent
    for info in pkgutil.iter_modules([str(package_dir)]):
        if info.name == "base":
            continue
        module = importlib.import_module(f".{info.name}", package=__package__)
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, Workflow)
                and attr is not Workflow
                and hasattr(attr, "name")
            ):
                instance = attr()
                _registry[instance.name] = instance
    return list(_registry.values())


def get_workflow(name: str) -> Workflow:
    """Get a workflow by name. Raises ValueError if not found."""
    discover_workflows()
    assert _registry is not None
    if name not in _registry:
        available = ", ".join(sorted(_registry.keys()))
        raise ValueError(f"Unknown workflow: {name!r}. Available: {available}")
    return _registry[name]
```

- [ ] **Step 3: Write tests**

```python
# tests/test_workflow_discovery.py
from workflows import discover_workflows, get_workflow
from workflows.base import Workflow
import pytest


def test_discover_finds_autoresearch():
    # Will pass once autoresearch.py is created (Task 13)
    # For now, just verify discovery runs without error
    workflows = discover_workflows()
    assert isinstance(workflows, list)


def test_get_workflow_unknown_raises():
    with pytest.raises(ValueError, match="Unknown workflow"):
        get_workflow("nonexistent_workflow_xyz")
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_workflow_discovery.py -v`
Expected: All PASS (discovery returns empty list for now, unknown raises).

- [ ] **Step 5: Commit**

```bash
git add workflows/base.py workflows/__init__.py tests/test_workflow_discovery.py
git commit -m "feat: Workflow ABC + auto-discovery from workflows/ dir"
```

---

### Task 10: Module base class and discovery

**Files:**
- Modify: `modules/base.py`
- Modify: `modules/__init__.py`
- Create: `tests/test_module_discovery.py`

- [ ] **Step 1: Write the Module base class**

```python
# modules/base.py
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
```

- [ ] **Step 2: Write module discovery**

```python
# modules/__init__.py
"""Module auto-discovery and loading."""

from __future__ import annotations

import importlib
import logging
import pkgutil
from pathlib import Path

from .base import Module

logger = logging.getLogger(__name__)

_all_modules: dict[str, type[Module]] | None = None


def discover_modules() -> dict[str, type[Module]]:
    """Scan modules/ and return {name: class} for all available modules."""
    global _all_modules
    if _all_modules is not None:
        return _all_modules

    _all_modules = {}
    package_dir = Path(__file__).parent
    for info in pkgutil.iter_modules([str(package_dir)]):
        if info.name == "base":
            continue
        module = importlib.import_module(f".{info.name}", package=__package__)
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, Module)
                and attr is not Module
                and hasattr(attr, "name")
                and attr.name
            ):
                _all_modules[attr.name] = attr
    return _all_modules


def load_enabled_modules(config: dict) -> list[Module]:
    """Load and instantiate only the modules listed in config."""
    enabled_names = config.get("modules", [])
    if not enabled_names:
        return []
    available = discover_modules()
    loaded = []
    for name in enabled_names:
        if name in available:
            loaded.append(available[name]())
            logger.info("Loaded module: %s", name)
        else:
            logger.warning("Module %r not found, skipping", name)
    return loaded
```

- [ ] **Step 3: Write stub modules (github_hub, dashboard, bootstrap)**

```python
# modules/github_hub.py
"""GitHub hub module — stub for future implementation."""
from .base import Module

class GitHubHubModule(Module):
    name = "github_hub"
    description = "Submit experiment results to a shared GitHub hub repo"

# modules/dashboard.py
"""Dashboard module — stub for future implementation."""
from .base import Module

class DashboardModule(Module):
    name = "dashboard"
    description = "Local web dashboard for monitoring experiment progress"

# modules/bootstrap.py
"""Bootstrap module — stub for future implementation."""
from .base import Module

class BootstrapModule(Module):
    name = "bootstrap"
    description = "Replay historical improvement path as measured milestones"
```

- [ ] **Step 4: Write tests**

```python
# tests/test_module_discovery.py
from modules import discover_modules, load_enabled_modules
from modules.base import Module


def test_discover_finds_stubs():
    available = discover_modules()
    assert "github_hub" in available
    assert "dashboard" in available
    assert "bootstrap" in available


def test_load_enabled_modules():
    config = {"modules": ["dashboard"]}
    loaded = load_enabled_modules(config)
    assert len(loaded) == 1
    assert loaded[0].name == "dashboard"


def test_load_no_modules():
    loaded = load_enabled_modules({"modules": []})
    assert loaded == []


def test_load_unknown_module_skipped():
    loaded = load_enabled_modules({"modules": ["nonexistent"]})
    assert loaded == []
```

- [ ] **Step 5: Run tests**

Run: `python -m pytest tests/test_module_discovery.py -v`
Expected: All PASS.

- [ ] **Step 6: Commit**

```bash
git add modules/ tests/test_module_discovery.py
git commit -m "feat: Module ABC + discovery + three stub modules"
```

---

## Chunk 4: Docker Executor + Workspace

### Task 11: Docker executor (core/docker.py)

**Files:**
- Modify: `core/docker.py`
- Create: `tests/test_docker.py`

- [ ] **Step 1: Write testable unit tests (no Docker needed)**

```python
# tests/test_docker.py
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


def test_docker_executor_build_docker_cmd():
    """Test the Docker command construction (without running anything)."""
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
        startup_script='echo "hi"; exec "$@"',
        agent_command=["claude", "-p", "hello"],
    )
    assert "docker" in cmd
    assert "run" in cmd
    assert "--rm" in cmd
    assert "test-image" in cmd
    assert any("2g" in c for c in cmd)
    assert any("FOO=bar" in c for c in cmd)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_docker.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement DockerExecutor**

```python
# core/docker.py
"""Docker container lifecycle — run agents and commands in sandboxed containers."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator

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
        docker_cfg = config.get("docker", {})
        self.image: str = docker_cfg.get("image", "crabline-sandbox")
        self.memory_limit: str = docker_cfg.get("memory_limit", "4g")
        self.cpus: int | float = docker_cfg.get("cpus", 2)
        self.pids_limit: int = docker_cfg.get("pids_limit", 256)
        self.default_timeout: int = docker_cfg.get("timeout", 1800)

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
        uid, gid = os.getuid(), os.getgid()
        cmd = [
            "docker", "run",
            "--rm",
            "-v", f"{workspace_path}:/workspace",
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
        for host_path, container_path in credential_volumes:
            cmd.extend(["-v", f"{host_path}:{container_path}:ro"])
        for key, value in env_vars.items():
            cmd.extend(["-e", f"{key}={value}"])
        cmd.append(self.image)

        # Startup script: create HOME, copy creds, git init, exec agent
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
        agent,  # AgentAdapter — avoid circular import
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

            # Detect changed files via git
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
                import shutil
                shutil.rmtree(temp_workspace, ignore_errors=True)

    async def run_command(
        self,
        workspace: Path,
        command: str,
        timeout: int = 600,
        gpu: bool = False,
    ) -> dict:
        """Run a bare shell command in a Docker container (no agent)."""
        uid, gid = os.getuid(), os.getgid()
        docker_cmd = [
            "docker", "run", "--rm",
            "-v", f"{workspace.resolve()}:/workspace",
            "-w", "/workspace",
            "--user", f"{uid}:{gid}",
            "-e", f"HOME={CONTAINER_HOME}",
            "--memory", self.memory_limit,
            "--cpus", str(self.cpus),
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(self.pids_limit),
        ]
        if gpu:
            docker_cmd.extend(["--gpus", "all"])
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
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_docker.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add core/docker.py tests/test_docker.py
git commit -m "feat: DockerExecutor — container lifecycle with timeout and change detection"
```

---

### Task 12: Workspace management (core/workspace.py)

**Files:**
- Modify: `core/workspace.py`
- Create: `tests/test_workspace.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_workspace.py
import os
from pathlib import Path
from core.workspace import prepare_workspace, diff_workspaces, cleanup_workspace

EXCLUDES = {".git", "__pycache__", ".venv", "state", "crabline", "crabline-v2", "IDEA"}


def test_prepare_workspace(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.py").write_text("x = 1")
    (source / ".git").mkdir()  # should be excluded
    (source / ".git" / "HEAD").write_text("ref")

    state_dir = tmp_path / "state"
    ws = prepare_workspace(source, "test-exp", state_dir=state_dir, excludes=EXCLUDES)

    assert ws.exists()
    assert (ws / "train.py").read_text() == "x = 1"
    assert not (ws / ".git").exists()  # excluded


def test_diff_workspaces(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "a.py").write_text("original")
    (base / "b.py").write_text("keep")

    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "a.py").write_text("modified")
    (candidate / "b.py").write_text("keep")
    (candidate / "c.py").write_text("new")

    diff = diff_workspaces(base, candidate)
    assert "a.py" in diff["modified"]
    assert "c.py" in diff["added"]
    assert "b.py" not in diff["modified"]


def test_promote_workspace(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.py").write_text("original")

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "train.py").write_text("modified")
    (scratch / "new_file.py").write_text("new")

    from core.workspace import promote_workspace
    promote_workspace(scratch, source)
    assert (source / "train.py").read_text() == "modified"
    assert (source / "new_file.py").read_text() == "new"


def test_cleanup_workspace(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "file.txt").write_text("data")
    cleanup_workspace(ws)
    assert not ws.exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_workspace.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement workspace module**

```python
# core/workspace.py
"""Workspace isolation — copy, diff, promote, cleanup."""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDES = {
    ".git", "__pycache__", ".venv", "node_modules",
    "state", "crabline", "crabline-v2", "IDEA",
    ".crabline_state", "autoresearch-ORIGINAL",
    ".desloppify",
}


def prepare_workspace(
    source: Path,
    name: str,
    state_dir: Path | None = None,
    excludes: set[str] | None = None,
) -> Path:
    """Copy source repo to a scratch workspace.

    Args:
        source: Path to the source repository.
        name: Unique name for this workspace (e.g., experiment ID).
        state_dir: Base directory for workspaces. Defaults to ./state.
        excludes: Directory/file names to skip during copy.

    Returns:
        Path to the created scratch workspace.
    """
    if state_dir is None:
        state_dir = Path("./state")
    if excludes is None:
        excludes = DEFAULT_EXCLUDES

    workspace = state_dir / "workspaces" / name
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)

    for item in source.iterdir():
        if item.name in excludes:
            continue
        dest = workspace / item.name
        if item.is_dir():
            shutil.copytree(item, dest, ignore=shutil.ignore_patterns(*excludes))
        else:
            shutil.copy2(item, dest)

    logger.info("Prepared workspace: %s", workspace)
    return workspace


def diff_workspaces(base: Path, candidate: Path) -> dict:
    """Compare two workspace directories.

    Returns:
        Dict with keys: added, modified, deleted (each a list of relative paths).
    """
    base_files = _file_hashes(base)
    candidate_files = _file_hashes(candidate)

    added = sorted(set(candidate_files) - set(base_files))
    deleted = sorted(set(base_files) - set(candidate_files))
    modified = sorted(
        f for f in set(base_files) & set(candidate_files)
        if base_files[f] != candidate_files[f]
    )
    return {"added": added, "modified": modified, "deleted": deleted}


def promote_workspace(
    scratch: Path,
    source_repo: Path,
    branch_name: str | None = None,
) -> None:
    """Copy changed files from scratch workspace back to the source repo.

    If branch_name is provided, creates a git branch first.
    """
    if branch_name:
        _create_branch(source_repo, branch_name)

    diff = diff_workspaces(source_repo, scratch)
    for rel_path in diff["added"] + diff["modified"]:
        src_file = scratch / rel_path
        dst_file = source_repo / rel_path
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
    for rel_path in diff["deleted"]:
        dst_file = source_repo / rel_path
        if dst_file.exists():
            dst_file.unlink()
    logger.info("Promoted workspace to %s (%d files changed)",
                source_repo, len(diff["added"]) + len(diff["modified"]))


def cleanup_workspace(scratch: Path) -> None:
    """Remove a scratch workspace after discard."""
    if scratch.exists():
        shutil.rmtree(scratch)
        logger.info("Cleaned up workspace: %s", scratch)


def _file_hashes(directory: Path) -> dict[str, str]:
    """Return {relative_path: sha256_hex} for all files in directory."""
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(directory))
            hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _create_branch(repo: Path, branch_name: str) -> None:
    """Create a git branch in the source repo."""
    import subprocess
    subprocess.run(
        ["git", "checkout", "-b", branch_name],
        cwd=str(repo), check=True,
        capture_output=True,
    )
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_workspace.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add core/workspace.py tests/test_workspace.py
git commit -m "feat: workspace isolation — copy, diff, promote, cleanup"
```

---

## Chunk 5: Runner + CLI

### Task 13: Runner (core/runner.py)

**Files:**
- Modify: `core/runner.py`
- Create: `tests/test_runner.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_runner.py
"""Tests for Runner — uses mocks to avoid Docker dependency."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from core.runner import Runner


def test_runner_resolves_roles():
    """Runner should map role names to agent adapters."""
    with patch("core.runner.get_workflow") as mock_wf, \
         patch("core.runner.get_agent") as mock_agent, \
         patch("core.runner.load_enabled_modules", return_value=[]), \
         patch("core.runner.DockerExecutor"):
        mock_wf.return_value = MagicMock(roles=["thinker", "builder"])
        mock_agent.side_effect = lambda name: MagicMock(name=name)

        runner = Runner(
            workflow_name="autoresearch",
            role_overrides={"thinker": "gemini"},
            config={"roles": {"builder": "claude"}, "state_dir": "/tmp/test"},
        )
        assert runner.role_assignments["thinker"] == "gemini"
        assert runner.role_assignments["builder"] == "claude"


def test_runner_fire_hook():
    """fire_hook should call matching methods on all modules."""
    with patch("core.runner.get_workflow") as mock_wf, \
         patch("core.runner.get_agent"), \
         patch("core.runner.load_enabled_modules") as mock_modules, \
         patch("core.runner.DockerExecutor"):
        mock_wf.return_value = MagicMock(roles=[])
        module = MagicMock()
        module.on_cycle_start = MagicMock()
        mock_modules.return_value = [module]

        runner = Runner("test", {}, {"state_dir": "/tmp/t"})
        runner.fire_hook("on_cycle_start", context={"test": True})
        module.on_cycle_start.assert_called_once_with(context={"test": True})


def test_runner_fire_hook_module_error_doesnt_crash():
    """Module errors in hooks should be logged, not crash the runner."""
    with patch("core.runner.get_workflow") as mock_wf, \
         patch("core.runner.get_agent"), \
         patch("core.runner.load_enabled_modules") as mock_modules, \
         patch("core.runner.DockerExecutor"):
        mock_wf.return_value = MagicMock(roles=[])
        module = MagicMock()
        module.on_cycle_start = MagicMock(side_effect=RuntimeError("boom"))
        mock_modules.return_value = [module]

        runner = Runner("test", {}, {"state_dir": "/tmp/t"})
        # Should not raise
        runner.fire_hook("on_cycle_start", context={})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_runner.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement Runner**

```python
# core/runner.py
"""Runner — the central orchestrator that connects workflows, agents, and modules."""

from __future__ import annotations

import logging
from pathlib import Path

from agents import get_agent
from core.docker import AgentResult, DockerExecutor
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
    ) -> dict:
        """Run a shell command in a Docker container (no agent).

        Used by workflows for training runs, evaluation scripts, etc.
        """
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
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_runner.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add core/runner.py tests/test_runner.py
git commit -m "feat: Runner — orchestrator connecting workflows, agents, and modules"
```

---

### Task 14: CLI entry point (core/cli.py)

**Files:**
- Modify: `core/cli.py`

- [ ] **Step 1: Implement CLI**

```python
# core/cli.py
"""CLI entry point — argparse with dynamic role flags per workflow."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from agents import discover_agents
from core.config import load_config
from core.runner import Runner
from workflows import discover_workflows, get_workflow

logger = logging.getLogger(__name__)


def _cmd_run(args: argparse.Namespace) -> int:
    """Execute one cycle of a workflow."""
    config = load_config()
    overrides = {}
    if args.modules is not None:
        mods = [] if args.modules == "none" else args.modules.split(",")
        overrides["modules"] = mods
    config_merged = {**config, **overrides} if overrides else config

    workflow = get_workflow(args.workflow)
    role_overrides = {}
    for role in workflow.roles:
        value = getattr(args, role, None)
        if value:
            role_overrides[role] = value

    runner = Runner(args.workflow, role_overrides, config_merged)
    result = asyncio.run(runner.run())

    import json
    print(json.dumps(result, indent=2, default=str))
    return 0 if result.get("status") == "completed" else 1


def _cmd_list_agents(args: argparse.Namespace) -> int:
    agents = discover_agents()
    for a in agents:
        print(f"  {a.name}")
    return 0


def _cmd_list_workflows(args: argparse.Namespace) -> int:
    workflows = discover_workflows()
    for w in workflows:
        print(f"  {w.name}: {w.description}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from core.config import load_config
    from core.state import StateManager
    from pathlib import Path
    import json

    config = load_config()
    state = StateManager(Path(config.get("state_dir", "./state")))
    experiments = state.list("experiments")
    print(json.dumps({
        "total_experiments": len(experiments),
        "kept": len([e for e in experiments if e.get("kept")]),
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with dynamic role flags."""
    parser = argparse.ArgumentParser(
        prog="crabline",
        description="Crabline v2 — multi-agent harness with Docker sandboxing",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable debug logging",
    )
    sub = parser.add_subparsers(dest="command")

    # -- run ----------------------------------------------------------------
    run_parser = sub.add_parser("run", help="Execute one workflow cycle")
    run_parser.add_argument(
        "workflow", nargs="?", default=None,
        help="Workflow to run (default: from config)",
    )
    run_parser.add_argument(
        "--modules", default=None,
        help="Comma-separated module list, or 'none' to disable all",
    )

    # Add dynamic role flags for all known workflows
    agent_names = [a.name for a in discover_agents()]
    for wf in discover_workflows():
        for role in wf.roles:
            flag = f"--{role}"
            if not any(a.option_strings and flag in a.option_strings
                       for a in run_parser._actions):
                run_parser.add_argument(
                    flag, choices=agent_names, default=None,
                    help=f"Agent for the '{role}' role",
                )
    run_parser.set_defaults(func=_cmd_run)

    # -- list-agents --------------------------------------------------------
    la = sub.add_parser("list-agents", help="List available agent adapters")
    la.set_defaults(func=_cmd_list_agents)

    # -- list-workflows -----------------------------------------------------
    lw = sub.add_parser("list-workflows", help="List available workflows")
    lw.set_defaults(func=_cmd_list_workflows)

    # -- status -------------------------------------------------------------
    st = sub.add_parser("status", help="Show experiment status")
    st.set_defaults(func=_cmd_status)

    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )

    # Per-run log file
    if args.command == "run":
        from core.config import load_config
        from core.state import StateManager
        config = load_config()
        sm = StateManager(Path(config.get("state_dir", "./state")))
        run_id = sm.generate_id("run")
        log_dir = sm.root / "runs"
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{run_id}.log")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s"))
        logging.getLogger().addHandler(fh)

    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(0)

    # Resolve default workflow from config if not specified
    if args.command == "run" and args.workflow is None:
        config = load_config()
        args.workflow = config.get("workflow", "autoresearch")

    sys.exit(args.func(args))
```

- [ ] **Step 2: Commit**

```bash
git add core/cli.py
git commit -m "feat: CLI entry point — argparse with dynamic role flags"
```

---

## Chunk 6: Autoresearch Workflow

### Task 15: Autoresearch workflow

**Files:**
- Create: `workflows/autoresearch.py`
- Create: `tests/test_autoresearch.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_autoresearch.py
"""Tests for the autoresearch workflow — mocked agent calls."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from workflows.autoresearch import AutoresearchWorkflow


def test_autoresearch_metadata():
    wf = AutoresearchWorkflow()
    assert wf.name == "autoresearch"
    assert "thinker" in wf.roles
    assert "builder" in wf.roles


def test_parse_val_bpb():
    from workflows.autoresearch import _parse_val_bpb
    assert _parse_val_bpb("val_bpb=1.234") == pytest.approx(1.234)
    assert _parse_val_bpb("some output\nval_bpb=0.999\ndone") == pytest.approx(0.999)
    assert _parse_val_bpb("no metrics here") is None


def test_select_best_proposal():
    from workflows.autoresearch import _select_best_proposal
    proposals = [
        {"title": "LR tweak", "summary": "tune lr", "change_class": "intra_harness",
         "expected_upside": "marginal", "risk": "low", "patch_hint": "train.py"},
        {"title": "New arch", "summary": "add skip connections for better gradient flow across deep layers",
         "change_class": "harness_mutation",
         "expected_upside": "significant improvement in training stability", "risk": "medium", "patch_hint": "train.py"},
    ]
    selected = _select_best_proposal(proposals)
    assert selected["title"] == "New arch"  # structural > hyperparameter


def test_parse_proposals():
    from workflows.autoresearch import _parse_proposals
    import json
    raw = json.dumps({
        "proposals": [
            {"title": "Test", "summary": "Try X", "change_class": "intra_harness",
             "expected_upside": "better", "risk": "low", "patch_hint": "train.py"}
        ]
    })
    proposals = _parse_proposals(raw)
    assert len(proposals) == 1
    assert proposals[0]["title"] == "Test"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_autoresearch.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement autoresearch workflow**

```python
# workflows/autoresearch.py
"""Autoresearch workflow — the Crabline research loop.

Two roles:
    - **thinker**: Analyzes results, proposes experiments
    - **builder**: Implements the selected proposal in the workspace

Pipeline:
    1. Thinker generates experiment proposals
    2. Best proposal is selected
    3. Builder edits workspace to implement proposal
    4. Training command runs in Docker (with GPU)
    5. Metrics parsed, compared against baseline
    6. Keep or discard
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from .base import Workflow

if TYPE_CHECKING:
    from core.runner import Runner

logger = logging.getLogger(__name__)

_PROPOSAL_SYSTEM_PROMPT = (
    "You are a research-planning assistant inside Crabline. "
    "Propose experiments conservatively, preserve benchmark comparability, "
    "and stay inside the current 5-minute harness unless a benchmark-boundary "
    "change is absolutely necessary. Favor direct edits to the current training "
    "setup over new track proposals. When offering multiple ideas, diversify them. "
    "Return ONLY valid JSON with the format: "
    '{"proposals": [{"title": "...", "summary": "...", "change_class": "...", '
    '"expected_upside": "...", "risk": "...", "patch_hint": "..."}]}'
)

_BUILDER_SYSTEM_PROMPT = (
    "You are a code editor inside a Docker container. Your workspace is at "
    "/workspace. Edit the files directly to implement the requested experiment. "
    "Make minimal, focused changes. Do not add unnecessary imports or refactoring."
)


class AutoresearchWorkflow(Workflow):
    """The autoresearch loop: think, propose, build, train, evaluate."""

    name = "autoresearch"
    description = "Automated ML research loop with thinker + builder agents"
    roles = ["thinker", "builder"]

    async def run(
        self,
        runner: Runner,
        role_assignments: dict[str, str],
        config: dict,
    ) -> dict:
        ar_config = config.get("autoresearch", {})
        source_repo = Path(ar_config.get("source_repo", "..")).resolve()
        train_command = ar_config.get("train_command", "uv run train.py")
        track_id = ar_config.get("track_id", "default")

        # Load baseline
        experiments = runner.state.list("experiments",
            filter_fn=lambda e: e.get("track_id") == track_id and e.get("kept"))
        baseline_bpb = min(
            (e["val_bpb"] for e in experiments if "val_bpb" in e),
            default=float("inf"),
        )
        logger.info("Baseline val_bpb: %s", baseline_bpb)

        # Build planning context
        recent = runner.state.list("experiments",
            filter_fn=lambda e: e.get("track_id") == track_id)[-10:]
        context_lines = [f"Track: {track_id}", f"Baseline val_bpb: {baseline_bpb}"]
        for exp in recent:
            status = "KEPT" if exp.get("kept") else "discarded"
            context_lines.append(
                f"  {exp.get('experiment_id', '?')}: val_bpb={exp.get('val_bpb', '?')} ({status})"
            )
        planning_context = "\n".join(context_lines)

        # 1. Thinker generates research note (analysis of recent results)
        logger.info("Invoking thinker (%s) for research note...", role_assignments["thinker"])
        note_result = await runner.invoke_agent(
            role="thinker",
            prompt=(
                f"Given this research context:\n\n{planning_context}\n\n"
                "Analyze recent experiment results. Identify patterns, diagnose failures, "
                "and suggest promising directions. Return your analysis as plain text."
            ),
        )
        research_note = note_result.text
        note_id = runner.state.generate_id("note")
        runner.state.save("research_notes", note_id, {
            "note_id": note_id, "track_id": track_id,
            "agent": role_assignments["thinker"], "text": research_note,
        })
        logger.info("Research note saved: %s", note_id)

        # 2. Thinker proposes experiments (informed by research note)
        logger.info("Invoking thinker (%s) for proposals...", role_assignments["thinker"])
        thinker_result = await runner.invoke_agent(
            role="thinker",
            prompt=(
                f"Given this research context:\n\n{planning_context}\n\n"
                f"And this research note:\n\n{research_note}\n\n"
                "Propose 3-5 experiments."
            ),
            system_prompt=_PROPOSAL_SYSTEM_PROMPT,
        )

        proposals = _parse_proposals(thinker_result.text)
        if not proposals:
            logger.warning("Thinker returned no parseable proposals")
            return {"status": "failed", "reason": "no_proposals"}

        # 2. Select best proposal
        selected = _select_best_proposal(proposals)
        logger.info("Selected proposal: %s", selected.get("title", "untitled"))

        # Save proposal
        proposal_id = runner.state.generate_id("prop")
        runner.state.save("proposals", proposal_id, {
            "proposal_id": proposal_id,
            "track_id": track_id,
            "proposals": proposals,
            "selected": selected,
            "agent": role_assignments["thinker"],
        })

        # 3. Prepare workspace and invoke builder
        from core.workspace import prepare_workspace
        exp_id = runner.state.generate_id("exp")
        workspace = prepare_workspace(
            source_repo, exp_id,
            state_dir=runner.state.root,
        )

        builder_prompt = (
            f"Implement this experiment in the workspace:\n\n"
            f"Title: {selected.get('title')}\n"
            f"Summary: {selected.get('summary')}\n"
            f"Patch hint: {selected.get('patch_hint')}\n\n"
            f"Edit the files directly. Focus on train.py."
        )

        logger.info("Invoking builder (%s)...", role_assignments["builder"])
        builder_result = await runner.invoke_agent(
            role="builder",
            prompt=builder_prompt,
            system_prompt=_BUILDER_SYSTEM_PROMPT,
            workspace=workspace,
        )

        if builder_result.exit_code != 0:
            logger.warning("Builder failed with exit code %d", builder_result.exit_code)
            from core.workspace import cleanup_workspace
            cleanup_workspace(workspace)
            return {"status": "failed", "reason": "builder_failed", "exit_code": builder_result.exit_code}

        # 4. Run training
        logger.info("Running training: %s", train_command)
        train_result = await runner.run_command(
            workspace, train_command, gpu=True,
            timeout=ar_config.get("time_budget", 300) + 60,
        )

        # 5. Parse metrics
        val_bpb = _parse_val_bpb(train_result["stdout"])

        # 6. Keep or discard
        kept = val_bpb is not None and val_bpb < baseline_bpb

        record = {
            "experiment_id": exp_id,
            "track_id": track_id,
            "proposal_id": proposal_id,
            "proposal_title": selected.get("title", ""),
            "val_bpb": val_bpb,
            "baseline_bpb": baseline_bpb,
            "kept": kept,
            "builder_agent": role_assignments["builder"],
            "thinker_agent": role_assignments["thinker"],
            "builder_exit_code": builder_result.exit_code,
            "train_exit_code": train_result["exit_code"],
            "train_duration": train_result["duration"],
            "changed_files": builder_result.changed_files,
        }
        runner.state.save("experiments", exp_id, record)

        if kept:
            logger.info("KEPT: val_bpb=%.6f (baseline=%.6f)", val_bpb, baseline_bpb)
            from core.workspace import promote_workspace
            promote_workspace(workspace, source_repo, branch_name=f"crabline/{exp_id}")
            runner.fire_hook("on_keep", record=record)
        else:
            reason = "no_metrics" if val_bpb is None else f"val_bpb={val_bpb:.6f} >= baseline={baseline_bpb:.6f}"
            logger.info("DISCARDED: %s", reason)
            from core.workspace import cleanup_workspace
            cleanup_workspace(workspace)
            runner.fire_hook("on_discard", record=record)

        runner.fire_hook("on_experiment_complete", record=record)
        return {"status": "completed", "kept": kept, **record}


def _parse_val_bpb(stdout: str) -> float | None:
    """Extract the last val_bpb value from training output."""
    matches = re.findall(r"val_bpb[=:]?\s*([\d.]+)", stdout)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _select_best_proposal(proposals: list[dict]) -> dict:
    """Score and rank proposals. Structural > hyperparameter > cosmetic."""
    class_priority = {"harness_mutation": 3, "intra_harness": 2}

    def score(p: dict) -> float:
        s = class_priority.get(p.get("change_class", ""), 1) * 100
        s += min(len(p.get("summary", "")), 300) / 10
        s += min(len(p.get("expected_upside", "")), 200) / 10
        return s

    return max(proposals, key=score)


def _parse_proposals(raw_text: str) -> list[dict]:
    """Extract proposals from agent text output (handles JSON in fenced blocks or raw)."""
    # Try fenced JSON blocks first
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    candidates = fenced + [raw_text.strip()]

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("proposals"), list):
            return [
                {
                    "title": p.get("title", f"proposal {i+1}"),
                    "summary": p.get("summary", ""),
                    "change_class": p.get("change_class", "intra_harness"),
                    "expected_upside": p.get("expected_upside", ""),
                    "risk": p.get("risk", ""),
                    "patch_hint": p.get("patch_hint", ""),
                }
                for i, p in enumerate(parsed["proposals"])
                if isinstance(p, dict)
            ]

    # Brute-force scan for JSON objects
    decoder = json.JSONDecoder()
    for i, ch in enumerate(raw_text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(raw_text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("proposals"), list):
            return _parse_proposals(json.dumps(obj))
    return []
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_autoresearch.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add workflows/autoresearch.py tests/test_autoresearch.py
git commit -m "feat: autoresearch workflow — think, propose, build, train, evaluate"
```

---

## Chunk 7: Documentation + Final Integration

### Task 16: Extensibility documentation

**Files:**
- Create: `docs/adding-agents.md`
- Create: `docs/adding-workflows.md`
- Create: `docs/adding-modules.md`

- [ ] **Step 1: Write adding-agents.md**

Document: what to create, what methods to implement, examples of each method, how discovery works. Reference the existing adapters as examples.

- [ ] **Step 2: Write adding-workflows.md**

Document: the Workflow base class, how roles work, how to call `runner.invoke_agent()` and `runner.run_command()`, how to fire hooks for workflow-specific events.

- [ ] **Step 3: Write adding-modules.md**

Document: the Module base class, available hooks and their kwargs, how to enable/disable via config and CLI, that hooks are sync-only.

- [ ] **Step 4: Commit**

```bash
git add docs/
git commit -m "docs: adding agents, workflows, and modules — extensibility guides"
```

---

### Task 17: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README**

Cover: what crabline-v2 is, quick start (install, build Docker image, run), CLI usage examples, architecture overview (three plugin axes), link to extensibility docs.

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README — quickstart, CLI usage, architecture overview"
```

---

### Task 18: Integration smoke test

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration test**

Test that the full CLI can be imported and built, that agent/workflow/module discovery all work together, and that the runner can be instantiated with mocked Docker.

```python
# tests/test_integration.py
"""Integration tests — verify all pieces connect."""

from unittest.mock import patch, MagicMock
from core.cli import build_parser
from agents import discover_agents, get_agent
from workflows import discover_workflows
from modules import discover_modules


def test_cli_parser_builds():
    parser = build_parser()
    assert parser is not None


def test_all_agents_discovered():
    agents = discover_agents()
    names = {a.name for a in agents}
    assert names >= {"claude", "gemini", "codex"}


def test_autoresearch_workflow_discovered():
    workflows = discover_workflows()
    names = {w.name for w in workflows}
    assert "autoresearch" in names


def test_all_stub_modules_discovered():
    modules = discover_modules()
    assert "github_hub" in modules
    assert "dashboard" in modules
    assert "bootstrap" in modules


def test_runner_instantiation():
    with patch("core.runner.DockerExecutor"):
        from core.runner import Runner
        runner = Runner(
            workflow_name="autoresearch",
            role_overrides={"thinker": "gemini", "builder": "claude"},
            config={"state_dir": "/tmp/crabline-test", "modules": []},
        )
        assert runner.role_assignments["thinker"] == "gemini"
        assert runner.role_assignments["builder"] == "claude"
```

- [ ] **Step 2: Run all tests**

Run: `python -m pytest tests/ -v`
Expected: All PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: integration smoke tests — all pieces connect"
```

---

### Task 19: Run desloppify and address findings

- [ ] **Step 1: Scan**

```bash
cd /home/deveraux/Desktop/autotrain/autoresearch-master/crabline-v2
desloppify scan --path .
```

- [ ] **Step 2: Run the subjective review**

```bash
desloppify review --prepare --path .
```

- [ ] **Step 3: Work through `desloppify next` loop**

Fix issues flagged by desloppify, re-scan, repeat until strict score > 90.

- [ ] **Step 4: Commit fixes**

```bash
git add -A
git commit -m "refactor: desloppify quality pass — address code quality findings"
```
