# Crabline v2 — Architecture Reference

## What It Is

Crabline v2 is a general-purpose multi-agent harness. It runs AI coding agents (Claude Code, Gemini CLI, Codex CLI) inside Docker containers, orchestrates them through configurable workflows, and evaluates results against measurable objectives.

The first workflow is the **autoresearch loop** — an automated ML experiment pipeline where one agent thinks and another builds. But the architecture supports any multi-agent task: prompt engineering, collaborative writing, code optimization, or anything else you can define as roles + a pipeline.

**The key idea:** you pick which agent handles which role. `--thinker gemini --builder claude`, or `--thinker claude --builder claude`, or any mix. The harness doesn't care — each agent is just a CLI adapter behind a uniform interface.

## Numbers

- **1,692 lines** of production code across 20 source files
- **73 tests** (unit + async orchestration + integration)
- **3 agent adapters** (Claude, Gemini, Codex)
- **1 workflow** (autoresearch) with the architecture supporting unlimited more
- **3 module stubs** (GitHub hub, dashboard, bootstrap) ready for implementation
- **0 external dependencies** beyond PyYAML

## Architecture: Three Plugin Axes

Everything is organized around three independently extensible axes:

```
crabline-v2/
├── agents/          WHO does the work (Claude, Gemini, Codex, ...)
├── workflows/       WHAT they do (autoresearch, prompt engineering, ...)
├── modules/         OPTIONAL capabilities (dashboards, GitHub integration, ...)
└── core/            THE HARNESS (Docker, workspace, runner, state, config, CLI)
```

All three axes use the same pattern: **auto-discovery**. Drop a file in the directory, subclass the base class, and it's available. No registration, no factories, no config changes.

The shared discovery mechanism lives in `core/discovery.py`:

```python
def discover_plugins(package_path, package_name, base_class):
    """Scan a package directory for subclasses of base_class.
    Returns {name: instance} for each discovered subclass."""
```

All three `__init__.py` files (agents, workflows, modules) delegate to this single function, keeping the pattern DRY.

---

## Agent Adapters (`agents/`)

Each agent adapter encapsulates one CLI tool's quirks. The harness never contains agent-specific logic — it's all behind the `AgentAdapter` interface.

### The interface (agents/base.py)

```python
class AgentAdapter(ABC):
    name: str                           # "claude", "gemini", "codex"

    def build_command(prompt, system_prompt, model) -> list[str]
    def parse_event(raw_line) -> dict | None     # default: JSON or raw_text
    def extract_text(events) -> str
    def credential_mounts() -> list[tuple[str, str]]
    def credential_setup_script() -> str
    def container_env() -> dict[str, str]
```

`parse_event` has a concrete default implementation (`_parse_json_or_raw`) that handles the common case — try JSON, fall back to `{"type": "raw_text"}`. Adapters only override it if they need custom parsing.

### How the three agents differ

| | Claude | Gemini | Codex |
|---|---|---|---|
| **Command** | `claude -p <prompt>` | `gemini -y -p <prompt>` | `codex exec ... <prompt>` |
| **Prompt delivery** | `-p` flag | `-p` flag | positional (last arg) |
| **System prompt** | `--append-system-prompt` | prepended to prompt | prepended to prompt |
| **Output format** | `--output-format stream-json --verbose` | `--output-format stream-json` | `--json` |
| **Non-interactive** | `--dangerously-skip-permissions` | `-y` | `--dangerously-bypass-approvals-and-sandbox` |
| **Session** | `--no-session-persistence` | (none needed) | `--ephemeral` |
| **Env vars** | `CLAUDE_CODE_SKIP_FIRST_RUN=1` | (none) | (none) |
| **Credential dir** | `~/.claude/` | `~/.gemini/` | `~/.codex/` |
| **Git required?** | No | No | Yes |

### Adding a new agent

Create `agents/cursor.py`, subclass `AgentAdapter`, implement the 5 abstract methods. Done. The CLI automatically adds `--builder cursor` and `--thinker cursor` flags.

See `docs/adding-agents.md` for a complete walkthrough.

---

## Workflows (`workflows/`)

A workflow defines **what** the agents do. It declares the roles it needs and provides an async `run()` method that orchestrates the pipeline.

### The interface (workflows/base.py)

```python
class Workflow(ABC):
    name: str           # "autoresearch"
    description: str    # human-readable one-liner
    roles: list[str]    # ["thinker", "builder"]

    async def run(self, runner, role_assignments, config) -> dict
```

The `runner` parameter gives workflows access to:
- `await runner.invoke_agent(role, prompt, system_prompt, workspace)` — call an agent in Docker
- `await runner.run_command(workspace, command, gpu=True)` — run a bare command in Docker
- `runner.state.save/load/list/generate_id` — JSON file persistence
- `runner.fire_hook(event_name, **kwargs)` — notify modules

### The autoresearch workflow (workflows/autoresearch.py)

This is the Crabline research loop, ported from v1 and cleaned up:

```
1. THINKER generates a research note (analysis of recent experiments)
2. THINKER proposes 3-5 experiments (informed by the note)
3. Best proposal selected (weighted: structural > hyperparameter > cosmetic)
4. BUILDER edits the workspace to implement the proposal
5. Training runs in Docker with GPU access
6. Metrics parsed (val_bpb from stdout)
7. Keep (promote workspace + git branch) or discard (cleanup)
8. Lifecycle hooks fire → modules respond
```

The two-phase thinker invocation (research note, then proposals) gives the agent institutional memory — it sees what worked, what failed, and why before proposing new experiments.

**Proposal selection** uses a weighted score: `harness_mutation` (structural changes) scores highest, `intra_harness` (hyperparameter tuning) scores second, and cosmetic changes score lowest. Within each class, longer, more detailed proposals score higher. This prioritizes ambitious experiments over safe tweaks.

**Metrics parsing** looks for the last `val_bpb=<float>` or `val_bpb: <float>` in training stdout — the same convention as `prepare.py` in the original autoresearch setup.

### Adding a new workflow

Create `workflows/prompt_engineer.py`, declare your roles, implement `run()`. The CLI auto-discovers it and adds role flags.

See `docs/adding-workflows.md`.

---

## Modules (`modules/`)

Modules are optional lifecycle hooks. They observe events but don't control flow.

### The interface (modules/base.py)

```python
class Module:
    name: str
    description: str

    def on_cycle_start(**kwargs)
    def on_cycle_end(**kwargs)
    def on_agent_invoke(**kwargs)
    def on_agent_response(**kwargs)
    def on_experiment_complete(**kwargs)
    def on_keep(**kwargs)
    def on_discard(**kwargs)
```

All hooks are **synchronous**. Modules that need I/O should use fire-and-forget threads. If a hook raises an exception, the runner logs it and continues — modules never crash the core loop.

The runner fires `on_cycle_start/end` and `on_agent_invoke/response` automatically. Workflow-specific hooks (`on_experiment_complete`, `on_keep`, `on_discard`) are fired by the workflow via `runner.fire_hook()`.

### Current modules (stubs)

- **github_hub** — submit experiment results to a shared GitHub repo
- **dashboard** — local web UI for monitoring progress
- **bootstrap** — replay historical improvement path as milestones

All three are stub implementations ready to be built out.

### Enabling modules

In `config/defaults.yaml`:
```yaml
modules:
  - dashboard
  - github_hub
```

Or via CLI: `--modules dashboard,github_hub` or `--modules none`.

See `docs/adding-modules.md`.

---

## Core: The Harness (`core/`)

### Docker Execution (`core/docker.py`)

The heart of the sandboxing model. Every agent invocation and every training run executes inside a Docker container.

**`DockerExecutor`** manages the full lifecycle:

1. Build the `docker run` command with resource limits, credential mounts, and env vars
2. Inject a startup script that copies credentials, git-inits the workspace, and `exec`s the agent
3. Stream stdout line-by-line, parsing each line through the agent's `parse_event()`
4. Enforce timeouts — kill the container if it exceeds the limit
5. Detect changed files via `git diff` after the agent exits
6. Return an `AgentResult` dataclass with text, events, exit code, changed files, and duration

**Security model:**
- `--rm` — container auto-removes on exit
- `--user $(uid):$(gid)` — runs as host user for correct file ownership
- `--memory 4g`, `--cpus 2`, `--pids-limit 256` — resource caps
- `--security-opt no-new-privileges` — no privilege escalation
- Credentials mounted read-only, copied to writable paths inside
- Only the workspace is read-write
- `HOME=/tmp/agent-home` — writable home that isn't the host's

**Critical details** (easy to miss in a rewrite):
- `git config --global --add safe.directory /workspace` — needed because UID/GID mismatch triggers git's safety check
- `CI=true` + `CLAUDE_CODE_SKIP_FIRST_RUN=1` — prevents interactive first-run prompts
- 10MB stdout buffer — default 64KB causes stalls on large output
- stderr merged into stdout — separating them loses error messages
- `exec "$@"` — replaces bash with the CLI process for clean PID 1

### Workspace Management (`core/workspace.py`)

Three-layer isolation:

```
Source repo          → NEVER touched by agents
  ↓ copy
Scratch workspace    → Mounted into Docker, agent edits directly
  ↓ promote (if kept)
Source repo + branch → Git branch with winning changes
```

Functions: `prepare_workspace`, `diff_workspaces` (SHA-256 comparison), `promote_workspace`, `cleanup_workspace`.

### Runner (`core/runner.py`)

The orchestrator. Connects everything:

1. Loads the workflow by name
2. Resolves role → agent assignments (CLI flags > config > default "claude")
3. Provides `invoke_agent()` and `run_command()` for workflows to call
4. Fires lifecycle hooks on all enabled modules
5. Ensures the Docker image exists before first use

### State (`core/state.py`)

Flat JSON files on disk. One file per record, organized by category:

```
state/
├── experiments/     exp-20260314-abc123.json
├── proposals/       prop-20260314-def456.json
├── research_notes/  note-20260314-789abc.json
├── runs/            run-20260314-xyz.log
└── workspaces/      (scratch copies)
```

`StateManager` provides `save()`, `load()`, `list()` with optional filtering, and `generate_id()` for timestamp+UUID identifiers.

### Config (`core/config.py`)

YAML defaults (`config/defaults.yaml`) merged with CLI overrides via deep merge. The config is a nested dict — see `core/types.py` for the `CrablineConfig`, `DockerConfig`, and `AutoresearchConfig` TypedDicts.

### CLI (`core/cli.py`)

Argparse with dynamic role flags:

```bash
crabline run autoresearch --thinker gemini --builder claude
crabline run autoresearch --thinker claude --builder claude  # all Claude
crabline list-agents
crabline list-workflows
crabline status
crabline -v run autoresearch  # debug logging
```

Role flags (`--thinker`, `--builder`) are generated automatically from the workflow's `roles` list. If a workflow declares `roles: ["writer", "editor"]`, the CLI adds `--writer` and `--editor` flags.

Per-run log files are written to `state/runs/{run-id}.log`.

### Types (`core/types.py`)

TypedDicts for structured data flowing through the system:

- `CrablineConfig` — top-level config shape
- `DockerConfig` — container resource settings
- `AutoresearchConfig` — autoresearch workflow settings
- `CommandResult` — return type from `run_command()`
- `WorkspaceDiff` — return type from `diff_workspaces()`

### Discovery (`core/discovery.py`)

The shared `discover_plugins()` function that all three plugin axes use. Scans a package directory for subclasses of a base type, instantiates each, and returns `{name: instance}`.

---

## Data Flow: One Autoresearch Cycle

```
CLI parses args
  → Runner resolves roles: thinker=gemini, builder=claude
  → Runner.run()
    → DockerExecutor.ensure_image()
    → fire_hook("on_cycle_start")
    → AutoresearchWorkflow.run()
      → Load baseline from state/experiments/
      → Build planning context (last 10 experiments)
      │
      → invoke_agent("thinker", research_note_prompt)
      │   → DockerExecutor.run(GeminiAdapter, prompt, workspace=None)
      │   → Container: gemini -y -p "..." --output-format stream-json
      │   → Stream stdout, parse events, extract text
      │   → Return AgentResult(text="Analysis: ...")
      → Save research note to state/research_notes/
      │
      → invoke_agent("thinker", proposal_prompt + research_note)
      │   → Same flow, returns proposal JSON
      → Parse proposals, select best
      → Save proposals to state/proposals/
      │
      → prepare_workspace(source_repo, experiment_id)
      │   → Copy source to state/workspaces/{exp-id}/
      │
      → invoke_agent("builder", implementation_prompt, workspace=scratch)
      │   → DockerExecutor.run(ClaudeAdapter, prompt, workspace=scratch)
      │   → Container: claude -p "..." --output-format stream-json
      │   → Agent edits files directly in /workspace
      │   → Return AgentResult(changed_files=["train.py"])
      │
      → run_command(workspace, "uv run train.py", gpu=True)
      │   → DockerExecutor.run_command(workspace, command, gpu=True)
      │   → Container runs training with GPU access
      │   → Return {stdout: "...val_bpb=1.17...", exit_code: 0}
      │
      → Parse val_bpb from stdout
      → Compare against baseline
      │
      ├─ KEPT: promote_workspace → git branch, fire_hook("on_keep")
      └─ DISCARDED: cleanup_workspace, fire_hook("on_discard")
      │
      → Save experiment record to state/experiments/
      → fire_hook("on_experiment_complete")
    → fire_hook("on_cycle_end")
  → Print JSON result
```

---

## What's Different From v1

| Aspect | v1 (crabline/) | v2 (crabline-v2/) |
|--------|---------------|-------------------|
| **Size** | 6,900 lines, 22 files | 1,692 lines, 20 files |
| **main.py** | 4,160 lines, 142 functions, 0 docstrings | No monolith — largest file is 283 lines |
| **Agent logic** | Hardcoded if/elif chains, scattered across files | Encapsulated in adapter classes, auto-discovered |
| **Server** | FastAPI middleman between harness and Docker | Direct Docker management, no server |
| **Types** | Everything is `dict` | TypedDicts, dataclasses, typed returns |
| **Discovery** | Manual registration, hardcoded agent names | Auto-discovery via package scanning |
| **State** | 7 copy-pasted list functions, 14 mkdir calls per read | Generic StateManager, lazy directory creation |
| **Tests** | 0 | 73 |
| **Docs** | 0 | README + 3 extensibility guides |
| **Extensibility** | Adding an agent requires editing 7+ files | Adding an agent = 1 new file |

---

## Configuration Reference

`config/defaults.yaml`:

```yaml
docker:
  image: crabline-sandbox      # Docker image name
  memory_limit: 4g             # Container memory cap
  cpus: 2                      # CPU allocation
  pids_limit: 256              # Max processes
  timeout: 1800                # Default agent timeout (seconds)

roles:
  thinker: gemini              # Default thinker agent
  builder: claude              # Default builder agent

workflow: autoresearch          # Default workflow

modules: []                    # Enabled modules (empty for now)

state_dir: ./state             # Where state files live

autoresearch:
  source_repo: ..              # Path to the ML repo
  train_command: "uv run train.py"
  time_budget: 300             # Training budget in seconds
  track_id: "4090-5min-build"  # Experiment track identifier
```

CLI flags override config values. `--thinker claude` overrides `roles.thinker`.

---

## Test Suite

```
tests/
├── test_agents.py              # 19 tests — command building, parsing, credentials
├── test_agent_discovery.py     #  3 tests — auto-discovery, get_agent, unknown raises
├── test_async_orchestration.py #  5 tests — runner invoke, workflow pipeline, timeout
├── test_autoresearch.py        #  9 tests — metadata, metrics parsing, proposal parsing
├── test_config.py              #  3 tests — YAML loading, deep merge, missing file
├── test_docker.py              #  4 tests — AgentResult, docker command building
├── test_integration.py         #  7 tests — full-stack discovery, CLI parser, runner
├── test_module_discovery.py    #  7 tests — stub discovery, loading, filtering
├── test_runner.py              #  3 tests — role resolution, hook dispatch, error isolation
├── test_state.py               #  7 tests — save/load, corrupt JSON, filtering, ID gen
├── test_workflow_discovery.py  #  2 tests — discovery, unknown raises
└── test_workspace.py           #  4 tests — prepare, diff, promote, cleanup
```

Run: `python -m pytest tests/ -v`

---

## Docker Image

`docker/Dockerfile` builds a sandbox image with all three CLI agents:

```dockerfile
FROM node:22-slim
# Install git, curl, python3, ripgrep
# Install claude-code, gemini-cli, codex via npm
# Set CLAUDE_CODE_SKIP_FIRST_RUN=1, CI=true
```

Build: `docker build -t crabline-sandbox docker/`

The image is agent-agnostic. The startup script (injected by DockerExecutor) handles agent-specific credential copying, git init, and process exec.
