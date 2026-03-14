# Crabline v2 Design Spec

## Overview

Crabline v2 is a general-purpose multi-agent harness that runs AI coding agents inside Docker containers, orchestrates them through configurable workflows, and evaluates results against measurable objectives. The first workflow is the autoresearch loop from Crabline v1, but the architecture supports arbitrary workflows (prompt engineering, collaborative writing, code optimization, etc.).

## Design Principles

1. **Docker is the sandbox.** Every agent invocation runs in a container. Agents have full freedom inside. The host is untouchable.
2. **Three plugin axes.** Agents (who), workflows (what), modules (optional capabilities). Each is a directory of files following a simple pattern.
3. **One agent per role.** Roles are defined by the workflow. Assignment is via CLI flags with config-file fallback.
4. **Workspace isolation.** The harness copies the source to scratch before any agent touches it. Agents edit the copy. Winners are promoted back.
5. **No separate server.** The harness manages Docker containers directly. No FastAPI middleman.
6. **Small files, clear boundaries.** No 4000-line monoliths. Each file has one job.

## Project Structure

```
crabline-v2/
├── agents/                    # Agent adapters (one file per agent)
│   ├── __init__.py            # discover_agents(), get_agent()
│   ├── base.py                # AgentAdapter base class
│   ├── claude.py              # Claude Code adapter
│   ├── gemini.py              # Gemini CLI adapter
│   └── codex.py               # Codex CLI adapter
│
├── workflows/                 # Workflow definitions (one file per workflow type)
│   ├── __init__.py            # discover_workflows(), get_workflow()
│   ├── base.py                # Workflow base class
│   └── autoresearch.py        # Autoresearch loop workflow
│
├── modules/                   # Optional hook-based capabilities
│   ├── __init__.py            # discover_modules(), load enabled modules
│   ├── base.py                # Module base class with lifecycle hooks
│   ├── github_hub.py          # GitHub Issues submission/ingestion/promotion
│   ├── dashboard.py           # Local web dashboard for monitoring
│   └── bootstrap.py           # Bootstrap reconstruction chain (autoresearch-specific)
│
├── core/                      # The harness itself
│   ├── __init__.py
│   ├── docker.py              # Container lifecycle: run, stream, stop
│   ├── workspace.py           # Copy, isolate, diff, promote workspaces
│   ├── runner.py              # Orchestrator: load workflow, assign roles, execute, fire hooks
│   ├── state.py               # JSON file state management (read/write/list)
│   ├── config.py              # Config loading: defaults.yaml + CLI overrides
│   └── cli.py                 # argparse entry point
│
├── config/
│   └── defaults.yaml          # Default role assignments, docker settings, paths
│
├── state/                     # Runtime state (gitignored)
│   ├── node.json
│   ├── workspaces/
│   ├── experiments/
│   ├── proposals/
│   ├── research_notes/
│   ├── runs/
│   └── ...
│
├── docker/
│   └── Dockerfile             # Sandbox image: node:22-slim + claude + gemini + codex
│
├── docs/
│   ├── adding-agents.md       # How to add a new agent adapter
│   ├── adding-workflows.md    # How to add a new workflow
│   └── adding-modules.md      # How to add a new module
│
├── pyproject.toml
└── README.md
```

## Agent Adapter Interface

Each agent adapter lives in `agents/` and implements the `AgentAdapter` base class. The harness never contains agent-specific logic -- all CLI flags, output parsing, credential paths, and workspace quirks live inside the adapter.

```python
class AgentAdapter:
    """Base class for all agent adapters."""

    name: str  # "claude", "gemini", "codex"

    def build_command(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str = "default",
    ) -> list[str]:
        """Return the CLI command to execute inside the Docker container.

        This is the full command (e.g., ["claude", "-p", prompt, ...]).
        The harness passes this to `docker run ... <image> bash -c '...; exec "$@"' -- <command>`.
        """

    def parse_event(self, raw_line: str) -> dict | None:
        """Parse one line of raw CLI stdout into a structured event dict.

        Each agent has its own output format. This method normalizes it into
        a dict with at minimum a "type" key. Return None for lines to skip
        (empty lines, whitespace, etc.).
        """

    def extract_text(self, events: list[dict]) -> str:
        """Extract the final text response from collected events.

        After streaming completes, the harness calls this to get the agent's
        actual text output from the accumulated event list.
        """

    def credential_mounts(self) -> list[tuple[str, str]]:
        """Return (host_path, container_path) for credential volume mounts.

        Example: [("~/.claude", "/tmp/_creds_claude")]
        These are mounted read-only. The container startup script copies them
        to writable locations.
        """

    def credential_setup_script(self) -> str:
        """Return a shell snippet that runs inside the container before the agent.

        Used to copy credentials from read-only mounts to writable locations,
        initialize git repos (Codex needs this), etc.
        """

    def container_env(self) -> dict[str, str]:
        """Return extra environment variables to set inside the container."""
```

### Adding a new agent

To add support for a new CLI agent (e.g., "cursor"):

1. Create `agents/cursor.py`
2. Implement the `AgentAdapter` interface (6 methods)
3. The harness auto-discovers it by scanning `agents/`

No registration, no factory, no config change needed. See `docs/adding-agents.md`.

## Workflow Interface

Each workflow lives in `workflows/` and implements the `Workflow` base class. A workflow declares the roles it needs and provides a `run()` method that orchestrates the pipeline.

```python
class Workflow:
    """Base class for all workflows."""

    name: str                    # "autoresearch", "prompt_engineer", "book_writer"
    description: str             # Human-readable description
    roles: list[str]             # ["thinker", "builder"] -- roles this workflow needs

    async def run(
        self,
        runner: Runner,
        role_assignments: dict[str, str],  # {"thinker": "gemini", "builder": "claude"}
        config: dict,
    ) -> dict:
        """Execute one cycle of this workflow.

        This method is async because it calls runner.invoke_agent() and
        runner.run_command(), both of which are async (they manage Docker containers).

        Args:
            runner: The harness runner, providing access to:
                - await runner.invoke_agent(role, prompt, system_prompt) -> AgentResult
                - await runner.run_command(workspace, command) -> dict
                - runner.state (read/write state files)
                - runner.fire_hook(event_name, **kwargs)
            role_assignments: Maps role name -> agent name (str)
            config: Workflow-specific configuration

        Returns:
            A result dict with at minimum {"status": "completed"|"failed"}.
            Workflow-specific keys (e.g., "val_bpb", "kept", "experiment_id") are added
            by the workflow implementation.
        """
```

### The autoresearch workflow

The autoresearch workflow implements the current Crabline loop with two roles:

- **Thinker**: Analyzes recent results, proposes experiments. Receives a planning packet with track context, baseline, timeline, and past research notes. Returns structured proposals.
- **Builder**: Takes a selected proposal and edits the workspace. Receives the scratch workspace seeded with the current code, plus the proposal as context. Edits files directly inside the container.

Pipeline:
1. Thinker generates a research note (analyze patterns, diagnose failures)
2. Thinker generates experiment proposals (informed by research note)
3. Best proposal is selected (ranking by novelty, relevance, change class). Selection uses a weighted score: novelty (how different from recent experiments), relevance (alignment with track goals), and change class (structural > hyperparameter > cosmetic).
4. Builder edits the workspace to implement the proposal
5. Harness runs the training command via `runner.run_command(workspace, config["autoresearch"]["train_command"])`. This executes in a Docker container -- the same sandbox model as agent invocations, but without an agent. The training command runs inside a container with the workspace mounted and GPU access (`--gpus all`).
6. Metrics are parsed from training stdout. The autoresearch workflow looks for the last line matching `val_bpb=<float>` in the training output. This is the same convention as `prepare.py` in v1.
7. Keep or discard: if `val_bpb < baseline_bpb`, the result is kept and the workspace is promoted. Otherwise it's discarded.
8. Lifecycle hooks fire (modules respond)

### Adding a new workflow

1. Create `workflows/my_workflow.py`
2. Define `name`, `description`, `roles`
3. Implement `run()` using `runner.invoke_agent()` and other runner methods
4. The harness auto-discovers it

See `docs/adding-workflows.md`.

## Module Interface

Modules are optional capabilities that hook into the harness lifecycle. They respond to events but don't control flow.

```python
class Module:
    """Base class for optional harness modules."""

    name: str
    description: str

    def on_cycle_start(self, **kwargs) -> None:
        """Called when a workflow cycle begins. Receives context=dict."""

    def on_cycle_end(self, **kwargs) -> None:
        """Called when a workflow cycle ends. Receives context=dict."""

    def on_experiment_complete(self, **kwargs) -> None:
        """Called after a measured experiment finishes. Receives record=dict.
        Workflows call runner.fire_hook("on_experiment_complete", record=...) directly."""

    def on_keep(self, **kwargs) -> None:
        """Called when a result is promoted/kept. Receives record=dict.
        Workflows call runner.fire_hook("on_keep", record=...) directly."""

    def on_discard(self, **kwargs) -> None:
        """Called when a result is discarded. Receives record=dict.
        Workflows call runner.fire_hook("on_discard", record=...) directly."""

    def on_agent_invoke(self, **kwargs) -> None:
        """Called before each agent invocation. Receives role, agent, prompt_summary."""

    def on_agent_response(self, **kwargs) -> None:
        """Called after each agent responds. Receives role, agent, response_summary."""
```

All module hooks are **synchronous**. Modules that need I/O (e.g., posting to GitHub, updating a websocket) should use fire-and-forget threads internally. The harness does not await module hooks.

Workflows may call `runner.fire_hook()` directly for workflow-specific events (`on_experiment_complete`, `on_keep`, `on_discard`). The Runner calls the core lifecycle hooks (`on_cycle_start`, `on_cycle_end`, `on_agent_invoke`, `on_agent_response`) automatically.

### Built-in modules

- **github_hub**: Builds GitHub Issue payloads from experiment records. Submits to a shared hub repo. Handles the promotion pipeline (submitted -> reproduced -> promoted). Active for autoresearch, optional for other workflows.
- **dashboard**: Local web UI that reads `state/` and renders progress. Workflow-agnostic -- it renders whatever state files exist. A simple static HTML page that polls JSON, or a lightweight local server.
- **bootstrap**: The milestone reconstruction chain for autoresearch. Replays the historical improvement path as measured milestones. Autoresearch-specific.

### Adding a new module

1. Create `modules/my_module.py`
2. Implement whichever lifecycle hooks you need (all are optional)
3. Enable it in config or via CLI flag

See `docs/adding-modules.md`.

## AgentResult

The standard return type from all agent invocations:

```python
@dataclass
class AgentResult:
    text: str                    # The agent's final text response
    events: list[dict]           # Raw parsed events from streaming
    exit_code: int               # Container exit code (0 = success)
    changed_files: list[str]     # Files modified in the workspace (relative paths)
    duration_seconds: float      # Wall-clock time for the invocation
```

Defined in `core/docker.py` alongside `DockerExecutor`.

## Core: Docker Execution

`core/docker.py` replaces the entire `cli_agent_api/` FastAPI server. It manages containers directly via `asyncio.create_subprocess_exec("docker", "run", ...)`.

### Container lifecycle

```python
class DockerExecutor:
    """Runs agent commands in sandboxed Docker containers."""

    async def run(
        self,
        agent: AgentAdapter,
        prompt: str,
        system_prompt: str | None,
        workspace: Path,
        model: str = "default",
        timeout: int = 1800,
    ) -> AgentResult:
        """Run an agent in a Docker container and return the result.

        1. Build the CLI command via agent.build_command()
        2. Mount workspace read-write at /workspace
        3. Mount credentials read-only via agent.credential_mounts()
        4. Run agent.credential_setup_script() + git init + exec command
        5. Stream stdout, parse via agent.parse_event()
        6. Collect events, extract text via agent.extract_text()
        7. Return AgentResult with text, events, exit code, changed files
        """
```

### Container configuration

From `config/defaults.yaml`:

```yaml
docker:
  image: crabline-sandbox
  memory_limit: 4g
  cpus: 2
  pids_limit: 256
  timeout: 1800
```

### Security model

- `--rm`: Container removed on exit
- `--user $(id -u):$(id -g)`: Container runs as the host user, so files written to the workspace have correct ownership
- `--memory`, `--cpus`, `--pids-limit`: Resource caps
- `--security-opt no-new-privileges`: No privilege escalation
- Credentials mounted read-only, copied to writable paths inside container
- Only the workspace directory is mounted read-write
- No network restrictions by default (agents need to authenticate), but can be locked down per config

## Core: Workspace Management

`core/workspace.py` handles the three-layer isolation model:

1. **Source repo** -> never touched by agents
2. **Scratch workspace** (`state/workspaces/{workflow}/{name}/`) -> copied from source, mounted into Docker container as `/workspace` read-write. This is the single mutable copy that the agent edits directly.
3. **Promoted result** -> if the result is kept, the scratch workspace is promoted back to the source repo (optionally materialized as a git branch)

There is no separate "agent scratch" layer. The harness workspace IS the Docker mount. This avoids an unnecessary copy step and simplifies the model: `prepare_workspace` creates the copy, Docker mounts it, the agent edits it in-place, and `promote_workspace` copies winners back.

Key functions:

- `prepare_workspace(source, name)` -> copy source to scratch workspace, return Path
- `diff_workspaces(base, candidate)` -> dict with added/modified/deleted file lists
- `promote_workspace(scratch, source_repo, branch_name=None)` -> copy winner back, optionally create git branch
- `cleanup_workspace(scratch)` -> remove a scratch workspace after discard

## Core: Runner (Orchestrator)

`core/runner.py` is the central orchestrator. It:

1. Loads the workflow
2. Resolves role assignments (CLI flags -> config file -> workflow defaults)
3. Loads the agent adapter for each assigned role
4. Provides the `invoke_agent()` method that workflows call
5. Fires lifecycle hooks to modules at each stage

```python
class Runner:
    def __init__(self, workflow_name, role_overrides, config):
        self.workflow = get_workflow(workflow_name)
        self.agents = {}  # role -> AgentAdapter
        self.role_assignments = {}  # role -> agent name (str)
        self.modules = load_enabled_modules(config)
        self.docker = DockerExecutor(config)
        self.state = StateManager(Path(config.get("state_dir", "./state")))
        self.config = config
        # Resolve role -> agent assignments
        for role in self.workflow.roles:
            agent_name = role_overrides.get(role) or config.get("roles", {}).get(role) or "claude"
            self.agents[role] = get_agent(agent_name)
            self.role_assignments[role] = agent_name

    async def invoke_agent(
        self,
        role: str,
        prompt: str,
        system_prompt: str | None = None,
        workspace: Path | None = None,
        model: str = "default",
    ) -> AgentResult:
        """Invoke the agent assigned to a role.

        If workspace is None, the DockerExecutor creates a temporary empty
        directory as the mount point (useful for thinker-style roles that
        don't edit files). The temp dir is cleaned up after the call.
        """
        agent = self.agents[role]
        self.fire_hook("on_agent_invoke", role=role, agent=agent.name, prompt_summary=prompt[:200])
        result = await self.docker.run(agent, prompt, system_prompt, workspace, model)
        self.fire_hook("on_agent_response", role=role, agent=agent.name, response_summary=result.text[:200])
        return result

    async def run_command(
        self,
        workspace: Path,
        command: str,
        timeout: int = 600,
        gpu: bool = False,
    ) -> dict:
        """Run a shell command inside a Docker container (no agent, just execution).

        Delegates to DockerExecutor with a bare command instead of an agent.
        Uses the same crabline-sandbox image and security settings.
        Pass gpu=True for training runs that need --gpus all.

        Used by workflows for training runs, evaluation scripts, etc.
        Returns {"stdout": str, "stderr": str, "exit_code": int, "duration": float}.
        """

    def fire_hook(self, event_name: str, **kwargs):
        """Fire a lifecycle hook on all enabled modules."""
        for module in self.modules:
            handler = getattr(module, event_name, None)
            if handler:
                handler(**kwargs)

    async def run(self):
        """Execute one cycle of the loaded workflow."""
        self.fire_hook("on_cycle_start", context={"workflow": self.workflow.name, "roles": self.role_assignments})
        result = await self.workflow.run(self, self.role_assignments, self.config)
        self.fire_hook("on_cycle_end", context=result)
        return result
```

## Core: CLI

`core/cli.py` is the entry point. Minimal argparse setup:

```
crabline run [workflow] [--thinker claude] [--builder gemini] [options]
crabline status [--workflow autoresearch]
crabline list-agents
crabline list-workflows
```

The `run` command:
1. Parses args
2. Loads config (defaults.yaml merged with CLI overrides)
3. Creates Runner with workflow + role assignments
4. Calls `asyncio.run(runner.run())` -- this is the async boundary. Everything above is sync; everything inside Runner is async.

Role flags are dynamic based on the workflow's declared roles. If a workflow declares `roles: ["thinker", "builder"]`, the CLI automatically adds `--thinker` and `--builder` flags.

## Core: State Management

`core/state.py` provides simple JSON file CRUD. Same flat-file model as Crabline v1 but cleaner:

```python
class StateManager:
    def __init__(self, state_dir: Path):
        self.root = state_dir

    def save(self, category: str, id: str, payload: dict) -> None:
        """Save a JSON record. E.g., save("experiments", "exp-123", {...})"""

    def load(self, category: str, id: str) -> dict | None:
        """Load a JSON record by ID."""

    def list(self, category: str, filter_fn=None) -> list[dict]:
        """List all records in a category, optionally filtered."""

    def generate_id(self, prefix: str) -> str:
        """Generate a unique ID: {prefix}-{timestamp}-{uuid6}"""
```

Categories are just subdirectories under `state/`. No schema enforcement at this level -- each workflow decides what to store.

## Configuration

`config/defaults.yaml`:

```yaml
# Docker settings
docker:
  image: crabline-sandbox
  memory_limit: 4g
  cpus: 2
  pids_limit: 256
  timeout: 1800

# Default role assignments (overridden by CLI flags)
roles:
  thinker: gemini
  builder: claude

# Default workflow
workflow: autoresearch

# Modules to enable
modules:
  - dashboard

# State directory
state_dir: ./state

# Autoresearch-specific defaults
autoresearch:
  source_repo: ..
  train_command: "uv run train.py"
  time_budget: 300
  track_id: "4090-5min-build"
```

## Error Handling

The harness uses a simple, fail-fast strategy:

- **Agent timeout**: If a Docker container exceeds its timeout, the harness kills it (`docker kill`), logs the timeout, and returns an `AgentResult` with `exit_code=-1` and empty text. The workflow decides what to do (typically: skip this cycle, log the failure).
- **Agent crash**: If the container exits non-zero, the harness captures stderr, logs it, and returns the `AgentResult` with the actual exit code. No retry -- the workflow can decide to retry with a different prompt or skip.
- **Training failure**: If the training command exits non-zero or produces no parseable `val_bpb`, the experiment is recorded as failed and discarded. No retry.
- **Docker unavailable**: If `docker run` itself fails (daemon not running, image not found), the harness exits with a clear error message. This is not recoverable at runtime.
- **Module errors**: If a module's hook handler raises an exception, the harness logs the error and continues. Modules must not break the core loop.

No automatic retries. The harness logs everything and moves on. The operator can re-run manually.

### Logging

The harness uses Python's standard `logging` module. Each run's full log is also written to `state/runs/{run-id}.log`. Log level is configurable via CLI (`--verbose` for DEBUG, default is INFO).

## Module Enable/Disable

Modules are enabled in `config/defaults.yaml` under the `modules` key (a list of module names). CLI can override:

```
crabline run autoresearch --modules dashboard,github_hub
crabline run autoresearch --modules none
```

The `modules/` directory contains all available modules. Only those listed in config (or CLI override) are loaded. The `discover_modules()` function scans the directory; `load_enabled_modules(config)` filters to only the enabled ones.

## Migration from Crabline v1

Crabline v2 is a clean rewrite, not a refactor. It does not share code with v1. The existing `crabline/` directory is untouched. v2 lives in `crabline-v2/`.

Data migration (experiment records, baselines, etc.) is not in scope for the initial build. The autoresearch workflow can be pointed at the same source repo and will establish its own baseline.

## What's NOT in v2 initial scope

- Batch cycle (parallel multi-candidate preparation). Start with single-cycle first.
- GitHub hub module (will be built after the core loop works).
- Bootstrap reconstruction (will be ported as a module later).
- Dashboard (will be built after core loop works).
- Codex testing (usage limit reached).

## What IS in v2 initial scope

1. Core harness: docker, workspace, runner, state, config, cli
2. Agent adapters: claude, gemini, codex (codex untested)
3. Autoresearch workflow: thinker + builder, single cycle
4. Documentation: adding-agents.md, adding-workflows.md, adding-modules.md
5. Module base class and hook system (github_hub, dashboard, bootstrap as stubs)
