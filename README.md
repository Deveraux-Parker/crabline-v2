# Crabline v2

General-purpose multi-agent harness with Docker sandboxing. Runs AI coding agents (Claude, Gemini, Codex) in isolated containers, orchestrates them through configurable workflows, and evaluates results against measurable objectives.

## Quick Start

```bash
# Install
cd crabline-v2
pip install -e ".[dev]"

# Build the Docker sandbox image
docker build -t crabline-sandbox docker/

# Run the autoresearch workflow
crabline run autoresearch --thinker gemini --builder claude
```

## CLI Usage

```bash
# Run a workflow (default: autoresearch)
crabline run [workflow] [--thinker agent] [--builder agent] [--modules list]

# List available agents
crabline list-agents

# List available workflows
crabline list-workflows

# Check experiment status
crabline status

# Enable debug logging
crabline -v run autoresearch
```

## Architecture

Three plugin axes, all auto-discovered from directories:

- **Agents** (`agents/`) — CLI adapters for Claude, Gemini, Codex, or any future agent
- **Workflows** (`workflows/`) — Task definitions (autoresearch, prompt engineering, etc.)
- **Modules** (`modules/`) — Optional lifecycle hooks (dashboards, GitHub integration, etc.)

## Design Principles

1. **Docker is the sandbox.** Every agent runs in a container. Full freedom inside, host untouchable.
2. **One agent per role.** Roles are defined by the workflow, assigned via CLI flags.
3. **Workspace isolation.** Source repo is never touched. Agents edit copies. Winners are promoted back.
4. **Small files, clear boundaries.** No monoliths. Each file has one job.

## Extending

- [Adding Agents](docs/adding-agents.md)
- [Adding Workflows](docs/adding-workflows.md)
- [Adding Modules](docs/adding-modules.md)

## Configuration

Edit `config/defaults.yaml` for default settings. CLI flags override config values.

## Project Structure

```
crabline-v2/
├── agents/          # Agent adapters (claude, gemini, codex)
├── workflows/       # Workflow definitions (autoresearch)
├── modules/         # Optional lifecycle hooks (stubs)
├── core/            # Harness: docker, workspace, runner, state, config, cli
├── config/          # defaults.yaml
├── docker/          # Dockerfile for sandbox image
├── docs/            # Extensibility guides
└── tests/           # Test suite
```
