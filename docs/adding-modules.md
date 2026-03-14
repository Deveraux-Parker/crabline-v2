# Adding a New Module

Modules are optional capabilities that respond to lifecycle events. They don't control flow — they observe and react.

## 1. Create the module file

Create `modules/<name>.py` (e.g., `modules/slack_notifier.py`).

## 2. Implement the hooks you need

```python
from .base import Module

class SlackNotifierModule(Module):
    name = "slack_notifier"
    description = "Post experiment results to Slack"

    def on_keep(self, **kwargs):
        record = kwargs.get("record", {})
        # Post to Slack...
        print(f"Kept: {record.get('experiment_id')}")

    def on_discard(self, **kwargs):
        record = kwargs.get("record", {})
        print(f"Discarded: {record.get('experiment_id')}")
```

All hooks are optional — only implement the ones you need.

## 3. Enable it

In `config/defaults.yaml`:
```yaml
modules:
  - slack_notifier
```

Or via CLI: `crabline run autoresearch --modules slack_notifier,dashboard`

Use `--modules none` to disable all modules.

## Available hooks

| Hook | When | Kwargs |
|------|------|--------|
| `on_cycle_start` | Workflow cycle begins | `context` (dict) |
| `on_cycle_end` | Workflow cycle ends | `context` (dict) |
| `on_agent_invoke` | Before agent call | `role`, `agent`, `prompt_summary` |
| `on_agent_response` | After agent responds | `role`, `agent`, `response_summary` |
| `on_experiment_complete` | Experiment finishes | `record` (dict) |
| `on_keep` | Result is promoted | `record` (dict) |
| `on_discard` | Result is discarded | `record` (dict) |

## Key details

- All hooks are **synchronous**. For I/O (HTTP, websockets), use fire-and-forget threads.
- If a hook raises an exception, the harness logs it and continues. Modules must not break the core loop.
- The `on_experiment_complete`, `on_keep`, and `on_discard` hooks are fired by the workflow, not the runner.
