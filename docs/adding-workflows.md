# Adding a New Workflow

Workflows define what Crabline does — the autoresearch loop is one workflow, but you can add prompt engineering, collaborative writing, or anything else.

## 1. Create the workflow file

Create `workflows/<name>.py` (e.g., `workflows/prompt_engineer.py`).

## 2. Implement the Workflow interface

```python
from __future__ import annotations
from typing import TYPE_CHECKING
from .base import Workflow

if TYPE_CHECKING:
    from core.runner import Runner

class PromptEngineerWorkflow(Workflow):
    name = "prompt_engineer"
    description = "Iterative prompt optimization with evaluation"
    roles = ["writer", "evaluator"]  # Roles this workflow needs

    async def run(self, runner, role_assignments, config):
        # Use runner to invoke agents
        result = await runner.invoke_agent(
            role="writer",
            prompt="Write an optimized prompt for...",
            system_prompt="You are a prompt engineer.",
        )

        # Run evaluation commands
        eval_result = await runner.run_command(
            workspace=some_path,
            command="python evaluate.py",
        )

        # Save state
        runner.state.save("evaluations", "eval-001", {"score": 95})

        # Fire workflow-specific hooks
        runner.fire_hook("on_experiment_complete", record={"score": 95})

        return {"status": "completed", "score": 95}
```

## 3. That's it

Discovery is automatic. Your workflow is available via: `crabline run prompt_engineer --writer claude --evaluator gemini`

The CLI automatically adds `--writer` and `--evaluator` flags based on your `roles` list.

## Runner API

Inside `run()`, you have access to:

- `await runner.invoke_agent(role, prompt, system_prompt, workspace, model)` → `AgentResult`
- `await runner.run_command(workspace, command, timeout, gpu)` → `dict`
- `runner.state.save/load/list/generate_id` — JSON file persistence
- `runner.fire_hook(event_name, **kwargs)` — notify modules

## Key details

- `run()` must be `async` — it calls async methods on the runner
- `roles` declares what agents the workflow needs — the CLI creates flags for each
- Return `{"status": "completed"}` or `{"status": "failed"}` at minimum
- Use `runner.fire_hook()` for workflow-specific events like `on_keep`, `on_discard`
