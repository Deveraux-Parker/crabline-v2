"""Autoresearch workflow — the Crabline research loop.

Two roles:
    - **thinker**: Analyzes results, proposes experiments
    - **builder**: Implements the selected proposal in the workspace

Pipeline:
    1. Thinker generates a research note (analysis)
    2. Thinker generates experiment proposals (informed by note)
    3. Best proposal is selected (weighted scoring)
    4. Builder edits workspace to implement proposal
    5. Training command runs in Docker (with GPU)
    6. Metrics parsed, compared against baseline
    7. Keep or discard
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
        """Execute one autoresearch cycle.

        The ``config`` dict is expected to conform to
        ``core.types.CrablineConfig``.  The ``autoresearch`` sub-key is
        expected to conform to ``core.types.AutoresearchConfig``::

            {
                "autoresearch": {
                    "source_repo": str,    # path to the ML repo under study
                    "train_command": str,  # default "uv run train.py"
                    "time_budget": int,    # seconds; default 300
                    "track_id": str,       # experiment track; default "default"
                }
            }
        """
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

        # 1. Thinker generates research note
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

        # 3. Select best proposal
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

        # 4. Prepare workspace and invoke builder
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

        # 5. Run training
        logger.info("Running training: %s", train_command)
        train_result = await runner.run_command(
            workspace, train_command, gpu=True,
            timeout=ar_config.get("time_budget", 300) + 60,
        )

        # 6. Parse metrics
        val_bpb = _parse_val_bpb(train_result["stdout"])

        # 7. Keep or discard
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
    matches = re.findall(r"val_bpb[=:]\s*([\d.]+)", stdout)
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
    """Extract proposals from agent text output."""
    # Try fenced JSON blocks first
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    candidates = fenced + [raw_text.strip()]

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError) as exc:
            logger.debug("Skipping non-JSON candidate: %s", exc)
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
        except json.JSONDecodeError as exc:
            logger.debug("Skipping non-JSON at offset %d: %s", i, exc)
            continue
        if isinstance(obj, dict) and isinstance(obj.get("proposals"), list):
            return _parse_proposals(json.dumps(obj))
    return []
