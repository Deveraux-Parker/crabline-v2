"""CLI entry point — argparse with dynamic role flags per workflow."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from agents import discover_agents
from core.config import load_config
from core.runner import Runner
from core.state import StateManager
from workflows import discover_workflows, get_workflow

logger = logging.getLogger(__name__)


def _cmd_run(args: argparse.Namespace) -> int:
    """Execute one cycle of a workflow."""
    config = getattr(args, "_config", None) or load_config()
    overrides = {}
    if args.modules is not None:
        mods = [] if args.modules == "none" else args.modules.split(",")
        overrides["modules"] = mods
    if overrides:
        from core.config import _deep_merge
        config = _deep_merge(config, overrides)

    workflow = get_workflow(args.workflow)
    role_overrides = {}
    for role in workflow.roles:
        value = getattr(args, role, None)
        if value:
            role_overrides[role] = value

    runner = Runner(args.workflow, role_overrides, config)
    result = asyncio.run(runner.run())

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
    added_flags = set()
    for wf in discover_workflows():
        for role in wf.roles:
            if role not in added_flags:
                run_parser.add_argument(
                    f"--{role}", choices=agent_names, default=None,
                    help=f"Agent for the '{role}' role",
                )
                added_flags.add(role)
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

    # Per-run log file and config (loaded once for the "run" command)
    if hasattr(args, "func") and args.command == "run":
        config = load_config()
        args._config = config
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

    # Resolve default workflow from config if not specified (reuse already-loaded config)
    if args.command == "run" and args.workflow is None:
        config = getattr(args, "_config", None) or load_config()
        args.workflow = config.get("workflow", "autoresearch")

    sys.exit(args.func(args))
