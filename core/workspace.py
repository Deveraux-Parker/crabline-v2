"""Workspace isolation — copy, diff, promote, cleanup."""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
from pathlib import Path

from core.types import WorkspaceDiff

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


def diff_workspaces(base: Path, candidate: Path) -> WorkspaceDiff:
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
    subprocess.run(
        ["git", "checkout", "-b", branch_name],
        cwd=str(repo), check=True,
        capture_output=True,
        timeout=30,
    )
