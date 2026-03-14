"""GitHub hub module — submit experiment results to a shared GitHub repo."""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .base import Module

logger = logging.getLogger(__name__)


class GitHubHubModule(Module):
    """Submit kept experiments as GitHub Issues and maintain a local feed."""

    name = "github_hub"
    description = "Submit experiment results to a shared GitHub hub repo"

    def __init__(self) -> None:
        self.repo = os.environ.get("CRABLINE_HUB_REPO", "")
        self.token = os.environ.get("GITHUB_TOKEN", "")
        self.feed_path: Path | None = None

    def on_cycle_start(self, **kwargs) -> None:
        context = kwargs.get("context", {})
        # Initialize feed path from state dir if available
        # The feed file lives alongside state for the dashboard to read
        state_dir = Path("./state")
        self.feed_path = state_dir / "feed.jsonl"

    def on_experiment_complete(self, **kwargs) -> None:
        """Append experiment summary to local JSONL feed for dashboard."""
        record = kwargs.get("record", {})
        if not record:
            return

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "experiment",
            "experiment_id": record.get("experiment_id", ""),
            "track_id": record.get("track_id", ""),
            "val_bpb": record.get("val_bpb"),
            "baseline_bpb": record.get("baseline_bpb"),
            "kept": record.get("kept", False),
            "proposal_title": record.get("proposal_title", ""),
            "thinker_agent": record.get("thinker_agent", ""),
            "builder_agent": record.get("builder_agent", ""),
            "train_duration": record.get("train_duration"),
            "changed_files": record.get("changed_files", []),
        }

        if self.feed_path:
            self.feed_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.feed_path, "a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
            logger.info("Feed entry appended: %s", record.get("experiment_id"))

    def on_keep(self, **kwargs) -> None:
        """Submit kept experiment as a GitHub Issue."""
        record = kwargs.get("record", {})
        if not record:
            return

        # Always log locally
        self.on_experiment_complete(**kwargs)

        # Submit to GitHub if configured
        if not self.repo or not self.token:
            logger.debug("GitHub hub not configured (set CRABLINE_HUB_REPO and GITHUB_TOKEN)")
            return

        try:
            _submit_issue(self.repo, self.token, record)
            logger.info("Submitted to GitHub: %s", record.get("experiment_id"))
        except Exception:
            logger.exception("Failed to submit to GitHub hub")

    def on_discard(self, **kwargs) -> None:
        """Log discarded experiments to the feed."""
        self.on_experiment_complete(**kwargs)


def _submit_issue(repo: str, token: str, record: dict) -> dict:
    """Create a GitHub Issue from an experiment record.

    Args:
        repo: GitHub repo in "owner/name" format.
        token: GitHub personal access token.
        record: Experiment record dict.

    Returns:
        The created issue response as a dict.
    """
    val_bpb = record.get("val_bpb")
    baseline = record.get("baseline_bpb")
    improvement = ""
    if val_bpb is not None and baseline is not None and baseline != float("inf"):
        delta = baseline - val_bpb
        improvement = f" (improvement: -{delta:.6f})"

    title = (
        f"[experiment] {record.get('proposal_title', 'untitled')}"
        f" — val_bpb={val_bpb}{improvement}"
    )

    body_lines = [
        f"## Experiment: {record.get('experiment_id', 'unknown')}",
        "",
        f"**Track:** {record.get('track_id', 'unknown')}",
        f"**Status:** {'KEPT' if record.get('kept') else 'DISCARDED'}",
        f"**val_bpb:** {val_bpb}",
        f"**Baseline:** {baseline}",
        "",
        f"**Thinker:** {record.get('thinker_agent', 'unknown')}",
        f"**Builder:** {record.get('builder_agent', 'unknown')}",
        f"**Train duration:** {record.get('train_duration', 'unknown')}s",
        "",
        "### Proposal",
        f"**Title:** {record.get('proposal_title', '')}",
        f"**ID:** {record.get('proposal_id', '')}",
        "",
        "### Changed Files",
    ]
    for f in record.get("changed_files", []):
        body_lines.append(f"- `{f}`")

    body_lines.extend([
        "",
        "---",
        "*Submitted by Crabline v2*",
    ])

    payload = {
        "title": title,
        "body": "\n".join(body_lines),
        "labels": ["crabline", "experiment", record.get("track_id", "")],
    }

    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/issues",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())
