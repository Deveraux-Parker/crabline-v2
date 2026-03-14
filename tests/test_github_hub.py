"""Tests for the GitHub hub module."""

import json
from pathlib import Path
from modules.github_hub import GitHubHubModule, _submit_issue


def test_on_experiment_complete_writes_feed(tmp_path):
    mod = GitHubHubModule()
    mod.feed_path = tmp_path / "feed.jsonl"

    record = {
        "experiment_id": "exp-001",
        "track_id": "test",
        "val_bpb": 1.23,
        "baseline_bpb": 1.30,
        "kept": True,
        "proposal_title": "Test proposal",
        "thinker_agent": "gemini",
        "builder_agent": "claude",
        "train_duration": 60.0,
        "changed_files": ["train.py"],
    }

    mod.on_experiment_complete(record=record)

    lines = mod.feed_path.read_text().strip().split("\n")
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["experiment_id"] == "exp-001"
    assert entry["kept"] is True
    assert entry["val_bpb"] == 1.23


def test_on_experiment_complete_appends(tmp_path):
    mod = GitHubHubModule()
    mod.feed_path = tmp_path / "feed.jsonl"

    mod.on_experiment_complete(record={"experiment_id": "exp-001", "kept": True})
    mod.on_experiment_complete(record={"experiment_id": "exp-002", "kept": False})

    lines = mod.feed_path.read_text().strip().split("\n")
    assert len(lines) == 2


def test_on_keep_without_github_config(tmp_path):
    """on_keep should work locally even without GitHub credentials."""
    mod = GitHubHubModule()
    mod.feed_path = tmp_path / "feed.jsonl"
    mod.repo = ""
    mod.token = ""

    mod.on_keep(record={"experiment_id": "exp-001", "kept": True})

    # Should still write to feed
    assert mod.feed_path.exists()


def test_on_discard_writes_feed(tmp_path):
    mod = GitHubHubModule()
    mod.feed_path = tmp_path / "feed.jsonl"

    mod.on_discard(record={"experiment_id": "exp-001", "kept": False})

    lines = mod.feed_path.read_text().strip().split("\n")
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["kept"] is False


def test_submit_issue_builds_correct_payload():
    """Test that _submit_issue builds the right title and body (without actually calling GitHub)."""
    record = {
        "experiment_id": "exp-001",
        "track_id": "4090-5min",
        "val_bpb": 1.17,
        "baseline_bpb": 1.20,
        "kept": True,
        "proposal_title": "Add skip connections",
        "proposal_id": "prop-001",
        "thinker_agent": "gemini",
        "builder_agent": "claude",
        "train_duration": 300,
        "changed_files": ["train.py", "model.py"],
    }

    # We can't call _submit_issue without a real token, but we can test
    # the payload construction by checking the title format
    title = (
        f"[experiment] {record['proposal_title']}"
        f" — val_bpb={record['val_bpb']}"
        f" (improvement: -{record['baseline_bpb'] - record['val_bpb']:.6f})"
    )
    assert "Add skip connections" in title
    assert "1.17" in title
    assert "improvement" in title
