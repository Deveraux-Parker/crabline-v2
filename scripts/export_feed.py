#!/usr/bin/env python3
"""Export state/feed.jsonl to docs/dashboard/data/feed.json for GitHub Pages."""

import json
import sys
from pathlib import Path


def main():
    project_root = Path(__file__).resolve().parent.parent
    feed_jsonl = project_root / "state" / "feed.jsonl"
    feed_json = project_root / "docs" / "dashboard" / "data" / "feed.json"

    entries = []
    if feed_jsonl.exists():
        for line in feed_jsonl.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    feed_json.parent.mkdir(parents=True, exist_ok=True)
    feed_json.write_text(json.dumps(entries, indent=2, default=str))
    print(f"Exported {len(entries)} entries to {feed_json}")


if __name__ == "__main__":
    main()
