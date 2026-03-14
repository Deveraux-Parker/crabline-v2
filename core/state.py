"""JSON file state management — flat files on disk, one per record."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)


class StateManager:
    """Simple JSON file CRUD.

    Records are stored as ``{state_dir}/{category}/{id}.json``.
    Categories are just subdirectories — no schema enforcement at this level.
    """

    def __init__(self, state_dir: Path) -> None:
        self.root = Path(state_dir)

    def save(self, category: str, id: str, payload: dict) -> None:
        """Save a JSON record. Creates the category directory if needed."""
        cat_dir = self.root / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        path = cat_dir / f"{id}.json"
        path.write_text(json.dumps(payload, indent=2, default=str))

    def load(self, category: str, id: str) -> dict | None:
        """Load a JSON record by ID. Returns None if missing or corrupt."""
        path = self.root / category / f"{id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load %s: %s", path, exc)
            return None

    def list(
        self,
        category: str,
        filter_fn: Callable[[dict], bool] | None = None,
    ) -> list[dict]:
        """List all records in a category, optionally filtered."""
        cat_dir = self.root / category
        if not cat_dir.is_dir():
            return []
        results = []
        for path in sorted(cat_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if filter_fn is None or filter_fn(record):
                results.append(record)
        return results

    def generate_id(self, prefix: str) -> str:
        """Generate a unique ID: {prefix}-{timestamp}-{uuid6}."""
        now = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        short_uuid = uuid.uuid4().hex[:6]
        return f"{prefix}-{now}-{short_uuid}"
