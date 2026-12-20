"""Structured JSONL training logger with timestamps and RSS memory tracking."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import psutil


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)


class TrainingLogger:
    """Records structured training events to memory and optionally a JSONL file."""

    def __init__(self, log_path: Path | str | None = None) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.events: list[dict[str, Any]] = []
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **payload: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "memory_rss_mb": _rss_mb(),
            **payload,
        }
        self.events.append(record)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
