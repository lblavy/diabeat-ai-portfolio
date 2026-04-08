from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any


class AuditLogger:
    # Initialize the file-backed logger used for the audit trail.
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    # Append one audit event as a single JSON line.
    def append(self, event: dict[str, Any]) -> None:
        record = {
            "logged_at": datetime.now(timezone.utc).isoformat(),
            **event,
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
