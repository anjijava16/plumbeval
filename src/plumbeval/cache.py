"""A small on-disk cache for judge verdicts."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class VerdictCache:
    """Stores judge verdicts in SQLite, so unchanged cases cost nothing on a re-run.

    Keys are hashes. Prompts are not stored, but verdicts are, and a judge's reasoning
    can quote the text it judged. Treat the file with the same care as your dataset.
    """

    def __init__(self, path: str | Path = ".plumbeval_cache.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        with self._lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS verdicts (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    @staticmethod
    def key(*parts: Any) -> str:
        payload = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM verdicts WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: Any) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO verdicts (key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
            )

    def clear(self) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM verdicts")

    def close(self) -> None:
        with self._lock:
            self._db.close()
