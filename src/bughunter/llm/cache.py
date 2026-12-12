"""Keep the first validated JSON response for a request on disk."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


def cache_key(provider: str, url: str, body: dict[str, Any]) -> str:
    data = json.dumps([1, provider, url, body], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS responses ("
                "cache_key TEXT NOT NULL PRIMARY KEY, response TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def get(self, key: str) -> str | None:
        with closing(self._connect()) as connection:
            row: tuple[str] | None = connection.execute(
                "SELECT response FROM responses WHERE cache_key = ?", (key,)
            ).fetchone()
        return row[0] if row else None

    def discard(self, key: str, value: str) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "DELETE FROM responses WHERE cache_key = ? AND response = ?", (key, value)
            )

    def keep_first(self, key: str, value: str) -> str:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT OR IGNORE INTO responses (cache_key, response) VALUES (?, ?)", (key, value)
            )
            row: tuple[str] | None = connection.execute(
                "SELECT response FROM responses WHERE cache_key = ?", (key,)
            ).fetchone()
        assert row is not None
        return row[0]
