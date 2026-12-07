"""Replies already generated, keyed by everything that shaped them. Replaying them makes episodes repeatable and
fast: the second run of a task never waits on the model."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path


class ReplyCache:
    def __init__(self, path: str | Path | None) -> None:
        """`None` keeps the cache in memory, for one process."""
        self._lock = threading.Lock()
        self._closed = False
        target = ":memory:" if path is None else str(path)
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(target, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS reply (key TEXT PRIMARY KEY, text TEXT NOT NULL, backend TEXT, created REAL)"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS profile (stamp TEXT, persona TEXT, json TEXT NOT NULL, created REAL,"
            " PRIMARY KEY (stamp, persona))"
        )
        self._db.commit()

    @staticmethod
    def key(*parts: object) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, key: str) -> str | None:
        with self._lock:
            if self._closed:
                return None
            row = self._db.execute("SELECT text FROM reply WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def put(self, key: str, text: str, backend: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._db.execute(
                "INSERT OR REPLACE INTO reply (key, text, backend, created) VALUES (?, ?, ?, ?)",
                (key, text, backend, time.time()),
            )
            self._db.commit()

    def get_profile(self, stamp: str, persona_id: str) -> str | None:
        """A profile the model learned for this persona from this exact seed, if any."""
        with self._lock:
            if self._closed:
                return None
            row = self._db.execute(
                "SELECT json FROM profile WHERE stamp = ? AND persona = ?", (stamp, persona_id)
            ).fetchone()
        return None if row is None else str(row[0])

    def put_profile(self, stamp: str, persona_id: str, profile_json: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._db.execute(
                "INSERT OR REPLACE INTO profile (stamp, persona, json, created) VALUES (?, ?, ?, ?)",
                (stamp, persona_id, profile_json, time.time()),
            )
            self._db.commit()

    def clear(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._db.execute("DELETE FROM reply")
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._db.close()
