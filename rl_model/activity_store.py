"""Durable activity journal, idempotency keys, quotas and virtual clock."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .action_schema import ContractError


class ActivityStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(path), timeout=30, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS activity_episodes (
                namespace TEXT PRIMARY KEY, episode TEXT NOT NULL, generation INTEGER NOT NULL,
                stamp TEXT NOT NULL, seed INTEGER NOT NULL, tick INTEGER NOT NULL, clock REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS activity_events (
                id TEXT PRIMARY KEY, namespace TEXT NOT NULL, episode TEXT NOT NULL,
                generation INTEGER NOT NULL, tick TEXT NOT NULL, persona TEXT NOT NULL,
                action TEXT NOT NULL, created REAL NOT NULL, status TEXT NOT NULL,
                payload TEXT NOT NULL, result TEXT,
                UNIQUE(namespace, episode, generation, tick, persona)
            );
            CREATE INDEX IF NOT EXISTS activity_window ON activity_events(namespace, created);
            CREATE INDEX IF NOT EXISTS activity_person
                ON activity_events(namespace, episode, generation, persona, action);
        """)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def attach(self, namespace: str, episode: str, stamp: str, seed: int) -> int:
        with self.transaction() as db:
            row = db.execute("SELECT * FROM activity_episodes WHERE namespace=?", (namespace,)).fetchone()
            if row:
                if (row["episode"], row["stamp"], row["seed"]) != (episode, stamp, seed):
                    raise ContractError("Journal belongs to another episode/configuration; call reset explicitly")
                return int(row["generation"])
            db.execute("INSERT INTO activity_episodes VALUES (?, ?, 0, ?, ?, 0, 0)", (namespace, episode, stamp, seed))
            return 0

    def current(self, namespace: str, episode: str, generation: int) -> bool:
        with self._lock:
            row = self.db.execute(
                "SELECT episode, generation FROM activity_episodes WHERE namespace=?", (namespace,)
            ).fetchone()
            return row is not None and (row["episode"], row["generation"]) == (episode, generation)

    def reset(self, namespace: str, episode: str, stamp: str, seed: int) -> int:
        with self.transaction() as db:
            db.execute(
                "UPDATE activity_events SET status='invalidated' WHERE namespace=? AND status='pending'", (namespace,)
            )
            db.execute(
                "UPDATE activity_episodes SET episode=?, generation=generation+1, stamp=?, seed=?, tick=0 "
                "WHERE namespace=?",
                (episode, stamp, seed, namespace),
            )
            row = db.execute("SELECT generation FROM activity_episodes WHERE namespace=?", (namespace,)).fetchone()
            return int(row[0])

    def tick(self, namespace: str, episode: str, generation: int, now: float, tick_id: str | None) -> tuple[str, float]:
        with self.transaction() as db:
            row = db.execute("SELECT * FROM activity_episodes WHERE namespace=?", (namespace,)).fetchone()
            if row is None or (row["episode"], row["generation"]) != (episode, generation):
                raise ContractError("Episode was reset by another worker")
            clock = max(float(row["clock"]), now)
            number = int(row["tick"]) + 1
            db.execute("UPDATE activity_episodes SET tick=?, clock=? WHERE namespace=?", (number, clock, namespace))
            return tick_id if tick_id is not None else str(number), clock

    def reserve(
        self,
        payload: dict[str, Any],
        *,
        max_per_tick: int,
        max_per_window: int,
        window_s: int,
        max_per_episode: int,
        cooldown_s: float,
    ) -> bool:
        with self.transaction() as db:
            row = db.execute(
                "SELECT episode, generation FROM activity_episodes WHERE namespace=?", (payload["namespace"],)
            ).fetchone()
            if row is None or (row["episode"], row["generation"]) != (payload["episode"], payload["generation"]):
                return False
            prefix = (payload["namespace"], payload["episode"], payload["generation"])
            duplicate = db.execute(
                "SELECT 1 FROM activity_events WHERE namespace=? AND episode=? AND generation=? "
                "AND tick=? AND persona=?",
                (*prefix, payload["tick"], payload["persona"]),
            ).fetchone()
            if duplicate:
                return False
            if db.execute(
                "SELECT 1 FROM activity_events WHERE namespace=? AND persona=? AND status='pending'",
                (payload["namespace"], payload["persona"]),
            ).fetchone():
                return False  # reconcile unknown outcomes before this actor takes another action
            count = db.execute(
                "SELECT COUNT(*) FROM activity_events WHERE namespace=? AND episode=? AND generation=? AND tick=?",
                (*prefix, payload["tick"]),
            ).fetchone()[0]
            window = db.execute(
                "SELECT COUNT(*) FROM activity_events WHERE namespace=? AND created>?",
                (payload["namespace"], payload["created"] - window_s),
            ).fetchone()[0]
            usage = db.execute(
                "SELECT COUNT(*), MAX(created) FROM activity_events WHERE namespace=? AND episode=? "
                "AND generation=? AND persona=? AND action=?",
                (*prefix, payload["persona"], payload["action"]),
            ).fetchone()
            if count >= max_per_tick or window >= max_per_window or usage[0] >= max_per_episode:
                return False
            if usage[1] is not None and payload["created"] - usage[1] < cooldown_s:
                return False
            db.execute(
                "INSERT INTO activity_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, NULL)",
                (
                    payload["id"],
                    *prefix,
                    payload["tick"],
                    payload["persona"],
                    payload["action"],
                    payload["created"],
                    json.dumps(payload, allow_nan=False),
                ),
            )
            return True

    def finish(self, event_id: str, status: str, result: dict[str, Any]) -> None:
        with self.transaction() as db:
            db.execute(
                "UPDATE activity_events SET status=?, result=? WHERE id=? AND status='pending'",
                (status, json.dumps(result, allow_nan=False), event_id),
            )

    def events(self, namespace: str, *, pending: bool = False, limit: int = 1000) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.db.execute(
                "SELECT * FROM activity_events WHERE namespace=? "
                + ("AND status='pending' " if pending else "")
                + "ORDER BY created DESC, rowid DESC LIMIT ?",
                (namespace, limit),
            ).fetchall()
        return [
            {
                **dict(row),
                "payload": json.loads(row["payload"]),
                "result": json.loads(row["result"]) if row["result"] else None,
            }
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self.db.close()
