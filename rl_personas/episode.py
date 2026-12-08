"""Everything that belongs to one task, replaced together on reset."""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from .script import Fact, Script
from .types import Message


@dataclass
class EpisodeState:
    script: Script
    seed: int
    # Serialize turns within an episode without blocking reset or a new episode.
    turns: threading.RLock = field(default_factory=threading.RLock)
    cancelled: threading.Event = field(default_factory=threading.Event)
    log: dict[tuple[str, str | None], list[Message]] = field(default_factory=lambda: defaultdict(list))
    seen: set[str] = field(default_factory=set)
    processed: set[str] = field(default_factory=set)
    authors: dict[str, str] = field(default_factory=dict)
    replies: Counter[str] = field(default_factory=Counter)
    away_sent: set[tuple[str, str]] = field(default_factory=set)
    clarified: set[tuple[str, str]] = field(default_factory=set)
    pending: dict[tuple[str, str], tuple[Fact, ...]] = field(default_factory=dict)

    @contextmanager
    def turn(self) -> Iterator[bool]:
        """Abandon waiting turns after reset so old work cannot occupy all executor slots."""
        acquired = False
        while not self.cancelled.is_set():
            if self.turns.acquire(timeout=0.05):
                acquired = True
                break
        try:
            yield acquired and not self.cancelled.is_set()
        finally:
            if acquired:
                self.turns.release()

    def remember(self, message: Message) -> bool:
        if message.id in self.seen:
            return False
        self.seen.add(message.id)
        self.authors[message.id] = message.author_id
        self.log[(message.conversation_id, message.thread_id)].append(message)
        return True

    def history(self, conversation: str, thread: str | None, limit: int) -> list[Message]:
        if limit <= 0:
            return []
        messages = list(self.log.get((conversation, thread), ()))
        if thread is not None:
            root = next((m for m in self.log.get((conversation, None), ()) if m.id == thread), None)
            messages = ([root] if root else []) + messages
        return messages[-limit:]
