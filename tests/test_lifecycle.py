from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest
from conftest import FakeBackend, make, msg

from rl_personas import Message, Reply, Script, World


class BlockingBackend(FakeBackend):
    """Block the first reply using events, without timing-dependent sleeps."""

    def __init__(self) -> None:
        super().__init__("on it")
        self.entered = threading.Event()
        self.release = threading.Event()
        self._claim = threading.Lock()
        self._blocked = False

    def complete(self, messages: Any, **kw: Any) -> str:
        with self._claim:
            block = not self._blocked
            self._blocked = True
        if block:
            self.entered.set()
            assert self.release.wait(5), "test did not release inference"
        return super().complete(messages, **kw)


def test_reset_during_inference_discards_old_reply_and_allows_new_turn(world: World) -> None:
    backend = BlockingBackend()
    responder = make(world, backend, learn=False, time_scale=0)
    posted: list[Reply] = []
    done = threading.Event()

    def post(reply: Reply) -> None:
        posted.append(reply)
        done.set()

    old = responder.respond_later(msg("old task", "D1", "old"), post)
    try:
        assert backend.entered.wait(2)
        responder.reset(script=Script.from_dict({"roles": {"U1": {"knows": {"budget": "$9"}}}}), seed=7)
        new = responder.respond_later(msg("budget?", "D1", "new"), post)
        [reply] = new.result(timeout=2)
        assert "$9" in reply.text and done.wait(2)
        backend.release.set()
        assert old.result(timeout=2) == []
        assert [r.in_reply_to for r in posted] == ["new"]
        assert [m.id for m in responder.history("D1", None)] == ["new"]
    finally:
        backend.release.set()
        responder.close()


@pytest.mark.parametrize("action", ["reset", "close"])
def test_stale_typing_and_post_callbacks_are_rejected(
    world: World, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    responder = make(world, FakeBackend(), learn=False)
    callbacks: list[Callable[[], None]] = []
    posted: list[Reply] = []
    typed: list[Reply] = []

    def schedule(delay: float, callback: Callable[[], None]) -> None:
        callbacks.append(callback)

    monkeypatch.setattr(responder._delivery, "schedule", schedule)
    responder.respond_later(msg("hi", "D1"), posted.append, typing=typed.append).result(timeout=2)
    assert len(callbacks) == 2
    getattr(responder, action)()
    for callback in callbacks:
        callback()  # Simulate a timer that had already started when cancellation happened.
    assert not posted and not typed
    responder.close()


def test_close_during_inference_is_idempotent_and_does_not_write_closed_cache(world: World) -> None:
    backend = BlockingBackend()
    responder = make(world, backend, learn=False, time_scale=0)
    posted: list[Reply] = []
    future = responder.respond_later(msg("hi", "D1"), posted.append)
    try:
        assert backend.entered.wait(2)
        responder.close()
        responder.close()
        backend.release.set()
        assert future.result(timeout=2) == []
        assert posted == []
        with pytest.raises(RuntimeError, match="closed"):
            responder.on_message(msg("again", "D1", "new"))
    finally:
        backend.release.set()
        responder.close()


def test_concurrent_turns_respect_reply_limit(world: World) -> None:
    backend = BlockingBackend()
    responder = make(world, backend, {"roles": {"U1": {"max_replies": 1}}}, learn=False, time_scale=0)
    first = responder.respond_later(msg("first", "D1", "a"), lambda r: None)
    try:
        assert backend.entered.wait(2)
        second = responder.respond_later(msg("second", "D1", "b"), lambda r: None)
        backend.release.set()
        assert len(first.result(timeout=2)) == 1
        assert second.result(timeout=2) == []
        assert len(backend.calls) == 1
    finally:
        backend.release.set()
        responder.close()


def test_duplicate_message_only_generates_once_and_reset_allows_replay(world: World) -> None:
    backend = FakeBackend()
    responder = make(world, backend, learn=False)
    message = msg("hi", "D1")
    try:
        responder.observe(message)  # Observation is separate from processing.
        assert len(responder.on_message(message)) == 1
        assert responder.on_message(message) == []
        assert len(backend.calls) == 1
        responder.reset()
        [replayed] = responder.on_message(message)
        assert replayed.source == "cache" and len(backend.calls) == 1
    finally:
        responder.close()


def test_post_return_value_enters_memory_and_reset_removes_it(world: World) -> None:
    responder = make(world, FakeBackend("vendor renewal is April"), learn=False, time_scale=0)
    delivered = threading.Event()

    def post(reply: Reply) -> Message:
        delivered.set()
        return Message("stored", reply.conversation_id, reply.persona_id, reply.text, 1_800_000_001)

    try:
        responder.respond_later(msg("hi", "D1"), post).result(timeout=2)
        assert delivered.wait(2)
        # history() acquires the same lock held by the delivery callback until observation completes.
        assert "stored" in {m.id for m in responder.history("D1", None)}
        assert "stored" in {m.id for m in responder.knowledge.recall("U1", "vendor renewal")}
        responder.reset()
        assert "stored" not in {m.id for m in responder.knowledge.recall("U1", "vendor renewal")}
    finally:
        responder.close()


def test_reset_cancels_queued_work(world: World) -> None:
    backend = BlockingBackend()
    responder = make(world, backend, learn=False)
    futures = []
    try:
        futures.append(responder.respond_later(msg("first", "D1", "first"), lambda r: None))
        assert backend.entered.wait(2)
        # One running inference and at most three workers waiting on this episode's turn lock.
        for i in range(8):
            futures.append(responder.respond_later(msg("queued", "D1", str(i)), lambda r: None))
        responder.reset()
        assert any(f.cancelled() for f in futures)
        # Waiting old turns release their worker slots even before old inference finishes.
        fresh = responder.respond_later(msg("new episode", "D1", "fresh"), lambda r: None)
        assert len(fresh.result(timeout=2)) == 1
        backend.release.set()
        for future in futures:
            if not future.cancelled():
                assert future.result(timeout=2) == []
    finally:
        backend.release.set()
        responder.close()
