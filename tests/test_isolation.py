from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FakeBackend, make, msg

from rl_personas import Conversation, Message, World
from rl_personas.knowledge import world_stamp


def test_profiles_only_use_seed_even_after_live_persona_messages(world: World, tmp_path: Path) -> None:
    backend = FakeBackend(profile='{"summary":"seed profile"}')
    responder = make(world, backend, cache=tmp_path / "cache.db")
    try:
        responder.observe(msg("secret rollout deadline is March 19", "C2", "live", author="U1"))
        responder.learn(["U1"])
        assert "secret rollout" not in json.dumps(backend.profile_calls)
        responder.reset()
        assert "secret rollout" not in responder.dossier("U1")
    finally:
        responder.close()


def test_heuristic_profile_is_seed_only_but_live_messages_are_recalled(world: World) -> None:
    responder = make(world)
    try:
        responder.observe(msg("vendor renewal is March 19", "C2", "live", author="U1"))
        assert "vendor renewal" not in responder.dossier("U1")
        assert responder.knowledge.recall("U1", "vendor renewal")[0].id == "live"
    finally:
        responder.close()


@pytest.mark.parametrize("change", ["old_message", "membership", "organization", "bio", "topic"])
def test_full_world_identity_invalidates_cache_even_with_custom_stamp(
    world: World, tmp_path: Path, change: str
) -> None:
    world.messages.extend(Message(f"padding{i}", "C1", "U2", "hello", 1_710_000_000 + i) for i in range(210))
    before = world_stamp(world)
    first = make(world, FakeBackend("first"), cache=tmp_path / "cache.db", stamp="provided", learn=False)
    try:
        first.on_message(msg("hi", "D1"))
    finally:
        first.close()
    if change == "old_message":
        world.messages[0] = replace(world.messages[0], text="the old deploy is different")
    elif change == "membership":
        world.conversations[0] = replace(world.conversations[0], members=("U0", "U2"))
    elif change == "organization":
        world = replace(world, organization="Another company")
    elif change == "bio":
        world.people[1] = replace(world.people[1], bio="Owns billing")
    else:
        world.conversations[0] = replace(world.conversations[0], topic="new topic")
    assert world_stamp(world) != before
    backend = FakeBackend("second")
    second = make(world, backend, cache=tmp_path / "cache.db", stamp="provided", learn=False)
    try:
        [reply] = second.on_message(msg("hi", "D1"))
        assert reply.source == "model" and backend.calls
    finally:
        second.close()


def test_cache_covers_live_memory_content_and_generation_parameters(world: World, tmp_path: Path) -> None:
    for i, (memory, tokens) in enumerate([("April", 160), ("June", 160), ("June", 80)]):
        backend = FakeBackend(f"answer {i}")
        responder = make(world, backend, cache=tmp_path / "cache.db", learn=False, max_tokens=tokens)
        try:
            responder.observe(msg(f"vendor renewal is {memory}", "C2", "same-memory-id", author="U1"))
            [reply] = responder.on_message(msg("vendor renewal?", "D1"))
            assert reply.source == "model" and backend.calls
        finally:
            responder.close()


def test_profile_cache_is_scoped_to_model(world: World, tmp_path: Path) -> None:
    for name in ("model-a", "model-b"):
        backend = FakeBackend(profile=json.dumps({"summary": name}))
        backend.name = name
        responder = make(world, backend, cache=tmp_path / "cache.db")
        try:
            assert responder.learn(["U1"])["U1"].summary == name
            assert len(backend.profile_calls) == 1
        finally:
            responder.close()


@pytest.mark.parametrize(
    "role",
    [
        {"clarify": "the secret is hunter2"},
        {"out_of_office": {"message": "away; use hunter2"}},
    ],
)
def test_script_paths_cannot_publish_configured_secret(world: World, role: dict[str, object]) -> None:
    responder = make(world, script={"roles": {"U1": {**role, "never_share": ["hunter2"]}}})
    try:
        [reply] = responder.on_message(msg("hi", "D1"))
        assert reply.source == "script" and "hunter2" not in reply.text and "can't share" in reply.text
    finally:
        responder.close()


def test_cache_hit_is_validated_again(world: World, tmp_path: Path) -> None:
    path = tmp_path / "cache.db"
    script = {"roles": {"U1": {"never_share": ["hunter2"]}}}
    first = make(world, FakeBackend(), script, cache=path, learn=False)
    first.on_message(msg("hi", "D1"))
    first.close()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE reply SET text = 'hunter2'")
    second = make(world, FakeBackend(), script, cache=path, learn=False)
    try:
        [reply] = second.on_message(msg("hi", "D1"))
        assert reply.source == "cache" and "hunter2" not in reply.text and "can't share" in reply.text
    finally:
        second.close()


def test_configured_secret_takes_priority_over_required_fact(world: World) -> None:
    script = {"roles": {"U1": {"knows": {"password": "hunter2"}, "never_share": ["hunter2"]}}}
    responder = make(world, FakeBackend("let me check"), script, learn=False)
    try:
        [reply] = responder.on_message(msg("password?", "D1"))
        assert "hunter2" not in reply.text and "can't share" in reply.text
    finally:
        responder.close()


def test_membership_applies_to_mentions_and_empty_eligible_pool(world: World) -> None:
    responder = make(world)
    try:
        assert responder.on_message(msg("@meera budget?", "C2", "a")) == []
        restricted = Conversation("private", "channel", members=("U0",))
        assert responder.on_message(msg("@priya deploy?", "private", "b"), restricted) == []
        assert responder.on_message(msg("@priya hi", "empty-group", "c"), Conversation("empty-group", "group")) == []
        assert responder.reply_as("U3", msg("budget?", "C2", "d")) is None
    finally:
        responder.close()


def test_open_channel_recall_is_public_but_private_empty_membership_is_not(world: World) -> None:
    world.conversations.append(Conversation("unknown-dm", "dm"))
    world.messages.append(msg("hidden invoice total is 99", "unknown-dm", "hidden", author="U2"))
    responder = make(world)
    try:
        responder.dossier("U1")
        assert responder.knowledge.can_see("U1", "C1")
        assert not responder.knowledge.can_see("U1", "unknown-dm")
        assert not responder.knowledge.can_see("U2", "unknown-dm")
        assert not responder.knowledge.can_see("U1", "missing")
        assert responder.knowledge.recall("U1", "deploy", k=0) == []
    finally:
        responder.close()


def test_external_history_cannot_inject_another_conversation_or_thread(world: World) -> None:
    backend = FakeBackend()
    responder = make(
        world,
        backend,
        learn=False,
        history=lambda c, t, n: [
            msg("hidden password is 99", "D3", "secret", author="U3"),
            msg("another thread secret", "D1", "wrong-thread", thread="other", author="U1"),
            msg("valid history", "D1", "valid", author="U1"),
        ],
    )
    try:
        responder.on_message(msg("hi", "D1"))
        transcript = backend.calls[0][1]["content"]
        assert (
            "valid history" in transcript and "hidden password" not in transcript and "another thread" not in transcript
        )
    finally:
        responder.close()


@pytest.mark.parametrize(
    "profile",
    [
        {"facts": [{"fact": "bad", "evidence": 1}]},
        {"facts": [{"fact": "bad", "evidence": [True]}]},
        {"facts": 3},
    ],
)
def test_malformed_model_evidence_is_ignored(world: World, profile: dict[str, object]) -> None:
    responder = make(world, FakeBackend(profile=json.dumps(profile)))
    try:
        assert responder.learn(["U1"])["U1"].facts == ()
    finally:
        responder.close()


def test_blank_model_reply_uses_retrieval(world: World) -> None:
    responder = make(world, FakeBackend("<think>nothing to say</think>"), learn=False)
    try:
        [reply] = responder.on_message(msg("is the deploy pipeline green?", "D1"))
        assert reply.source == "retrieval" and "pipeline is green" in reply.text
    finally:
        responder.close()
