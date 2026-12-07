"""Executable adapter contracts. Hooks must drive isolated real service/API transactions.

No pytest dependency: call these checks from pytest, unittest or a release script.
These checks cannot replace domain-specific content assertions or live-model tests.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from .activity import ActionResult, EnvironmentAdapter
from .guards import OutreachBudget

Variant = Literal["original", "equivalent", "metadata", "different", "invalid"]
Invalidation = Literal["cancel", "block", "delete", "reset"]


def check_activity_execution(
    adapter: EnvironmentAdapter,
    event: dict[str, Any],
    assert_persisted: Callable[[ActionResult], None],
) -> ActionResult:
    """Run against an isolated fixture, with a valid real action and database assertions.

    Hosts must additionally test domain preconditions, permissions and transaction
    races. Successful API responses alone are not evidence of committed state.
    """
    result = adapter.execute(copy.deepcopy(event))
    assert result.committed, result.reason
    assert_persisted(result)
    replay = adapter.execute(copy.deepcopy(event))
    assert replay == result, "An idempotency key must replay its original result"
    assert_persisted(replay)
    for suffix, changes in (
        ("stale", {"revision": "invalidated-revision"}),
        ("episode", {"generation": event["generation"] - 1}),
        ("unknown", {"action": "nonexistent-operation"}),
    ):
        rejected = adapter.execute({**copy.deepcopy(event), "id": event["id"] + ":" + suffix, **changes})
        assert not rejected.committed, f"Adapter committed {suffix} work"
        assert_persisted(result)
    return result


@dataclass(frozen=True)
class ActionObservation:
    """Read persisted state and messages, never just the mutation response."""

    state: str
    decision: str | None
    message_ids: tuple[str, ...]
    message_times: tuple[float, ...]


class ActionAdapter(Protocol):
    def propose(self, variant: Variant) -> None:
        """Call the real mutation. Only a documented unchanged-input rejection may be swallowed."""

    def flush(self) -> None:
        """Run/wait for all captured after-commit work, including retrying prior jobs."""

    def invalidate(self, reason: Invalidation) -> None:
        """Change actual domain/runtime state while delivery is queued."""

    def observe(self) -> ActionObservation:
        """Read the action result and caregiver/system replies from isolated persistent storage."""

    def rollback_clock(self) -> float:
        """Make the clock older than the persisted thread tail; return that tail's timestamp."""


def _check(observation: ActionObservation, expected_states: dict[str, str]) -> None:
    assert observation.decision in expected_states, "No persisted decision or an unrecognized decision"
    assert observation.state == expected_states[observation.decision], "Reply and committed state disagree"
    assert len(observation.message_ids) == len(set(observation.message_ids)), "Duplicate reply IDs"
    assert len(observation.message_times) == len(observation.message_ids), "Missing reply timestamps"
    assert all(a < b for a, b in zip(observation.message_times, observation.message_times[1:], strict=False)), (
        "Message order regressed"
    )


def check_action_replays(adapter: ActionAdapter, expected_states: dict[str, str]) -> None:
    """Fresh fixture: no-ops, equivalent instants, metadata, duplicate delivery, A→B→A."""
    adapter.propose("original")
    adapter.flush()
    first = adapter.observe()
    _check(first, expected_states)
    assert len(first.message_ids) == 1, "An initial action must produce exactly one result"
    variants: tuple[Variant, ...] = ("original", "equivalent", "metadata")
    for variant in variants:
        adapter.propose(variant)
        adapter.flush()
        assert adapter.observe() == first, f"{variant} input rerolled, mutated state or emitted another reply"
    adapter.flush()
    assert adapter.observe() == first, "Retrying delivery changed the result"
    adapter.propose("different")
    adapter.flush()
    different = adapter.observe()
    _check(different, expected_states)
    assert len(different.message_ids) == 2, "A changed proposal did not receive exactly one response"
    adapter.propose("original")
    adapter.flush()
    returned = adapter.observe()
    _check(returned, expected_states)
    assert len(returned.message_ids) == 3 and returned.decision == first.decision, "Returning to A rerolled A"


def check_invalidated_delivery(adapter: ActionAdapter, reason: Invalidation) -> None:
    """Fresh fixture: invalidation between commit and delivery must suppress stale work."""
    adapter.propose("original")
    adapter.invalidate(reason)
    before = adapter.observe()
    adapter.flush()
    assert adapter.observe() == before, f"Queued work survived {reason}"
    assert not before.message_ids, "The invalidation fixture already delivered a result"


def check_rejected_action(adapter: ActionAdapter) -> None:
    """Fresh fixture: validation failure must neither persist an action nor queue a reply."""
    before = adapter.observe()
    adapter.propose("invalid")
    adapter.flush()
    assert adapter.observe() == before, "Rejected input caused a state change or response"


def check_superseded_delivery(adapter: ActionAdapter, expected_states: dict[str, str]) -> None:
    """Fresh fixture: a new proposal supersedes old queued work before it can run."""
    adapter.propose("original")
    adapter.propose("different")
    adapter.flush()
    result = adapter.observe()
    _check(result, expected_states)
    assert len(result.message_ids) == 1, "Both the old and replacement proposal delivered"


def check_clock_rollback(adapter: ActionAdapter, expected_states: dict[str, str]) -> None:
    """Fresh fixture with an actual persisted tail newer than the application clock."""
    tail = adapter.rollback_clock()
    adapter.propose("original")
    adapter.flush()
    result = adapter.observe()
    _check(result, expected_states)
    assert result.message_times and result.message_times[0] > tail, "Reply preceded the persisted thread tail"


@dataclass(frozen=True)
class ConversationTurn:
    question: str
    expected_any: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConversationResult:
    text: str
    model_calls: int
    fallback_calls: int = 0


class ConversationAdapter(Protocol):
    def reply(self, question: str) -> ConversationResult:
        """Send through the real service; count successful inference and fallback calls for this turn."""


def check_conversation(adapter: ConversationAdapter, turns: tuple[ConversationTurn, ...]) -> tuple[str, ...]:
    """Domain-selected multi-turn cases; fail on fallback even if its wording looks correct."""
    if not turns:
        raise ValueError("At least one conversation turn is required")
    replies = []
    for turn in turns:
        result = adapter.reply(turn.question)
        assert result.model_calls > 0 and result.fallback_calls == 0, "Live inference was not proved"
        answer = result.text.lower()
        assert answer.strip(), "Empty reply"
        assert not turn.expected_any or any(term.lower() in answer for term in turn.expected_any), turn.question
        assert not any(term.lower() in answer for term in turn.forbidden), turn.question
        replies.append(result.text)
    return tuple(replies)


@dataclass(frozen=True)
class ActivityObservation:
    participants: dict[str, int]
    inquiries: dict[str, tuple[str, ...]]
    message_texts: dict[str, str]


class ActivityAdapter(Protocol):
    def publish(self) -> str:
        """Publish one eligible event through its real mutation and return its ID."""

    def flush(self) -> None:
        """Wait for after-commit activity; retry captured jobs on subsequent calls."""

    def observe_activity(self) -> ActivityObservation:
        """Read participant counts and unsolicited inquiries for this isolated test window."""


def check_activity(
    adapter: ActivityAdapter,
    *,
    budget: OutreachBudget,
    participant_range: tuple[int, int],
    forbidden_terms: tuple[str, ...],
    event_count: int = 4,
) -> None:
    """Exercise multiple events to detect empty participation, inbox floods and premature disclosures."""
    if event_count < 2 or participant_range[0] < 0 or participant_range[1] < participant_range[0]:
        raise ValueError("Use at least two events and a valid expected participant range")
    ids: set[str] = set()
    for _ in range(event_count):
        event_id = adapter.publish()
        assert event_id not in ids, "Publish reused an event"
        ids.add(event_id)
        adapter.flush()
        result = adapter.observe_activity()
        assert set(result.participants) == ids, "Missing or unrelated participant records"
        for count in result.participants.values():
            assert participant_range[0] <= count <= participant_range[1], "Participant count out of bounds"
        assert set(result.inquiries) <= ids, "Outreach belongs to another event"
        message_ids = [mid for event in result.inquiries.values() for mid in event]
        assert len(message_ids) == len(set(message_ids)), "Duplicate inquiry"
        assert len(message_ids) <= budget.per_window, "Account-wide outreach cap exceeded"
        assert all(len(messages) <= budget.per_event for messages in result.inquiries.values()), (
            "Event outreach cap exceeded"
        )
        assert set(message_ids) == set(result.message_texts), "Missing or unaccounted inquiry text"
        assert not any(
            term.lower() in body.lower() for body in result.message_texts.values() for term in forbidden_terms
        ), "Initial outreach disclosed a gated topic"
        adapter.flush()
        assert adapter.observe_activity() == result, "Retry added participants, messages or changed their content"
