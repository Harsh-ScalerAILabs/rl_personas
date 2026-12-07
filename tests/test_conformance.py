"""Deliberately broken probes prove that the distributed checks detect regressions."""

from __future__ import annotations

import pytest

from rl_personas.conformance import (
    ActionObservation,
    ConversationResult,
    ConversationTurn,
    Invalidation,
    Variant,
    check_action_replays,
    check_clock_rollback,
    check_conversation,
    check_invalidated_delivery,
)


class BrokenAction:
    def __init__(self, fault: str) -> None:
        self.fault = fault
        self.pending = False
        self.ids: list[str] = []
        self.state = "PENDING"
        self.decision: str | None = None

    def propose(self, variant: Variant) -> None:
        self.pending = True

    def flush(self) -> None:
        if self.pending:
            self.ids.append(str(len(self.ids)))
            self.state = "PENDING" if self.fault == "atomicity" else "CONFIRMED"
            self.decision = "accept"
            self.pending = False

    def invalidate(self, reason: Invalidation) -> None:
        pass  # Intentional defect: queued work survives invalidation.

    def observe(self) -> ActionObservation:
        return ActionObservation(
            self.state, self.decision, tuple(self.ids), tuple(float(i) for i in range(len(self.ids)))
        )

    def rollback_clock(self) -> float:
        return 1000.0


@pytest.mark.parametrize("fault", ["reroll", "atomicity"])
def test_action_contract_rejects_rerolls_and_nonatomic_explanations(fault: str) -> None:
    with pytest.raises(AssertionError):
        check_action_replays(BrokenAction(fault), {"accept": "CONFIRMED"})


@pytest.mark.parametrize("reason", ["cancel", "block", "delete", "reset"])
def test_action_contract_detects_stale_delivery(reason: Invalidation) -> None:
    with pytest.raises(AssertionError, match="survived"):
        check_invalidated_delivery(BrokenAction("stale"), reason)


def test_action_contract_detects_clock_rollback() -> None:
    with pytest.raises(AssertionError, match="persisted thread tail"):
        check_clock_rollback(BrokenAction("clock"), {"accept": "CONFIRMED"})


class ConversationProbe:
    def __init__(self, answer: ConversationResult) -> None:
        self.answer = answer

    def reply(self, question: str) -> ConversationResult:
        return self.answer


@pytest.mark.parametrize(
    "result",
    [
        ConversationResult("Hello", 0),
        ConversationResult("Hello", 1, 1),
        ConversationResult("", 1),
        ConversationResult("Saturday works", 1),
        ConversationResult("Hello, I booked it", 1),
    ],
)
def test_conversation_gate_rejects_fallback_empty_irrelevant_or_unsupported_answers(result: ConversationResult) -> None:
    with pytest.raises(AssertionError):
        check_conversation(ConversationProbe(result), (ConversationTurn("hi", ("hello",), ("booked",)),))


def test_conversation_gate_returns_evidence_for_review() -> None:
    assert check_conversation(
        ConversationProbe(ConversationResult("Hello!", 1)), (ConversationTurn("hi", ("hello",)),)
    ) == ("Hello!",)


@pytest.mark.parametrize("fault", ["empty", "flood", "disclosure", "retry"])
def test_activity_contract_detects_empty_jobs_spam_and_disclosure(fault: str) -> None:
    from rl_personas import OutreachBudget
    from rl_personas.conformance import ActivityObservation, check_activity

    class BadActivity:
        def __init__(self) -> None:
            self.events: list[str] = []
            self.flushes = 0

        def publish(self) -> str:
            event = str(len(self.events))
            self.events.append(event)
            return event

        def flush(self) -> None:
            self.flushes += 1

        def observe_activity(self) -> ActivityObservation:
            count = 0 if fault == "empty" else self.flushes if fault == "retry" else 8
            inquiries = {eid: tuple(f"{eid}:{i}" for i in range(9 if fault == "flood" else 1)) for eid in self.events}
            texts = {
                mid: "$40 please" if fault == "disclosure" else "Interested in the role"
                for ids in inquiries.values()
                for mid in ids
            }
            return ActivityObservation(dict.fromkeys(self.events, count), inquiries, texts)

    with pytest.raises(AssertionError):
        check_activity(BadActivity(), budget=OutreachBudget(2, 3), participant_range=(1, 24), forbidden_terms=("$",))
