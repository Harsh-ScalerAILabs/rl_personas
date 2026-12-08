from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest

from rl_personas import (
    EventGuard,
    OutreachBudget,
    SemanticProposal,
    UnchangedProposal,
    choose_outcome,
    next_timestamp,
    participation_target,
)


def proposal(start: datetime, **metadata: object) -> SemanticProposal:
    return SemanticProposal.from_record(
        "interview:person-pair", {"start": start, "duration": 30, **metadata}, fields=("start", "duration")
    )


def test_semantic_proposals_ignore_save_metadata_and_normalize_instants() -> None:
    start = datetime(2030, 1, 1, 12, tzinfo=UTC)
    first = proposal(start, updated_at="old", request_id="one")
    equivalent = proposal(
        start.astimezone(timezone(timedelta(hours=5, minutes=30))), updated_at="new", request_id="two"
    )
    assert equivalent == first
    with pytest.raises(UnchangedProposal):
        first.require_change(equivalent)
    other = proposal(start + timedelta(hours=1))
    first.require_change(other)
    for seed in range(20):
        result = first.choose(seed=seed, outcomes=("yes", "no"))
        other.choose(seed=seed, outcomes=("yes", "no"))
        assert equivalent.choose(seed=seed, outcomes=("yes", "no")) == result
        # Preserve the already-shipped Care slot key so an upgrade does not reroll its episodes.
        legacy = json.dumps([start.replace(tzinfo=None).isoformat(), 30])
        assert result == choose_outcome(seed=seed, event_id=first.scope, revision=legacy, outcomes=("yes", "no"))


def test_proposal_freezes_selected_values_and_canonicalizes_mapping_order() -> None:
    record: dict[str, object] = {"terms": {"rate": 29, "days": ["mon"]}}
    first = SemanticProposal.from_record("pair", record, fields=("terms",))
    record["terms"] = {"rate": 30}
    same = SemanticProposal.from_record("pair", {"terms": {"days": ["mon"], "rate": 29}}, fields=("terms",))
    assert first == same
    with pytest.raises(ValueError, match="different participants"):
        first.require_change(SemanticProposal("someone-else", first.key))


@pytest.mark.parametrize("value", [datetime(2030, 1, 1), float("nan"), float("inf"), {1: "ambiguous"}, object()])
def test_ambiguous_identity_values_are_rejected(value: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        SemanticProposal.from_record("pair", {"value": value}, fields=("value",))


@pytest.mark.parametrize(
    "revision,generation,eligible", [("new", 4, True), ("old", 5, True), ("old", None, True), ("old", 4, False)]
)
def test_stale_or_ineligible_delivery_is_rejected(revision: str, generation: int | None, eligible: bool) -> None:
    assert not EventGuard("old", 4).allows(revision=revision, generation=generation, eligible=eligible)


def test_clock_rollback_checks_actual_tail_not_only_cached_metadata() -> None:
    now = datetime(2030, 1, 1, tzinfo=UTC)
    actual_tail = now + timedelta(days=1)
    result = next_timestamp(now, now - timedelta(hours=1), actual_tail)
    assert result > actual_tail
    assert next_timestamp(result, result) > result
    with pytest.raises(ValueError):
        next_timestamp(now, now.replace(tzinfo=None))


def test_participants_do_not_multiply_outreach_and_budgets_never_go_negative() -> None:
    budget = OutreachBudget(per_event=2, per_window=3)
    assert budget.allowance(requested=19, event_sent=0, window_sent=0) == 2
    assert budget.allowance(requested=19, event_sent=0, window_sent=2) == 1
    assert budget.allowance(requested=19, event_sent=0, window_sent=9) == 0
    assert budget.allowance(requested=19, event_sent=2, window_sent=0) == 0
    with pytest.raises(ValueError):
        budget.allowance(requested=1, event_sent=-1, window_sent=0)
    counts = {participation_target([8, 8, 14, 19], seed=0, event_id=str(i), cap=24, available=100) for i in range(100)}
    assert counts == {8, 11, 14}
    assert participation_target([900], seed=0, event_id="x", cap=24, available=2) <= 2
    assert participation_target([], seed=0, event_id="x", cap=24, available=0) == 0
