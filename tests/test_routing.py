from __future__ import annotations

from typing import Any

from conftest import make, msg

from rl_personas import World


def responders(world: World, text: str, conv: str, script: dict[str, Any] | None = None, **kw: Any) -> list[str]:
    return [r.persona_id for r in make(world, script=script).on_message(msg(text, conv, **kw))]


def test_dm_is_always_answered(world: World) -> None:
    assert responders(world, "hello", "D2") == ["U2"]


def test_mentions_are_answered_in_order(world: World) -> None:
    assert responders(world, "@meera and <@U1> can you check this", "C1") == ["U3", "U1"]
    assert responders(world, "@priya ping", "C1") == ["U1"]  # first name works when unique


def test_channel_chatter_is_ignored(world: World) -> None:
    assert responders(world, "lunch was great", "C1") == []


def test_channel_question_goes_to_the_relevant_person(world: World) -> None:
    assert responders(world, "is the deploy pipeline blocked?", "C1") == ["U1"]
    assert responders(world, "when is the budget forecast due?", "C1") == ["U3"]


def test_scripted_fact_routes_the_question(world: World) -> None:
    script = {"roles": {"U2": {"knows": {"renewal_date": "March 3"}}}}
    assert responders(world, "anyone know the renewal date", "C1", script) == ["U2"]


def test_thread_reply_goes_to_its_starter(world: World) -> None:
    assert responders(world, "thanks!", "C1", thread="m9") == ["U3"]


def test_silent_and_only_if_asked(world: World) -> None:
    assert responders(world, "hi", "D1", {"roles": {"U1": {"silent": True}}}) == []
    assert responders(world, "deploy blocked?", "C1", {"roles": {"U1": {"only_if_asked": True}}}) == []
    assert responders(world, "@priya deploy blocked?", "C1", {"roles": {"U1": {"only_if_asked": True}}}) == ["U1"]


def test_group_chat_always_gets_an_answer(world: World) -> None:
    assert responders(world, "budget question for you", "G1") == ["U3"]
    assert len(responders(world, "random thought", "G1")) == 1


def test_personas_do_not_answer_each_other_by_default(world: World) -> None:
    assert responders(world, "hello", "D1", author="U2") == []
