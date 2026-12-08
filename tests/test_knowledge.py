from __future__ import annotations

import json
from pathlib import Path

from conftest import FakeBackend, make, msg

from rl_personas import Message, World
from rl_personas.knowledge import KnowledgeBase, Profile
from rl_personas.persona import analyse
from rl_personas.similarity import Lexical


def kb(world: World) -> KnowledgeBase:
    return KnowledgeBase(world, analyse(world), Lexical())


def test_people_only_recall_what_they_could_see(world: World) -> None:
    k = kb(world)
    priya = [m.text for m in k.recall("U1", "migration schema review")]
    meera = k.recall("U3", "migration schema review")
    assert priya[0] == "migration is blocked on the schema review, should clear today"
    assert meera and all(m.conversation_id != "C2" for m in meera)  # #eng is Priya's channel, not Meera's


def test_new_messages_become_knowledge_and_reset_forgets_them(world: World) -> None:
    k = kb(world)
    k.add(Message("n1", "C2", "U0", "the vendor contract renewal moved to April", 1_800_000_000))
    assert [m.id for m in k.recall("U1", "vendor contract")] == ["n1"]
    assert k.recall("U3", "vendor contract") == []
    k.reset()
    assert k.recall("U1", "vendor contract") == []
    assert k.recall("U1", "migration")  # the seed survives


def test_statements_collaborators_and_experts(world: World) -> None:
    k = kb(world)
    assert "reminder: deploy freeze starts friday" in [m.text for m in k.statements("U1")]
    assert k.collaborators("U1")[0][0] == "U0"
    assert k.experts("who handles the deploy pipeline", exclude={"U0"})[0] == "U1"
    assert k.experts("budget forecast", exclude={"U0"})[0] == "U3"


def test_heuristic_profile_and_dossier(world: World) -> None:
    k = kb(world)
    profile = k.profile("U1")
    assert profile.source == "heuristic" and "Priya Shah" in profile.summary and "deploy" in profile.summary
    dossier = k.dossier("U1")
    assert "## Facts" in dossier and "#eng" in dossier


def test_model_profile_keeps_only_grounded_facts(world: World, tmp_path: Path) -> None:
    learned = {
        "summary": "Priya runs the platform team and owns deploys.",
        "responsibilities": ["deploy pipeline", "migrations"],
        "projects": ["kubernetes upgrade"],
        "facts": [
            {"fact": "Deploy freeze starts Friday", "evidence": [4]},
            {"fact": "Priya is getting promoted", "evidence": []},  # no evidence: dropped
            {"fact": "Q3 revenue was $9M", "evidence": [99]},  # cites nothing real: dropped
        ],
        "opinions": [],
        "relationships": ["Alex Agent: asks her about deploys"],
    }
    backend = FakeBackend("ok", profile="```json\n" + json.dumps(learned) + "\n```")
    responder = make(world, backend, cache=tmp_path / "c.db")
    profiles = responder.learn(["U1"])
    p = profiles["U1"]
    assert p.source == "fake" and p.facts == ("Deploy freeze starts Friday (from #eng)",)
    assert "[4] (#eng) reminder: deploy freeze starts friday" in backend.profile_calls[0][1]["content"]

    # Stored: a new process for the same seed reuses it without asking the model again.
    again = FakeBackend("ok")
    responder2 = make(world, again, cache=tmp_path / "c.db")
    assert responder2.learn(["U1"])["U1"] == p and again.profile_calls == []


def test_profile_and_memories_reach_the_reply_prompt(world: World) -> None:
    backend = FakeBackend("ok", profile=json.dumps({"summary": "Priya owns the deploy pipeline."}))
    make(world, backend).on_message(msg("what's blocking the schema migration?", "D1"))
    system = backend.calls[0][0]["content"]
    assert "Who you are: Priya owns the deploy pipeline." in system
    assert "[#eng] Priya Shah: migration is blocked on the schema review" in system


def test_bad_model_json_falls_back_to_data_profile(world: World) -> None:
    backend = FakeBackend("ok", profile="I am not JSON")
    responder = make(world, backend)
    assert responder.learn(["U1"])["U1"].source == "heuristic"


def test_without_a_model_people_answer_from_memory_or_redirect(world: World) -> None:
    responder = make(world, None)
    [own] = responder.on_message(msg("any update on the schema migration?", "D1"))
    assert own.text == "migration is blocked on the schema review, should clear today"
    [redirect] = responder.on_message(msg("do you know when the deploy freeze starts?", "D3", "x2"))
    assert redirect.text == "Not sure, @priya would know."  # Meera can't see #eng; Priya owns deploys


def test_profile_round_trips() -> None:
    p = Profile(summary="s", facts=("a", "b"), source="m")
    assert Profile.from_json(p.to_json()) == p
