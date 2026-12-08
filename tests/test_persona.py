from __future__ import annotations

from rl_personas import World, analyse


def test_voice_is_learned_from_history(world: World) -> None:
    personas = analyse(world)
    priya, raj, meera = personas["U1"].style, personas["U2"].style, personas["U3"].style
    assert priya.lowercase == 1.0 and priya.emoji == 0
    assert raj.emoji == 1.0 and raj.lowercase == 0
    assert meera.period_end == 1.0
    assert priya.samples and all(isinstance(s, str) for s in priya.samples)


def test_topics_separate_people(world: World) -> None:
    personas = analyse(world)
    assert "deploy" in personas["U1"].topics
    assert "deploy" not in personas["U3"].topics


def test_exchanges_and_delay(world: World) -> None:
    priya = analyse(world)["U1"]
    assert ("is the deploy pipeline green?", "yeah pipeline is green, deploy goes out after standup") in priya.exchanges
    assert priya.style.reply_delay_s == 60.0


def test_bots_and_silent_people_get_defaults(world: World) -> None:
    personas = analyse(world)
    assert "B1" not in personas
    quiet = analyse(World(world.people, world.conversations, []))
    assert quiet["U1"].style.messages == 0
