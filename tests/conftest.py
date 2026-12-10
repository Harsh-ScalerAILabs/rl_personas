from __future__ import annotations

from typing import Any

import pytest

from rl_personas import Conversation, Lexical, Message, Person, Responder, Script, World
from rl_personas.prompt import ChatMessages

AGENT = "U0"


def seeded_world() -> World:
    people = [
        Person(AGENT, "Alex Agent", handle="alex"),
        Person("U1", "Priya Shah", handle="priya", title="Engineering Manager", team="Platform"),
        Person("U2", "Raj Mehta", handle="raj", title="Account Executive", team="Sales"),
        Person("U3", "Meera Iyer", handle="meera", title="Finance Lead", team="Finance"),
        Person("B1", "Deploy Bot", handle="deploybot", is_bot=True),
    ]
    conversations = [
        Conversation("C1", "channel", "general"),
        Conversation("C2", "channel", "eng", members=(AGENT, "U1")),
        Conversation("D1", "dm", members=(AGENT, "U1")),
        Conversation("D2", "dm", members=(AGENT, "U2")),
        Conversation("D3", "dm", members=(AGENT, "U3")),
        Conversation("G1", "group", members=(AGENT, "U1", "U3")),
    ]
    lines = [
        ("C2", "U0", "is the deploy pipeline green?"),
        ("C2", "U1", "yeah pipeline is green, deploy goes out after standup"),
        ("C2", "U0", "any blockers on the migration?"),
        ("C2", "U1", "migration is blocked on the schema review, should clear today"),
        ("C2", "U1", "kubernetes upgrade done, deploy pipeline back to normal"),
        ("C2", "U1", "reminder: deploy freeze starts friday"),
        ("C1", "U2", "Huge win today, Acme signed the renewal! 🎉"),
        ("C1", "U2", "Pipeline review with the sales team at 3pm 🚀"),
        ("C1", "U0", "who owns the quarterly forecast?"),
        ("C1", "U3", "Finance owns the forecast. I will share the budget sheet by Friday."),
        ("C1", "U3", "Please submit expense reports before the invoice cutoff."),
        ("C1", "U3", "The budget review is on Thursday."),
    ]
    messages = [
        Message(f"m{i}", conv, author, text, ts=1_700_000_000 + i * 60) for i, (conv, author, text) in enumerate(lines)
    ]
    return World(people, conversations, messages, organization="Acme Corp")


class FakeBackend:
    """Records prompts; answers with a fixed text or one computed from the prompt."""

    name = "fake"

    def __init__(self, text: str = "sure, on it", profile: str = '{"summary": "learned by the model"}') -> None:
        self.text = text
        self.profile = profile
        self.calls: list[ChatMessages] = []  # reply prompts
        self.profile_calls: list[ChatMessages] = []  # profiling prompts
        self.up = True

    def available(self) -> bool:
        return self.up

    def complete(
        self, messages: ChatMessages, *, seed: int, temperature: float, max_tokens: int, json_mode: bool = False
    ) -> str:
        if json_mode:
            self.profile_calls.append(messages)
            return self.profile
        self.calls.append(messages)
        return self.text


@pytest.fixture
def world() -> World:
    return seeded_world()


def make(world: World, backend: Any = None, script: dict[str, Any] | None = None, **kw: Any) -> Responder:
    kw.setdefault("candidates", 1)  # one model call per reply, so tests can count calls; best-of-N has its own tests
    return Responder(
        world,
        agent_ids={AGENT},
        backend=backend,
        script=Script.from_dict(script or {}),
        similarity=Lexical(),
        **kw,
    )


def msg(text: str, conv: str, mid: str = "x1", thread: str | None = None, author: str = AGENT) -> Message:
    return Message(mid, conv, author, text, ts=1_800_000_000, thread_id=thread)
