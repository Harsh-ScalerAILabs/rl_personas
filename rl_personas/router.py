"""Who answers a new message. Real people answer DMs and @mentions, their own threads, and questions about their
work; they ignore the rest of the channel."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from .persona import Persona
from .script import Fact, Script
from .similarity import Similarity
from .text import terms
from .types import Conversation, Message

MENTION_ID = re.compile(r"<@([A-Za-z0-9_.\-]+)>")  # Slack's stored form: <@U123>
MENTION_NAME = re.compile(r"(?<![\w.])@([A-Za-z0-9_.\-]+)")  # typed form: @priya
MAX_MENTIONED = 4  # "@a @b @c @d @e can you all…" gets the first four


@dataclass(frozen=True, slots=True)
class Directory:
    """Every way a persona can be named in a message, lower-cased."""

    names: Mapping[str, str]

    @classmethod
    def build(cls, personas: Mapping[str, Persona]) -> Directory:
        names: dict[str, str] = {}
        first_names: dict[str, list[str]] = {}
        for pid, persona in personas.items():
            p = persona.person
            for alias in (p.id, p.handle, p.name.replace(" ", ""), p.name.replace(" ", ".")):
                if alias:
                    names.setdefault(alias.lower(), pid)
            if p.name:
                first_names.setdefault(p.name.split()[0].lower(), []).append(pid)
        for first, pids in first_names.items():
            if len(pids) == 1:  # "@priya" is only a name when one person answers to it
                names.setdefault(first, pids[0])
        return cls(names)

    def mentioned(self, text: str) -> list[str]:
        found = sorted([*MENTION_ID.finditer(text), *MENTION_NAME.finditer(text)], key=lambda m: m.start())
        out: list[str] = []
        for alias in (m.group(1) for m in found):
            pid = self.names.get(alias.lower().rstrip(".,:;!?"))
            if pid and pid not in out:
                out.append(pid)
        return out


def asked_facts(text: str, facts: Collection[Fact]) -> list[Fact]:
    said = set(terms(text))
    return [f for f in facts if said.intersection(f.keywords)]


def route(
    message: Message,
    conversation: Conversation,
    *,
    personas: Mapping[str, Persona],
    directory: Directory,
    script: Script,
    similarity: Similarity,
    thread_root_author: str | None,
) -> list[str]:
    """Persona ids that answer `message`, in the order they would."""

    def can_answer(pid: str, *, addressed: bool) -> bool:
        role = script.role(pid)
        return (
            pid in personas
            and pid != message.author_id
            and not role.silent
            and (addressed or not role.only_if_asked)
            and (pid in conversation.members if conversation.members else conversation.kind == "channel")
        )

    members = [pid for pid in conversation.members if pid in personas]
    mentioned = [pid for pid in directory.mentioned(message.text) if can_answer(pid, addressed=True)]

    if conversation.kind == "dm":
        return [pid for pid in members if can_answer(pid, addressed=True)][:1]
    if mentioned:
        return mentioned[:MAX_MENTIONED]

    pool = [pid for pid in (members if conversation.members else list(personas)) if can_answer(pid, addressed=False)]
    if message.thread_id and thread_root_author in pool:
        return [str(thread_root_author)]
    best = _most_relevant(message.text, pool, personas=personas, script=script, similarity=similarity)
    if conversation.kind == "group":
        # Someone in a small group DM always picks it up: the most relevant, else the first member.
        return [best] if best else pool[:1]
    is_question = "?" in message.text
    if best and (is_question or asked_facts(message.text, script.role(best).knows)):
        return [best]
    return []


def _most_relevant(
    text: str, pool: list[str], *, personas: Mapping[str, Persona], script: Script, similarity: Similarity
) -> str | None:
    """The persona whose facts or usual topics the message is about, if anyone's clearly are."""
    for pid in pool:
        if asked_facts(text, script.role(pid).knows):
            return pid
    profiles = [
        " ".join((*personas[pid].topics, personas[pid].person.title, personas[pid].person.team)) for pid in pool
    ]
    scores = similarity.scores(text, profiles)
    ranked = sorted(zip(scores, pool, strict=True), key=lambda s: (-s[0], s[1]))
    if ranked and ranked[0][0] >= similarity.threshold:
        return ranked[0][1]
    return None
