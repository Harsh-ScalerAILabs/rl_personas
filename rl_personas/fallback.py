"""Replies without any model: the persona's own past answers, chosen by what the new message is about.

This tier keeps an environment responsive in CI, on a machine without Ollama, or when the model errors.
"""

from __future__ import annotations

from collections.abc import Sequence

from .persona import Persona, Style
from .script import Fact
from .similarity import Similarity
from .text import EMOJI, is_greeting, stable_unit
from .types import Person

GENERIC = ("could you tell me a little more?", "what would you like to know?", "could you clarify what you need?")
GREETING_QUESTION = GENERIC[1]
OPENER_SHARE = 1 / 3
HELLOS = frozenset({"hey", "hi", "hello", "yo", "hiya", "morning"})  # openers that greet, unlike "sure" or "thanks"


def retrieve(
    persona: Persona,
    text: str,
    asked: Sequence[Fact],
    similarity: Similarity,
    *,
    seed: int,
    remembered: Sequence[str] = (),
    expert: Person | None = None,
) -> str:
    """Scripted facts, else their answer to a similar question, else something relevant they said, else a pointer
    to whoever knows, else a short acknowledgement in their voice."""
    if asked:
        return " ".join(f.say for f in asked)
    # Small talk has no retrieval topic. Style examples are never evidence for a new answer.
    if is_greeting(text):
        return greeting(persona.style)
    if persona.exchanges:
        prompts = [said for said, _ in persona.exchanges]
        scores = similarity.scores(text, prompts)
        best = max(range(len(scores)), key=lambda i: (scores[i], -i))
        if scores[best] >= similarity.threshold:
            return persona.exchanges[best][1]
    if remembered:
        scores = similarity.scores(text, remembered)
        best = max(range(len(scores)), key=lambda i: (scores[i], -i))
        if scores[best] >= similarity.threshold:
            return remembered[best]
    if expert is not None:
        who = f"@{expert.handle}" if expert.handle else expert.name
        return f"not sure, {who} would know"
    question = GENERIC[int(stable_unit(seed, persona.person.id, text) * len(GENERIC))]
    # Their habitual opener on about one line in three: on every line it would read as a tic.
    return generic(persona.style, question, opener=stable_unit(seed, persona.person.id, text, "opener") < OPENER_SHARE)


def greeting(style: Style) -> str:
    """Say hello the way this person does: their own opener, their punctuation, their casing, their emoji."""
    hello = _hello(style) or "hi"
    return _cased(f"{hello}{'!' if style.exclaim >= 0.3 else ','} {GREETING_QUESTION}{_emoji(style)}", style)


def generic(style: Style, question: str, *, opener: bool = False) -> str:
    """A request for more detail in this person's casing, optionally opened the way they open a message."""
    hello = _hello(style) if opener else ""
    return _cased(f"{hello}, {question}" if hello else question, style)


def _hello(style: Style) -> str:
    return next((o for o in style.openers if o in HELLOS), "")


def _emoji(style: Style) -> str:
    """The first emoji in the person's own typical messages, for people who usually use one."""
    if style.emoji < 0.25:
        return ""
    found = next((m.group(0) for sample in style.samples if (m := EMOJI.search(sample))), "")
    return f" {found}" if found else ""


def _cased(text: str, style: Style) -> str:
    return text if style.lowercase >= 0.7 else text[:1].upper() + text[1:]
