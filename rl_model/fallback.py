"""Replies without any model: the persona's own past answers, chosen by what the new message is about.

This tier keeps an environment responsive in CI, on a machine without Ollama, or when the model errors.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from .persona import Persona
from .script import Fact
from .similarity import Similarity
from .text import stable_unit
from .types import Person

GENERIC = ("could you tell me a little more?", "what would you like to know?", "could you clarify what you need?")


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
    if re.fullmatch(r"(?:hi|hey|hello|hiya)(?:\s+[\w'-]+){0,2}[.!?\s]*", text.strip(), re.I):
        return "hi! what would you like to know?"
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
    return GENERIC[int(stable_unit(seed, persona.person.id, text) * len(GENERIC))]
