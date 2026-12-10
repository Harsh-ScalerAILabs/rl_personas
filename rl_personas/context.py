"""Freeze the inputs to one reply; generation never reads changing episode state."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from . import prompt
from .knowledge import KnowledgeBase
from .persona import Persona
from .policy import ReplyPlan
from .similarity import Lexical, Similarity
from .text import is_greeting, normalize, words
from .types import Conversation, Message, Person

MAX_EXAMPLES = 3
MAX_EXAMPLE_WORDS = 60  # a long past message would crowd out the rest of a small model's context
RECENT_REPLIES = 5


@dataclass(frozen=True)
class ReplyContext:
    persona: Persona
    plan: ReplyPlan
    message: Message
    messages: prompt.ChatMessages
    remembered: tuple[str, ...]
    expert: Person | None
    recent: tuple[str, ...] = ()  # this persona's latest replies here, oldest first: candidates must not echo them


def build_context(
    persona: Persona,
    plan: ReplyPlan,
    message: Message,
    conversation: Conversation,
    history: Sequence[Message],
    knowledge: KnowledgeBase,
    people: Mapping[str, Person],
    organization: str,
    agent_ids: Collection[str],
    memory_count: int,
    similarity: Similarity | None = None,
) -> ReplyContext:
    # An external history callback must not inject messages from another conversation/thread.
    history = [
        m
        for m in history
        if m.conversation_id == conversation.id and (m.thread_id == message.thread_id or m.id == message.thread_id)
    ]
    memories = knowledge.recall(
        persona.person.id, message.text, k=memory_count, exclude={m.id for m in history} | {message.id}
    )
    ranked = knowledge.experts(message.text, exclude={message.author_id, *agent_ids})
    experts = (
        []
        if not ranked or ranked[0] == persona.person.id
        else [people[pid] for pid in ranked if pid != persona.person.id][:2]
    )
    messages = prompt.build(
        persona,
        plan.role,
        conversation,
        history,
        message,
        people=people,
        organization=organization,
        asked=plan.asked,
        profile=knowledge.profile(persona.person.id),
        memories=[f"[{knowledge.where(m.conversation_id)}] {knowledge.name(m.author_id)}: {m.text}" for m in memories],
        experts=experts,
        examples=pick_examples(persona, message.text, similarity or Lexical(), shown=[m.text for m in history]),
    )
    return ReplyContext(
        persona,
        plan,
        message,
        messages,
        tuple(m.text for m in memories if m.author_id == persona.person.id),
        experts[0] if experts else None,
        tuple(m.text for m in history if m.author_id == persona.person.id and m.id != message.id)[-RECENT_REPLIES:],
    )


def pick_examples(
    persona: Persona, text: str, similarity: Similarity, *, shown: Collection[str] = (), k: int = MAX_EXAMPLES
) -> tuple[tuple[str, str], ...]:
    """The persona's past (message, reply) pairs most like `text`, as conversation examples; best match last.

    Ties go to the earlier pair, so the choice and its order are fixed by the seed data. A greeting has no
    topic and pairs unrelated to the message (score 0) are left out: an example is voice, never an answer.
    Replies already visible in the transcript (`shown`) are not repeated.
    """
    if k <= 0 or not persona.exchanges or is_greeting(text):
        return ()
    scores = similarity.scores(text, [said for said, _ in persona.exchanges])
    seen = {normalize(t) for t in shown}
    chosen: list[tuple[str, str]] = []
    for index in sorted(range(len(scores)), key=lambda i: (-scores[i], i)):
        said, answered = persona.exchanges[index]
        if scores[index] <= 0 or len(chosen) == k:
            break
        if normalize(answered) in seen or max(len(words(said)), len(words(answered))) > MAX_EXAMPLE_WORDS:
            continue
        seen.add(normalize(answered))
        chosen.append((said, answered))
    return tuple(reversed(chosen))
