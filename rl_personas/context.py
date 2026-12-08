"""Freeze the inputs to one reply; generation never reads changing episode state."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from . import prompt
from .knowledge import KnowledgeBase
from .persona import Persona
from .policy import ReplyPlan
from .types import Conversation, Message, Person


@dataclass(frozen=True)
class ReplyContext:
    persona: Persona
    plan: ReplyPlan
    message: Message
    messages: prompt.ChatMessages
    remembered: tuple[str, ...]
    expert: Person | None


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
    )
    return ReplyContext(
        persona,
        plan,
        message,
        messages,
        tuple(m.text for m in memories if m.author_id == persona.person.id),
        experts[0] if experts else None,
    )
