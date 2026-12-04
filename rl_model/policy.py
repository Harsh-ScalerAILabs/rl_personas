"""Turn task rules into an explicit plan before asking a model to write anything."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .episode import EpisodeState
from .persona import Persona
from .router import asked_facts
from .script import Fact, Role
from .text import stable_unit
from .types import Conversation, Message, Person


def choose_outcome(*, seed: int, event_id: str, revision: str, outcomes: Sequence[str]) -> str:
    """Equal-probability action choice that is stable across retries of one event revision.

    The environment must persist the selected action and its reply atomically, and
    discard the result if the event changes or the episode resets before commit.
    """
    if not outcomes or len(set(outcomes)) != len(outcomes):
        raise ValueError("outcomes must be a non-empty sequence of distinct choices")
    if not event_id:
        raise ValueError("event_id must not be empty")
    return outcomes[int(stable_unit("outcome-v1", seed, event_id, revision) * len(outcomes))]


@dataclass(frozen=True)
class ReplyPlan:
    role: Role
    asked: tuple[Fact, ...]
    thread_id: str | None
    delay_s: float
    scripted: str | None = None


def plan_reply(
    episode: EpisodeState,
    persona: Persona,
    message: Message,
    conversation: Conversation,
    people: Mapping[str, Person],
    time_scale: float,
) -> ReplyPlan | None:
    """Called while the episode's turn and state locks are held."""
    pid = persona.person.id
    role = episode.script.role(pid)
    here = (pid, conversation.id)
    if role.silent or (role.max_replies is not None and episode.replies[pid] >= role.max_replies):
        return None
    thread = message.thread_id or (message.id if role.reply_in_thread else None)
    if role.out_of_office:
        if here in episode.away_sent:
            return None
        episode.away_sent.add(here)
        ooo = role.out_of_office
        text = ooo.message
        if ooo.redirect_to:
            person = people.get(ooo.redirect_to)
            who = (f"@{person.handle}" if person.handle else person.name) if person else ooo.redirect_to
            text += f" For anything urgent, please reach out to {who}."
        return ReplyPlan(role, (), thread, round(time_scale, 2), text)

    base = role.delay_s if role.delay_s is not None else persona.style.reply_delay_s
    jitter = 0.75 + 0.5 * stable_unit(episode.seed, message.id, pid)
    delay = round(base * jitter * time_scale, 2)
    asked = tuple(dict.fromkeys([*episode.pending.pop(here, ()), *asked_facts(message.text, role.knows)]))
    if role.clarify and here not in episode.clarified and (asked or not role.knows):
        episode.clarified.add(here)
        episode.pending[here] = asked or role.knows
        return ReplyPlan(role, (), thread, delay, role.clarify)
    return ReplyPlan(role, asked, thread, delay)
