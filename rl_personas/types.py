"""The rows an environment hands rl_personas: who exists, where they talk, and what they have said."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["dm", "group", "channel"]
Source = Literal["cache", "model", "retrieval", "script"]


@dataclass(frozen=True, slots=True)
class Person:
    id: str
    name: str
    handle: str = ""  # what people type after @ (e.g. "priya"); defaults to nothing
    title: str = ""
    team: str = ""
    timezone: str = ""
    bio: str = ""  # one or two lines the persona may draw on: "joined from Stripe, owns the billing service"
    is_bot: bool = False  # bots never get a simulated voice


@dataclass(frozen=True, slots=True)
class Conversation:
    id: str
    kind: Kind
    name: str = ""  # "general" for #general; empty for DMs
    members: tuple[str, ...] = ()  # person ids; empty means "anyone may be here" (e.g. a public channel)
    topic: str = ""


@dataclass(frozen=True, slots=True)
class Message:
    id: str
    conversation_id: str
    author_id: str
    text: str
    ts: float  # seconds since the epoch
    thread_id: str | None = None  # the root message's id when this is a thread reply


@dataclass(frozen=True, slots=True)
class World:
    """The seeded snapshot. Personas learn their voice from `messages`; it is read once, at start-up."""

    people: list[Person]
    conversations: list[Conversation]
    messages: list[Message]
    organization: str = ""


@dataclass(frozen=True, slots=True)
class Reply:
    """A message a persona wants to post. The environment posts it, through its own API, after `delay_s`."""

    persona_id: str
    conversation_id: str
    thread_id: str | None
    text: str
    delay_s: float
    in_reply_to: str
    source: Source  # where the text came from: replayed cache, the model, past messages, or the task script
