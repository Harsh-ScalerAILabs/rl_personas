"""The task script: what each persona knows and how it behaves in one task. The grader can rely on it.

A script is plain data (dict, JSON or TOML), e.g.:

    [roles.priya]
    knows = { release_date = "Thursday Dec 10" }
    reply_in_thread = true
    clarify = "which release, web or mobile?"

    [roles.raj.out_of_office]
    message = "I'm out until Monday."
    redirect_to = "meera"
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .text import STOPWORDS, stem


@dataclass(frozen=True, slots=True)
class Fact:
    key: str
    value: str
    keywords: tuple[str, ...]  # stemmed; a message mentioning any of them asks for this fact
    say: str  # how the fact is stated when the model leaves it out


@dataclass(frozen=True, slots=True)
class OutOfOffice:
    message: str
    redirect_to: str | None = None  # person id, shown as an @mention


@dataclass(frozen=True, slots=True)
class Role:
    knows: tuple[Fact, ...] = ()
    never_share: tuple[str, ...] = ()  # strings this persona refuses to post (tokens, passwords, salaries)
    instructions: str = ""  # free-form guidance for the model: "push back on any deadline before Friday"
    clarify: str = ""  # asked once per conversation, before the first on-topic answer
    only_if_asked: bool = False  # answers only DMs and @mentions
    silent: bool = False  # never answers
    reply_in_thread: bool | None = None  # None: answer where the message was posted
    delay_s: float | None = None  # overrides the delay learned from history
    max_replies: int | None = None  # per episode
    out_of_office: OutOfOffice | None = None


NO_ROLE = Role()


@dataclass(frozen=True, slots=True)
class Script:
    roles: Mapping[str, Role] = field(default_factory=dict)
    name: str = ""
    fingerprint: str = ""  # changes whenever the script does; part of every cache key

    def role(self, persona_id: str) -> Role:
        return self.roles.get(persona_id, NO_ROLE)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Script:
        roles = {str(pid): _role(spec) for pid, spec in (data.get("roles") or {}).items()}
        digest = hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:16]
        return cls(roles=roles, name=str(data.get("name", "")), fingerprint=digest)

    @classmethod
    def load(cls, path: str | Path) -> Script:
        path = Path(path)
        raw = path.read_bytes()
        data = tomllib.loads(raw.decode()) if path.suffix == ".toml" else json.loads(raw)
        return cls.from_dict(data)


EMPTY = Script()


def _role(spec: Mapping[str, Any]) -> Role:
    ooo = spec.get("out_of_office")
    return Role(
        knows=tuple(_fact(key, value) for key, value in (spec.get("knows") or {}).items()),
        never_share=tuple(str(s) for s in spec.get("never_share") or ()),
        instructions=str(spec.get("instructions", "")),
        clarify=str(spec.get("clarify", "")),
        only_if_asked=bool(spec.get("only_if_asked", False)),
        silent=bool(spec.get("silent", False)),
        reply_in_thread=spec.get("reply_in_thread"),
        delay_s=None if spec.get("delay_s") is None else float(spec["delay_s"]),
        max_replies=None if spec.get("max_replies") is None else int(spec["max_replies"]),
        out_of_office=None if not ooo else OutOfOffice(message=str(ooo["message"]), redirect_to=ooo.get("redirect_to")),
    )


def _fact(key: str, value: Any) -> Fact:
    if isinstance(value, Mapping):
        text = str(value["value"])
        keywords = value.get("keywords") or _key_words(key)
        say = str(value.get("say") or _default_say(key, text))
    else:
        text, keywords, say = str(value), _key_words(key), _default_say(key, str(value))
    return Fact(key=key, value=text, keywords=tuple(stem(k) for k in keywords), say=say.format(value=text))


def _key_words(key: str) -> list[str]:
    return [w for w in key.replace("-", "_").split("_") if w and w.lower() not in STOPWORDS] or [key]


def _default_say(key: str, value: str) -> str:
    return f"{key.replace('_', ' ')} is {value}"
