"""Persona analysis: each seeded person's voice, interests and reply habits, learned from what they have written."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace

from .text import EMOJI, terms, words
from .types import Message, Person, World

GREETINGS = frozenset({"hey", "hi", "hello", "yo", "hiya", "morning", "sure", "ok", "okay", "yeah", "yep", "thanks"})
MAX_MESSAGES_PER_PERSON = 500  # the most recent ones; enough for a stable voice, cheap on huge seeds
MAX_PAIRS_PER_PERSON = 300
MAX_SAMPLES = 6
MAX_TOPICS = 12
REPLY_WINDOW_S = 3600.0  # a message within an hour of someone else's counts as a reply to it


@dataclass(frozen=True, slots=True)
class Style:
    messages: int  # how many messages this was learned from; 0 means defaults
    median_words: float
    lowercase: float  # share of messages written without capitals
    emoji: float  # share of messages with an emoji
    exclaim: float
    period_end: float  # share of messages ending in "."
    openers: tuple[str, ...]  # greetings this person habitually starts with
    samples: tuple[str, ...]  # typical messages, shown to the model as examples of the voice
    reply_delay_s: float  # median time this person takes to answer


DEFAULT_STYLE = Style(
    messages=0,
    median_words=12.0,
    lowercase=0.3,
    emoji=0.1,
    exclaim=0.1,
    period_end=0.4,
    openers=(),
    samples=(),
    reply_delay_s=30.0,
)


@dataclass(frozen=True, slots=True)
class Persona:
    person: Person
    style: Style
    topics: tuple[str, ...]  # stemmed words this person talks about more than others do
    exchanges: tuple[tuple[str, str], ...]  # (what someone said, what this person answered), from history


def analyse(world: World) -> dict[str, Persona]:
    """One persona per person who is not a bot."""
    by_author: dict[str, list[Message]] = defaultdict(list)
    for message in world.messages:
        if message.text.strip():
            by_author[message.author_id].append(message)
    recent = {
        author: sorted(messages, key=lambda m: (m.ts, m.id))[-MAX_MESSAGES_PER_PERSON:]
        for author, messages in by_author.items()
    }
    exchanges, delays = _exchanges(world.messages)

    counts = {author: Counter(t for m in messages for t in terms(m.text)) for author, messages in recent.items()}
    spread: Counter[str] = Counter()
    for c in counts.values():
        spread.update(c.keys())

    return {
        person.id: Persona(
            person=person,
            style=_style([m.text for m in recent.get(person.id, [])], delays.get(person.id, [])),
            topics=_topics(counts.get(person.id, Counter()), spread, len(counts)),
            exchanges=tuple(exchanges.get(person.id, [])[-MAX_PAIRS_PER_PERSON:]),
        )
        for person in world.people
        if not person.is_bot
    }


def _exchanges(messages: Iterable[Message]) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[float]]]:
    """Consecutive messages by different people in one conversation or thread: who answered what, and how fast."""
    streams: dict[tuple[str, str | None], list[Message]] = defaultdict(list)
    for m in messages:
        if m.text.strip():
            streams[(m.conversation_id, m.thread_id)].append(m)
    pairs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    delays: dict[str, list[float]] = defaultdict(list)
    for stream in streams.values():
        stream.sort(key=lambda m: (m.ts, m.id))
        for before, after in zip(stream, stream[1:], strict=False):
            gap = after.ts - before.ts
            if after.author_id != before.author_id and 0 <= gap <= REPLY_WINDOW_S:
                pairs[after.author_id].append((before.text.strip(), after.text.strip()))
                delays[after.author_id].append(gap)
    return pairs, delays


def _style(texts: list[str], delays: list[float]) -> Style:
    delay = min(600.0, max(5.0, statistics.median(delays))) if delays else DEFAULT_STYLE.reply_delay_s
    if not texts:
        return replace(DEFAULT_STYLE, reply_delay_s=delay)
    n = len(texts)
    lengths = [len(words(t)) for t in texts]
    median = float(statistics.median(lengths))
    lettered = [t for t in texts if any(c.isalpha() for c in t)]
    openings = Counter(w.lower() for t in texts for w in words(t)[:1] if w.lower() in GREETINGS)
    return Style(
        messages=n,
        median_words=median,
        lowercase=sum(t == t.lower() for t in lettered) / max(1, len(lettered)),
        emoji=sum(bool(EMOJI.search(t)) for t in texts) / n,
        exclaim=sum("!" in t for t in texts) / n,
        period_end=sum(t.rstrip().endswith(".") for t in texts) / n,
        openers=tuple(w for w, c in openings.most_common(3) if c >= max(2, 0.1 * n)),
        samples=_samples(texts, lengths, median),
        reply_delay_s=delay,
    )


def _samples(texts: list[str], lengths: list[int], median: float) -> tuple[str, ...]:
    """Messages of typical length, most typical first; ties keep seed order, so the choice is stable."""
    seen: set[str] = set()
    ranked = sorted(range(len(texts)), key=lambda i: (abs(lengths[i] - median), i))
    out: list[str] = []
    for i in ranked:
        text = texts[i].strip()
        if 2 <= lengths[i] <= 40 and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
        if len(out) == MAX_SAMPLES:
            break
    return tuple(out)


def _topics(counts: Counter[str], spread: Counter[str], people: int) -> tuple[str, ...]:
    """Words this person uses often and few others use: tf-idf over people."""
    scored = [(count * math.log(1 + people / spread[term]), term) for term, count in counts.items() if count >= 2]
    scored.sort(key=lambda s: (-s[0], s[1]))
    return tuple(term for _, term in scored[:MAX_TOPICS])
