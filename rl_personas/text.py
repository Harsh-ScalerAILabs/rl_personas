"""Small text helpers shared by persona analysis, routing and matching. Pure, deterministic, stdlib only."""

from __future__ import annotations

import hashlib
import re

WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_\-]*")
EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿⭐✅]|:[a-z0-9_+\\-]+:")
SPACE = re.compile(r"\s+")
GREETING = re.compile(r"(?:hi|hey|hello|hiya)(?:\s+[\w'-]+){0,2}[.!?\s]*", re.I)

STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been before being below between both but by
    can could did do does doing done down during each few for from further get got had has have having he her here
    hers him his how i if in into is it its itself just let me more most my no nor not now of off on once only or
    other our ours out over own same she should so some such than that the their theirs them then there these they
    this those through to too under until up very was we were what when where which while who whom why will with
    would you your yours yourself ok okay yeah yes hey hi hello thanks thank please pls lol sure going gonna want
    know think need like one also really still well actually anyone someone today tomorrow
    """.split()
)


def words(text: str) -> list[str]:
    return WORD.findall(text)


def stem(word: str) -> str:
    """A crude, stable stemmer: enough that `release`, `releases` and `released` meet."""
    w = word.lower()
    for suffix in ("ing", "ed", "es", "s"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def terms(text: str) -> list[str]:
    """Content words, stemmed: what a message is about."""
    return [stem(w) for w in words(text) if w.lower() not in STOPWORDS and not w.isdigit() and len(w) > 1]


def is_greeting(text: str) -> bool:
    """Bare small talk ("hi", "hello sarah"): it has no topic, so nothing from history is evidence for an answer."""
    return GREETING.fullmatch(text.strip()) is not None


def normalize(text: str) -> str:
    return SPACE.sub(" ", text).strip().lower()


def stable_unit(*parts: object) -> float:
    """A number in [0, 1) fixed by its inputs: the same episode makes the same choices on every machine."""
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64
