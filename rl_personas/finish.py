"""Turns raw model output into a message the persona would post, and enforces the task script on it."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .persona import Persona, Style
from .script import Fact, Role
from .text import EMOJI, words

THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
AI_SENTENCE = re.compile(r"[^.!?\n]*\bas an ai\b[^.!?\n]*[.!?]?", re.I)
SPEAKER = re.compile(r"^\s*([A-Z][\w .'()\-]{0,40}):\s", re.M)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
REFUSAL = "sorry, I can't share that over chat"


def finish(raw: str, persona: Persona, role: Role, asked: Sequence[Fact]) -> str:
    return validate(voice(raw, persona, role), persona, role, asked)


def voice(raw: str, persona: Persona, role: Role) -> str:
    """Model or retrieval text as the persona would type it, before the script is enforced on it."""
    text = clean(raw, persona.person.name)
    text = restyle(text, persona.style, keep=[f.value for f in role.knows])
    return punctuate(text, persona.style)


def has_facts(text: str, asked: Sequence[Fact]) -> bool:
    return all(f.value in text for f in asked)


def leaks(text: str, never_share: Sequence[str]) -> bool:
    lowered = text.lower()
    return any(secret.lower() in lowered for secret in never_share if secret)


def validate(text: str, persona: Persona, role: Role, asked: Sequence[Fact]) -> str:
    """Check every output path without rewriting scripted or already-finished wording.

    Required facts are inserted exactly; a conflicting configured secret always wins.
    This checks literal secret strings, not paraphrases or general truthfulness.
    """
    text = ensure_facts(text, asked, persona.style)
    safe = redact(text, role.never_share, persona.style)
    return punctuate(safe, persona.style) if safe != text else text


def punctuate(text: str, style: Style) -> str:
    """Sentence case and a closing full stop for people who write that way."""
    if style.lowercase < 0.3 and text[:1].islower():
        text = text[0].upper() + text[1:]
    if style.period_end >= 0.7 and text[-1:].isalnum():
        text += "."
    return text


def clean(raw: str, name: str) -> str:
    text = THINK.sub("", raw).strip()
    who = re.escape(name)  # "Priya: sure" and the transcript's "You (Priya): sure" -> "sure"
    text = re.sub(rf"^\s*(?:You\s*\(\s*{who}\s*\)|{who}|You)\s*:\s*", "", text)
    later = [m for m in SPEAKER.finditer(text) if m.start() > 0]
    if later:  # the model wrote the next speaker's line too
        text = text[: later[0].start()]
    text = AI_SENTENCE.sub("", text)
    text = text.strip().strip('"').strip("“”").strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def restyle(text: str, style: Style, keep: Sequence[str] = ()) -> str:
    limit = max(25, int(style.median_words * 3))
    if len(words(text)) > limit:
        kept: list[str] = []
        for sentence in SENTENCE_END.split(text):
            if kept and len(words(" ".join([*kept, sentence]))) > limit:
                break
            kept.append(sentence)
        text = " ".join(kept)
    if style.messages >= 5 and style.emoji == 0:
        text = re.sub(r"\s{2,}", " ", EMOJI.sub("", text)).strip()
    if style.lowercase >= 0.7:
        text = _lower_prose(text, keep)
    if style.period_end < 0.2 and text.endswith(".") and not text.endswith(".."):
        text = text[:-1]
    return text or "ok"


def ensure_facts(text: str, asked: Sequence[Fact], style: Style) -> str:
    """Every fact the message asked about appears verbatim: the grader can check for it."""
    missing = [f for f in asked if f.value not in text]
    for fact in missing:
        say = _lower_prose(fact.say, [fact.value]) if style.lowercase >= 0.7 else fact.say
        if fact.value not in say:
            say = f"{say} ({fact.value})"
        text = f"{text.rstrip()}{'' if text.rstrip().endswith(('.', '!', '?')) else ' —'} {say}".strip()
    return text


def redact(text: str, never_share: Sequence[str], style: Style) -> str:
    """A persona never posts its secrets, whatever the model wrote."""
    if leaks(text, never_share):
        return REFUSAL if style.lowercase < 0.7 else REFUSAL.lower()
    return text


def _lower_prose(text: str, keep: Sequence[str] = ()) -> str:
    """Lower-case words, but leave mentions, links, code and scripted fact values exactly as written."""
    tokens = re.split(r"(\s+)", text)
    text = "".join(t if t.startswith(("@", "<", "http", "`")) else t.lower() for t in tokens)
    for value in sorted((k for k in keep if k), key=len, reverse=True):
        text = text.replace(value.lower(), value)
    return text
