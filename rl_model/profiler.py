"""The model reads one person's messages and writes their profile: who they are, what they own, what they know.

Runs offline on the local model, once per person per seed (profiles are stored). Every fact must cite the numbered
message it came from; facts citing nothing, or a number that does not exist, are dropped. Valid citation numbers
do not prove that the source supports the generated claim.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .backends import Backend, BackendError
from .knowledge import KnowledgeBase, Profile
from .types import Person

MAX_MESSAGES = 120
MAX_CHARS = 9000
MAX_ITEMS = 8
MAX_ITEM_CHARS = 220
PROFILE_VERSION = 2

SYSTEM = (
    "You analyse workplace chat messages to build a profile of ONE employee, for a realistic simulation of them. "
    "Use only what the numbered messages show; never guess. Respond with a single JSON object and nothing else."
)

SCHEMA = """Return JSON with exactly these keys:
{
  "summary": "two sentences: who they are and what they focus on",
  "responsibilities": ["what they own or are accountable for"],
  "projects": ["named projects, systems, customers or initiatives they work on"],
  "facts": [{"fact": "a concrete thing they know: a date, owner, number, status or decision", "evidence": [3, 7]}],
  "opinions": ["views or preferences they have expressed"],
  "relationships": ["Name: how they work with this person"],
  "communication": ["how they write: tone, length, habits"]
}
At most 8 items per list. Every fact must list the message numbers that support it."""


def learn_profile(
    backend: Backend, kb: KnowledgeBase, person: Person, *, organization: str = "", seed: int = 0
) -> Profile:
    """Raises BackendError when the model is unreachable or answers with something unusable."""
    messages = kb.own_messages(person.id, seed_only=True)[-MAX_MESSAGES:]
    if not messages:
        return kb.heuristic_profile(person.id)
    lines: list[str] = []
    used = 0
    for number, m in enumerate(messages, 1):
        line = f"[{number}] ({kb.where(m.conversation_id)}) {m.text.strip()[:300]}"
        if used + len(line) > MAX_CHARS:
            break
        lines.append(line)
        used += len(line)
    role = ", ".join(x for x in (person.title, f"{person.team} team" if person.team else "") if x)
    at = f" at {organization}" if organization else ""
    mates = [kb.name(p) for p, _ in kb.collaborators(person.id)]
    user = (
        f"Employee: {person.name}{', ' + role if role else ''}{at}.\n"
        + (f"People they talk with most: {', '.join(mates)}.\n" if mates else "")
        + "Their messages, oldest first:\n"
        + "\n".join(lines)
        + "\n\n"
        + SCHEMA
    )
    raw = backend.complete(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        seed=seed,
        temperature=0.0,
        max_tokens=900,
        json_mode=True,
    )
    data = parse_json(raw)
    by_number = {n: m for n, m in enumerate(messages[: len(lines)], 1)}

    facts: list[str] = []
    items = data.get("facts")
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        evidence = item.get("evidence")
        cited = [n for n in evidence if type(n) is int and n in by_number] if isinstance(evidence, list) else []
        fact = _clip(item.get("fact"))
        if fact and cited:  # grounded, or dropped
            facts.append(f"{fact} (from {kb.where(by_number[cited[0]].conversation_id)})")

    return Profile(
        summary=_clip(data.get("summary"), 400),
        responsibilities=_items(data.get("responsibilities")),
        projects=_items(data.get("projects")),
        facts=tuple(facts[:MAX_ITEMS]),
        opinions=_items(data.get("opinions")),
        relationships=_items(data.get("relationships")),
        source=backend.name,
    )


def parse_json(raw: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise BackendError(f"model returned no JSON object: {raw[:200]!r}")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise BackendError(f"model returned invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise BackendError("model returned JSON that is not an object")
    return data


def _clip(value: Any, limit: int = MAX_ITEM_CHARS) -> str:
    return " ".join(str(value).split())[:limit] if value else ""


def _items(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(x for x in (_clip(v) for v in value if isinstance(v, str | int | float)) if x)[:MAX_ITEMS]
