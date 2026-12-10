"""What each persona knows, gathered from the seeded data and everything said since.

* Memory: every message a person wrote or could see (DMs and groups they are in, channels they belong to). Meera
  cannot recall what was said in #eng if she is not in #eng. That is what makes information asymmetry real.
* Recall: a BM25 index over all messages, filtered by who could see them, answers "what do I remember about X".
* Statements: the concrete things a person has said (dates, owners, numbers, statuses, decisions).
* Collaborators: who they actually talk to, from who answers whom.
* Expertise: who the go-to person is for a topic, so a persona can say "ask Priya, she owns deploys".
* Profile: a summary of the person. Built from the above without a model, or by the model (see `profiler.py`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .persona import Persona
from .similarity import Lexical, Semantic, Similarity
from .text import terms
from .types import Message, World

FACTY = re.compile(
    r"\d|\$|%|\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tomorrow|tonight|next week|eod|"
    r"deadline|due|owns?|owner|responsible|blocked|blocker|decided|decision|approved|signed|launch|release|ship|"
    r"budget|cutoff|freeze|moved|delayed|done|finished|will|won't|can't)\b",
    re.I,
)
MAX_STATEMENTS = 40
MAX_COLLABORATORS = 6
REPLY_WINDOW_S = 3600.0
K1, B = 1.2, 0.75  # BM25
RERANK_POOL = 30  # BM25 hits re-ordered by meaning when a semantic model is installed
RERANK_BM25_WEIGHT = 0.5


@dataclass(frozen=True, slots=True)
class Profile:
    summary: str = ""
    responsibilities: tuple[str, ...] = ()
    projects: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()  # each grounded in something the person said
    opinions: tuple[str, ...] = ()
    relationships: tuple[str, ...] = ()
    source: str = "heuristic"  # or the model that wrote it, e.g. "ollama:qwen2.5:7b"

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> Profile:
        data: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(raw).items()}
        return cls(**data)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]


def world_stamp(world: World) -> str:
    """Fingerprint every seed field, including visibility and older messages.

    Preserve people/conversation order: it affects routing tie breaks and group fallback.
    """
    digest = hashlib.sha256()
    digest.update(json.dumps(world.organization).encode())
    for name, rows in (
        ("people", world.people),
        ("conversations", world.conversations),
        ("messages", sorted(world.messages, key=lambda m: (m.ts, m.id))),
    ):
        digest.update(f"\n{name}\n".encode())
        for row in rows:
            digest.update(json.dumps(asdict(row), sort_keys=True, separators=(",", ":")).encode())
            digest.update(b"\n")
    return digest.hexdigest()


class KnowledgeBase:
    def __init__(self, world: World, personas: Mapping[str, Persona], similarity: Similarity | None = None) -> None:
        self._lock = threading.RLock()
        self._people = {p.id: p for p in world.people}
        self._personas = personas
        self._conversations = {c.id: c for c in world.conversations}
        self._similarity = similarity or Lexical()
        self._docs: list[Message] = []
        self._doc_terms: list[Counter[str]] = []
        self._postings: dict[str, list[int]] = defaultdict(list)
        self._total_len = 0
        self._ids: set[str] = set()
        self._posters: dict[str, set[str]] = defaultdict(set)  # who has spoken where: membership of open channels
        self._by_author: dict[str, list[int]] = defaultdict(list)
        self._profiles: dict[str, Profile] = {}

        for message in sorted(world.messages, key=lambda m: (m.ts, m.id)):
            self._add(message)
        self._seed_size = len(self._docs)
        self._seed_posters = {k: set(v) for k, v in self._posters.items()}
        self._collaborators = self._count_collaborators(world.messages)

    # ---- growing and resetting ----------------------------------------------------------------------------------

    def add(self, message: Message) -> None:
        """A new message becomes knowledge for everyone who could see it."""
        with self._lock:
            self._add(message)

    def _add(self, message: Message) -> None:
        if message.id in self._ids or not message.text.strip():
            return
        self._ids.add(message.id)
        index = len(self._docs)
        counts = Counter(terms(message.text))
        self._docs.append(message)
        self._doc_terms.append(counts)
        self._total_len += sum(counts.values())
        for term in counts:
            self._postings[term].append(index)
        self._posters[message.conversation_id].add(message.author_id)
        self._by_author[message.author_id].append(index)

    def reset(self) -> None:
        """Forget everything said after the seed (a new episode)."""
        with self._lock:
            for index in range(len(self._docs) - 1, self._seed_size - 1, -1):
                message, counts = self._docs[index], self._doc_terms[index]
                for term in counts:
                    if self._postings[term] and self._postings[term][-1] == index:
                        self._postings[term].pop()
                self._by_author[message.author_id].pop()
                self._ids.discard(message.id)
                self._total_len -= sum(counts.values())
            del self._docs[self._seed_size :], self._doc_terms[self._seed_size :]
            self._posters = defaultdict(set, {k: set(v) for k, v in self._seed_posters.items()})

    # ---- who knows what ------------------------------------------------------------------------------------------

    def can_see(self, person_id: str, conversation_id: str) -> bool:
        conversation = self._conversations.get(conversation_id)
        if conversation is not None and conversation.members:
            return person_id in conversation.members
        # Only channels may be open. Missing membership never makes a DM/group public.
        return conversation is not None and conversation.kind == "channel"

    def recall(self, person_id: str, query: str, *, k: int = 6, exclude: Collection[str] = ()) -> list[Message]:
        """The k messages this person saw or wrote that best match `query`, best first.

        BM25 finds the candidates. With a `Semantic` similarity, the best `RERANK_POOL` visible ones are then
        re-ordered by an equal mix of their normalized BM25 score and how close they are in meaning.
        """
        wanted = set(terms(query))
        if not wanted or k <= 0:
            return []
        rerank = isinstance(self._similarity, Semantic)
        with self._lock:
            n = len(self._docs)
            average = self._total_len / max(1, n)
            scores: dict[int, float] = defaultdict(float)
            for term in wanted:
                postings = self._postings.get(term)
                if not postings:
                    continue
                idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
                for index in postings:
                    tf = self._doc_terms[index][term]
                    length = sum(self._doc_terms[index].values())
                    scores[index] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / average))
            ranked = sorted(scores.items(), key=lambda s: (-s[1], -s[0]))
            # Visibility is decided here, before any re-ordering: a message the person could not see is never a
            # candidate, whatever its meaning score would have been.
            pool: list[tuple[int, float, Message]] = []
            for index, bm25 in ranked:
                message = self._docs[index]
                if message.id in exclude or not self.can_see(person_id, message.conversation_id):
                    continue
                pool.append((index, bm25, message))
                if len(pool) == (RERANK_POOL if rerank else k):
                    break
        if not rerank or len(pool) < 2:
            return [message for _, _, message in pool[:k]]
        top = max(bm25 for _, bm25, _ in pool) or 1.0
        meaning = self._similarity.scores(query, [message.text for _, _, message in pool])
        mixed = [
            (RERANK_BM25_WEIGHT * bm25 / top + (1 - RERANK_BM25_WEIGHT) * min(1.0, max(0.0, close)), index, message)
            for (index, bm25, message), close in zip(pool, meaning, strict=True)
        ]
        mixed.sort(key=lambda m: (-m[0], -m[1]))
        return [message for _, _, message in mixed[:k]]

    def own_messages(self, person_id: str, *, seed_only: bool = False) -> list[Message]:
        with self._lock:
            return [self._docs[i] for i in self._by_author.get(person_id, ()) if not seed_only or i < self._seed_size]

    def statements(self, person_id: str, *, seed_only: bool = False) -> list[Message]:
        """Concrete things this person has said, most recent last."""
        return [m for m in self.own_messages(person_id, seed_only=seed_only) if FACTY.search(m.text)][-MAX_STATEMENTS:]

    def collaborators(self, person_id: str) -> list[tuple[str, int]]:
        return self._collaborators.get(person_id, [])

    def experts(self, query: str, *, exclude: Collection[str] = (), k: int = 2) -> list[str]:
        """People whose work `query` is about, most relevant first."""
        pool = [pid for pid in self._personas if pid not in exclude]
        if not pool:
            return []
        texts = [self._expertise_text(pid) for pid in pool]
        scores = self._similarity.scores(query, texts)
        ranked = sorted(zip(scores, pool, strict=True), key=lambda s: (-s[0], s[1]))
        return [pid for score, pid in ranked if score >= self._similarity.threshold][:k]

    def _expertise_text(self, pid: str) -> str:
        persona, profile = self._personas[pid], self._profiles.get(pid)
        extra = (*profile.responsibilities, *profile.projects) if profile else ()
        return " ".join((*persona.topics, persona.person.title, persona.person.team, *extra))

    def name(self, person_id: str) -> str:
        person = self._people.get(person_id)
        return person.name if person else person_id

    def where(self, conversation_id: str) -> str:
        c = self._conversations.get(conversation_id)
        if c is None:
            return conversation_id
        if c.kind == "dm":
            return "DM"
        return "group chat" if c.kind == "group" else f"#{c.name or c.id}"

    # ---- profiles ------------------------------------------------------------------------------------------------

    def profile(self, person_id: str) -> Profile:
        with self._lock:
            return self._profiles.get(person_id) or self.heuristic_profile(person_id)

    def has_learned(self, person_id: str) -> bool:
        with self._lock:
            return person_id in self._profiles

    def set_profile(self, person_id: str, profile: Profile) -> None:
        with self._lock:
            self._profiles[person_id] = profile

    def clear_profiles(self) -> None:
        with self._lock:
            self._profiles.clear()

    def heuristic_profile(self, person_id: str) -> Profile:
        persona = self._personas.get(person_id)
        person = self._people.get(person_id)
        if persona is None or person is None:
            return Profile()
        role = ", ".join(x for x in (person.title, f"{person.team} team" if person.team else "") if x)
        topics = ", ".join(persona.topics[:6])
        mates = [self._people[p].name for p, _ in self.collaborators(person_id) if p in self._people]
        summary = f"{person.name}{' (' + role + ')' if role else ''}"
        summary += f" mostly talks about {topics}." if topics else "."
        if mates:
            summary += f" Works most with {', '.join(mates[:3])}."
        return Profile(
            summary=summary,
            responsibilities=tuple(persona.topics[:5]),
            facts=tuple(
                f"{m.text} ({self.where(m.conversation_id)})" for m in self.statements(person_id, seed_only=True)[-10:]
            ),
            relationships=tuple(mates),
        )

    def dossier(self, person_id: str) -> str:
        """Everything known about one persona, readable: for checking what the model learned."""
        person = self._people[person_id]
        profile = self.profile(person_id)
        lines = [f"# {person.name} ({person.id})", f"source: {profile.source}", "", profile.summary]
        for title, items in (
            ("Responsibilities", profile.responsibilities),
            ("Projects", profile.projects),
            ("Facts", profile.facts),
            ("Opinions", profile.opinions),
            ("Relationships", profile.relationships),
        ):
            if items:
                lines += ["", f"## {title}", *[f"- {i}" for i in items]]
        seen = sorted({self.where(c) for c in self._conversations if self.can_see(person_id, c)})
        lines += ["", "## Can see", ", ".join(seen) or "(nothing)"]
        return "\n".join(lines)

    # ---- set-up --------------------------------------------------------------------------------------------------

    @staticmethod
    def _count_collaborators(messages: list[Message]) -> dict[str, list[tuple[str, int]]]:
        streams: dict[tuple[str, str | None], list[Message]] = defaultdict(list)
        for m in messages:
            streams[(m.conversation_id, m.thread_id)].append(m)
        pairs: dict[str, Counter[str]] = defaultdict(Counter)
        for stream in streams.values():
            stream.sort(key=lambda m: (m.ts, m.id))
            for a, b in zip(stream, stream[1:], strict=False):
                if a.author_id != b.author_id and b.ts - a.ts <= REPLY_WINDOW_S:
                    pairs[a.author_id][b.author_id] += 1
                    pairs[b.author_id][a.author_id] += 1
        return {pid: c.most_common(MAX_COLLABORATORS) for pid, c in pairs.items()}
