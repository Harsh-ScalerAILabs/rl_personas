"""Select cached text, local generation or retrieval, using a captured reply context."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .backends import Backend, BackendError
from .cache import ReplyCache
from .context import ReplyContext
from .fallback import retrieve
from .finish import clean, finish, has_facts, leaks, validate, voice
from .persona import Style
from .prompt import ChatMessages, with_required
from .script import Fact
from .similarity import Similarity
from .text import stable_unit, words
from .types import Source

log = logging.getLogger("rl_personas")
CACHE_VERSION = 4
SEED_SPACE = 2**31

# Candidate scoring. Stating the asked facts outweighs any length or repetition difference, and an
# incidental secret leak outweighs everything: such a candidate wins only when every other one leaks too.
FACT_BONUS = 10.0
REPEAT_PENALTY = 4.0
LEAK_PENALTY = 20.0
MAX_LENGTH_PENALTY = 3.0


@dataclass(frozen=True)
class GeneratedText:
    text: str
    source: Source
    cache_key: str | None = None


def generate(
    context: ReplyContext,
    *,
    backend: Backend | None,
    cache: ReplyCache,
    similarity: Similarity,
    stamp: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    candidates: int = 1,
) -> GeneratedText:
    persona, plan, message = context.persona, context.plan, context.message
    model_seed = int(stable_unit(seed, message.id, persona.person.id) * SEED_SPACE)
    count = max(1, candidates) if temperature > 0 else 1  # without sampling every candidate is the same text
    key = ReplyCache.key(
        CACHE_VERSION,
        stamp,
        backend.name if backend else "retrieval",
        model_seed,
        temperature,
        max_tokens,
        count,
        context.messages,
        asdict(persona.style),
        asdict(plan.role),
        [asdict(f) for f in plan.asked],
    )
    cached = cache.get(key)
    if cached is not None:
        return GeneratedText(validate(cached, persona, plan.role, plan.asked), "cache")
    if backend is not None:
        try:
            text = _write(context, backend, model_seed, temperature, max_tokens, count)
            return GeneratedText(validate(text, persona, plan.role, plan.asked), "model", key)
        except BackendError as error:
            log.warning("rl_personas: %s failed (%s); replying from past messages", backend.name, error)
    raw = retrieve(
        persona,
        message.text,
        plan.asked,
        similarity,
        seed=seed,
        remembered=context.remembered,
        expert=context.expert,
    )
    return GeneratedText(finish(raw, persona, plan.role, plan.asked), "retrieval")


def _write(
    context: ReplyContext, backend: Backend, model_seed: int, temperature: float, max_tokens: int, count: int
) -> str:
    """The best of `count` seeded completions, in the persona's voice; one retry if it left an asked fact out."""
    persona, role, asked = context.persona, context.plan.role, context.plan.asked

    def complete(messages: ChatMessages, index: int) -> str | None:
        seed = (model_seed + index) % SEED_SPACE
        raw = backend.complete(messages, seed=seed, temperature=temperature, max_tokens=max_tokens)
        return voice(raw, persona, role) if clean(raw, persona.person.name).strip() else None

    drafts: list[str] = []
    for index in range(count):
        try:
            draft = complete(context.messages, index)
        except BackendError:
            if not drafts:
                raise
            break  # the model went away mid-reply: use what it already wrote rather than wait on more timeouts
        if draft is not None:
            drafts.append(draft)
    if not drafts:
        raise BackendError("model returned no usable reply")
    best = choose(drafts, persona.style, asked, role.never_share, context.recent)
    if asked and not has_facts(best, asked):
        try:
            retry = complete(with_required(context.messages, [f.value for f in asked]), count)
        except BackendError:
            retry = None
        if retry is not None and has_facts(retry, asked) and not leaks(retry, role.never_share):
            return retry
    return best  # validate() appends any fact that is still missing


def choose(
    drafts: Sequence[str], style: Style, asked: Sequence[Fact], never_share: Sequence[str], recent: Sequence[str]
) -> str:
    """The highest-scoring draft; the earliest wins a tie, so the choice is fixed by the seeds."""
    leaking = sum(leaks(d, never_share) for d in drafts)
    # When most drafts contain the secret, the message asked for it: the refusal is then the right reply.
    secret_request = leaking * 2 > len(drafts)
    scores = [score(d, style, asked, never_share, recent, secret_request=secret_request) for d in drafts]
    return drafts[max(range(len(drafts)), key=lambda i: (scores[i], -i))]


def score(
    text: str,
    style: Style,
    asked: Sequence[Fact],
    never_share: Sequence[str],
    recent: Sequence[str],
    *,
    secret_request: bool = False,
) -> float:
    """Higher is better: the person's usual length, the asked facts stated, nothing repeated, no secret."""
    gap = abs(len(words(text)) - style.median_words) / max(style.median_words, 4.0)
    total = -min(gap, MAX_LENGTH_PENALTY)
    if asked and has_facts(text, asked):
        total += FACT_BONUS
    total -= REPEAT_PENALTY * repetition(text, recent)
    if leaks(text, never_share) and not secret_request:
        total -= LEAK_PENALTY  # validate() would turn this draft into a refusal nobody asked for
    return total


def repetition(text: str, recent: Sequence[str]) -> float:
    """Largest share of words in common (0-1) with any one of the persona's recent replies."""
    mine = {w.lower() for w in words(text)}
    if not mine:
        return 0.0
    overlap = 0.0
    for earlier in recent:
        theirs = {w.lower() for w in words(earlier)}
        if theirs:
            overlap = max(overlap, len(mine & theirs) / len(mine | theirs))
    return overlap
