"""Select cached text, local generation or retrieval, using a captured reply context."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

from .backends import Backend, BackendError
from .cache import ReplyCache
from .context import ReplyContext
from .fallback import retrieve
from .finish import clean, finish, validate
from .similarity import Similarity
from .text import stable_unit
from .types import Source

log = logging.getLogger("rl_personas")
CACHE_VERSION = 3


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
) -> GeneratedText:
    persona, plan, message = context.persona, context.plan, context.message
    model_seed = int(stable_unit(seed, message.id, persona.person.id) * 2**31)
    key = ReplyCache.key(
        CACHE_VERSION,
        stamp,
        backend.name if backend else "retrieval",
        model_seed,
        temperature,
        max_tokens,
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
            raw = backend.complete(context.messages, seed=model_seed, temperature=temperature, max_tokens=max_tokens)
            if not clean(raw, persona.person.name).strip():
                raise BackendError("model returned no usable reply")
            return GeneratedText(finish(raw, persona, plan.role, plan.asked), "model", key)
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
