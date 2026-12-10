"""The responder: hand it each new message; it says who answers, what they write, and when."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Collection
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Literal

from .backends import Backend, BackendError, OllamaBackend
from .cache import ReplyCache
from .context import build_context
from .delivery import Delivery
from .episode import EpisodeState
from .finish import validate
from .generation import generate
from .knowledge import KnowledgeBase, Profile, world_stamp
from .persona import Persona, analyse
from .policy import plan_reply
from .profiler import PROFILE_VERSION, learn_profile
from .router import Directory, route
from .script import EMPTY, Script
from .similarity import Similarity, default_similarity
from .types import Conversation, Message, Person, Reply, World

log = logging.getLogger("rl_personas")

HistoryFn = Callable[[str, str | None, int], list[Message]]  # (conversation, thread, limit) -> oldest first
PostFn = Callable[[Reply], Message | None]


class Responder:
    """Create one per environment process and share it; it is safe across request threads.

    `load` returns the seeded `World` (or is one). `agent_ids` are the people the RL agent plays: personas answer
    them. Pass `history` to read live conversation history from your database; without it the responder keeps its
    own log from the seed plus every message it is shown.
    """

    def __init__(
        self,
        load: Callable[[], World] | World,
        *,
        agent_ids: Collection[str],
        history: HistoryFn | None = None,
        backend: Backend | Literal["auto"] | None = "auto",
        cache: str | Path | None = None,
        script: Script | None = None,
        seed: int = 0,
        time_scale: float = 1.0,
        history_limit: int = 10,
        temperature: float = 0.6,
        candidates: int = 3,
        max_tokens: int = 160,
        respond_to_personas: bool = False,
        similarity: Similarity | None = None,
        learn: bool = True,
        memories: int = 6,
        stamp: str | None = None,
    ) -> None:
        self._load = load
        self.agent_ids = frozenset(agent_ids)
        self._history_fn = history
        self._backend_spec = backend
        self._backend: Backend | None = None
        self._backend_checked = False
        self._cache = ReplyCache(cache)
        self.time_scale = time_scale
        self.history_limit = history_limit
        self.temperature = temperature
        self.candidates = candidates  # completions per reply; the best one is kept (1 when temperature is 0)
        self.max_tokens = max_tokens
        self.respond_to_personas = respond_to_personas
        self._similarity = similarity
        self.learn_lazily = learn  # profile a persona with the model the first time it replies
        self.memory_count = memories
        self._stamp = stamp
        self.knowledge: KnowledgeBase

        self._lock = threading.RLock()
        self._closed = False
        self._episode = EpisodeState(script or EMPTY, seed)
        self._delivery = Delivery()
        self._profile_locks: dict[str, threading.RLock] = {}
        self._profile_keys: dict[str, str] = {}
        self._world: World | None = None
        self._personas: dict[str, Persona] = {}
        self._people: dict[str, Person] = {}
        self._conversations: dict[str, Conversation] = {}
        self._directory = Directory({})

    # ---- set-up ---------------------------------------------------------------------------------------------------

    def _ensure(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("Responder is closed")
            if self._world is not None:
                return
            loaded = self._load() if callable(self._load) else self._load
            # Own the collection containers; callers may later mutate their original World lists.
            world = World(list(loaded.people), list(loaded.conversations), list(loaded.messages), loaded.organization)
            self._personas = analyse(world)
            self._people = {p.id: p for p in world.people}
            self._conversations = {c.id: c for c in world.conversations}
            self._directory = Directory.build(
                {pid: p for pid, p in self._personas.items() if pid not in self.agent_ids}
            )
            self.knowledge = KnowledgeBase(world, self._personas, self._similarity or default_similarity())
            self._stamp = ReplyCache.key(self._stamp, world_stamp(world))
            self._profile_locks = {pid: threading.RLock() for pid in self._personas}
            for message in sorted(world.messages, key=lambda m: (m.ts, m.id)):
                self._remember(message)
            self._world = world

    @property
    def script(self) -> Script:
        return self._episode.script

    @script.setter
    def script(self, value: Script) -> None:
        with self._lock:
            self._episode.script = value

    @property
    def seed(self) -> int:
        return self._episode.seed

    @seed.setter
    def seed(self, value: int) -> None:
        with self._lock:
            self._episode.seed = value

    def _current(self, episode: EpisodeState) -> bool:
        return not self._closed and self._episode is episode

    @property
    def personas(self) -> dict[str, Persona]:
        self._ensure()
        return {pid: p for pid, p in self._personas.items() if pid not in self.agent_ids}

    @property
    def similarity(self) -> Similarity:
        if self._similarity is None:
            self._similarity = default_similarity()
        return self._similarity

    def backend(self) -> Backend | None:
        """The model in use, or None when replies come from past messages. Checked once; see `refresh_backend`."""
        if not self._backend_checked:
            self.refresh_backend()
        return self._backend

    def refresh_backend(self) -> Backend | None:
        spec = self._backend_spec
        candidate: Backend | None = OllamaBackend() if spec == "auto" else spec
        if candidate is not None and not candidate.available():
            log.warning(
                "rl_personas: %s is not available; personas reply from their past messages. "
                "Start it (e.g. `ollama serve` and `ollama pull qwen2.5:3b`) and call refresh_backend().",
                candidate.name,
            )
            candidate = None
        with self._lock:
            if self._closed:
                raise RuntimeError("Responder is closed")
            if self._backend is not candidate and self._world is not None:
                self.knowledge.clear_profiles()
                self._profile_keys.clear()
            self._backend, self._backend_checked = candidate, True
            return candidate

    def learn(
        self,
        persona_ids: Collection[str] | None = None,
        *,
        force: bool = False,
        progress: Callable[[str, Profile], None] | None = None,
    ) -> dict[str, Profile]:
        """Have the model read each persona's messages and write their profile. Stored in the cache file, so it
        runs once per seed. Without a model, returns the profiles built from the data alone."""
        self._ensure()
        backend = self.backend()
        out: dict[str, Profile] = {}
        for pid in persona_ids if persona_ids is not None else list(self.personas):
            if backend is None:
                out[pid] = self.knowledge.profile(pid)
            else:
                out[pid] = self._learn_one(pid, backend, force=force) or self.knowledge.profile(pid)
            if progress is not None:
                progress(pid, out[pid])
        return out

    def _learn_one(self, pid: str, backend: Backend, *, force: bool = False) -> Profile | None:
        # One profile inference per persona at a time; reset never waits for model inference.
        with self._profile_locks[pid]:
            with self._lock:
                if self._closed:
                    return None
                assert self._stamp is not None
                key = ReplyCache.key(PROFILE_VERSION, self._stamp, backend.name)
                if not force:
                    if self._profile_keys.get(pid) == key:
                        return self.knowledge.profile(pid)
                    stored = self._cache.get_profile(key, pid)
                    if stored is not None:
                        profile = Profile.from_json(stored)
                        self.knowledge.set_profile(pid, profile)
                        self._profile_keys[pid] = key
                        return profile
                organization = self._world.organization if self._world else ""
                profile_seed = int(self._stamp[:8], 16) % 2**31
            try:
                profile = learn_profile(
                    backend, self.knowledge, self._people[pid], organization=organization, seed=profile_seed
                )
            except BackendError as error:
                log.warning("rl_personas: could not profile %s (%s); using the data-only profile", pid, error)
                return None
            with self._lock:
                if self._closed or self._backend is not backend:
                    return None
                self.knowledge.set_profile(pid, profile)
                self._profile_keys[pid] = key
                self._cache.put_profile(key, pid, profile.to_json())
                return profile

    def dossier(self, persona_id: str) -> str:
        """What the persona knows about itself and its work, readable."""
        self._ensure()
        return self.knowledge.dossier(persona_id)

    def reset(self, *, script: Script | None = None, seed: int | None = None) -> None:
        """Replace episode state and cancel pending delivery. Running old inference is discarded on completion.

        Reset the environment database separately; external history and already-posted messages belong to it.
        """
        self._ensure()
        with self._lock:
            if self._closed:
                raise RuntimeError("Responder is closed")
            self._episode.cancelled.set()
            self._episode = EpisodeState(
                script if script is not None else self.script,
                seed if seed is not None else self.seed,
            )
            self._delivery.cancel_pending()
            self.knowledge.reset()
            assert self._world is not None
            for message in sorted(self._world.messages, key=lambda m: (m.ts, m.id)):
                self._remember(message)

    # ---- history --------------------------------------------------------------------------------------------------

    def observe(self, message: Message) -> None:
        """Tell the responder a message was posted (it sees the agent's messages through `on_message`)."""
        self._ensure()
        with self._lock:
            self._remember(message)

    def _remember(self, message: Message) -> None:
        if self._episode.remember(message):
            self.knowledge.add(message)

    def history(self, conversation_id: str, thread_id: str | None) -> list[Message]:
        self._ensure()
        if self.history_limit <= 0:
            return []
        if self._history_fn is not None:
            return self._history_fn(conversation_id, thread_id, self.history_limit)[-self.history_limit :]
        with self._lock:
            return self._episode.history(conversation_id, thread_id, self.history_limit)

    # ---- replying -------------------------------------------------------------------------------------------------

    def on_message(self, message: Message, conversation: Conversation | None = None) -> list[Reply]:
        """Generate replies now. The same message ID is processed at most once per episode."""
        self._ensure()
        with self._lock:
            episode = self._episode
        return self._on_message(message, conversation, episode)

    def _conversation(self, message: Message, conversation: Conversation | None) -> Conversation:
        conv = conversation or self._conversations.get(message.conversation_id)
        if conv is not None and conv.id != message.conversation_id:
            raise ValueError("Conversation ID must match the message")
        return conv or Conversation(message.conversation_id, "channel")

    def _on_message(self, message: Message, conversation: Conversation | None, episode: EpisodeState) -> list[Reply]:
        with episode.turn() as active:
            if not active:
                return []
            with self._lock:
                if not self._current(episode):
                    return []
                conv = self._conversation(message, conversation)
                self._remember(message)
                if message.author_id not in self.agent_ids and not self.respond_to_personas:
                    return []
                if message.id in episode.processed:
                    return []
                episode.processed.add(message.id)
                targets = route(
                    message,
                    conv,
                    personas=self.personas,
                    directory=self._directory,
                    script=episode.script,
                    similarity=self.similarity,
                    thread_root_author=episode.authors.get(message.thread_id) if message.thread_id else None,
                )
            replies = [self._reply(pid, message, conv, episode) for pid in targets]
            with self._lock:
                return [r for r in replies if r is not None] if self._current(episode) else []

    def reply_as(self, persona_id: str, message: Message, conversation: Conversation | None = None) -> Reply | None:
        """Force a persona to answer, bypassing relevance but respecting membership and task rules."""
        self._ensure()
        with self._lock:
            episode = self._episode
        with episode.turn() as active:
            if not active:
                return None
            with self._lock:
                if not self._current(episode):
                    return None
                if persona_id not in self.personas:
                    raise ValueError(f"Not a simulated persona: {persona_id}")
                conv = self._conversation(message, conversation)
                if conv.members and persona_id not in conv.members:
                    return None
                if not conv.members and conv.kind != "channel":
                    return None
            return self._reply(persona_id, message, conv, episode)

    def _reply(self, pid: str, message: Message, conv: Conversation, episode: EpisodeState) -> Reply | None:
        with self._lock:
            if not self._current(episode):
                return None
            persona = self._personas[pid]
            plan = plan_reply(episode, persona, message, conv, self._people, self.time_scale)
            if plan is None:
                return None
            if plan.scripted is not None:
                text = validate(plan.scripted, persona, plan.role, ())
                episode.replies[pid] += 1
                return Reply(pid, conv.id, plan.thread_id, text, plan.delay_s, message.id, "script")

            backend = self.backend()
        if backend is not None and self.learn_lazily:
            self._learn_one(pid, backend)
        with self._lock:
            if not self._current(episode):
                return None
            context = build_context(
                persona,
                plan,
                message,
                conv,
                self.history(conv.id, message.thread_id),
                self.knowledge,
                self._people,
                self._world.organization if self._world else "",
                self.agent_ids,
                self.memory_count,
                self.similarity,
            )
            stamp, seed = self._stamp or "", episode.seed
            temperature, max_tokens, candidates = self.temperature, self.max_tokens, self.candidates
        result = generate(
            context,
            backend=backend,
            cache=self._cache,
            similarity=self.similarity,
            stamp=stamp,
            seed=seed,
            temperature=temperature,
            max_tokens=max_tokens,
            candidates=candidates,
        )
        with self._lock:
            if not self._current(episode):
                return None
            if result.cache_key is not None and backend is not None:
                self._cache.put(result.cache_key, result.text, backend.name)
            episode.replies[pid] += 1
            return Reply(pid, conv.id, plan.thread_id, result.text, plan.delay_s, message.id, result.source)

    def respond_later(
        self,
        message: Message,
        post: PostFn,
        *,
        conversation: Conversation | None = None,
        typing: Callable[[Reply], None] | None = None,
        typing_lead_s: float = 3.0,
    ) -> Future[list[Reply]]:
        """Generate in the background and deliver only while the captured episode is current.

        The future covers generation/scheduling, not completion of delivery. Callbacks run under the lifecycle
        lock: keep them short and never wait for another responder worker from a callback.
        """
        self._ensure()
        started = time.monotonic()
        with self._lock:
            episode = self._episode

        def deliver(reply: Reply) -> None:
            with self._lock:
                if not self._current(episode):
                    return
                stored = post(reply)
                if stored is not None and self._current(episode):
                    self._remember(stored)

        def show_typing(reply: Reply) -> None:
            with self._lock:
                if typing is not None and self._current(episode):
                    typing(reply)

        def work() -> list[Reply]:
            replies = self._on_message(message, conversation, episode)
            with self._lock:
                if not self._current(episode):
                    return []
                for reply in replies:
                    remaining = max(0.0, reply.delay_s - (time.monotonic() - started))
                    if typing is not None:
                        self._delivery.schedule(max(0.0, remaining - typing_lead_s), partial(show_typing, reply))
                    self._delivery.schedule(remaining, partial(deliver, reply))
                return replies

        with self._lock:
            if self._closed:
                raise RuntimeError("Responder is closed")
            return self._delivery.submit(work)

    def close(self) -> None:
        """Idempotently cancel pending work. Running inference cannot publish after this returns."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._episode.cancelled.set()
            self._delivery.close()
            self._cache.close()
