# Dynamic RL: architecture

For the generalized activity engine introduced in 0.5, see
[activity-guide.md](activity-guide.md). The chat pipeline described below remains
available alongside it.

`rl_personas` turns a seeded chat environment into a workplace that answers back. The RL agent sends a message;
simulated teammates respond using their voice, visible memories and task rules. A local model is optional.
Agent training, reward calculation and task grading belong to the surrounding RL environment.

This guide describes **0.4.0**, including the implemented refactor. Open the
[editable Excalidraw drawing](rl_personas-redesigned.excalidraw) in Excalidraw using **Open**. The three frames cover
the system, the reply flow and module/state ownership. The [original drawing](rl_personas.excalidraw) is preserved.
Previously exported share links are snapshots and do not change when this local drawing is updated.

## The system

![System overview](architecture/01-overview.svg)

Your application owns its database and chat endpoints. Its adapter maps rows into a `World` of people,
conversations and messages. `Responder` consumes those objects and returns `Reply` objects. The application
persists replies through its own `post` callback; the library does not write directly into application tables.

Setup happens on first use: copy the seeded collections, derive voice/topics/timing, index memory and fingerprint
the complete world. Model profiles are loaded or learned lazily once the backend is known. `learn()` prepares
profiles ahead of time. Both model and heuristic profiles use seed messages only; live messages enter recall.

## One message

![Reply flow](architecture/02-reply-flow.svg)

1. Observe the message and claim its ID once per episode. Non-agent authors normally stop after observation.
2. Route to a DM participant, mentioned person, thread author or relevant teammate. Respect membership and silence.
3. Apply task rules: limits, away notices, clarification, pending facts, thread placement and response delay.
4. Capture history (the persona's own lines marked `You (name):`), profile, permitted memories, expert
   suggestions and the 2–3 past exchanges most like the message (as example turns) into a reply context.
5. Use a validated cache hit, local model, or retrieval fallback. The model writes `candidates` seeded
   completions; a pure-Python score keeps the best, and one retry runs if it left an asked fact out.
   Blank model output also uses retrieval.
6. Validate the output, return or schedule it, and check the episode again before posting.

A clarification deliberately defers its requested facts until the next answer. Direct script text is validated
without changing its wording. Model/retrieval text is cleaned and restyled, then validated. Cache hits are
validated again. Validation adds exact required values and refuses text containing configured secret strings;
a secret takes precedence over a conflicting required fact.

`on_message()` returns replies for synchronous callers. After storing each reply, call `observe(stored_message)`.
`respond_later()` manages workers/timers and automatically observes a `Message` returned by `post(reply)`.
Its future covers generation and scheduling, not completed delivery.

## Modules and state

![Module architecture](architecture/03-modules.svg)

| Module | Job |
| --- | --- |
| [`engine.py`](../rl_personas/engine.py) | Public `Responder` facade, initialization, profiles and episode coordination |
| [`episode.py`](../rl_personas/episode.py) | One task's script/seed, history, event IDs, reply counts, clarification state and cancellation |
| [`router.py`](../rl_personas/router.py), [`policy.py`](../rl_personas/policy.py) | Select personas; produce `ReplyPlan` or silence |
| [`context.py`](../rl_personas/context.py) | Capture prompt and retrieval inputs into `ReplyContext` |
| [`generation.py`](../rl_personas/generation.py) | Cache lookup, best-of-N model generation with one fact retry, retrieval fallback; return `GeneratedText` |
| [`finish.py`](../rl_personas/finish.py) | Voice cleanup and shared, repeatable output validation |
| [`delivery.py`](../rl_personas/delivery.py) | Executor, pending futures, timers and cancellation |
| [`persona.py`](../rl_personas/persona.py), [`knowledge.py`](../rl_personas/knowledge.py), [`profiler.py`](../rl_personas/profiler.py) | Voice, indexed recall and seed-only profiles |
| [`cache.py`](../rl_personas/cache.py) | In-memory or SQLite reply/profile artifacts |
| [`types.py`](../rl_personas/types.py), [`script.py`](../rl_personas/script.py), [`backends.py`](../rl_personas/backends.py) | Environment contracts, task configuration and model adapters |

The modules remain one Python library inside the environment process. The public API and adapter pattern are
unchanged. `ReplyPlan`, `ReplyContext`, `GeneratedText` and `EpisodeState` are internal implementation types.

There are three lifetimes:

- **Seed:** copied world, voice and base memory stay until the responder is replaced with a new dataset.
- **Episode:** live history, deduplication, counters and task behavior are replaced together by `reset()`.
- **Artifacts:** profiles and finished model replies survive only through matching cache keys.

## Reset and concurrency

Reset marks the old episode canceled, creates a new state object, cancels queued jobs/timers and restores memory
to the seed. Work captures the episode object; generation completion, typing and posting all reject an old object.
Waiting turns stop waiting after cancellation so they do not occupy all executor slots behind a slow old model call.

Turns within one episode are serialized. Model inference runs outside the lifecycle lock, so reset can proceed
while it is running. Post/typing callbacks run inside that lock: a callback already running finishes before reset
returns. Keep callbacks short and never wait for another responder worker from inside them.

Reset does not erase application messages or reset an external history provider. Coordinate the environment's
own reset separately. One responder represents one active episode; use separate instances for parallel worlds.
`close()` is idempotent and invalidates pending output. Running model calls may finish in the background but
cannot publish or write reply-cache entries after close.

## Visibility and reproducibility

Explicit members restrict both routing and recall, including mentions. A channel with no members is public.
A DM/group without members is inaccessible. The context builder filters externally supplied history to the
requested conversation/thread. Adapters must supply correct membership; this library is not an authentication layer.

World fingerprints include all people, conversations, messages, membership, timestamps, thread IDs and organization.
`stamp=` adds a namespace instead of replacing this fingerprint. Profile cache keys also include backend name and
profile schema version; profiling randomness derives from the world, not the current episode.

Reply keys include the complete prompt, world identity, role/style, required facts, model seed, temperature,
token limit, candidate count and cache version. Only the chosen candidate is stored. Scripted/retrieval outputs are not written to the reply cache. Backend names must
identify meaningful model/configuration revisions. Cached text is repeatable; uncached inference may differ
across runtime/model versions. Old-format cache rows are ignored without deleting them.

## Validation and limits

Validation includes 66 tests covering existing behavior plus reset during inference, stale callbacks, queued work,
concurrent reply limits, duplicate events, live-profile isolation, full cache identity, output checks and visibility.
Ruff, formatting and strict mypy checks accompany the suite. The SQLite demo also runs with `--offline`.

This is an in-process scheduler, not a durable job queue. Delivery failures are logged; automatic retries and
cross-process exactly-once delivery are not provided. Secret validation matches literal strings case-insensitively,
not paraphrases. Profile facts need valid citation numbers, but semantic support is not proven. Scripted facts
make exact values available to a grader; they do not prevent every contradiction a small model might generate.


## Behavioral quality and domain actions

[Behavioral contract](behavioral-contract.md) is the integration gate. The optional
retrieval tier supports limited fallback behavior; it is not a substitute for a
verified language model when the product expects open-ended dialogue.

`choose_outcome` in `policy.py` provides repeatable stochastic action selection.
Domain validation and writes remain in the environment adapter. The adapter records
an event revision, chooses only a valid outcome, rejects stale work, and commits
the resulting state and explanation atomically. A language-model response alone
never establishes that a domain action succeeded.
