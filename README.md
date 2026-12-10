# rl_personas

**Offline simulated people for reinforcement-learning environments.**

`rl_personas` fills an RL environment with believable, repeatable people. It does two things:

1. **Conversation (`Responder`).** When the RL agent posts a message in a chat-style app (Slack, Teams, Discord,
   a support inbox), the right seeded people answer, in their own voice, from what they could actually know, at a
   human pace.
2. **Activity (`ActivityEngine`).** Personas also *act* in the app (book a room, cancel, write a review, apply to
   a job) through the application's real, verified API operations. A local model decides whether the action fits
   the persona and writes the allowed content.

Everything runs locally. The core package uses only the Python standard library, models run on your machine
(Ollama, llama.cpp or any local OpenAI-compatible server), and with no model at all personas still answer from
their own past messages.

> Formerly published as `rl_model` (0.1.0 – 0.5.0). From 0.6.0 the import package is `rl_personas` and the
> distribution is `rl-personas`. See [Migrating from `rl_model`](#migrating-from-rl_model).

---

## Contents

1. [What it is and what it is not](#what-it-is-and-what-it-is-not)
2. [Architecture](#architecture)
3. [Infrastructure and requirements](#infrastructure-and-requirements)
4. [Installation](#installation)
5. [Local model setup](#local-model-setup)
6. [Conversation: quick start](#conversation-quick-start)
7. [Conversation: reference](#conversation-reference)
8. [What personas know](#what-personas-know)
9. [Task scripts](#task-scripts)
10. [Repeatability and caching](#repeatability-and-caching)
11. [Activity: personas that act](#activity-personas-that-act)
12. [The `rl-activity` CLI](#the-rl-activity-cli)
13. [Shared safeguards for domain actions](#shared-safeguards-for-domain-actions)
14. [Conformance checks](#conformance-checks)
15. [What each environment must supply](#what-each-environment-must-supply)
16. [Examples](#examples)
17. [Project layout](#project-layout)
18. [Development, testing and releases](#development-testing-and-releases)
19. [Documentation index](#documentation-index)
20. [Guarantees and limitations](#guarantees-and-limitations)
21. [Migrating from `rl_model`](#migrating-from-rl_model)
22. [Keeping this README current](#keeping-this-readme-current)

---

## What it is and what it is not

| It is | It is not |
|---|---|
| A library the RL environment imports into its own backend process | A hosted service, a separate server or a job queue |
| A persona simulator built from the environment's **seeded data** | A trained or fine-tuned model; nothing is trained here |
| A way to make task-relevant facts **exact and gradable** via task scripts | A grader, reward function or RL training loop (those belong to the environment) |
| An executor for **verified, existing** application operations | A way to invent APIs; a Markdown file cannot create a missing endpoint |
| Offline by default (loopback-only model and bridge URLs) | A guarantee about third-party runtimes' own network behavior |

Quality comes from three inputs: realistic seed data, task scripts for every graded fact, and the size of the
local model you run (`qwen2.5:3b` by default and in CI; `qwen2.5:7b-instruct`, `qwen3:8b` or `llama3.1:8b` for
natural conversation). See [Local model setup](#local-model-setup).

---

## Architecture

### The whole system

```
┌───────────────────────── RL environment (your app, your process) ──────────────────────────┐
│                                                                                            │
│  RL agent ──▶ app API ──▶ app DB (seeded users, channels, messages, bookings, …)           │
│                 │   ▲                                                                      │
│                 │   │ post(reply) / execute(event): the app writes with its own code       │
│                 ▼   │                                                                      │
│   ┌──────────────── rl_personas (imported library) ─────────────────┐                      │
│   │                                                                 │                      │
│   │  Responder ── conversation ─────────────────────────────────┐   │                      │
│   │    load_world(db) → World → personas, knowledge, profiles   │   │                      │
│   │    on_message / respond_later → Reply objects               │   │                      │
│   │                                                             │   │                      │
│   │  ActivityEngine ── actions ─────────────────────────────────┤   │                      │
│   │    RL_BEHAVIOR.md + OpenAPI + adapter → verified actions    │   │                      │
│   │    tick() → observe → choose → decide → validate → execute  │   │                      │
│   │                                                             ▼   │                      │
│   │  Backends: Ollama · llama.cpp (in-process) · OpenAI-compatible (all local)            │
│   │  Stores:   reply/profile cache (SQLite) · activity journal (SQLite)                   │
│   └─────────────────────────────────────────────────────────────────┘                      │
└────────────────────────────────────────────────────────────────────────────────────────────┘
```

Responsibilities are split deliberately:

- **The environment owns truth and mutations.** Its database, its API handlers, its transactions, its clock, its
  rewards. The library never writes into application tables; it hands back `Reply` objects or calls the adapter's
  `execute()`, and the application commits with its own code.
- **The library owns behavior.** Who answers, in what voice, with what knowledge, under which task rules, when,
  and which verified action a persona attempts next.
- **The model only phrases and assesses.** A model reply never proves an action happened; only committed state does.

### Conversation pipeline (one agent message)

```
agent message
  ─▶ observe   claim the message ID once per episode; record it in live history and memory
  ─▶ route     who answers?  DM → the other person · @mention → them · thread → its starter
               · channel → only a question about someone's work or a scripted fact
               (membership is enforced: people cannot answer or recall where they are not members)
  ─▶ policy    task rules first: silent, only_if_asked, out-of-office, clarify-once, max_replies, delay, thread
  ─▶ context   persona profile + voice samples + scripted facts + recent history (the persona's own lines
               marked "You (name):") + 6 recalled memories + "who would know" expert suggestions
               + the 2–3 past exchanges most like this message, as user/assistant example turns
  ─▶ cache     exactly this conversation seen before? replay the validated reply (repeatable episodes)
  ─▶ model     local backend, temperature 0.6, seed derived from (episode seed, message id, persona);
               3 candidates (seed, seed+1, seed+2), scored in pure Python: usual length, asked facts stated,
               no echo of the persona's last 5 replies, no stray secret; the best one is kept
               · an asked fact still missing → one retry whose system prompt ends
                 "Your reply must include exactly: <values>"
  ─▶ fallback  no model / model error / blank output → the persona's closest past answer, or a greeting /
               request for detail built from their own opener, casing, punctuation and emoji
  ─▶ finish    clean and restyle model/retrieval text into the person's voice; validate every source:
               required facts appear verbatim (appended only if the retry also left them out),
               configured secrets are refused
  ─▶ Reply(persona_id, conversation_id, thread_id, text, delay_s, in_reply_to, source)
  ─▶ delivery  respond_later: typing() a few seconds early, post() after delay_s, only if the episode is current
```

### Activity pipeline (one tick)

```
tick(tick_id)
  ─▶ reserve   SQLite journal reservation: per-tick / per-window budgets, cooldowns, per-episode limits
  ─▶ observe   adapter.observe(persona) → Snapshot(revision, authoritative persona, opportunities)
  ─▶ choose    seeded, weighted choice among opportunities whose action passes all five gates
  ─▶ decide    ModelPlanner: does this fit the persona? fill ONLY the opportunity's `generate` fields
               (schema-constrained output; any extra key rejects the decision)
  ─▶ validate  JSON-schema check of complete arguments + adapter.validate (ownership, state, rules)
  ─▶ execute   adapter.execute(event): revalidate and commit atomically with an idempotency receipt
  ─▶ journal   committed / rejected / pending; pending is recovered later with the SAME event ID
```

The five gates an action must pass: enabled by the author in `RL_BEHAVIOR.md`; present in the current OpenAPI
document; input schema supported; synchronized contract hash matches; adapter verification binding matches.

### Module map

| Area | Module | Responsibility |
|---|---|---|
| Public API | [`__init__.py`](rl_personas/__init__.py) | Exports and `__version__` |
| Data contracts | [`types.py`](rl_personas/types.py) | `Person`, `Conversation`, `Message`, `World`, `Reply` |
| Conversation | [`engine.py`](rl_personas/engine.py) | `Responder` facade: setup, profiles, episodes, lifecycle |
| | [`episode.py`](rl_personas/episode.py) | Per-episode script/seed, live history, dedupe, counters, cancellation |
| | [`router.py`](rl_personas/router.py) | Selects which personas answer a message |
| | [`policy.py`](rl_personas/policy.py) | Task-rule plan (`ReplyPlan`) and `choose_outcome` |
| | [`context.py`](rl_personas/context.py) | Captures permitted prompt and retrieval inputs; picks past exchanges as conversation examples |
| | [`prompt.py`](rl_personas/prompt.py) | Prompt assembly and `GROUNDING_RULES` |
| | [`generation.py`](rl_personas/generation.py) | Cache → model (best of N candidates, one fact retry) → retrieval sequence |
| | [`fallback.py`](rl_personas/fallback.py) | Retrieval answers from a persona's past messages; greeting and generic lines in the persona's voice |
| | [`finish.py`](rl_personas/finish.py) | Voice cleanup and shared output validation |
| | [`delivery.py`](rl_personas/delivery.py) | Thread pool, timers, typing/post callbacks |
| | [`script.py`](rl_personas/script.py) | Task scripts: `Script`, `Role`, `Fact`, `OutOfOffice` |
| Knowledge | [`persona.py`](rl_personas/persona.py) | Voice, topics and reply timing learned from the seed (`analyse`, `Style`) |
| | [`knowledge.py`](rl_personas/knowledge.py) | Visibility-scoped memory, statements, expertise, `KnowledgeBase`, `Profile` |
| | [`profiler.py`](rl_personas/profiler.py) | Model-written profiles whose facts must cite seed messages |
| | [`similarity.py`](rl_personas/similarity.py) | Lexical matching, or semantic matching via the optional rl_search model |
| | [`text.py`](rl_personas/text.py) | Tokenizing and stemming helpers |
| Models | [`backends.py`](rl_personas/backends.py) | `OllamaBackend`, `LlamaCppBackend`, `OpenAICompatibleBackend` |
| | [`local_transport.py`](rl_personas/local_transport.py) | Loopback-only URL policy, no proxies, no redirects |
| Storage | [`cache.py`](rl_personas/cache.py) | In-memory or SQLite reply and profile cache |
| | [`activity_store.py`](rl_personas/activity_store.py) | SQLite activity journal: reservations, events, receipts, generations |
| Activity | [`activity.py`](rl_personas/activity.py) | `ActivityEngine`, `ModelPlanner`, `EnvironmentAdapter`, `Opportunity`, `Snapshot` |
| | [`capabilities.py`](rl_personas/capabilities.py) | `RL_BEHAVIOR.md` loading, OpenAPI `discover`, `sync`, bindings, drift |
| | [`action_schema.py`](rl_personas/action_schema.py) | Fail-closed JSON-schema subset validator |
| | [`activity_http.py`](rl_personas/activity_http.py) | `HttpEnvironmentAdapter` for non-Python hosts |
| | [`activity_cli.py`](rl_personas/activity_cli.py) | The `rl-activity` command |
| Safeguards | [`guards.py`](rl_personas/guards.py) | `SemanticProposal`, `EventGuard`, `OutreachBudget`, `next_timestamp`, `participation_target` |
| | [`conformance.py`](rl_personas/conformance.py) | Executable adapter checks (actions, activity, conversation) |

Diagrams: [docs/architecture.md](docs/architecture.md) (rendered SVGs) and the editable
[Excalidraw drawing](docs/rl_personas-redesigned.excalidraw).

### State and lifetimes

| Lifetime | What lives there | Ends when |
|---|---|---|
| **Seed** | Copied `World`, voices, base memory, world fingerprint | The `Responder` is replaced with a new dataset |
| **Episode** | Live history, message-ID dedupe, reply counters, clarification state, script, seed | `reset()` |
| **Artifacts** | Model profiles and finished model replies (reply cache); activity journal | Cache keys stop matching / you delete the file |

---

## Infrastructure and requirements

| Component | Requirement |
|---|---|
| Python | 3.12+ (`.python-version` pins 3.12) |
| Package manager / build | [uv](https://docs.astral.sh/uv/); build backend `hatchling` |
| Runtime dependencies | **None** for the core |
| Optional extra `llamacpp` | `llama-cpp-python>=0.3` for in-process GGUF inference |
| Optional extra `semantic` | `numpy`, `tokenizers`, `safetensors`, plus the `rl-search-model` wheel for meaning-based matching |
| Dev dependencies | `pytest`, `ruff`, `mypy` (strict) |
| Local model runtime | Ollama (default), llama.cpp, or a local OpenAI-compatible server (llama-server, LM Studio, vLLM) |
| Console script | `rl-activity` → `rl_personas.activity_cli:main` |

### Files it writes (all paths chosen by the host)

| File | Created by | Contents | Commit it? |
|---|---|---|---|
| Reply/profile cache, e.g. `data/rl_personas.db` | `Responder(cache=...)` | Validated model replies and model-written profiles | No, git-ignore it |
| Activity journal, e.g. `data/rl_activity.db` (CLI default `rl_activity.db`) | `ActivityStore(path)` | Reservations, events, receipts, generations, model call counts | No |
| `RL_BEHAVIOR.md` generated sections | `rl-activity sync` / `watch` | `capabilities` and `observations` | Yes, review the diff |

`.gitignore` already excludes `*.db`, `*.db-shm`, `*.db-wal`, `.env*`, `dist/` and tool caches.

### Network policy

HTTP model backends and the HTTP bridge accept **loopback URLs only** by default, ignore proxy environment
variables and refuse redirects. A Python integration that deliberately uses a remote server must pass
`offline_only=False`; the CLI always keeps the local-only policy. For strict verification, block network egress and
run the live model checks.

### Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `RL_BRIDGE_TOKEN` | `rl-activity --bridge` | Sent as an authorization header to the HTTP bridge; never placed in prompts or the manifest |
| `RL_HOTEL_DB` | `examples/hotel_activity.py` | SQLite path for the hotel example |

### Hardware guide

| Model | RAM | Reply time (Apple M-series) | Use |
|---|---|---|---|
| none | — | ~1 ms | CI, machines without a model (retrieval and scripts only) |
| `qwen2.5:3b` | ~3 GB | ~1 s | Default and CI; fine on CPU in Docker |
| `qwen2.5:7b-instruct`, `qwen3:8b`, `llama3.1:8b` | ~6 GB | 1–3 s | Natural conversation |
| `qwen2.5:14b` | ~10 GB | 2–5 s | Best voice on a 24 GB Mac |

Reply time is per model call. With the default `candidates=3` an uncached reply makes three calls (four when
a scripted fact needs the retry); cached replies make none. Set `candidates=1` where latency matters more.

---

## Installation

### In an RL environment (vendored wheel, recommended)

Commit the wheel into the environment so Docker and CI builds need no GitHub access:

```bash
cd ~/Desktop/rl_personas && uv build      # dist/rl_personas-0.6.0-py3-none-any.whl
cp dist/rl_personas-0.6.0-py3-none-any.whl <your-env>/backend/vendor/
```

```toml
# <your-env>/backend/pyproject.toml
dependencies = ["rl-personas==0.6.0"]

[tool.uv.sources]
rl-personas = { path = "vendor/rl_personas-0.6.0-py3-none-any.whl" }
```

Then `uv lock && uv sync` in the environment, and verify the installed copy:

```bash
uv run python -c "import rl_personas; print(rl_personas.__version__)"   # 0.6.0
```

Extras: `rl-personas[llamacpp]`, `rl-personas[semantic]`.

### From source

```bash
git clone https://github.com/Harsh-ScalerAILabs/rl_personas.git
cd rl_personas && uv sync
uv run pytest -q
```

The wheel bundles the integration docs so they travel with every install:
`rl_personas/BEHAVIORAL_CONTRACT.md`, `INTEGRATION_GUIDE.md`, `ACTIVITY_GUIDE.md` and `RL_BEHAVIOR.schema.json`.

---

## Local model setup

```bash
brew install ollama        # Linux: curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
ollama pull qwen2.5:3b     # ~2 GB; qwen2.5:7b for richer replies
```

```python
from rl_personas import LlamaCppBackend, OllamaBackend, OpenAICompatibleBackend

OllamaBackend("qwen2.5:7b")  # host="http://127.0.0.1:11434", timeout=60.0
LlamaCppBackend("/models/qwen2.5-3b-instruct-q4_k_m.gguf")  # in-process; n_ctx=4096, n_gpu_layers=-1
OpenAICompatibleBackend("qwen2.5-3b", "http://127.0.0.1:8080")  # llama-server, LM Studio, vLLM
```

`Responder(backend="auto")` (the default) uses Ollama when it is reachable. Without a model the responder logs a
warning and personas answer from their past messages; this is a limited fallback, **not** equivalent to
open-ended conversation. After starting a model, call `responder.refresh_backend()`.

**Recommended models.** CI: `qwen2.5:3b`. For natural conversation: `qwen2.5:7b-instruct`, `qwen3:8b`
(`finish.py` already strips its `<think>` blocks) or `llama3.1:8b`, e.g. `OllamaBackend("qwen2.5:7b-instruct")`.

A backend's `name` (e.g. `ollama:qwen2.5:3b`) is part of every cache key, so one model never replays another's
replies. Custom backends implement the `Backend` protocol and may add `complete_structured(...)` for
schema-constrained activity decisions.

---

## Conversation: quick start

### 1. Map your rows to a `World`

One adapter function per environment. [`examples/slack_demo.py`](examples/slack_demo.py) is a complete one.

```python
from rl_personas import Conversation, Message, Person, World


def load_world(db) -> World:
    return World(
        people=[Person(id, name, handle=handle, title=title, team=team, is_bot=bool(bot)) for ... in db.execute(...)],
        conversations=[Conversation(id, kind, name, members=(...), topic=topic) for ... in db.execute(...)],
        messages=[Message(id, channel_id, user_id, text, ts, thread_id) for ... in db.execute(...)],
        organization="Acme Corp",
    )
```

### 2. Create one `Responder` and call it from your post-message endpoint

```python
from rl_personas import Responder

responder = Responder(
    lambda: load_world(db),
    agent_ids={"U_AGENT"},  # the user(s) the RL agent plays
    history=lambda conv, thread, n: fetch_history(db, conv, thread, n),  # optional live history
    cache="data/rl_personas.db",  # replies replayed across runs; git-ignore it
)


@app.post("/api/chat.postMessage")
def post_message(body):
    message = save_message(body)  # your existing code
    responder.respond_later(message, post=save_reply, typing=show_typing)
    return message
```

`respond_later` generates in the background, calls `typing(reply)` a few seconds early and `post(reply)` after
`reply.delay_s`. `post` stores the reply with your code and should return the stored `Message` so the responder
learns from it. Synchronous environments call `responder.on_message(message)` instead, then
`responder.observe(stored_message)` after storing each reply.

### 3. Run episodes

```python
responder.reset(script=Script.load("tasks/release_date.toml"), seed=episode_seed)  # per task / episode
responder.close()  # on shutdown
```

`reset()` cancels pending jobs and timers, replaces task state and rejects late results from the old episode.
Reset your own database separately.

---

## Conversation: reference

### Data types (`rl_personas.types`)

| Type | Fields | Notes |
|---|---|---|
| `Person` | `id, name, handle="", title="", team="", timezone="", bio="", is_bot=False` | `handle` is what follows `@`; `<@U123>` ids and unique first names also resolve. Bots never get a voice |
| `Conversation` | `id, kind ("dm" \| "group" \| "channel"), name="", members=(), topic=""` | Empty `members` = public channel. A DM/group with no members is inaccessible |
| `Message` | `id, conversation_id, author_id, text, ts, thread_id=None` | `ts` in epoch seconds; `thread_id` = root message id for thread replies |
| `World` | `people, conversations, messages, organization=""` | The seed; each person's latest 500 messages shape their voice |
| `Reply` | `persona_id, conversation_id, thread_id, text, delay_s, in_reply_to, source` | `source` ∈ `model`, `cache`, `retrieval`, `script` |

### `Responder(...)` options

| Option | Default | Meaning |
|---|---|---|
| `load` | required | `World` or a zero-arg callable returning one (called once, on first use) |
| `agent_ids` | required | Person ids played by the RL agent |
| `history` | `None` | `(conversation_id, thread_id, n) -> list[Message]` from your DB; else in-memory history |
| `backend` | `"auto"` | `"auto"`, a `Backend`, or `None` for no model |
| `cache` | `None` | SQLite path for replies and profiles; `None` keeps them in memory |
| `script` | empty | Initial task `Script` |
| `seed` | `0` | Episode seed for model sampling and stochastic choices |
| `time_scale` | `1.0` | Multiplies delays; `0` posts instantly (tests, fast rollouts) |
| `history_limit` | `10` | Recent messages put in the prompt |
| `temperature` | `0.6` | Model temperature; sampling stays repeatable because every call is seeded |
| `candidates` | `3` | Completions generated per reply (seeds `model_seed + index`); the best-scoring one is kept. One call when `temperature` is `0` |
| `max_tokens` | `160` | Model output limit per reply |
| `respond_to_personas` | `False` | Whether personas answer messages written by other personas |
| `similarity` | lexical | A `Similarity`; semantic if the optional extra is installed |
| `learn` | `True` | Write each persona's model profile the first time they reply |
| `memories` | `6` | Recalled memories per prompt |
| `stamp` | `None` | Extra cache namespace (does not replace the world fingerprint) |

### Methods

| Method | Purpose |
|---|---|
| `on_message(message, conversation=None) -> list[Reply]` | Synchronous replies to one message |
| `respond_later(message, post, *, conversation=None, typing=None, typing_lead_s=3.0) -> Future` | Background generation and timed delivery |
| `reply_as(persona_id, message, conversation=None) -> Reply \| None` | Force one persona to answer |
| `observe(message)` | Record a stored message in history and memory |
| `history(conversation_id, thread_id)` | The live history the responder sees |
| `reset(*, script=None, seed=None)` | Start a new episode |
| `learn(persona_ids=None, *, force=False, progress=None)` | Write model profiles now instead of lazily |
| `dossier(persona_id) -> str` | Human-readable summary of what a persona knows |
| `refresh_backend()` | Re-detect the model after starting it |
| `close()` | Idempotent shutdown; pending output is discarded |
| Properties and attributes | `personas`, `backend`, `similarity`, `script`, `seed`, `knowledge` (the `KnowledgeBase`) |

### Routing examples

| Message or event | What happens |
|---|---|
| a DM to Priya | Priya answers, lowercase and terse like her seeded messages, ~1 min later |
| `@meera what's the Q4 budget?` in #general | Meera answers with the scripted fact `$1.2M`, every run |
| `lunch was great` in #general | Nobody answers: chatter is ignored |
| `is the deploy pipeline blocked?` in #general | Priya answers: deploys are what she talks about |
| a reply in Meera's thread | Meera answers in the thread |
| a DM to Raj, who is out this task | One out-of-office reply pointing to @meera, then silence |
| a candidate reply contains a configured secret | Final validation replaces it with a refusal |

### Concurrency rules

Turns within one episode are serialized; model inference runs outside the lifecycle lock, so `reset()` never waits
for a slow model call. Post/typing callbacks run inside the lock: keep them short and never wait on another
responder worker from inside one. Repeated message IDs are processed at most once per episode. One `Responder`
represents one active episode; use separate instances for parallel worlds.

---

## What personas know

Each persona builds knowledge from the seed and keeps learning from what is said during an episode.

| Layer | Built from | Used for |
|---|---|---|
| **Memory** | Every message they wrote or could see (their DMs/groups, channels they belong to) | Recall at reply time: the most relevant memories go into the prompt. BM25 finds them; with the `semantic` extra the top 30 visible hits are re-ordered by an equal mix of BM25 and meaning |
| **Past exchanges** | (message, their reply) pairs from the seed | The 2–3 most like the new message are shown to the model as user/assistant turns, closest last; voice only, never evidence |
| **Knowledge boundaries** | Conversation membership | Meera cannot recall #eng if she is not in #eng: information asymmetry for hard tasks |
| **Statements** | Their own messages with dates, owners, numbers, statuses, decisions | Profile facts |
| **Collaborators** | Who answers whom | Relationships |
| **Expertise** | Distinctive topics, title, team, responsibilities | "not sure, @priya would know" instead of a made-up answer |
| **Profile** | The model reads their messages once and writes summary, responsibilities, projects, facts, opinions, relationships | The "who you are" part of every prompt |

Profiles use **seed messages only**; facts must cite valid source-message numbers or they are dropped (a valid
citation does not prove the source supports the claim). Profiles are cached by world fingerprint, backend name and
profile version. Live messages are available through recall but never enter reusable profiles.

```python
responder.learn()  # profile everyone now
print(responder.dossier("U1"))  # summary, facts, projects, collaborators, visibility
responder.knowledge.recall("U1", "schema migration")  # the messages Priya remembers about it
```

---

## Task scripts

A small model invents things. For RL, the graded ones must not be invented, so each task can script what people
know and how they behave. Facts that are asked about are guaranteed to appear verbatim in the reply.

```toml
# tasks/release_date.toml
name = "release-date"

[roles.U1]                                   # Priya
knows = { release_date = "Thursday Dec 10" } # "when's the release?" → reply contains "Thursday Dec 10"
clarify = "which release, web or mobile?"    # asked once first; the next reply states the fact
reply_in_thread = true
delay_s = 45

[roles.U3]                                   # Meera
knows = { q4_budget = { value = "$1.2M", keywords = ["budget", "q4", "spend"], say = "we have {value} for Q4" } }
never_share = ["4111-1111-1111-1111"]        # never posted, whatever the model writes
instructions = "push back on any spend above $50k without a PO"

[roles.U2.out_of_office]                     # Raj
message = "I'm at a customer offsite until Monday."
redirect_to = "U3"
```

| Role key | Type | Meaning |
|---|---|---|
| `knows` | table | Facts: a string, or `{value, keywords, say}`. Keywords default to the words of the key |
| `never_share` | list | Literal strings this persona refuses to post (case-insensitive match) |
| `instructions` | string | Free-form guidance for the model |
| `clarify` | string | Asked once per conversation before the first on-topic answer |
| `only_if_asked` | bool | Answers DMs and @mentions only |
| `silent` | bool | Never answers |
| `reply_in_thread` | bool | Force thread / top-level placement |
| `delay_s` | float | Override the delay learned from history |
| `max_replies` | int | Per-episode cap |
| `out_of_office` | table | `message`, optional `redirect_to` person id |

Secrets take precedence over conflicting facts. This is literal string checking, not detection of paraphrased
disclosures. Load with `Script.load(path)` or `Script.from_dict(data)`; the script fingerprint is part of every
cache key.

---

## Repeatability and caching

- Temperature 0.6 with a model seed derived from `(seed, message id, persona)`: candidate `i` uses
  `model_seed + i` and the fact retry uses the next seed, so the same episode samples the same text.
- Candidates are scored without a model (length against the persona's median, asked facts present, word overlap
  with their last 5 replies in the conversation, redaction to the refusal unless most candidates contained the
  secret); ties go to the lower index.
- Model replies are cached by world fingerprint, prompt (including the example turns), role/style, backend name,
  model seed, temperature, token limit, candidate count and cache version (`CACHE_VERSION = 4`). Only the chosen
  text is stored. A matching rerun replays with `source="cache"`, and cached text is validated again.
  Script and retrieval outputs are never cached. Caches written by 0.6.0 are ignored, not deleted.
- `stamp=` adds a namespace; it does not bypass dataset fingerprinting. Custom backend names should identify the
  model revision. Uncached generation is not guaranteed identical across model/runtime versions.
- Delays come from each person's real reply gaps with stable jitter.
- Old-format cache rows are ignored, not deleted.

---

## Activity: personas that act

Full guide: [docs/activity-guide.md](docs/activity-guide.md).

### `RL_BEHAVIOR.md`

One fenced `rl-behavior` JSON block per environment (schema: [docs/rl-behavior.schema.json](docs/rl-behavior.schema.json)).
Example: [examples/hotel/RL_BEHAVIOR.md](examples/hotel/RL_BEHAVIOR.md). Create one with
`uv run rl-activity init --environment "Describe the actual product"`.

| Section | Author / generated | Contents |
|---|---|---|
| `version` | author | `1` |
| `environment` | author | The product's domain and purpose |
| `instructions` | author | General behavioral guidance (never execution authority) |
| `personas` | author | Existing application actor ids with preferences and voice |
| `actions` | author | Keyed by OpenAPI `operationId` (or `METHOD /path`): `enabled`, `weight`, `cooldown_s`, `max_per_episode`, optional persona list, `instructions`, human-readable `preconditions` |
| `activity` | author | `participation` (1.0), `max_per_tick` (1), `max_per_window` (20), `window_s` (3600), `max_context_chars` (24000) |
| `capabilities` | generated | Method/path, resolved input schema, contract hash, verification evidence, status, unsupported reason |
| `observations` | generated | Bounded outcome counts and suggested integration refinements from the journal |

New APIs appear as unverified candidates; removed APIs become disabled tombstones; schema or security changes
invalidate old verification. **The adapter enforces preconditions; the Markdown only documents them.**

### Adapter protocol (`EnvironmentAdapter`)

| Method | Responsibility |
|---|---|
| `openapi()` | Current OpenAPI 3.x document of real operations |
| `bindings()` | `{operation_id: Binding(contract_hash, evidence)}` from passing real integration checks |
| `observe(persona_id)` | Bounded, actor-visible `Snapshot(revision, persona, opportunities)` |
| `validate(persona_id, capability, arguments, revision)` | `None` if eligible, else a rejection reason |
| `execute(event)` | Revalidate and commit atomically with the idempotency receipt; return `ActionResult` |
| `activate(namespace, episode, generation)` | Persist the active generation; reject rewinds |

```python
Opportunity(
    id="review:booking-123",
    action="write_review",
    arguments={"path": {"booking_id": "booking-123"}, "body": {}},
    facts={"stay_experience": {"room": "clean", "breakfast": "limited choice"}},
    generate=("body.rating", "body.text"),  # the ONLY fields the model may fill
)
```

### Running the engine

```python
from rl_personas import ActivityEngine, ActivityStore, Behavior, ModelPlanner, OllamaBackend

store = ActivityStore("data/rl_activity.db")
engine = ActivityEngine(
    Behavior.load("RL_BEHAVIOR.md"),
    adapter,
    ModelPlanner(OllamaBackend("qwen2.5:3b")),
    store=store,
    namespace="hotel-simulation",
    episode="episode-42",
    seed=42,
)
engine.recover()  # replay pending receipts with their original IDs
engine.tick("environment-step-1")  # safe to repeat on retry
# or: engine.run(interval_s=30, max_ticks=100, stop=shutdown_event)
engine.reset(episode="episode-43")  # adopt a new episode
engine.close()
store.close()
```

### HTTP bridge for non-Python hosts

Pass `--bridge http://127.0.0.1:PORT` (or use `HttpEnvironmentAdapter`) and implement:

| Endpoint | Request | Response |
|---|---|---|
| `GET /rl/openapi` | — | OpenAPI document |
| `GET /rl/bindings` | — | `{operation_id: {contract_hash, evidence}}` |
| `POST /rl/observe` | `{persona_id}` | `{revision, persona, opportunities}` |
| `POST /rl/validate` | `{persona_id, capability, arguments, revision}` | `{rejection: null \| string}` |
| `POST /rl/execute` | full persisted event | `{committed, state, reason}` |
| `POST /rl/activate` | `{namespace, episode, generation}` | `{}` |

Route these to real domain handlers, never an arbitrary URL proxy. Bind to loopback.

### Correctness guarantees

- Journal reservations enforce budgets, cooldowns and limits across workers sharing a journal and namespace;
  clock rollback cannot reset them.
- Event ids derive from namespace, generation, tick and persona. A lost acknowledgement stays `pending` and blocks
  that persona until recovered with the same id.
- Exactly-once effects depend on the **host's** transaction and durable unique receipt.

Supported OpenAPI subset: 3.x; GET/POST/PUT/PATCH/DELETE; path/query parameters and JSON bodies; local `$ref`.
Multipart, recursive/external refs, unsupported keywords and required header/cookie parameters are marked
unsupported. Wrap them in a JSON operation in the host if needed.

---

## The `rl-activity` CLI

```bash
uv run rl-activity COMMAND [options]
```

| Command | What it does |
|---|---|
| `init` | Write a starter `RL_BEHAVIOR.md` (`--environment "…"`) |
| `sync` | Discover operations (`--openapi file` = discovery only; `--adapter` = bind verified operations) and update generated sections |
| `check` | CI gate: exit 1 if the inventory would change; never edits the file |
| `watch` | Poll API contracts and keep generated sections current (`--interval`) |
| `run` | Execute `--ticks` activity ticks with a real model; never silently falls back to scripts |
| `inspect` | Summarize the journal |
| `refine` | Evidence-based diagnostics from the latest journal events |

| Option | Default | Meaning |
|---|---|---|
| `--manifest` | `RL_BEHAVIOR.md` | Behavior contract path |
| `--openapi` | — | Exported OpenAPI JSON (sync/check without an adapter) |
| `--adapter` | — | `module:factory` returning an `EnvironmentAdapter` |
| `--bridge` | — | Loopback HTTP bridge URL |
| `--journal` | `rl_activity.db` | Activity journal path |
| `--namespace` / `--episode` / `--seed` | `default` / `1` / `0` | Episode identity |
| `--ticks` / `--interval` | `1` / `60` | Run length and spacing (seconds) |
| `--backend` | `ollama` | `ollama`, `openai-compatible`, `llamacpp` |
| `--model` / `--model-url` / `--model-path` | `qwen2.5:3b` / — / — | Model selection |
| `--reset` | off | Invalidate old work and start this episode |

---

## Shared safeguards for domain actions

| Primitive | Use |
|---|---|
| `choose_outcome(seed, event_id, revision, outcomes)` | Seeded, equal-probability choice, stable across retries of the same revision |
| `SemanticProposal.from_record(scope, record, fields=...)` | Decision identity from selected fields only (UTC-normalized); `.choose(...)`, `.require_change(next)` raises `UnchangedProposal` |
| `EventGuard` | Compare delivery revision and episode generation at commit |
| `next_timestamp(now, *tails)` | Always advance beyond stored thread tails (clock rollback safe) |
| `OutreachBudget(per_event, per_window).allowance(...)` | Cap outreach per event and per window |
| `participation_target(...)` | Bounded, seeded participant counts from comparable records |
| `GROUNDING_RULES` | Prompt rules; include them in any custom prompt |

```python
from datetime import UTC, datetime

from rl_personas import OutreachBudget, SemanticProposal

proposal = SemanticProposal.from_record(
    "appointment:family:provider",
    {"start": datetime(2030, 1, 1, 9, tzinfo=UTC), "minutes": 30, "updated_at": "ignored"},
    fields=("start", "minutes"),
)
outcome = proposal.choose(seed=0, outcomes=("accept", "reschedule"))
allowance = OutreachBudget(per_event=2, per_window=3).allowance(requested=12, event_sent=0, window_sent=2)  # → 1
```

These helpers do not write to your database; the adapter owns validation and the atomic transaction.

---

## Conformance checks

`rl_personas.conformance` ships executable checks to run against **real service hooks and isolated storage**:

| Check | Verifies |
|---|---|
| `check_activity_execution(adapter, event, assert_persisted)` | Commit, replay, stale revision, stale generation, nonexistent operation |
| `check_action_replays`, `check_rejected_action`, `check_superseded_delivery`, `check_clock_rollback`, `check_invalidated_delivery` | No-ops, equivalent inputs, retries, A → B → A, cancel/block/delete/reset, clock rollback |
| `check_activity` | Outreach caps, real participation, duplicate-delivery protection, premature disclosures |
| `check_conversation(adapter, turns)` | Live multi-turn replies are relevant, avoid forbidden terms, and used the model (no fallback) |

They use plain assertions; do not run them under `python -O`. Details: [docs/integration-guide.md](docs/integration-guide.md).

---

## What each environment must supply

| # | Item | Needed for |
|---|---|---|
| 1 | Realistic seeded database (people, conversations, messages, domain records) | Everything; persona quality tracks seed quality |
| 2 | `load_world(db) -> World` adapter with titles, teams, bios, handles and correct membership | Conversation |
| 3 | Post-message hook calling `respond_later` (or `on_message` + `observe`) | Conversation |
| 4 | One task script (`tasks/*.toml`) per graded task | Exact, gradable facts |
| 5 | `RL_BEHAVIOR.md` | Activity |
| 6 | OpenAPI document of real write operations | Activity |
| 7 | `EnvironmentAdapter` (or HTTP bridge) | Activity |
| 8 | Conformance and domain tests whose evidence feeds `bindings()` | Activity; release gate |
| 9 | An event inventory: each user action, data source, eligibility checks, result states, tests | Release gate ([behavioral contract](docs/behavioral-contract.md)) |

---

## Examples

| Example | Run | Shows |
|---|---|---|
| [`examples/slack_demo.py`](examples/slack_demo.py) | `uv run python examples/slack_demo.py` (`--offline` without a model) | Complete chat adapter over a local SQLite Slack-like app |
| [`examples/eval_replies.py`](examples/eval_replies.py) | `uv run python examples/eval_replies.py --out report.json` (`--offline`, `--model M`, `--judge M`, `--compare A B`) | Reply-quality report on a seeded chat world: 50 prompts, per-persona length gap, style match, distinct-2, fact rate, secret leaks, fallback rate, optional judge scores |
| [`examples/hotel_activity.py`](examples/hotel_activity.py) | `uv run python -m examples.hotel_activity --demo` | Booking, cancellation and review through real service handlers (scripted planner) |
| [`examples/hotel/RL_BEHAVIOR.md`](examples/hotel/RL_BEHAVIOR.md) | — | A complete behavior contract |
| [`examples/verify_activity_model.py`](examples/verify_activity_model.py) | `uv run python -m examples.verify_activity_model --model-url http://127.0.0.1:8080 --model MODEL` | Live-inference gate: four real model decisions, checked against persisted records |

---

## Project layout

```
rl_personas/
├── rl_personas/            # the library (see Module map)
├── tests/                  # pytest suite: routing, persona, knowledge, responder, lifecycle,
│                           #   isolation, guards, conformance, activity, activity bridge
├── examples/               # slack_demo, eval_replies, hotel_activity, verify_activity_model, hotel/RL_BEHAVIOR.md
├── docs/
│   ├── architecture.md     # diagrams and module/state ownership (+ architecture/*.svg)
│   ├── activity-guide.md   # activity engine, CLI, adapters, bridge
│   ├── integration-guide.md
│   ├── behavioral-contract.md
│   ├── activity-validation.md   # recorded validation run (0.5.0)
│   ├── rl-behavior.schema.json
│   └── *.excalidraw        # editable architecture drawings
├── AGENTS.md               # rules for anyone (human or agent) changing this repo
├── CHANGELOG.md
├── pyproject.toml          # metadata, extras, ruff/mypy/pytest config, wheel doc bundling
└── uv.lock
```

---

## Development, testing and releases

```bash
uv sync                                   # create .venv with dev tools
uv run pytest -q                          # test suite
uv run ruff check rl_personas tests examples
uv run ruff format --check .
uv run mypy                               # strict
uv run python examples/slack_demo.py --offline   # deterministic smoke demo, no model needed
uv run python examples/eval_replies.py --out before.json   # reply-quality report; rerun after a change and --compare
```

Release process:

1. Update code, tests, docs, **this README** and `CHANGELOG.md`.
2. Bump `version` in `pyproject.toml` and `__version__` in `rl_personas/__init__.py`.
3. Run all checks above; for generation/context/model changes, also run a live multi-turn model check.
4. `uv build` and confirm the wheel contains the bundled docs.
5. Copy the wheel into each environment's `vendor/`, update its pin and lockfile, reinstall, and run that
   environment's adapter tests against the installed copy.

---

## Documentation index

| Document | Read it when |
|---|---|
| [AGENTS.md](AGENTS.md) | Before changing anything in this repo |
| [docs/behavioral-contract.md](docs/behavioral-contract.md) | Before integrating or changing an adapter; observed failures and release gates |
| [docs/integration-guide.md](docs/integration-guide.md) | Writing an adapter and wiring conformance checks |
| [docs/activity-guide.md](docs/activity-guide.md) | Using `RL_BEHAVIOR.md`, the activity engine, CLI and HTTP bridge |
| [docs/architecture.md](docs/architecture.md) | Diagrams, reply flow, reset/concurrency and visibility details |
| [docs/activity-validation.md](docs/activity-validation.md) | Evidence from the recorded activity validation run |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each version |

---

## Guarantees and limitations

- In-process scheduler, not a durable job queue: delivery failures are logged, not retried; no cross-process
  exactly-once delivery for chat replies.
- Secret checking is literal and case-insensitive; paraphrased disclosures are not detected.
- Scripted facts make exact values available to a grader; they do not prevent every contradiction a small model
  might write.
- Profile citations are checked for validity, not for semantic support.
- The library is not an authentication layer: adapters must supply correct membership and visibility.
- Activity coverage is limited to the opportunities the adapter exposes; nothing is inferred or implemented
  automatically. Passing tests is not proof of conversational quality: inspect live multi-turn runs.

---

## Migrating from `rl_model`

| Before (≤ 0.5.0) | Now (0.6.0) |
|---|---|
| `from rl_model import ...` | `from rl_personas import ...` |
| `rl-model==0.5.0` | `rl-personas==0.6.0` |
| `vendor/rl_model-0.5.0-py3-none-any.whl` | `vendor/rl_personas-0.6.0-py3-none-any.whl` |
| `python -m rl_model.activity_cli` | `python -m rl_personas.activity_cli` (the `rl-activity` command is unchanged) |
| logger `rl_model` | logger `rl_personas` |

Behavior, API and cache formats are unchanged; existing caches and journals remain valid.

---

## Keeping this README current

This README is the authoritative description of the project's **architecture and infrastructure**. Any change to
modules, public APIs, pipelines, data stores, dependencies, extras, model backends, network policy, environment
variables, CLI commands/options, build or release process must update the relevant section here in the same
change. See [AGENTS.md](AGENTS.md).
