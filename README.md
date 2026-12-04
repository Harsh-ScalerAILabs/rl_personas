# rl_model

**New in 0.5: persona-driven activity across RL environments.** Add an
`RL_BEHAVIOR.md` capability contract and connect a Python adapter or local HTTP
bridge. The engine schedules verified application actions, uses a local model to
assess persona fit and generate content, and journals execution for replay/recovery.
OpenAPI synchronization keeps the supported API inventory current. See the
[activity integration guide](docs/activity-guide.md) and
[hotel example](examples/hotel/RL_BEHAVIOR.md) for bookings, cancellations and reviews.
The [validation record](docs/activity-validation.md) includes the automated checks
and an actual local-model booking/cancellation/review run.

```bash
uv run python -m examples.hotel_activity --demo  # isolated service demo; scripted planner
uv run rl-activity --help                      # init / sync / check / watch / run / inspect / refine
```

Each environment must implement and verify its actual actions; the Markdown file
does not create missing APIs. The existing chat API below remains available.

Simulated people for any chat-style RL environment (Slack, Teams, Discord, support inbox) whose data lives in
SQLite. You hand it your seeded users, channels and messages; when the agent sends a message, the right people
answer it, in their own voice, at a human pace:

| Message or event | What happens |
|---|---|
| a DM to Priya | Priya answers, lowercase and terse like her seeded messages, ~1 min later |
| `@meera what's the Q4 budget?` in #general | Meera answers with the scripted fact `$1.2M`, every run |
| `lunch was great` in #general | nobody answers: chatter is ignored |
| `is the deploy pipeline blocked?` in #general | Priya answers: deploys are what she talks about |
| a reply in Meera's thread | Meera answers in the thread |
| a DM to Raj, who is out this task | one out-of-office reply pointing to @meera, then silence |
| a candidate reply contains a configured secret | final validation replaces it with a refusal |

It runs fully offline. Replies come from a local model (Ollama, llama.cpp, or any local OpenAI-compatible server);
with no model at all, each person answers from their own past messages, so the environment never goes quiet.
The core package uses only the standard library.

## How it decides

For a visual walkthrough and the module structure, see the
[architecture guide](docs/architecture.md) and [editable Excalidraw drawing](docs/rl_model-redesigned.excalidraw).

```
agent message ─▶ route      who answers? DM → the other person · @mention → them · thread → its starter
                             · channel → only a question about someone's work or scripted facts
              ─▶ script     task rules first: out-of-office, clarifying question, reply limits
              ─▶ cache      seen this exact conversation before? replay the reply (repeatable episodes)
              ─▶ model      prompt = persona (role, voice, sample messages) + facts + recent history
              ─▶ fallback   no model / model error → the persona's closest past answer
              ─▶ finish     clean model/retrieval text and match the person's voice;
                             validate every source, including scripted and cached replies
              ─▶ Reply(persona_id, conversation_id, thread_id, text, delay_s, source)
```

## Quick start

### 1. Install

Same pattern as rl_search: commit the wheel into the app so Docker and CI builds need no GitHub access.

```bash
cd ~/Desktop/rl_model && uv build            # dist/rl_model-0.5.0-py3-none-any.whl
cp dist/rl_model-0.5.0-py3-none-any.whl <your-env>/backend/vendor/
```

```toml
# backend/pyproject.toml
dependencies = ["rl-model==0.5.0"]

[tool.uv.sources]
rl-model = { path = "vendor/rl_model-0.5.0-py3-none-any.whl" }
```

### 2. Install a local model (once per machine)

```bash
brew install ollama        # Linux: curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
ollama pull qwen2.5:3b     # ~2 GB, fast even on CPU; qwen2.5:7b for richer replies
```

Without a model, only limited scripted/retrieval behavior is available; this is not equivalent to open-ended conversation. The responder logs a warning. Call
`responder.refresh_backend()` after starting the model.

Other backends, all local:

```python
from rl_model import LlamaCppBackend, OllamaBackend, OpenAICompatibleBackend

OllamaBackend("qwen2.5:7b")
LlamaCppBackend("/models/qwen2.5-3b-instruct-q4_k_m.gguf")  # in-process; pip install rl-model[llamacpp]
OpenAICompatibleBackend("qwen2.5-3b", "http://127.0.0.1:8080")  # llama-server, LM Studio, vLLM
```

### 3. Map your rows to a World

One function, like rl_search's `load_catalog`. [`examples/slack_demo.py`](examples/slack_demo.py) is a complete
Slack adapter.

```python
from rl_model import Conversation, Message, Person, World

def load_world(db) -> World:
    return World(
        people=[Person(id, name, handle=handle, title=title, team=team, is_bot=bool(bot)) for ... in db.execute(...)],
        conversations=[Conversation(id, "dm" | "group" | "channel", name, members=(...), topic=topic) for ...],
        messages=[Message(id, channel_id, user_id, text, ts, thread_id) for ...],  # the seeded history
        organization="Acme Corp",
    )
```

| Field | Put here |
|---|---|
| `Person.handle` | what people type after `@`; `<@U123>` ids and unique first names work too |
| `Person.title`, `team`, `bio` | who they are; the model speaks as them, routing uses them |
| `Person.is_bot` | bots never get a voice |
| `Conversation.members` | person ids; empty means a public channel anyone may answer in |
| `Message.thread_id` | the root message's id for thread replies, else `None` |
| `World.messages` | the seed; each person's voice, topics, reply speed and past answers are learned from it (latest 500 each) |

### 4. Create one responder and call it from your "post message" endpoint

```python
from rl_model import Responder

responder = Responder(
    lambda: load_world(db),
    agent_ids={"U_AGENT"},  # the user(s) the RL agent plays
    history=lambda conv, thread, n: fetch_history(db, conv, thread, n),  # optional: live history from your DB
    cache="data/rl_model.db",  # replies replayed across runs; git-ignore it
)


@app.post("/api/chat.postMessage")
def post_message(body):
    message = save_message(body)  # your existing code
    responder.respond_later(message, post=save_reply, typing=show_typing)  # replies arrive like a person's
    return message
```

`respond_later` generates in the background and calls `post(reply)` after each `reply.delay_s` (and
`typing(reply)` a few seconds before). `post` should store the reply with your own code and may return the stored
`Message`. For a synchronous environment, `responder.on_message(message)` returns the replies directly.

Return the stored `Message` from `post`, or call `responder.observe(stored_message)` after synchronous posting,
so the responder learns from its own replies. The background future completes after generation and scheduling;
it does not wait for delivery. Keep callbacks short and do not wait for another responder worker inside them.

Episode lifecycle:

```python
responder.reset(script=Script.load("tasks/release_date.toml"), seed=episode_seed)  # per task / episode
responder.close()  # on shutdown
```

`reset()` cancels pending jobs and timers, replaces task state, and rejects old inference results or callbacks.
Reset your environment database separately. Repeated message IDs are processed at most once per episode;
reset allows those IDs to be replayed. Use `reset(script=..., seed=...)` for task changes rather than mutating
configuration during active requests. Turns within an episode are serialized to keep clarification and reply
limits consistent; reset does not wait for a running model call to finish.

## What personas know: gathered from the seed

Each persona builds knowledge from the seeded data, and keeps learning from what is said during an episode.

| Layer | Built from | Used for |
|---|---|---|
| **Memory** | every message they wrote or could see: their DMs and groups, channels they are in | recall at reply time: the 6 most relevant memories go into the prompt |
| **Knowledge boundaries** | channel membership | Meera can't recall #eng if she isn't in #eng: information asymmetry for hard tasks |
| **Statements** | their own messages with dates, owners, numbers, statuses, decisions | the profile's facts |
| **Collaborators** | who answers whom | the profile; relationships |
| **Expertise** | each person's distinctive topics, title, team, responsibilities | "not sure, @priya would know" instead of a made-up answer |
| **Profile** | the model reads their messages once and writes summary, responsibilities, projects, facts, opinions, relationships | the "who you are" part of every reply prompt |

Model profiles use **only seeded messages**, even when learned after the episode has started. Facts must cite
valid source-message numbers; invalid citations are dropped. Citation validity does not prove that the source
supports the generated claim. Profiles are cached by the complete world fingerprint, backend name and profile
version. Live messages are available through recall, but never enter reusable profiles. Without a model, the
profile is built from seed data alone.

Explicit conversation membership applies to both routing and recall. A channel with no members is public;
a DM or group with missing members is inaccessible. External history is filtered to the requested conversation
and thread before it enters the model prompt.

```python
responder.learn()  # profile everyone now (else each persona is profiled before its first reply)
print(responder.dossier("U1"))  # what Priya knows: summary, facts, projects, who she works with, what she can see
responder.knowledge.recall("U1", "schema migration")  # the messages Priya remembers about it
```

Without a model, replies still use the knowledge: an answer they gave to a similar question, else something
relevant they said, else a pointer to the colleague who owns the topic.

## Task scripts: facts the grader can rely on

A small model invents things. For RL, the task-relevant ones must not be invented, so each task can script what
people know and how they behave. Facts asked about are guaranteed to appear verbatim in the reply.
Configured secret strings take precedence over conflicting facts: the response becomes a refusal. This is
literal, case-insensitive string checking, not a general check for paraphrased disclosures or factual truth.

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

Other role options: `only_if_asked` (answers DMs and @mentions only), `silent`, `max_replies` (per episode).
A fact's keywords default to the words of its key (`release_date` → `release`, `date`).

## Repeatable episodes

* Temperature 0 and a seed derived from `(seed, message id, persona)`.
* Model replies are cached by the full world fingerprint, prompt contents, role/style, backend name, model seed,
  temperature, token limit and cache version. A matching re-run replays text with `source="cache"`; cached text
  is validated again. Scripts and retrieval results are not stored in the reply cache.
* `stamp=` adds a cache namespace; it does not bypass dataset fingerprinting. Custom backend names should identify
  the model revision/configuration. Uncached generation is not guaranteed identical across model/runtime versions.
* Delays come from each person's real reply gaps, with stable jitter. `time_scale=0` posts instantly (tests,
  fast rollouts); `1.0` is human pace.
* `Reply.source` (`model` / `cache` / `retrieval` / `script`) tells you where every reply came from.

## Meaning-based matching (optional)

With `numpy`, `tokenizers`, `safetensors` and the `rl-search-model` wheel installed, routing and fallback use
rl_search's model, so "notebook" matches someone who talks about "laptops". Without them, matching is by shared
words.

## Hardware

| Model | RAM | Reply time (Apple M-series) | Use |
|---|---|---|---|
| none | — | ~1 ms | CI, or machines without a model |
| `qwen2.5:3b` | ~3 GB | ~1 s | default; fine on CPU in Docker |
| `qwen2.5:7b` | ~6 GB | 1–3 s | more natural replies |
| `qwen2.5:14b` | ~10 GB | 2–5 s | best voice on a 24 GB Mac |

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run python examples/slack_demo.py
uv run python examples/slack_demo.py --offline  # deterministic smoke demo; no model server required
```

## Folder map

| Start here | Responsibility |
|---|---|
| `rl_model/engine.py` | Public `Responder` API, setup and episode coordination |
| `rl_model/episode.py` | Task-local history, counters, deduplication and cancellation |
| `rl_model/router.py`, `policy.py` | Who replies and which task rules apply |
| `rl_model/context.py` | Capture permitted context for one reply |
| `rl_model/generation.py`, `backends.py`, `fallback.py` | Cache, local model and retrieval paths |
| `rl_model/finish.py` | Voice cleanup and shared output validation |
| `rl_model/delivery.py` | Background work and timer lifecycle |
| `rl_model/persona.py`, `knowledge.py`, `profiler.py` | Seed-derived people, memory and profiles |
| `examples/slack_demo.py` | Complete adapter with a local SQLite chat environment |
| `tests/test_lifecycle.py`, `test_isolation.py` | Reset, concurrency, privacy and cache regressions |
| `docs/architecture.md` | Diagrams, contracts and remaining limitations |

See [CHANGELOG.md](CHANGELOG.md) for the changes in 0.4.0.


## Behavior requirements for every environment

Read [the behavioral contract](docs/behavioral-contract.md) before integrating or
changing an adapter. It records the Care incidents, their root causes, shared
prevention rules and separate plumbing, meaning, action-state and live-model gates.
The wheel also includes this document as `rl_model/BEHAVIORAL_CONTRACT.md`, so the
requirements travel with vendored installations instead of staying only in this checkout.

For stochastic actions, use the shared policy primitive:

```python
from rl_model import choose_outcome

action = choose_outcome(
    seed=episode_seed, event_id=event.id, revision=event.revision,
    outcomes=("accept", "reschedule"),
)
```

This chooses with equal probability and preserves the choice on retries of the
same event revision. The adapter still owns validation, atomic state/reply writes,
reset guards and stale-event rejection. New revisions can receive a different
choice; this does not force alternating outcomes.


## Reusable adapter safeguards (0.4.0)

See [the integration guide](docs/integration-guide.md) for the mandatory adapter
checks and the division between shared policy and application-owned transactions.
The wheel includes both that guide and `BEHAVIORAL_CONTRACT.md`.

```python
from datetime import UTC, datetime
from rl_model import SemanticProposal, OutreachBudget, next_timestamp

proposal = SemanticProposal.from_record(
    "appointment:family:provider",
    {"start": datetime(2030, 1, 1, 9, tzinfo=UTC), "minutes": 30,
     "updated_at": "transport metadata is deliberately excluded"},
    fields=("start", "minutes"),
)
outcome = proposal.choose(seed=0, outcomes=("accept", "reschedule"))
# On resubmit: previous_proposal.require_change(proposal), BEFORE mutating or queuing.
allowance = OutreachBudget(per_event=2, per_window=3).allowance(
    requested=12, event_sent=0, window_sent=2,
)  # 1 initial inquiry, not 12
```

`EventGuard` compares delivery revisions and episode generations at commit;
`next_timestamp` advances beyond actual stored tails; `participation_target` varies
participant counts within supplied limits. The adapter supplies validated facts,
eligibility and persisted usage, and owns the atomic transaction. These helpers
are not autonomous database writers or a universal calendar implementation.
