# Persona-driven activity for any RL environment

`rl_personas` 0.5 adds a domain-independent activity engine alongside the existing
chat `Responder`. A hotel, marketplace, support app, project tracker or other
environment supplies its own `RL_BEHAVIOR.md` and an adapter. The engine uses a
local language model to assess persona fit and generate allowed content, then
executes only current, enabled, verified application operations.

This is a reusable execution framework, not a trained universal agent. A Markdown
file cannot implement missing APIs, infer every business rule, or make an
unintegrated application work. Integrate and test the adapter once per environment.
Python hosts implement a protocol; other languages can expose the HTTP bridge.
Neither approach requires changing the shared engine for each domain.

## Quick start: run the isolated hotel example

From the project root:

```bash
uv sync
uv run python -m examples.hotel_activity --demo
```

This creates an in-memory SQLite hotel and commits three real service mutations:
Alice cancels her booking, Bob reviews a completed stay, and Cara books an available
room. The host advances its simulated clock, completes Cara's stay, and she reviews
it. The demo deliberately uses `source="script"`; it proves the adapter and
lifecycle, not language-model quality.

For actual local model decisions, first install your local model runtime/weights.
Then use a persistent **isolated** example database and journal:

```bash
export RL_HOTEL_DB=/tmp/rl-hotel-example.db
uv run rl-activity sync --manifest examples/hotel/RL_BEHAVIOR.md \
  --adapter examples.hotel_activity:create_adapter
uv run rl-activity run --manifest examples/hotel/RL_BEHAVIOR.md \
  --adapter examples.hotel_activity:create_adapter \
  --journal /tmp/rl-hotel-activity.db --episode hotel-1 --seed 7 \
  --backend ollama --model qwen2.5:3b --ticks 3 --interval 1
uv run rl-activity inspect --journal /tmp/rl-hotel-activity.db
```

`--backend openai-compatible --model MODEL --model-url http://127.0.0.1:8080`
uses a local OpenAI-compatible server. `--backend llamacpp --model-path /models/model.gguf`
uses in-process inference (install the `llamacpp` extra first). CLI execution checks
model availability and never silently falls back to scripts. Inspect `model_calls`,
`model_failures`, event `source` and committed application rows during validation.
The hotel adapter is a service-level example, not an existing hotel website.

For a repeatable live-inference gate, run:

```bash
uv run python -m examples.verify_activity_model \
  --model-url http://127.0.0.1:8080 --model YOUR_LOCAL_MODEL \
  --output /tmp/rl-activity-live.json
```

The helper requires four actual model-generated decisions across booking,
cancellation and two completed-stay reviews, then checks persisted records. For a
cached Gemma GGUF and installed `llama-completion`, `--gemma-gguf /models/gemma.gguf`
uses CPU-only inference without any listening socket. This option uses Gemma's
specific chat template and records the model-file SHA-256 in the report. It does
not change the package's default model.

## The repository convention

Use exactly one fenced `rl-behavior` **JSON** block in `RL_BEHAVIOR.md`. Ordinary
Markdown outside it explains domain choices. JSON avoids an additional YAML parser
and makes validation deterministic. `docs/rl-behavior.schema.json` documents the
format for editors. The loader validates runtime settings and input schemas.

```bash
uv run rl-activity init --environment "Describe the actual product"
```

Author these sections:

- `version`: currently `1`.
- `environment`: the product's domain and purpose.
- `instructions`: general behavioral guidance, never execution authority.
- `personas`: existing application actor IDs and their preferences/voice. The adapter
  supplies authoritative qualifications, needs and state; preferences are not proof
  of credentials or permission.
- `actions`: keyed by OpenAPI `operationId` (or `METHOD /path` when absent). Each rule
  has `enabled`, `weight`, `cooldown_s`, `max_per_episode`, optional persona-ID list,
  instructions and human-readable preconditions. **The adapter enforces preconditions.**
- `activity`: participation probability, `max_per_tick`, `max_per_window`, `window_s`,
  and `max_context_chars`. Defaults: 1.0, 1, 20, 3600, 24000 respectively.

Generated sections:

- `capabilities`: actual method/path, resolved input schema, API contract hash,
  adapter verification evidence, status and any unsupported reason.
- `observations`: bounded outcome counts and suggested integration refinements from
  the journal. It does not redefine personas, enable APIs, or change action budgets.

An action is executable only if all five gates pass: author-enabled, present in the
current OpenAPI document, supported input schema, matching synchronized contract hash,
and a matching adapter verification binding. New APIs are candidates, not silently
enabled behavior. Removed APIs are retained as tombstones, with execution disabled.
Changing a schema, response contract or security contract invalidates old verification.

## Automatic synchronization and refinement

```bash
# Discovery only; no application calls. Candidates remain unverified.
uv run rl-activity sync --openapi openapi.json

# Bind to a verified adapter; factory must perform/read real integration verification.
uv run rl-activity sync --adapter my_env.rl_adapter:create_adapter

# CI gate: exits 1 if the generated inventory would change; never edits the file.
uv run rl-activity check --adapter my_env.rl_adapter:create_adapter

# Poll API contracts and update generated sections; Ctrl-C stops.
uv run rl-activity watch --adapter my_env.rl_adapter:create_adapter \
  --journal data/rl_activity.db --interval 30

# Explicitly summarize up to the latest 1,000 journal events.
uv run rl-activity refine --journal data/rl_activity.db
```

Run `check` in your CI after exporting the current routes/schema and running adapter
checks. Run `watch` alongside development when continuous updates are wanted; it is
not installed as a permanent background service. The watcher atomically updates
generated inventory and observations while retaining authored rules and Markdown.
Avoid simultaneous editing of the JSON block while sync is writing it.

Refinement is evidence-based diagnostics, not unconstrained self-modification:
pending acknowledgements suggest receipt recovery; rejected operations suggest
rechecking eligibility/context and adding regressions. Automatically learning new
domain policies or increasing activity volume is not implemented.

Each episode pins its behavior contract. Restart with the same journal/configuration
to resume. Adopt behavioral changes with `run --reset --episode NEW_ID` or
`engine.reset(episode=..., behavior=Behavior.load(...))`. Observations alone do not
change episode identity. API removal/drift is still checked on every tick and again
before execution, even when the behavior snapshot has not been reloaded.

## Python adapter protocol

Implement the six methods in `EnvironmentAdapter`:

| Method | Responsibility |
| --- | --- |
| `openapi()` | Return current OpenAPI 3.x for actual application operations. |
| `bindings()` | Map operation IDs to `Binding(contract_hash, evidence)` from passing real service integration checks. |
| `observe(persona_id)` | Return a bounded, actor-visible `Snapshot` with revision, authoritative profile and actionable opportunities. |
| `validate(persona_id, capability, arguments, revision)` | Return `None` if eligible; otherwise a rejection reason. Check ownership, existence, current state and business rules. |
| `execute(event)` | Atomically revalidate and execute through real handlers, storing the action, generated content, and idempotency receipt together. |
| `activate(namespace, episode, generation)` | Persist the active generation, invalidating older work; reject attempts to rewind it. |

An opportunity is a real possibility derived from application state, for example:

```python
Opportunity(
    id="review:booking-123",
    action="write_review",
    arguments={"path": {"booking_id": "booking-123"}, "body": {}},
    facts={"stay_experience": {"room": "clean", "breakfast": "limited choice"}},
    generate=("body.rating", "body.text"),
)
```

Only `generate` paths may be filled by the model. Actor identity, booking IDs, dates
and other grounded inputs remain fixed unless the adapter explicitly permits
generation of those fields. The resulting complete arguments are schema-validated
and domain-validated. Keep actor IDs, permission flags and routing information out
of the generation allowance.

Native backends request schema-constrained output. The schema contains the actual
allowed generated keys, with no placeholder fields; when none are allowed, `fields`
must be an empty object. Custom backends may implement `complete_structured(...)`;
otherwise the planner requests JSON and validates it before execution. A backend
that rejects structured output causes a failed decision, never an unvalidated action.
See the [Ollama structured-output contract](https://ollama.com/blog/structured-outputs)
and [llama-cpp-python response-format documentation](https://llama-cpp-python.readthedocs.io/en/latest/).

The scheduler samples an eligible opportunity using seeded weights. The model then
assesses whether it fits the persona and either declines or supplies content. This
provides varied activity without letting the model invent new API names or endpoints.
It is not a search over arbitrary website affordances: coverage depends on the
opportunities your adapter exposes. Include every supported workflow you want active.

```python
from rl_personas import ActivityEngine, ActivityStore, Behavior, ModelPlanner, OllamaBackend

store = ActivityStore("data/rl_activity.db")
engine = ActivityEngine(
    Behavior.load("RL_BEHAVIOR.md"),
    adapter,
    ModelPlanner(OllamaBackend("qwen2.5:3b")),
    store=store, namespace="hotel-simulation", episode="episode-42", seed=42,
)
engine.recover()
engine.tick("environment-step-1")  # repeat this ID safely on retry
# Alternatively: engine.run(interval_s=30, max_ticks=100, stop=shutdown_event)
engine.close()
store.close()
```

The environment controls simulated time, lifecycle transitions and rewards. For a
booking site it completes a stay only after the simulated checkout date; only then
does `observe()` expose a review opportunity. Use current records as facts; previous
model prose is not evidence that a stay or action occurred.

## Non-Python hosts: HTTP bridge

Use `--bridge http://127.0.0.1:PORT` instead of `--adapter`. Implement these endpoints:

| Endpoint | Request | Response |
| --- | --- | --- |
| `GET /rl/openapi` | — | Actual OpenAPI document |
| `GET /rl/bindings` | — | `{operation_id: {contract_hash, evidence}}` |
| `POST /rl/observe` | `{persona_id}` | `{revision, persona, opportunities}` |
| `POST /rl/validate` | `{persona_id, capability, arguments, revision}` | `{rejection: null or string}` |
| `POST /rl/execute` | Full persisted event | `{committed: boolean, state: object, reason: string}` |
| `POST /rl/activate` | `{namespace, episode, generation}` | `{}` |

This bridge routes to the host's real domain handlers. Do not implement execute as
an arbitrary URL proxy. Event fields include `id`, `namespace`, `episode`,
`generation`, `persona`, `action`, `contract_hash`, `revision`, `arguments`,
`opportunity_id`, `reason`, `source`, `planner`, `tick`, and `created`.

An optional `RL_BRIDGE_TOKEN` becomes an authorization header and never enters the
model prompt or manifest. Bind the bridge to loopback and restrict it to the
simulation environment. Cookies/header credentials are supplied by the adapter,
not model-generated arguments.

## Correctness, restart and concurrency

- SQLite journal reservations enforce per-tick/window budgets, persona/action
  cooldowns and per-episode limits across workers using the same journal/namespace.
  Reservations count attempts, including rejected/pending work, to bound load.
- Clock rollback cannot reset budgets. Window usage survives an episode reset.
- Event IDs derive from namespace, episode generation, tick and persona. Supply
  stable tick IDs when several processes represent the same environment step.
- A lost execution acknowledgement remains `pending`; recover replays the same ID.
  Pending actors cannot reserve another action until the outcome is reconciled.
  If the API contract changed before recovery, the event stays pending for host
  receipt reconciliation instead of inventing success or retrying a new action.
- Exactly-once domain effects depend on the **host's transaction and durable unique
  receipt**, not just the library journal. Replays return the original receipt.
- Reset rejects old inference results and tells the adapter to invalidate old
  generations. Reset the application's own data separately. A commit already in
  progress may finish before reset returns. Keep adapter callbacks bounded.
- `close()` stops this engine and rejects its late inference results; it does not
  erase the journal or prevent a new process from recovering pending receipts.
- API contract hashes attest schemas plus declared security; behavior changes that
  preserve a schema still require adapter regression tests. An attestation is not
  independent proof if an adapter simply fabricates it.

## Validation gates

Use `rl_personas.conformance.check_activity_execution(adapter, event, assert_persisted)`
against fresh isolated fixtures. It checks commit, replay, stale revision, stale
generation and nonexistent operations. `assert_persisted` must query real records.
The hotel example runs these checks before advertising bindings.

Add domain tests for all permission/precondition failures, simultaneous changes,
cancellation, deletion, duplicate delivery, and lifecycle transitions. Inspect a
live multi-turn local-model run and require `source="model"`; a health check or
scripted demo is not language-model verification. Required schema values and valid
citations alone do not prove semantic grounding of generated reviews/messages.

## Offline operation and supported contracts

Core activity execution uses only Python's standard library. The model weights,
runtime, package wheels and optional semantic model must be available locally first.
HTTP model backends and the bridge default to loopback-only URLs; environment
proxies and redirects are disabled. Explicit `offline_only=False` in the Python API
allows intentional remote deployments; the CLI keeps its local-only policy.

For strict deployment verification, block network egress and run the live model
checks. Third-party runtimes and the host application have their own configuration;
the library cannot certify their entire network behavior.

Discovery supports OpenAPI 3.x, GET/POST/PUT/PATCH/DELETE, path/query inputs and JSON
bodies, with local `$ref` resolution. The built-in fail-closed schema subset supports
ordinary objects, arrays, scalar types, enums, bounds, patterns, common formats and
combinators. Multipart uploads, recursive/external refs, unsupported validation
keywords and required header/cookie parameters are marked unsupported. Provide a
JSON wrapper operation in the host when such an action is needed. No missing
feature is inferred or implemented automatically.
