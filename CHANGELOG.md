# Changelog

## Unreleased

Reply quality. Three `Responder` defaults changed: `temperature` 0.0 → 0.6, `history_limit` 20 → 10, and the new
`candidates` option defaults to 3 (up to four model calls per uncached reply; pass `candidates=1` for one).
Pass the old values to keep the old behavior.

- Past exchanges are conversation examples: the 2–3 seeded (message, reply) pairs most like the incoming message
  are inserted as user/assistant turns before the final user message, closest match last, ties to the earlier
  pair. Greetings and unrelated pairs get none. The voice-sample list is cut to three when examples are present.
- Sampling at temperature 0.6 with the seed still derived from `(episode seed, message id, persona)`.
- The transcript labels the persona's own messages `You (name):`; that label is stripped from model output.
- Best-of-N: `candidates` seeded completions are scored in pure Python (usual length, asked facts stated,
  overlap with the persona's last five replies, redaction to the refusal) and the best is kept; ties go to the
  lower index. Only the chosen text is cached.
- A reply missing an asked fact gets one retry whose system prompt ends `Your reply must include exactly: …`.
  The append by `ensure_facts` remains the last resort.
- System prompt reordered: identity and location, hard rules, bio/profile/memories/experts, style, voice
  examples, then the facts to state and `never_share` last. `GROUNDING_RULES` is shorter (896 → 750 characters)
  with every rule kept; custom prompts that embed it pick up the new wording.
- `KnowledgeBase.recall` re-orders the top 30 visible BM25 hits by an equal mix of BM25 and meaning when the
  similarity is `Semantic`. Visibility is applied before re-ordering.
- The no-model fallback builds its greeting and generic lines from the persona's style: their opener, casing,
  exclamation habit and emoji. The greeting reply is no longer one shared string.
- `CACHE_VERSION` is 4: replies cached by 0.6.0 are ignored (not deleted) and regenerated.
- Added `examples/eval_replies.py`, a reply-quality harness with a JSON report and optional `--judge` model.
- README recommends `qwen2.5:3b` for CI and `qwen2.5:7b-instruct`, `qwen3:8b` or `llama3.1:8b` for natural
  conversation.

## 0.6.0 — 2026-12-07

- **Renamed the project from `rl_model` to `rl_personas`.** The import package is now `rl_personas`, the distribution is `rl-personas`, the wheel is `rl_personas-0.6.0-py3-none-any.whl`, and bundled docs live under `rl_personas/`. Replace `from rl_model import ...` with `from rl_personas import ...` and update vendored wheel paths and lockfiles in each environment.
- The logger and worker-thread prefix are now `rl_personas`; update any logging configuration that targeted `rl_model`.
- No behavior, API or cache-format changes: existing reply/profile caches and activity journals remain valid. The `rl-activity` command is unchanged.
- Rewrote the README as the complete reference for architecture, integration, configuration and infrastructure, and required that architecture or infrastructure changes update it.

## 0.5.0 — 2026-12-04

- Added the domain-independent `ActivityEngine`, `ModelPlanner`, durable SQLite journal, seeded scheduling, quotas, cooldowns, lifecycle generations, reset and receipt recovery.
- Added schema-constrained activity decisions to native model backends; validated a four-action local Gemma run without fallback after catching and rejecting an extra-field cancellation decision.
- Added the versioned `RL_BEHAVIOR.md` convention, fail-closed action input validation, OpenAPI discovery, verified adapter bindings, capability drift detection and preserved removed-operation records.
- Added `rl-activity` commands for initialization, synchronization, CI checks, continuous watching, model-driven execution, inspection and evidence-based refinement diagnostics.
- Added Python adapter and local HTTP bridge protocols; model-generated values are restricted to explicitly allowed fields on grounded opportunities.
- Added an isolated SQLite hotel example with real booking/cancellation/review handlers, elapsed-stay lifecycle, verification checks and a clearly labelled scripted demo.
- Added reusable activity execution conformance checks and regression coverage for model output, ownership, unsupported APIs, state changes, reset, budget rollback and lost acknowledgements.
- HTTP model backends now default to loopback-only endpoints, ignore environment proxies and reject redirects. Intentional remote Python integrations must pass `offline_only=False`.
- Included the activity guide and behavior JSON schema in the wheel; existing chat `Responder` remains supported.

## 0.4.0 — 2026-12-03

- Added `SemanticProposal`: explicit decision fields, UTC normalization, immutable snapshots, unchanged-input rejection, and choices independent of save metadata.
- Added `EventGuard`, `next_timestamp`, `OutreachBudget`, and `participation_target` for reusable delivery, ordering and activity limits.
- Applied shared grounding instructions to the default prompt; exported them for custom domain prompts.
- Shipped `rl_model.conformance` with executable adapter checks for no-ops, equivalent inputs, retries, A → B → A, cancellation/block/delete/reset, superseded work, invalid input, clock rollback, cross-event outreach caps, initial disclosure and live conversation evidence.
- Bundled the current behavioral contract and integration guide in the wheel. Care now consumes these helpers and executes the shipped checks against isolated real mutations and database reads.
- Preserved the existing Care slot-key serialization and population revision when moving them to shared code, avoiding a release-induced reroll.

## 0.3.2 — 2026-12-03

- Export `choose_outcome`: seeded, equal-probability choices keyed by event ID and revision, stable on retries.
- Add a cross-environment behavioral contract and agent guidance covering observed Care failures,
  authoritative state, bounded context, model verification and regression ownership.

## 0.3.1 — 2026-12-03

- Unmatched retrieval no longer copies arbitrary short style samples as replies.
- Greetings bypass historical exchanges, including contaminated greeting/answer pairs.
- Generic fallback asks for clarification instead of implying agreement or action.

## 0.3.0 — 2026-12-02

The public `Responder` integration stays the same. Task state, rule planning, context capture, generation and
delivery now live in separate modules, with updated architecture diagrams and an offline integration demo.

- Reset replaces episode state, cancels queued work/timers, and discards stale model results and callbacks.
  Waiting turns yield worker slots after cancellation. Close is idempotent and safe during generation.
- Duplicate incoming message IDs are processed at most once per episode. Turns are serialized within an episode
  so concurrent requests cannot exceed reply limits or race clarification state.
- Every reply source receives output validation, including direct scripts and cache hits. Script wording stays
  intact unless it contains a configured secret. Required facts are inserted exactly; configured secrets win.
- Profiles read only seed messages and use a deterministic world-derived profiling seed. They are cached by
  full snapshot identity, backend name and profile version. Malformed evidence is ignored safely.
- Reply cache keys include complete prompt contents, world identity and generation parameters. A custom `stamp`
  namespaces entries instead of overriding dataset identity. Old cache entries remain on disk but are not reused.
- Explicit membership restricts mentions as well as relevance routing. Channels without members are public;
  DMs/groups without members are inaccessible. Context filters external history by conversation and thread.
- Empty model output falls back to retrieval. Zero requested memories returns no recalled messages.

Behavior changes to account for when upgrading: duplicate event IDs no longer generate repeated replies;
`reply_as` respects silence, limits and membership; empty-member public channels can be recalled by every
persona; live messages do not become reusable profile facts; model-backed cached profiles are loaded lazily
when the selected backend is known. Call `learn()` to prepare profiles before reading dossiers.

Known limits: this is an in-process scheduler, not a durable queue. Running model calls are not forcibly
terminated; their results are ignored after reset/close. Callbacks already running finish before reset returns.
Use one responder per independently running environment episode, reset external storage separately, and keep
callback work short. Secret matching is literal and evidence citations are structurally checked, not fact-checked.
