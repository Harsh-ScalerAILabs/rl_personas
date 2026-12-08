# Activity engine validation — 2026-12-04

> Recorded for 0.5.0, when the package was named `rl_model`; commands below use that name.

Version: **0.5.0**. Tests exercised isolated storage, not a live user's environment.

## Automated checks

- `uv run pytest -q`: **136 passed**.
- `uv run ruff check rl_model tests examples`: passed.
- `uv run mypy`: passed, 44 source files.
- `rl-activity check` against the hotel manifest and verified adapter: current.
- Built wheel installed in a fresh isolated environment: imports, structured-output
  backends, bundled guides/schema and real-handler conformance passed.
- Installed CLI `init`, `sync` and `check`: passed.

Regression coverage includes removed/changed APIs, unsupported schemas, unauthorized
model fields, malformed model decisions, persona ownership, completed-stay eligibility,
duplicate events, concurrent workers, pending acknowledgements, restart recovery,
reset/close during inference, stale state, clock rollback, quotas and local transport.
A separate support-ticket service test exercises the same engine via all six HTTP
bridge request/response shapes. Its transport is simulated; the service writes SQLite.

## Actual local-model execution

The [recorded run](../examples/hotel/live-validation.json) used
`gemma-3-12b-it-Q4_K_M.gguf` through `llama-completion` on CPU. It made **four actual
inference calls**, with **zero model failures and no scripted/retrieval fallback**.
The model file was already local; the verification path uses no inference server
or hosted provider. Total elapsed time was **242.5 seconds**, including a fresh
CLI/model process per call; this is not a persistent-server throughput benchmark.

Model SHA-256:
`15b8fd9d8672cd4240c178c217ca781409291f34e353d2e913b29c7602ceb3ff`.

Verified committed results:

1. Alice cancelled her existing reservation because her simulated work trip was cancelled.
2. Bob reviewed his completed stay, mentioning the spacious room, quick check-in and limited breakfast choice.
3. Cara booked the available economy room within her authoritative budget.
4. After the host advanced its simulated clock and completed Cara's stay, she reviewed its quiet room, quick check-in and cleanliness.

The live run exposed an output-format failure before schema-constrained generation
was added. The executor rejected that extra-field decision without cancelling the
booking. The corrected run above passed, and a regression test preserves that gate.

## Scope

The package's default remains `qwen2.5:3b` via Ollama. That model was not installed
and was **not** the model used in this live check. The native backend request shapes
are tested; runtime compatibility must be checked with the chosen local server.

These results verify the library and supplied fixtures, not every application or
possible utterance. New environments require real handler bindings, authoritative
opportunities, transaction/receipt guarantees and their own integration/model checks.
Automatic refinement currently produces outcome diagnostics and suggestions; it
does not invent new APIs or autonomously rewrite authored behavior policies.
