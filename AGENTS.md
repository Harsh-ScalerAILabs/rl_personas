# Working on rl_personas

Before changing behavior or integrating this library with an RL environment, read
[docs/behavioral-contract.md](docs/behavioral-contract.md). It records observed
failures, their causes, responsibility boundaries and required regression gates.

- Fix reusable behavior in this package; keep application mutations in the adapter.
- Follow `docs/integration-guide.md` for new adapters. Use the shared guard primitives
  and run `rl_personas.conformance` through real service hooks against isolated storage.
  Document unsupported events; importing the wheel alone does not enforce domain rules.
- Treat source profiles and committed state as truth. Style samples and prior model
  replies are not new facts. Do not solve open-ended chat by growing phrase lists.
- Use seeded, event-and-revision-based choices for stochastic actions. Check state
  again before committing; commit the action and its explanation atomically.
- Test exact reported failures plus meaningful variants, stale events, reset and
  clock rollback. For model behavior, inspect a live multi-turn run and prove the
  configured model generated the answers. Do not equate test counts with quality.
- Run `uv run pytest -q`, `uv run ruff check rl_personas tests examples` and `uv run mypy`
  for core changes. When updating an environment's vendored wheel, verify its actual
  installed artifact and the adapter's focused tests.
- Update the behavioral contract for a new failure class, and the changelog when
  public behavior changes. Preserve user data and unrelated worktree changes.

## README must reflect architecture and infrastructure

`README.md` is the authoritative, detailed description of this project. **Any change
to architecture or infrastructure must update the README in the same change**; a
change that leaves the README stale is incomplete and must not be merged.

This includes, at minimum:

- **Architecture:** adding, removing, renaming or re-scoping modules; changes to the
  conversation or activity pipelines, routing, policy, knowledge, caching, delivery,
  lifecycle/state, adapter protocols, the HTTP bridge or the `RL_BEHAVIOR.md` format;
  any public API (exports, constructor options, methods, data types, defaults).
- **Infrastructure:** Python version, build backend, dependencies and extras, model
  backends and their defaults, network/offline policy, files written (caches,
  journals), environment variables, CLI commands and options, the console script,
  wheel contents, and the build, vendoring or release process.

Update the matching README sections (Architecture diagrams and module map,
Infrastructure and requirements, reference tables, CLI, Project layout, Development
and releases), keep `docs/architecture.md` consistent with it, and record the change
in `CHANGELOG.md`. Reviewers should reject architecture or infrastructure diffs that
do not touch the README.
