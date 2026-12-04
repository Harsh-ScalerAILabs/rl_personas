# Working on rl_model

Before changing behavior or integrating this library with an RL environment, read
[docs/behavioral-contract.md](docs/behavioral-contract.md). It records observed
failures, their causes, responsibility boundaries and required regression gates.

- Fix reusable behavior in this package; keep application mutations in the adapter.
- Follow `docs/integration-guide.md` for new adapters. Use the shared guard primitives
  and run `rl_model.conformance` through real service hooks against isolated storage.
  Document unsupported events; importing the wheel alone does not enforce domain rules.
- Treat source profiles and committed state as truth. Style samples and prior model
  replies are not new facts. Do not solve open-ended chat by growing phrase lists.
- Use seeded, event-and-revision-based choices for stochastic actions. Check state
  again before committing; commit the action and its explanation atomically.
- Test exact reported failures plus meaningful variants, stale events, reset and
  clock rollback. For model behavior, inspect a live multi-turn run and prove the
  configured model generated the answers. Do not equate test counts with quality.
- Run `uv run pytest -q`, `uv run ruff check rl_model tests examples` and `uv run mypy`
  for core changes. When updating an environment's vendored wheel, verify its actual
  installed artifact and the adapter's focused tests.
- Update the behavioral contract for a new failure class, and the changelog when
  public behavior changes. Preserve user data and unrelated worktree changes.
