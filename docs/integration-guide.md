# Integrating rl_personas 0.6.0

For the generalized `RL_BEHAVIOR.md` activity engine, capability synchronization,
Python/HTTP adapters, scheduling and recovery, start with [activity-guide.md](activity-guide.md).
The responsibilities and regression gates below also apply to activity adapters.

The wheel includes this guide, `BEHAVIORAL_CONTRACT.md`, and executable checks in
`rl_personas.conformance`. Importing the package does not register handlers in your app.
An adapter owns its database and must connect the primitives below to its real events.

## Map domain responsibilities first

Record an event inventory beside the adapter: each user action, authoritative data
source, eligibility checks, result states, after-commit hook, and regression test.
Include non-chat events (applications, invitations, approvals, edits and cancellations).
Explicitly mark unsupported events. Never infer successful actions from fluent text.

| Shared primitive | Adapter supplies and persists |
| --- | --- |
| `SemanticProposal` | Stable participant scope, explicitly selected decision fields, parsed units/datetimes |
| `EventGuard` | Request revision, episode generation, current eligibility after re-reading state |
| `next_timestamp` | Current clock, actual indexed thread tail, cached conversation tail |
| `OutreachBudget` | Per-event/account caps and persisted usage within a defined window |
| `participation_target` | Bounded comparable counts and eligible candidate count |
| `GROUNDING_RULES` | Authoritative profile/context, computed domain assessments, current question |

`SemanticProposal.from_record(scope, record, fields=(...))` freezes only the selected
facts. Aware datetimes normalize to UTC; naive datetimes are rejected. Parse user
time-zone strings and numeric units before creating proposals. `previous.require_change(next)`
raises `UnchangedProposal` for equivalent input; handle it before changing status,
timestamps, or queueing work. Do not include updated_at, a fresh request ID, or
irrelevant notes in these fields. Schema/order changes to the selected fields change
the key and require an explicit episode migration decision.

Use transport revision and generation separately with `EventGuard.allows`. Check it
again at commit, together with ownership, cancellation, blocking, expiry and existence.
Persist the decision, domain transition, response and unread metadata in one transaction.
Use an event-revision response ID/unique constraint to prevent duplicate delivery.
Guard helpers do not provide database locking or replace compare-and-swap updates.

Read outreach usage and commit new inquiries in one transaction. Participant counts
and message counts are independent. Never run a message-per-participant loop without
an outreach allowance. Initial messages contain only a relevant inquiry; personal
details and negotiation require user engagement. Do not generate personal facts to
make participants different. A missing or unchecked attribute remains unknown.

The default responder includes `GROUNDING_RULES`; custom prompts must include it too.
Domain code computes calendar/eligibility assessments. The model explains them.
Prompt instructions are not proof against all hallucinations: test meaningful follow-ups,
topic changes, qualification strength and prohibited claims against the active model.

## Run the shipped action checks

Implement the `ActionAdapter` protocol using an isolated fixture database:

- `propose(variant)`: call the actual API/service mutation. Variants are original,
  equivalent (such as another timezone spelling), metadata-only, different, invalid.
  Swallow only the documented validation rejection for invalid/unchanged proposals;
  other errors fail the test. Keep the same participant throughout each fixture.
- `flush()`: wait for captured after-commit jobs and replay them on subsequent calls.
  Do not directly insert expected results into the database.
- `invalidate(reason)`: cancel, block, delete or reset while delivery is queued.
- `observe()`: return `ActionObservation` from committed domain state and result messages.
  Derive the decision from the persisted result, not the expected answer. Include only
  generated action replies in message IDs/timestamps, ordered chronologically.
- `rollback_clock()`: install a persisted message tail newer than the clock and cached
  metadata; return its epoch timestamp.

Use a fresh fixture for EACH check and each invalidation reason. Exercise each outcome
through the policy (for example select a reproducible seed), rather than mocking the
action function under test.

```python
from rl_personas.conformance import (
    check_action_replays, check_invalidated_delivery, check_clock_rollback,
    check_rejected_action, check_superseded_delivery,
)

# Replace these names with your actual domain statuses.
states = {"accept": "CONFIRMED", "reschedule": "PENDING"}
# Each new_adapter() allocates isolated storage and real service hooks.
check_action_replays(new_adapter(), states)
check_clock_rollback(new_adapter(), states)
check_rejected_action(new_adapter())
check_superseded_delivery(new_adapter(), states)
for reason in ("cancel", "block", "delete", "reset"):
    check_invalidated_delivery(new_adapter(), reason)
```

Care's concrete implementation is `backend/tests/test_rl_model_contract.py` in
`rl_care`. Its suite covers both accept and reschedule results. This is a reference
for connecting hooks, not a portable replacement for another app's domain model.

## Run activity and outreach checks

Implement `ActivityAdapter.publish()` using the real create/post mutation,
`flush()` using after-commit jobs, and `observe_activity()` using persisted participant
counts, inquiry IDs and initial message text. Run `check_activity` with a fresh fixture
containing eligible participants, the configured `OutreachBudget`, a realistic participant
range, and domain-specific forbidden terms for premature disclosures. It publishes
multiple events, checks per-event and account-wide caps, verifies that participation
actually occurs, and retries delivery to catch duplicate applications/messages.

Care uses this shipped check through its real `CreateJobCC` path. Use domain tests
alongside it for candidate suitability, blocked/remote profiles, time-window boundaries,
and disclosure meanings that cannot be assessed by term matching alone.

## Run live conversation checks

Implement `ConversationAdapter.reply(question)` through the real send path and read
the posted reply. Return `ConversationResult` with successful model-call and fallback
counts measured for that turn. Do not infer model use from service health or plausible
wording. `check_conversation` fails on empty/irrelevant/prohibited text or fallback.

Provide a sequence of `ConversationTurn` cases with expected/forbidden terms, then
add domain-specific assertions for facts that simple term matching cannot evaluate.
Include the reported user wording, paraphrases, contaminated old answers, greetings,
repetition, profile questions, availability/terms, and a timing follow-up after a
topic switch. Inspect the actual returned replies. Run in isolated storage, never
by flooding the user's inbox.

## Release gate

1. Run the shipped checks against the host adapter and its additional domain tests.
2. Run live conversations when generation, context or model configuration changes.
3. Build a versioned wheel, update the host's vendor path and lockfile, and reinstall.
4. Verify the installed version, imports, bundled docs, and that the installed suite runs.
5. Record tested event coverage and remaining gaps. Other untested adapters remain unverified.

The package has no pytest runtime dependency; the checks use assertions and can be
called from pytest/unittest or a non-optimized Python release script. Do not run
the conformance checks with `python -O`, which disables Python assertions.
