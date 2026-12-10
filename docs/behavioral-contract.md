# Behavioral contract for RL environment integrations

Last updated: 2026-12-04. Derived from observed failures while integrating `rl_personas`
with `rl_care`. These requirements apply to every new adapter using this library;
Care is the reference implementation, not a restriction to the care domain.

## Generalized activity contract (0.5)

`RL_BEHAVIOR.md` is a verified capability contract, not authority to invent APIs.
An enabled operation must match current OpenAPI and adapter verification evidence.
New APIs remain candidates, removed APIs are disabled, and contract drift invalidates
old bindings. Observation/refinement updates must not overwrite authored persona or
activity rules. Unsupported schemas fail closed.

Model output may fill only adapter-approved fields on an existing opportunity.
In the live hotel test, a model copied a placeholder output key into a cancellation
decision. Keep response schemas specific to the actual generation allowance, use
schema-constrained decoding when available, and reject every extra key. An action
with no generated fields must produce `fields={}`; never repair a fabricated ID into
an executable request. Regression: `test_model_empty_generation_schema_cannot_offer_argument_fields`.
Application code owns actor identity, visibility, eligibility, authoritative facts,
state transitions and final commit validation. Generated reviews require a completed
owned stay and real simulated experience; text alone never proves an action occurred.

A timed-out execution may already have committed. Keep it pending, block replacement
activity for that actor, and recover using the original idempotency receipt. Persist
state, generated content and that receipt atomically. Recheck event revision and
episode generation within the same application transaction. Test clock rollback,
concurrent reservations, resets during inference, and capability changes before commit.

The core activity tests and hotel service checks cover these failure classes. Each
new environment must supply its own real-handler checks plus live model validation;
the hotel example does not certify unrelated repositories. See [activity-guide.md](activity-guide.md).

## Findings and required prevention

| Observed failure | Cause | Required prevention | Evidence / regression |
| --- | --- | --- | --- |
| “hello” received “Saturday at 10 works” twice | An unrelated short style sample was selected as an answer | Style examples are never factual evidence. Handle greetings independently; unmatched retrieval asks for clarification and must not imply a commitment | Core `test_fallback_never_uses_unrelated_style_samples_as_answers`, `test_greeting_ignores_a_bad_historical_greeting_reply`; past exchanges shown to the model as example turns skip greetings and unrelated pairs: `test_examples_are_ordered_deterministically_with_ties_to_the_earlier_pair` |
| “tell about yourself” failed while “tell me about yourself” worked | Exact phrase matching was mistaken for conversational understanding | Open-ended interaction requires a working language model. Keep rules as a bounded fallback, test paraphrases and missing optional words, and never advertise fallback as equivalent quality | Care contaminated-history and introduction-paraphrase tests; live model test |
| “past work experiences” got a generic question with a year count appended | The adapter's keyword matcher and library fact matcher disagreed; exact-fact insertion was treated as a quality check | The complete answer must address the intent. Merely containing a required value does not prove relevance or correctness | Live experience → expertise → informal follow-up sequence |
| “expertise” could not use skills already in the bio | The response system had facts but lacked language understanding | Feed the actual domain profile and recent dialogue to a model; evaluate relevant evidence in the answer rather than adding one phrase per screenshot | `model_messages`; live expertise and speciality turns |
| New bio answers appeared above an old wrong answer | The reference clock restarted on reload; sends overwrote the conversation timestamp with an earlier time | Every message-producing path must advance beyond the stored thread tail. Include action cards and generated replies. Test with a backwards clock and stale conversation metadata | Care text and interview clock-restart regressions |
| An interview card stayed Pending without a caregiver response | Only free-text messages were wired to the responder | Inventory domain events, including create/reschedule/cancel. Trigger behavior after successful commit. Persist action results and explanations together | Care interview decision/card tests |
| Model upgraded “comfortable with pets” to training and newborn training to certification | Fluent paraphrasing strengthened the claim beyond the evidence | Preserve the level of each qualification. Give authoritative facts separately from conversational text, inspect generated answers, and test against invented credentials | Live model qualification checks; explicit grounding instructions |
| Early checks passed while basic conversation still failed | Tests proved delivery and storage, not usefulness | Maintain separate plumbing, behavior, action-state, and live-inference gates. A large passing count is not proof of conversational quality | Required gates below |
| New posts remained empty although historical jobs had applicants | Job creation did not trigger participant activity | Inventory non-chat events. Derive bounded turnout from comparable records, use existing eligible entities, and persist applications after commit | Care job applicant tests |
| Plausible chat confused requested hours with a caregiver's available hours | The model was asked to perform state/calendar reasoning | Compute availability through the domain recurrence checker and provide an explicit assessment; test timing follow-ups after topic changes | Care live job-discussion sequence |
| Resubmitting an unchanged interview time flipped a reschedule request to acceptance | The random decision key included a database update timestamp | Separate stale-work revisions from semantic decision identity. Normalize inputs; no-op submissions must not reroll, reset status or create messages. Test equivalent time-zone inputs, metadata-only edits and A → B → A proposals | Care unchanged-slot regressions |

## Responsibilities

**The environment owns truth and actions.** Profiles, availability, ownership, current
booking state and timestamps come from authoritative records. The language model
may phrase a reply; it does not establish that a mutation happened. “Accepted”,
“booked”, “cancelled” or “paid” must correspond to a committed domain transition.
Do not infer a completed hire or booking from conversational agreement alone.

**The policy chooses behavior before wording.** For domain decisions use
`SemanticProposal.from_record(scope, record, fields=...).choose(seed=..., outcomes=...)`.
Select only decision-relevant fields. `choose_outcome` remains the lower-level primitive. Equal choices
have equal selection probability. This is not forced alternation and does not
promise an even split in a small number of requests. Preserve stable event IDs and
revisions when replaying an episode. Retries of one event revision must not reroll.
Use normalized decision-relevant facts for the choice key; save timestamps and request
IDs belong to delivery/concurrency guards, not to the meaning of the proposal.
Unchanged input must preserve the outcome. Choose only valid actions for the current state; randomness cannot override a
cancelled event, a blocked participant or an expired appointment.

**State and explanation form one result.** Acceptance changes the relevant status
and posts an acceptance message in one transaction. Asking to reschedule leaves
the proposed slot unconfirmed until a replacement is submitted. A reschedule creates
a new revision; stale queued decisions cannot accept the old slot. Idempotency
must be per event revision, not merely per conversation or original card.

**Context has boundaries.** Separate authoritative profile facts from recent user
and assistant messages. Historical generated answers are not new qualifications or
availability evidence. Exclude other conversations, unauthorized people and future
messages. Bound both row count and prompt size. Keep the current user message.

**Delivery has boundaries.** Enqueue after commit, capture the episode generation,
and recheck event revision, ownership, membership, blocks, existence and status at
commit. Reset/restore/shutdown invalidate pending work. A failed model or full queue
must not roll back a user message already committed. Log failure and fallback modes.

**Participation is not inbox volume.** Keep application/participant counts separate
from proactive-message counts. Use per-event and account-wide outreach budgets,
never one unsolicited thread per participant. Initial inquiries must not disclose
negotiation or personal details. Gate those topics on user engagement and relevance;
a greeting is not a reason to dump a profile. Randomness varies valid choices,
not personal facts: missing or unchecked attributes remain unknown. Preserve the
job/task context when a participant card opens a conversation. Test topic changes,
conflicting hours, retry idempotence and cross-event message budgets.

**Runtime health is part of behavior.** Verify the configured model is installed,
reachable, and actually generating responses. A smoke test must count successful
model calls and fail if fallback supplied the answer. Document model identity,
artifact checksum, startup command, timeout, fallback and restart procedure. Do not
silently substitute a hosted provider or claim a model is active from a health check
of the web app alone.

**UI observations need data checks.** When a screenshot appears to show a regression,
compare persisted message IDs, insertion sequence, timestamps, displayed order and
the running revision before editing response rules. Do not erase old bad replies
to make a test appear to pass. Back up narrowly scoped data repairs and preserve the
original message content.

## Integration release gates

1. **Plumbing:** user action commits, exactly one matching response persists, sender
   and conversation are correct, previews/unread counts and existing API reads agree.
2. **Meaning:** test greetings, paraphrases, plurals, informal wording, biography,
   expertise, mixed questions, repeated questions and topic changes. Include bad old
   answers in history. Verify both relevant content and prohibited unsupported claims.
3. **Actions:** exercise every outcome through the real service/API transaction;
   check the card/domain record and text together. Test duplicate jobs, cancellation,
   reschedule, expiry, block, deletion, reset and clock rollback.
4. **Live model:** run a multi-turn conversation against the configured model using
   isolated storage. Inspect actual outputs, qualification strength and latency;
   prove no fallback was used. Repeat only after changes relevant to generation.
5. **Regression ownership:** put generic fixes and tests in `rl_personas`; keep domain
   facts, mutations and adapter tests in the environment. Record unsupported events
   explicitly. Update the vendored wheel and lockfile, then verify the installed copy.

For each new environment, record its event inventory, authoritative data sources,
supported transitions, model/fallback modes and test evidence beside its adapter.
An adapter is not behaviorally complete merely because it returns chat text.

## Current guarantees and limits

Core tests enforce routing/isolation, secret-string checks, fallback safeguards,
seeded choices, deduplication and reset lifecycle behavior. Care adapter tests enforce
the domain-specific posting and interview transitions. The live Care test verifies a
small conversation against the installed local model. These checks prevent the
observed regressions within their tested scope; they do not prove correctness for
every possible utterance or automatically certify other repositories. Existing RL
adapters must pass these gates before being described as compliant.


## Executable package support (0.4.0)

The installed `rl_personas.conformance` module provides reusable action, activity and conversation
checks; `INTEGRATION_GUIDE.md` in the same package explains the hooks. Care exercises
the action checks in `backend/tests/test_rl_model_contract.py` and the live conversation
check in `backend/tests/test_job_applicants.py`. The tests drive real service mutations,
wait for after-commit work, and read committed records. Core negative-control tests
intentionally violate the contracts to verify that the checks reject broken adapters.

General safeguards now live in `rl_personas.guards` and are consumed by Care. Calendar
recurrence, profile fields, ownership queries, job selection, status transitions and
atomic writes remain domain responsibilities. Shared prompt instructions discourage
unsupported claims; domain-specific content tests and live inference remain required.
Installing the wheel provides executable safeguards and checks, but cannot automatically
wire the host application's event handlers or certify an adapter that never runs them.
