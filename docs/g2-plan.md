# G2 plan: multi-step tasks that can be trusted

Status (updated 2026-11-10): **G2.0 to G2.10 done, not committed.**
- **G2.0:** the design record, `docs/g2.0-task-model.md`.
- **G2.1:** the task store, `task_store.py` and `tests/test_task_store.py`.
- **G2.2:** task validation against the registry, `task_validation.py` and `docs/g2.2-task-validation.md`.
- **G2.3:** decomposition templates, `decomposition.py` and `docs/g2.3-decomposition.md`.
- **G2.4:** `task_permissions.py` and `docs/g2.4-permission-preview.md`.
- **G2.5:** `task_executor.py` and `docs/g2.5-executor.md`.
- **G2.6:** `task_recovery.py` and `docs/g2.6-recovery.md`.
- **G2.7:** `task_verification.py` and `docs/g2.7-verification.md`.
- **G2.8:** `ui/tasks.py` and `docs/g2.8-task-ui.md`.
- **G2.9:** `task_service.py` and `docs/g2.9-task-controls.md`.
- **G2.10:** `tests/test_g2_end_to_end.py` and `docs/g2-release-report.md`.

Until the Tasks view (G2.8), nothing in the app uses the task engine, so no acceptance item below is met at the app
level before then. Milestones not marked done are a plan. G2 builds on G1 (commits `b5586d4` to `96df267` on `hosted-parity`) and doesn't rebuild what already works.

## 1. What G2 is for

Personal Agent answers one request at a time. A few requests already run more than one step (research then save,
plan then add the tasks), each by its own hand-written path. G2 makes multi-step work a first-class capability: a
task is broken into explicit steps, each step's permission is known before it runs, its state is kept so it can be
resumed, failures are retried or reported honestly, and every completed action is verified from the tool's own
result. Cost and progress are visible throughout.

## 2. What already exists (reuse, do not rebuild)

| Need | Already in the code | Where |
| --- | --- | --- |
| Routing by code, never by a model | the capability registry and its route steps | `capabilities.py`, `ChatSession._ask` |
| A two-step task with a confirmation | plan, offer to add the tasks, "yes" adds them | `planner.py`, `_route_plan_offer`, `_add_planned` |
| Research, then save as a note or to-dos | code searches and reads, then saves when asked | `research_save.py`, `ChatSession._researched` |
| Confirmation before a change | delete, forget, update ask first; outcomes approved, declined, timed out, interrupted | `tools.py`, `decisions.CONFIRM_RESULTS` |
| Verification of an action | each writing tool reports its own result (`ActionResult`); unbacked claims are taken out | `action_claims.py` |
| Honest partial failure | a failed model call reports what was already done (`completed_actions`, `failure_report`) | `chat._chat_reply` |
| Failure classes | provider, harness, malformed tool call, the model's own failure | `failures.py`, `benchmark.py` |
| Retries, one layer only | provider `max_retries` in `providers.toml`; CrewAI's hidden retry disabled | `llm.py`, `agent.py` |
| Bounded agent loops | `max_iter`, research's own step limit, the hosted app's lower limit | `agent.py`, `demo/session.py` |
| Observability | one decision record per message: route, capability, model, tools offered and used, confirmations, check codes, token counts, timings, never content | `decisions.py` |
| Cost control | the hosted token budget, whole-turn admission, minimal tools, bounded context | `budget.py`, G0.3 |
| Safety on every answer | the allergy guard, food-choice restriction, G1a answer checks | `allergy_guard.py`, `food_policy.py`, `answer_checks.py` |

## 3. What is genuinely missing

1. **A task model.** There is no object for "a task with steps"; each multi-step path is its own code.
2. **Decomposition.** No general way to turn a request into steps; the planner orders a person's own tasks, it does
   not decompose a goal into tool calls.
3. **Permission before execution.** Confirmations happen inside a tool, mid-run; there is no up-front view of what a
   task will read, change or send, and no per-step permission class.
4. **Execution state.** Nothing is persisted between steps; a crash, a timeout or closing the app loses the run.
5. **Recovery.** No resume, no idempotency keys, no record of which steps finished.
6. **Step-level retry policy.** Retries exist per provider call only; a failed tool step is not retried or skipped by
   rule.
7. **Task-level verification.** Each action is verified alone; nothing checks that a task as a whole did what it said.
8. **Long-running work.** Everything runs inside one reply; no progress, cancel or background continuation.
9. **Task-level cost.** The budget is per message on the hosted app only; the private app has no per-task ceiling.

## 4. Design principles (from G0 to G1)

- Code decides; a model proposes. Decomposition may be suggested by a model, but the steps are validated by code
  against the registry before anything runs.
- Every step is a registered capability with a known privacy class and confirmation rule; no new side channel.
- Nothing irreversible without the person's yes; the plan is shown before the first change.
- State is local, in SQLite, never sent to a cloud model; decision records stay content-free.
- Verification comes from tools' own results, never from a model's wording.
- The allergy restriction, privacy gateway and G0.3 budget apply to every step unchanged.

## 5. Proposed sequence

| Step | Scope | Builds on |
| --- | --- | --- |
| G2.0 | **Done** (`docs/g2.0-task-model.md`). Design record: task, step, permission class, state machine (pending, running, waiting for confirmation, done, failed, cancelled, skipped); an ADR, no code | registry, decisions |
| G2.1 | **Done** (`task_store.py`). Task store: SQLite tables for tasks and steps with status, attempts, results and idempotency keys; content stays local | memory store patterns |
| G2.2 | **Done** (`task_validation.py`). Step model over the registry: each step names a capability and its arguments; a validator rejects unknown capabilities, private-only steps on the hosted app, and argument shapes the tool schema refuses | `capabilities.py`, `item_text.py` |
| G2.3 | **Done** (`decomposition.py`). Decomposition: code templates for known shapes (research then save; plan then add; gather then summarise); a model may propose steps for other requests, validated by G2.2; nothing runs from an unvalidated plan | `planner.py`, `research_save.py` |
| G2.4 | **Done** (`task_permissions.py`). Permission preview: before the first step, show what the task will read, change and send, and ask once for the whole set of reversible changes; irreversible steps still ask on their own | tool confirmations |
| G2.5 | **Done** (`task_executor.py`). Executor: runs steps in order, records state after each, enforces per-step timeouts and a retry policy by failure class (transient provider errors retried with backoff within the budget; malformed arguments retried once with the error; the model's own failure never retried silently) | `failures.py`, `llm.py` |
| G2.6 | **Done** (`task_recovery.py`). Recovery: resume a task from its last completed step after a crash or restart; idempotency keys stop a resumed step adding a to-do twice | G2.1 |
| G2.7 | **Done** (`task_verification.py`). Task verification: at the end, compare the plan with the tools' recorded results; the final answer is built from those results, with a note for anything skipped or failed | `action_claims.py` |
| G2.8 | **Done** (`ui/tasks.py`). Long-running tasks: progress lines, cancel, and continuation in the background for the private app; the hosted app keeps its per-message limits | Streamlit UI |
| G2.9 | **Done** (`task_service.py`). Observability and cost: a task record (steps, attempts, tokens, time, outcome codes) linked to the message records; a per-task token ceiling in the private app, the hosted budget unchanged | `decisions.py`, `budget.py` |
| G2.10 | **Done** (`tests/test_g2_end_to_end.py`). Validation: offline suite, a Track B-style task set, and a local-only holdout on fresh prompts with every displayed answer read by hand | `benchmark.py` |

## 6. Acceptance checklist

- [x] A task and its steps are stored locally and survive an app restart. (G2.1, G2.6, scenario C)
- [x] Every step is a registered capability; an unknown or disallowed step is refused before anything runs. (G2.2, G2.5 revalidation)
- [x] The person sees what a task will change before the first change, and irreversible steps still ask on their own. (G2.4, scenario E)
- [x] A declined, timed-out or interrupted confirmation stops the task cleanly and says what was and was not done. (G2.4, G2.5, the report)
- [~] Transient failures are retried within limits; malformed arguments get one corrected retry; nothing else is
      retried silently; every retry is in the record. (Done except the corrected retry: template arguments are
      written by code, so it is not offered; see docs/g2-release-report.md section 13.)
- [x] A crashed task resumes from its last completed step with no duplicated action. (G2.6, scenario C)
- [x] The final answer reports only what tools' own results show; a claimed action without a result is never shown. (G2.5, G2.7)
- [x] A long task shows progress and can be cancelled; cancelling leaves a consistent store. (G2.8)
- [x] Each task has a record with steps, attempts, tokens, time and outcome codes, and no content. (G2.9)
- [x] The private app enforces a per-task token ceiling; the hosted budget is unchanged. (G2.9; hosted tasks are
      also admitted against it)
- [x] The allergy restriction, privacy gateway and answer checks apply to every step (regression tests). (G2.10:
      the allergy guard and food-choice restriction; G2.10a: the G1a answer checks on the plan, the research
      summary and any model text passed through a reference; the gateway is never bypassed.)
- [x] No step sends private data to a cloud model; Cloud and Backup stay one approved message with no tools.
      (G2.2, scenario H)
- [x] Full offline suite green; a fresh local holdout of multi-step tasks inspected by hand, results reported as
      measured, not certified. (G2.10a: 15 trials plus 1 added, scenarios A-L, on `qwen3.5:2b`, loopback only,
      every trial read by hand: `benchmarks/results/g2-task-holdout-1/REVIEW.md`. It found three defects, fixed:
      see docs/g2-release-report.md section 17.)

## 7. Out of scope for G2

New providers or automatic model switching; any change to the privacy gateway or the G0.3 budget; re-enabling
personal food suggestions (that needs its own authorised change and independent validation); G3 to G5 work.
