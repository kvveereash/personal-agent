# G2 release report: multi-step tasks that can be trusted

Date 2026-11-10. Branch `hosted-parity`, base commit `96df267`. All G2 work is local and uncommitted: not pushed,
merged or deployed. No Groq or paid model call was made. Every result below is from the offline suite: real stores,
a stand-in model and research. **Personal Agent is not allergy-safe and not medically certified.**

## 1. Milestones

| Milestone | Result | Main files | Tests |
|---|---|---|---|
| G2.0 design record | done | `docs/g2.0-task-model.md` | - |
| G2.1 task store | done | `task_store.py` | `test_task_store.py` |
| G2.2 validation against the registry | done | `task_validation.py`, `capabilities.changes` | `test_task_validation.py` |
| G2.3 decomposition | done | `decomposition.py` | `test_decomposition.py` |
| G2.4 permission preview | done | `task_permissions.py`, schema v2 | `test_task_permissions.py` |
| G2.5 executor and retry policy | done | `task_executor.py`, `task_runners.py` | `test_task_executor.py` |
| G2.6 resume and recovery | done | `task_recovery.py` | `test_task_recovery.py` |
| G2.7 task-level verification | done | `task_verification.py` | `test_task_verification.py` |
| G2.8 Tasks view | done | `task_service.py`, `ui/tasks.py`, schema v3 | `test_task_ui.py`, page tests |
| G2.9 records, budgets, limits | done | `task_service.py`, executor budget gate | `test_task_controls.py` |
| G2.10 end-to-end | done (offline) | - | `test_g2_end_to_end.py` |
| G2.10a final acceptance | done | `task_runners.checked_text`, `llm.measured_usage`, verification and preview fixes | `test_task_answer_checks.py`, `test_task_local_usage.py`, `test_task_holdout_findings.py` |

Full offline suite after each milestone, each run in a fresh TEMP/TMP:

| After | Passed | Skipped |
|---|---|---|
| G2.2 | 5,807 | 17 |
| G2.3 | 5,839 | 17 |
| G2.4 | 5,887 | 17 |
| G2.5 | 5,910 | 17 |
| G2.6 | 5,923 | 17 |
| G2.7 | 5,942 | 17 |
| G2.8 | 5,958 | 17 |
| G2.9 | 5,974 | 17 |
| G2.10 | 5,987 | 17 |
| G2.10a | 6,006 | 17 |

## 2. Architecture

```
            request (Tasks view, or code)
                      |
                decomposition.py ---- planner.plan_tasks, research_save.parse_research_task
                      |  Draft (steps, purposes, expected outcome)
                task_validation.py -- capabilities.py (registry: apps, conditions, privacy, confirmation, changes)
                      |                 routing.minimal_tool_groups (hosted)
                task_permissions.py - preview, the person's answer, fingerprint, lapse
                      |  approved task
   task_service.py -- task_executor.py -- task_runners.py --> the tools' own code (AddTodoTool, CreateNoteTool...),
   (one per owner)         |                                  planner/assistant.plan, research + assistant.summarise
        |                  |   budget gate (task ceiling, hosted admission) -> llm (budget.guarded, G0.3)
        |            task_recovery.py (intent, reconcile, resume)
        |            task_verification.py (read-after-write) -> settle
        |
   task_store.py (SQLite tasks.db per workspace or visitor sandbox; owner-scoped; state machine; events)
        |
   ui/tasks.py (Streamlit view in both apps; reads the store on every draw)
```

## 3. Task lifecycle

```
draft --submit--> awaiting_confirmation --approve(person, fingerprint)--> ready --start--> running
  |                    |    \--reject / change--> cancelled (rejected / superseded)      |   ^
  |                    \--cancel--> cancelled                                             v   |
  |                ready --approval lapsed--> awaiting_confirmation        waiting (a step asks, interrupted,
  |                                                                                 needs_person)
running --settle(verification)--> completed (verified only) | partially_completed | failed | cancelled

step: pending --deps succeeded--> ready --claim--> running --> succeeded (final)
                                    |                  \--> failed --retry (floor + policy)--> ready
                                    \--confirm=step--> awaiting_confirmation --yes--> running   \--give up--> skipped
                                                                       \--no / timed out / interrupted--> skipped
```

## 4. Database schema and migrations

There is one `tasks.db` per workspace (private app) or per visitor sandbox (hosted app). `PRAGMA user_version` is
migrated one version per transaction; a newer or damaged file is refused and never overwritten.

| Version | Milestone | Adds |
|---|---|---|
| v1 | G2.1 | `tasks`, `task_steps`, `task_step_deps`, `task_events`, with CHECK constraints on every state, and foreign keys |
| v2 | G2.4 | tasks: `template`, `plan_fingerprint`, `approval_fingerprint`, `approval_source`, `approval_expires_at`, `expected_outcome`, `verification`, `verification_detail`; steps: `ref_id`, `purpose`, `expected`, `privacy`, `intent`, `applied_ref` (added columns only) |
| v3 | G2.8 | tasks: `client_token`, unique per owner |

Upgrades from v1 and v2 files are tested and keep every row.

## 5. Permission and confirmation model

- **Minimum confirmation**, from the registry:
  - a capability that asks first (`ASK`/`APPROVE`) → `step`: asks on its own, just before it runs;
  - a capability that changes data → `task`: covered by the task's approval;
  - one that only reads → `none`.
- **No downgrades:** a plan can never lower its confirmation.
- **Approval:** only from the person: a button (`person_ui`) or an exact typed phrase (`person_typed`), for the
  fingerprint of the plan shown. Unclear answers do nothing.
- **Changed plans:** a plan changed since it was shown, or since approval, is refused at approval, at start and at each
  step.
- **Lapse:** an approval lapses after 15 minutes if the task hasn't started.
- **Ending early:** reject, cancel and change requests end a plan before anything runs.
- **Each run:** steps that ask on their own still ask, and a restart never turns waiting into approval.

## 6. Execution and retries

- **Each step:** the executor re-checks the plan, resolves references, re-validates the step against today's registry,
  waits for a `step` confirmation, claims it atomically, runs it through the capability's own code, and records the
  code's own result.
- **Success comes only from a writing tool's `ActionResult`.**
- **Retries:** only transient provider failures (per-minute limit, timeout, unreachable, server), at most 2 retries,
  with a growing pause. Everything else is never retried. Neither is an unknown outcome on a step that changes data.
  Refused retries are recorded.
- **Partial work:** independent work continues after a failure, and dependent steps are skipped. No other provider is
  ever tried.

## 7. Resume and idempotency

- **Keys and intent:** each step's idempotency key (`task_id:position`) never changes. Before a write, the executor
  records its intent: the exact item, plus the store's high-water mark or prior state.
- **After a restart:** each interrupted step is decided from the stores. Applied means recorded with its reference
  and never repeated. Not applied means safe to run again. Unknown means the task waits for the person
  (`person_retry` or give up), and it is never re-run blindly.
- **Safe at any time:** reconciliation runs once per service, and is safe concurrently.
- **Tokens:** usage is charged the moment a model call returns, so a crash can't undercount.

## 8. Task-level verification

| Template | Verified when |
|---|---|
| `plan_and_add` | the plan names every task; each to-do exists exactly once, with the title, under the number its step recorded |
| `research_and_save` | at least one page was read; the note exists and holds exactly the research step's result |

Only `verified` gives `completed`:

| Verification | Task outcome |
|---|---|
| `verified` | `completed` |
| `partially_verified`, `unverifiable` | `partially_completed` |
| `failed_verification` | `failed` |
| none at all | `partially_completed` (`unverified`) |

Model claims are never evidence.

## 9. The Tasks view

A sidebar **Tasks** button in both apps opens a view that reads the store on every draw. In it, the person can:
- turn a request into a plan, or be told it's a chat request;
- see the full preview, then approve, reject or cancel;
- run or resume a task, and follow its progress (it redraws every 2 s while running);
- confirm or decline a step that asks on its own;
- decide what happens to an interrupted step;
- see tokens used against the ceiling;
- read the final report with its verification, and delete a finished task.

A redraw or double click never creates a second task (`client_token`). The existing chat, notes, to-dos and memory
are unchanged.

## 10. Budgets and isolation

- **Per-task ceilings:** private 20,000 tokens; hosted 8,000. A model call is refused before it's made when measured
  usage plus its estimate would pass the ceiling. Usage is measured and never reset, and limits are never raised.
- **Hosted admission:** every hosted task model call is admitted like a chat message (quota, concurrency, shared daily
  ledger), and G0.3's per-minute budget still applies inside it.
- **Other limits:** steps, attempts, a time limit, 5 open tasks per owner, one run at a time per owner, 30-day
  retention.
- **Isolation:** every query is owner-scoped. Hosted visitors each have their own file and owner.

## 11. End-to-end scenarios (`test_g2_end_to_end.py`)

| Scenario | Shown |
|---|---|
| A plan and add | preview before anything ran; approved; to-dos created; verified; completed |
| B research and save | one research call with the topic only; source recorded; note saved holding exactly the summary; verified; completed |
| C failure and recovery | crash right after the 2nd to-do was stored; the restart finds it applied from the store; resume adds only the 3rd; the plan isn't re-run; verified |
| D partial failure | one add refused; the independent adds succeed; the dependent step never runs; partially completed |
| E destructive step | no delete before the yes; a restart while waiting doesn't bypass it; "no" prevents it; a later "yes" deletes exactly that one |
| F budget exhaustion | the research call is refused before it is made; the plan's result is kept; outcome `budget_exhausted`; a restart with roomier defaults neither resets usage nor calls again |
| G another owner | view, cancel, run, report, delete, record and approve all refused as not found; nothing leaks |
| H cloud and privacy | only the topic is searched (no to-do or note text); private data → web refused; Cloud/Backup entries run no task; `cloud.send` can't be a step; the task modules never reach the cloud gateway; a failing model is retried on itself only, never swapped |
| Safety | a food-choice task is restricted while an allergy is known (nothing looked up or saved); a plan suggesting the allergen is withheld by the guard |
| Migrations | v1 and v2 files upgraded to v3 in place |

## 12. Totals

Final offline suite, fresh TEMP/TMP: **5,987 passed, 17 skipped, 0 failed**, 111 warnings. There are three warning
types, all from third-party code or the demo's import order: pydantic's ReadOnly TypedDict note, a deprecation, and
runpy's "found in sys.modules" for `personal_agent.demo.app`. None comes from a task module (the count was 108 before
G2.8).

The G2 tests in that total:

| File | Tests |
|---|---|
| store | 58 |
| validation | 113 |
| decomposition | 32 |
| permissions | 48 |
| executor | 23 |
| recovery | 13 |
| verification | 14 |
| view and service | 14 |
| controls | 16 |
| end to end | 13 |

Plus page tests in `test_ui.py` and `test_demo.py`.

## 13. Limitations and known defects

- **Templates:** only two (`plan_and_add`, `research_and_save` to a note). Research to to-dos and any other request
  stay with the chat. No model-proposed plans yet: a model proposal would pass the same validation, but no route
  produces one.
- **Chat routes unchanged:** the chat's plan offer and research save still run their own way. The task engine is
  reached from the Tasks view, which avoids changing the routing baseline and the G1 golden tables.
- **Malformed arguments aren't retried** (the plan asked for one corrected retry). A template's arguments are written
  by code, so a retry would fail the same way. Revisit when a model proposes plans.
- **Step time limits:** a step is never interrupted. Model calls end at the provider timeout, and a step over the
  task deadline isn't started.
- **Research facts can't be verified by code.** Verification proves a page was read and the note holds exactly the
  summary.
- **Reconciliation for adds** relies on the exact title above the high-water mark. Two identical new titles, or a
  note that existed before, are treated as unknown and left to the person.
- **The local model's plan text is unreliable** (holdout, section 17): it misstated durations the person typed and
  once turned "20m" into "$20". The plan text changes nothing; the to-dos come from the person's own words. Code
  checks only that every task is named, and the G1a checks look for phishing and saved-fact conflicts, not wrong
  numbers.
- **The planner doesn't read "30m" or "45m" as minutes** (pre-G2 `planner.parse_task`; "45 min" and "2h" work), so
  such plans go to the model although the preview says "by code when every task has a duration".
- **Typed answers are exact phrases:** "no, don't do that" is unclear (nothing runs; the question is asked again).
- **A step's tokens are measured only when Ollama reports usage.** A call that reports none is charged 0; the step's
  estimate is still checked before the call.

## 14. Security and privacy review

- **Content stays local:** task content lives only in the local task file. Events, summaries and records are codes,
  counts and registry ids, checked with canary tests.
- **No network code** in the store, validator, decomposition or permission layer. The runners reach the network only
  through the session's existing model and research paths.
- **Nothing goes to the cloud:** tasks run only from the local entry. Cloud and Backup stay one approved message
  through the unchanged privacy gateway, and private data can't flow into a web step.
- **The model can't decide permission:** it never approves, confirms, chooses a capability's permission or reports an
  outcome.
- **SQL:** every query uses placeholders; column names come from code.
- **Hosted:** each visitor has their own sandbox file, every hosted model call is admitted against the existing
  quotas, and the G0.3 budget is unchanged.

## 15. Not changed

Provider defaults, model ids, the privacy gateway, G0.3 budget logic, benchmark evidence, the registry's routing and
selection (only the new `changes` field), the routing baseline and the model-selection golden tables.

## 16. Recommended next step

G2 meets its acceptance checklist (section 17). Next, after review and commit of G2:
- route the chat's plan offer and research save through the task engine;
- add a model-proposed plan path behind the same validation;
- teach the planner "30m"/"45m" durations (pre-G2 code) so more plans are built by code.

## 17. G2.10a: final acceptance

**G1a answer checks on task text** (`task_runners.checked_text`, `task_executor._unsafe_reference`):
- The plan and the research summary (and so the note filled from it) go through the same checks as a chat answer,
  in the same order: the allergy restriction and guard, then `answer_checks.check_answer` with the saved facts.
- A phishing draft is refused (`phishing_replaced`): nothing is kept, saved or passed on, and the steps that wait
  for it are skipped. A saved-fact conflict keeps the text and adds its note (`fact_conflict_warning`).
- Model text a step takes through a reference is checked again before any tool stores it. Text the person typed is
  stored as written. Only approved check codes are recorded. Tests: `test_task_answer_checks.py` (11).

**The local holdout** (`benchmarks/results/g2-task-holdout-1/`, git-ignored): `qwen3.5:2b` through the apps' own
`ChatSession` and `TaskService`; a fresh synthetic workspace per trial; a socket guard that allows only loopback
(no connection refused, all 49 connections in the first run loopback); synthetic pages on a loopback server read by
the app's own web client. Every trial was read by hand (`REVIEW.md`): all 12 scenarios A-L pass. D1's automatic check
failed in the first run because the script expected a task status "rejected" that the store does not have (a
rejection is cancelled with outcome "rejected"); the script was corrected and the trial re-run.

**Defects the holdout found, fixed** (each with tests):
1. **Local model tokens never reached the task budget.** The local stream asked Ollama for no usage, so every
   private-app task charged 0 measured tokens and its budget never accumulated. Within a task step
   (`llm.measured_usage()`) the local stream now asks for its usage and reports it; ordinary chat streams are
   unchanged. After the fix: a restart kept 528 tokens; research was refused on the accumulated total (500 + the
   4,000 estimate > a 4,300 ceiling), which it would have passed before. `test_task_local_usage.py` (3).
2. **A delete was never read back.** In a task built from steps, a delete counted as verified however the list
   looked. It is now verified only when its to-do is gone. `test_task_holdout_findings.py`.
3. **The preview said "Nothing here changes your data"** when the only change was a delete that asks on its own. It
   now says "Only the steps that ask you on their own change your data." `test_task_holdout_findings.py`.

**Warning audit:** 111 warnings, all from three sources, none from a task module and none suppressed:

| Count | Kind | Source |
|---|---|---|
| 86 | Deprecation (third-party) | `datetime.utcnow()` as a pydantic `default_factory` in CrewAI's memory types (`crewai/memory/types.py`), raised inside pydantic, so the project's `crewai.*` filter does not match it; from the memory tests |
| 24 | Import order (application entry) | runpy's "found in sys.modules" for `personal_agent.demo.app`, from `demo/streamlit_app.py` running the hosted page with `runpy`; once per page run in `test_demo.py` |
| 1 | Third-party | pydantic's note on a `ReadOnly` TypedDict item in the OpenAI types (`test_budget.py`) |

The rise from 108 to 111 at G2.8 is the new page test `test_g28_each_visitor_has_their_own_tasks`, which runs the
hosted page four more times through the same entry script. It changes no behaviour; the entry script is pre-G2
deployment code and was not changed.

**Acceptance (all ten conditions):**

| # | Condition | Evidence |
|---|---|---|
| 1 | G1a safeguards cover model-generated task text | `test_task_answer_checks.py`; holdout B3 (the conflict note in the saved note) |
| 2 | All lifecycle scenarios pass | Holdout A-L by hand; `test_g2_end_to_end.py` |
| 3 | No duplicate successful destructive actions | Holdout E1, H1 (a delete cut off after it applied ran once) |
| 4 | No execution without the required permission | Holdout D1 (stale, model and unclear answers refused), E1, L1 |
| 5 | Resume keeps earlier work and budget use | Holdout G1 (528 tokens kept), I1 (480 kept, nothing re-run) |
| 6 | Verification reflects the stored state | Holdout J1 (an outside delete: partially verified, not completed); delete read-back fix |
| 7 | User isolation holds | Holdout K1 |
| 8 | Budget enforcement works | Holdout I1, I2 (measured, accumulated) |
| 9 | Fresh local holdout reviewed by hand | `REVIEW.md` |
| 10 | Full regression passes | 6,006 passed, 17 skipped, 0 failed, fresh TEMP/TMP |
