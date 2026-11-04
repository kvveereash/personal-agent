# G1b: capability registry (plan)

Status: **G1b.1-G1b.4 committed** (be5a35f). **G1b.5 implemented** (2026-11-04, offline, not committed: waiting
for your review). G1b.6 is not started. Part of G1 (`docs/g1-orchestrator-plan.md`). Decisions taken: G1b.1-4 first, research stays off the
cloud, about and help wording unchanged, the model role table moves to G1c. See "G1b.1-G1b.4 as built" at the end.

## Starting point

- **Branch:** `hosted-parity`, HEAD `7d71627` (G1a), four commits ahead of `origin/demo-staging` (`8fcab83`);
  `origin/main` is at `0f0b9a9`.
- **Working tree:** the other session's uncommitted G0.3 budget-admission changes (`budget.py`, `agent.py`,
  `demo/app.py`, `tests/test_budget.py`, `tests/test_failures.py`, `tests/test_budget_admission.py`,
  `docs/g0.3-token-budget.md`). G1b must not edit those files until they are committed. This plan doesn't need to.

## What exists today (inspected)

| Area | Where | Facts that matter for a registry |
|---|---|---|
| Routing | `ChatSession._ask` (chat.py) | One hand-written chain of **12 ordered steps**, see below |
| Commands | `chat.reply` → `_match_command`; `_memory_commands` | `help`, `exit`/`quit`, `memory status`, `memory backup`, `memory backups`, `memory restore NAME` (asks first), `memory reindex`, `clear history` (asks first). The hosted app replaces two of them (`memory reindex`, `memory status`) |
| Cloud and Backup | `ChatSession.reply` → `cloud_reply`; `cloud_gateway.py` | `/cloud MSG` and `/backup MSG` (or the UI's choice): the privacy checks, then an approval naming the model and showing the text. The hosted app has neither |
| Agent tools | `tools.build_tools`; `routing.tool_groups` | 14 tools in 4 groups. Each tool has a pydantic `args_schema` (e.g. `AddTodoArgs`, `TodoIdArgs`, `CreateNoteArgs`). `delete_todo`, `update_memory` and `forget_memory` call `confirm`. The memory tools exist only when memory is shared with the model; the web tools only with research on. The hosted allowlist (`HOSTED_TOOLS`) is checked in `test_demo.py` |
| Capability text | `about.py` (`about_reply`: Chat, To-dos, Notes, Calculator, Daily planning, Memory, Web research lines, plus `CANNOT`), `chat.HELP`, `demo/session.HOSTED_HELP` | **Three hand-kept copies** of what the app can do, checked by `test_about.py` and `test_hosted_parity.py` (the help text exactly) |
| Privacy boundary | `ChatSession._handled_locally` → `cloud_gateway.check(handled_locally=…)` | **A fourth hand-kept list:** commands, "remember that", about, to-dos, notes, verify, research, planning, research tasks and the calculator are kept off the cloud |
| Answer checks | `answer_checks.py`, `ChatSession._checked` (G1a) | Run on every model route; code routes are skipped (`CODE_ROUTES = ("code", "calc")`) |
| Route names | `ChatSession._route` | `code`, `calc`, `chat`, `plan`, `agent`, `research`, `cloud`: shown as UI chips (`ui/page.py ROUTE_CHIPS`) and used by `evals.ROUTES`, the timings log and the benchmark |
| Tests and evaluation | `tests/` (~70 files, 3,017 offline tests), `evals/` (local-only live evaluation), `benchmarks/` (the G0.6 benchmark) | Many tests check one route each; none checks that the lists above agree with one another |

**The routing chain in `_ask`, in order:**
1. the yes/no answer to a plan's offer to add tasks;
2. "remember that …";
3. "who are you?" / "what can you do?";
4. the calculator;
5. plain to-do requests (add, list, complete, "delete #N" with confirmation);
6. plain note requests (save, read, list);
7. "verify …";
8. research tasks run by code (search, read, maybe save);
9. research questions (the research agent);
10. the daily planner;
11. direct answers from saved facts;
12. the fast chat route, then the full agent with tools.

**The problem G1b solves:** what the app can do lives in about seven places. These are the chain, the commands, the
tool list, the about text, two help texts and the local-only list, and nothing checks that they agree. A new feature
(like the calculator in G0.5a) has to be added by hand to each, and a missed one is silent.

## The registry

A new module, `src/personal_agent/capabilities.py`: plain data and pure functions, with no model and no I/O. Each
capability is one record:

```python
@dataclass(frozen=True)
class Capability:
    id: str                    # stable, dotted: "todos.add", "calc.arithmetic", "research.task", "tool.delete_todo"
    name: str                  # "Add a to-do"
    description: str           # one sentence, in the app's own words
    request_types: tuple[str, ...]  # what it answers: "command", "question", "request", "tool-call"
    handler: str               # the route or callable that runs it, by name: "todo_commands.run_todo_request",
                               #   "ChatSession._researched", "tools.AddTodoTool"; checked to exist by a test
    route: str                 # the ChatSession._route it produces: code | calc | chat | plan | agent | research | cloud
    input_schema: type | None  # a pydantic model or dataclass describing its input (tool args_schema, TodoRequest...)
    execution: Execution       # CODE | TOOL | RESEARCH | MODEL (+ CLOUD for /cloud and /backup)
    privacy: Privacy           # see below
    confirmation: Confirmation # NONE | ASK (the person types yes) | APPROVE (cloud: the exact text is shown)
    apps: frozenset[str]       # {"private", "hosted"}: where it exists
    conditions: tuple[str, ...]  # when it is available: "memory", "memory_shared", "web", "local_model_or_remote_routes"
    examples: tuple[str, ...]  # requests it must answer (positive)
    not_examples: tuple[str, ...]  # near-misses it must leave alone (negative)
    about_line: str | None = None   # its line in "what can you do?", if it has one
    help_examples: tuple[str, ...] = ()  # its entries in `help`
    checks: tuple[str, ...] = ()    # answer checks that apply (G1a): derived from execution, recorded for review
```

**Execution types:**

| Value | Means | Examples |
|---|---|---|
| CODE | Answered by code, no model | calculator, plain to-do and note commands, "remember that", about, memory commands, direct memory answers |
| TOOL | A tool the full agent may call | the 14 tools |
| RESEARCH | Web search and page reads, then an answer | verify, research tasks, research questions |
| MODEL | A model writes the answer | fast chat route, full agent, planner (model part) |
| CLOUD | One approved message to a cloud model | `/cloud`, `/backup` |

**Privacy classes:**

| Class | Means | Cloud gateway |
|---|---|---|
| `private-data` | Reads or changes the person's stores (to-dos, notes, memory, history) | Always handled on this computer; never offered to the cloud |
| `local-code` | No personal data, worked out by code (calculator, about, help) | Handled on this computer: nothing to send |
| `public-web` | Sends a search query or fetches a public page (Wikipedia, the page asked for) | Handled on this computer (today's rule): the query goes to the web, not to a cloud model |
| `general` | General text a model answers (chat, agent with no personal data) | May be offered to the cloud, after the checks and the person's approval |
| `cloud-approved` | The approved text, sent to Groq | It *is* the gateway |

On the hosted app, the visitor's own data is already on the host and is sent to Groq for that visitor's session.
The registry records this as a per-app note, not as a different class, so the private app's rules stay exactly as
they are.

**About 35 capabilities** (final list in milestone 1):
- `help`, `exit`;
- `memory.status`, `memory.backup`, `memory.backups`, `memory.restore` (ASK), `memory.reindex`, `history.clear`
  (ASK);
- `cloud.send` (APPROVE), `backup.send` (APPROVE);
- `plan.offer_reply`, `memory.remember`, `about.identity`, `about.capabilities`, `calc.arithmetic`;
- `todos.add`, `todos.list`, `todos.complete`, `todos.delete` (ASK);
- `notes.save`, `notes.read`, `notes.list`;
- `verify.claim`, `research.task`, `research.answer`, `plan.day`, `memory.answer`, `chat.fast`, `agent.general`;
- the 14 tools as `tool.<name>` (three with ASK).

## How the registry stays true: tests that tie it to the code

The registry is only useful if it can't drift. Every milestone adds tests that compare it with the code, not with
itself:

| Test | Fails when |
|---|---|
| Every tool built by `build_tools` (all groups, memory and web on) has exactly one `tool.<name>` capability, with `input_schema` equal to the tool's `args_schema`, and `confirmation == ASK` exactly for tools that call `confirm` | A tool is added, renamed or gains a confirmation without a registry change |
| Every command key in `_memory_commands`, plus `help`, `exit`, `/cloud` and `/backup`, has a capability, and vice versa | A command is added or removed silently |
| Every `handler` names something that exists (import and attribute lookup) | A handler is renamed |
| Every capability's `examples` reach its `route`, and its `not_examples` don't, through a `ChatSession` with a stand-in model that fails the test if a CODE capability ever reaches it | A route change catches or misses requests it shouldn't |
| `privacy` agrees with `_handled_locally` on every example: `private-data`, `local-code` and `public-web` examples are handled locally; `general` ones are not | The privacy boundary and the registry disagree |
| Each `route` is a known route (`ROUTE_CHIPS`, `evals.ROUTES`) | A new route has no chip or evaluation name |
| Hosted availability: capabilities without `"hosted"` are refused or absent on `DemoChatSession`, and hosted tools ⊆ `HOSTED_TOOLS` | The hosted app gains a capability by accident |

These are the **capability-specific tests**: one parametrized suite driven by the registry's own examples, so adding
a capability adds its tests.

## Milestones (each small, independently testable, behaviour unchanged until stated)

| Milestone | Contents | Behaviour change | Tests |
|---|---|---|---|
| **G1b.1 Registry as data** | `capabilities.py`: the `Capability` type, the enums and the full list (~35), each with examples and not-examples. Nothing reads it yet | None | Registry shape (unique ids, known enums, non-empty examples); tools ↔ registry; commands ↔ registry; handlers exist |
| **G1b.2 Capability-specific tests** | One suite that routes every example and not-example through a `ChatSession` with a stand-in model and checks route, model use and confirmation; privacy examples against `_handled_locally`; hosted availability | None (tests only). Any disagreement found is reported, not silently "fixed" | The new suite. A mismatch becomes either a registry correction or a recorded bug for you |
| **G1b.3 Capability text from the registry** | `about_reply` and both help texts are built from `about_line` and `help_examples`, filtered by app and conditions (memory, web, planning on remote models). The wording is moved verbatim | **The text stays the same.** Tests compare against today's exact strings first; any wording change is a separate decision | `test_about.py`, `test_hosted_parity.py` unchanged and passing; a new test that every capability with an `about_line` appears when its conditions hold |
| **G1b.4 The privacy boundary from the registry** | `_handled_locally` asks the registry's local-only predicates (privacy class ≠ `general`) instead of its own list | None. A golden test of today's `_handled_locally` answers on a corpus (all examples, not-examples and the existing cloud-gateway test messages) must be identical before and after | Golden corpus; `test_cloud_gateway.py`, `test_manual_backup.py`, `test_calc_route.py` unchanged |
| **G1b.5 Dispatch from the registry** | `_ask`'s chain becomes an ordered loop over the registry's routable capabilities (each with `match(request, session)` and `run(...)`), in today's order. This is the orchestrator's decision point (G1) | None intended. A golden route corpus (request → route, handler, model calls) recorded before the change must be identical after | Golden route corpus; the full offline suite |
| **G1b.6 The decision record** | Each reply records which capability answered and why (`capability_id`, matched rule, privacy class, confirmation). It appears in the timings log, the evaluation and benchmark records, and the UI chip's hover text | Additive only: a new field in the log and the chip title; the wording of replies is unchanged | Record present for every route; no personal text in the log (ids and classes only) |

G1b.1 and G1b.2 are pure additions and can land together. G1b.3 and G1b.4 each remove one hand-kept copy. G1b.5 is
the riskiest, because it touches the routing chain, so it comes last, behind a golden corpus. G1b.6 needs G1b.5.

**Model role table:** the G1 plan put measured model capabilities in G1b. Recommendation: keep it out of G1b and do
it as G1c, linking `MODEL`/`TOOL` capabilities to the models measured fit for them (with the G0.6 evidence). G1b
stays about *what the app can do*, not *which model does it*.

## Risks and how they are handled

- **Wording churn:** moving texts could change a word that tests or people rely on. G1b.3 moves them verbatim and
  compares exact strings.
- **A registry that lies:** every field that has a code counterpart is tested against the code (tools, schemas,
  confirmations, commands, routes, privacy). Fields without one (description, examples) are reviewed once, by you.
- **Routing regressions in G1b.5:** a golden corpus recorded from the current code, including every test's request
  that asserts a route, must not change.
- **Concurrent work:** G1b touches `chat.py`, `about.py`, `demo/session.py` (help text) and new files. It doesn't
  touch the budget files or `agent.py` while they are uncommitted in another session. G1b.5 changes `chat.py`
  heavily; it should wait until the G0.3 budget work is committed.
- **No change to:** providers, defaults, privacy rules, fallback, or what any route answers.

## Decisions needed

1. **Scope:** G1b.1–G1b.4 now, and G1b.5–G1b.6 after review (recommended), or all six in one go.
2. **Privacy for web research:** keep today's rule (research is handled locally and never offered to the cloud),
   recommended, or let general research questions be offered to Cloud mode in future (a privacy change, not in G1b).
3. **Help and about wording:** keep it exactly as it is in G1b.3 (recommended), or allow wording improvements in the
   same milestone.
4. **Model role table:** as G1c (recommended), or inside G1b.

## G1b.1-G1b.4 as built

| Milestone | What | Behaviour change |
|---|---|---|
| Baseline first | `tests/routing_baseline.py` recorded `tests/baselines/routing_baseline.json` from the unchanged routing code: 66 requests x 3 configurations (private app with and without web research, hosted app) = 198 observations (route, reply kind, stand-in model use, local-only decision, confirmations). `tests/text_baseline.py` recorded the exact help texts and the identity and capability answers for 7 configurations (17 texts) | - |
| G1b.1 | `src/personal_agent/capabilities.py`: **43 capabilities**: 10 commands, 13 code routes, 3 research routes, the planner, 2 model routes and the 14 tools. Handlers, matchers and schemas are `module:attribute` strings; importing the module loads only `personal_agent` and itself. `tests/test_capabilities.py` checks each record against the code | None |
| G1b.2 | `tests/test_capability_routes.py`: every example and near miss, in every configuration where the capability exists, against the baseline (route, no model for code, no confirmation where none, local-only decision), plus private-only capabilities refused on the hosted app | None |
| G1b.3 | `chat.HELP`, `demo/session.HOSTED_HELP` and `about_reply` are built from `HELP_EXAMPLES`, `HELP_COMMANDS` and `ABOUT_LINES` in the registry. Each help entry and about line names its capability | None: all 17 texts identical to the baseline |
| G1b.4 | `ChatSession._handled_locally` takes its matcher functions from the registry (`capabilities.gateway_matchers`, the same 9 functions); help, the exit words and the session's own commands are unchanged | None: identical decisions to a verbatim copy of the old code on more than 2,500 requests in 3 session kinds |

Findings, recorded in the registry and not changed (G1b keeps behaviour as it was):
- `exit` / `quit` count as local commands, but in a chat session (the web UI) they reach the chat route; only the
  command-line loop ends the chat.
- Not in the local-only check, although they touch personal data:
  - the yes/no answer to a plan's offer;
  - direct answers from saved facts.

  The gateway's own personal-data check still runs on them.
- On the hosted app a bare date (`2026-11-03`) is refused as possible personal data before routing; in the private
  app it reaches the agent.

## G1b.5 design (concrete, 2026-11-04)

**Goal:** `ChatSession._ask` chooses the route by walking the registry's top-level route steps in order, instead of
its hand-written chain. Same precedence, same matchers, same handlers, same results.

**Registry (data only):** a capability that is a top-level route carries `route_step` (a step name) and
`route_order` (its place in the chain). Capabilities that share one parser share one step: the four to-do routes
are the step `todos`, the three note routes `notes`, the two about answers `about`. Commands, Cloud and Backup,
and the 14 tools have no step: they are not top-level routes (commands and Cloud/Backup are handled before `_ask`,
in `reply()`, exactly as now). `capabilities.route_steps()` returns the steps in order, and refuses a step whose
capabilities disagree on its order.

| Order | Step | Capabilities | Matches when (unchanged) |
|---|---|---|---|
| 1 | `plan_offer` | plan.offer_reply | a plan offered to add tasks on the previous message, and this one is yes or no |
| 2 | `remember` | memory.remember | "remember that ..." |
| 3 | `about` | about.identity, about.capabilities | `about_kind` |
| 4 | `calculator` | calc.arithmetic | `calculation_reply` gives an answer |
| 5 | `todos` | todos.add/list/complete/delete | `parse_todo_request` |
| 6 | `notes` | notes.save/read/list | `parse_note_request` |
| 7 | `verify` | verify.claim | `verification_request` |
| 8 | `research_task` | research.task | `parse_research_task`, on a local model or with remote routes |
| 9 | `research` | research.answer | research on and `is_research_request` |
| 10 | `planner` | plan.day | the assistant plans, a local model or remote routes, and `is_planning_request` |
| 11 | `memory_answer` | memory.answer | memory on and `answer_from_memory` answers (a store error: on to the next step) |
| 12 | `chat` | chat.fast | the assistant chats, a local model or remote routes, and `is_chat_request` |
| 13 | `agent` | agent.general | always: the fallback for anything not matched above |

**Code:** each step's body moves verbatim from `_ask` into its own `ChatSession` method (`_route_<step>`), which
returns the answer or `NOT_MINE` to pass to the next step. `_ask` takes the pending plan offer first (as now),
then loops over `route_steps()`. A table maps step names to methods, and a test checks that it covers exactly the
registry's steps. The router is code only: no model is asked which route to take, and the privacy gateway,
confirmations and answer checks stay where they are.

**Proof of equivalence:**
- The 198 baseline observations.
- A verbatim copy of today's `_ask` kept in the tests, compared with the new router on the corpus and on requests
  that match several steps at once. It compares the route, the answer, model use, confirmations and the stores
  after each request.
- The existing route, Cloud, Backup, hosted and destructive-action suites.

## G1b.5 as built (2026-11-04)

- `capabilities.py`: `route_step` / `route_order` on `Capability`, set from `TOP_LEVEL_ROUTES` (19 capabilities, 13
  steps); `route_steps()` checks the table (one order per step, no two steps on one order, `agent` last).
- `chat.py`: `_ask` loops over `route_steps()`; the 13 old blocks are `_route_<step>` methods, moved verbatim, each
  returning `NOT_MINE` when the request is not its own. `_ROUTE_METHODS` maps steps to methods.
- `tests/legacy_router.py`: the old `_ask` from be5a35f, generated verbatim, as the reference.
- `tests/test_registry_routing.py`: old and new compared on the 66 corpus requests and 20 multi-match requests, in
  all 3 configurations (route, reply, model use, confirmations, to-dos, notes, facts, corrections, plan offer);
  precedence, the step table, top-level eligibility, a malformed table refused, no model on code routes.
- One mismatch seen in the full suite and investigated: "memory backup" names its file by the clock to the second,
  and the two runs fell either side of a second. Not routing; the harness now replaces only that stamp.
- Results: the 198 baseline observations unchanged; old and new identical on 258 request runs; offline suite 3,329
  passed, 17 skipped.
