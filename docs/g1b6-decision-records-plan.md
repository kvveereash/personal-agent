# G1b.6: decision records (plan)

Status: **design approved** with the recommended decisions (2026-11-04). **G1b.6a committed** (67ff6b8).
**G1b.6b.1 committed** (213596a). **G1b.6c committed** (4c94f35). G0.3b committed (96792d8). **G1b.6b.2
implemented** (offline, not committed: waiting for review). See the "as built" sections at the end. Builds on G1b.5 (c92b370): routing by the
capability registry. Part of G1 (`docs/g1-orchestrator-plan.md`, `docs/g1b-capability-registry-plan.md`).

**Goal:** one structured record per request saying how Personal Agent handled it — which capability, route and
rule, which model, which tools how many times, what the person confirmed, how it ended, what the answer checks
did, how long it took and how many tokens it used — and nothing of what was said.

## 1. What exists today (inspected)

| Piece | Where | What it records | Gaps for G1b.6 |
|---|---|---|---|
| Stage timings | `chat.py` `ask` / `cloud_reply` → `_log_timings`, `<workspace>/logs/timings.jsonl`, renamed to `timings.1.jsonl` past 1 MB | at, route, model, ok, `context_s` / `model_s` / `other_s` / `total_s`. Never text. Write failure is swallowed (`OSError` only) | No line for help, commands, refusals or the length limit (they never reach `ask`). No capability, reason, tools, confirmations, outcome detail, checks, tokens, id |
| Hosted call diagnostics | `diagnostics.py`, on in the hosted app only (`demo/app.py` `diagnostics.enable()`), one stderr line per Groq call | call kind, model, HTTP status, outcome (exception class), latency, tokens, rate headers | Per call, not per request; no link to a request; server log is shared by all visitors |
| Token usage hooks | `llm.py`: `_track_token_usage_internal` (CrewAI LLM), `single_request` (cloud), streaming `seen.usage` — each calls `budget.note_usage` / `diagnostics.note_usage` / the benchmark probe | prompt and completion tokens when the provider reports them | The fast chat stream asks for usage only when counting is on (`stream_options`), so local chat tokens are often not reported |
| Research log | `research.py` `RequestLog` | `searches`, `fetches`, `search_results` counts; also queries, URLs, snippets, page text, user texts | Counts are safe; everything else is content |
| Failure classes | `failures.py` `FailureKind` (rate_minute, rate_day, budget, timeout, unreachable, auth, model_gone, too_large, server, empty, bad_request, unknown) and `classify(exc, provider)` | structured kind | Already code-only: reusable as the failure reason |
| Route state | `ChatSession._route` ("code", "calc", "chat", "research", "plan", "agent", "cloud"), `_corrections`, `_sources`, `_context_facts` | per-request flags | `_corrections` are sentences, one with a memory id (`answer_checks.py:177`); not codes |
| Gateway verdict | `cloud_gateway.check` → `Verdict(allowed, reasons)` | sentences ("it contains an email address", "it matches something in your notes") | Fixed phrases, but sentences; need codes |
| Confirmations | `make_confirm` (CLI: EOF/Ctrl-C → no), `ChatWorker._confirm` (web: 300 s timeout → no), tools' `self.confirm(...)`, `run_todo_request`, cloud approval | yes/no only | A timeout and an interruption both look like "no" to the session |
| Cancellation | `reply()` catches `KeyboardInterrupt` → `Reply("error", "Cancelled.")`; `ChatWorker.stop()` declines a pending confirmation | text only | No structured "cancelled" |
| Partial work | `ChatSession.reply` on error: `completed_actions(before, after)` and the streamed text → `failure_report` | text only | No structured "partial" |
| Hosted session | `DemoChatSession` (`demo/session.py`): a visitor folder per session (`sandbox.new_sandbox`), swept after a TTL; limits refuse before any model (too long, personal data, quota, busy, unverified budget, daily budget); several visitors' sessions in one Streamlit process, each on its own worker thread | — | Refusals are not recorded anywhere; any process-wide recorder would mix visitors |
| Registry | `capabilities.py`: 43 capability ids, `Execution`, `Privacy`, `Confirmation`, `route_step`, 14 tool names | — | The vocabulary for records: ids and names are fixed code text |

Execution paths (all to be covered):

1. **Commands and help** — `chat.reply()` before `ask`: `help`, the memory and history commands; also the length
   limit. No model.
2. **Deterministic code routes** — steps plan_offer, remember, about, calculator, todos, notes, memory_answer;
   verify's fixed replies; research's "search is off" reply.
3. **Local model** — chat, planner, research, agent on Ollama (`provider.is_local`).
4. **Session cloud provider** — the same routes when the chat provider is remote (Groq), and every route on the
   hosted app (`remote_routes = True`).
5. **Cloud mode** — `/cloud …` or the Cloud switch: gateway check → approval → `single_request`, no tools.
6. **Manual GPT-OSS backup** — `/backup …`: the same gateway with the backup provider, text-only check, never
   automatic (`BACKUP_OFFER_KINDS` only offers it in the failure reply).
7. **Agent and tools** — `_route_agent`: CrewAI with the request's tool groups; the 14 tools, the delete/update/
   forget confirmations, the web tools.
8. **Hosted demo** — `DemoChatSession.reply` → limits → `ChatSession.reply`.
9. **Failed and cancelled** — exceptions turned into `Reply("error", …)`, Ctrl-C, worker stop, confirmation
   timeout, cloud failures and empty answers.

## 2. Principles

- **Allowlist, not redaction.** A record is built only from values code already owns: registry ids and names,
  enum members, counts, durations, provider and model names from configuration. No field accepts a string that
  came from the person, a page, a tool argument, a model, or an exception message. Redaction of free text is not
  used, because it fails open.
- **One record per message**, written once, at the end, by whoever received the message first (outermost
  `reply`).
- **Never in the way.** Recording and writing never raise into the request and never change a reply, a route, a
  prompt or what is sent to a model.
- **Missing is explicit.** Every optional measure carries a status: `measured`, `not_reported` (the provider
  gave nothing), `not_applicable` (no model, no tool), or `unavailable` (the recorder could not see it).
- **Stays where the data is.** Records live in the same folder as the person's (or visitor's) data, never in a
  shared or remote place, and are never sent to a model or the cloud.

## 3. Data schema (version 1)

One JSON object per line. Field order fixed; unknown fields ignored by readers.

| Field | Type | Values | Notes |
|---|---|---|---|
| `v` | int | `1` | schema version |
| `id` | str | 32 hex chars | correlation id: `uuid4().hex`, new per message; also on the timings line (see §6) |
| `session` | str | 32 hex chars | the existing `ChatSession.session_id` (random per session, not linked to a person) |
| `at` | str | ISO 8601, seconds, local offset | when the message arrived |
| `app` | str | `private` \| `hosted` | |
| `entry` | str | `chat` \| `cloud` \| `backup` | how the message was sent (prefix or switch) |
| `capability` | str \| null | a registry id, e.g. `todos.add`, `cloud.send`, `memory.backup` | null only when refused before any capability was chosen (hosted limits, length limit) |
| `capability_name` | str \| null | the registry `name` of that id | static text from `capabilities.py` |
| `step` | str \| null | a `route_steps()` name | null for commands, cloud, backup and refusals |
| `route` | str | `none` \| `code` \| `calc` \| `chat` \| `research` \| `plan` \| `agent` \| `cloud` | `ChatSession._route` at the end; `none` for refusals |
| `execution` | str | `code` \| `model` \| `research` \| `cloud` \| `none` | from the registry capability, `none` for refusals |
| `reason` | str | a code from `REASONS` (§3.1) | why this capability / why refused |
| `model` | object \| null | `{"provider": "groq", "model": "openai/gpt-oss-120b", "local": false}` | provider and model from `ProviderConfig` names only (never the key env value, base URL or headers); null when no model ran |
| `tools` | object | `{"status": "measured", "calls": {"add_todo": 1}, "by_code": {"create_note": 1}, "web": {"searches": 1, "fetches": 1}}` | `calls`: tools the model invoked, by registry tool name; `by_code`: tools code ran itself (research saves, plan-offer adds); `web`: `RequestLog` counts. Never arguments, results, queries or URLs. `status: not_applicable` on routes with no tools |
| `confirmation` | object | `{"requested": 1, "approved": 0, "declined": 1, "timed_out": 0, "interrupted": 0}` | counts, all zero when none asked; cloud approval counts as one |
| `outcome` | str | `success` \| `partial` \| `failure` \| `cancelled` \| `refused` | §3.2 |
| `failure` | object \| null | `{"kind": "rate_minute", "exception": "RateLimitError"}` | `kind` from `FailureKind` (or `local_error`); `exception` the exception class name only, checked against `^[A-Za-z_][A-Za-z0-9_.]{0,79}$`. Never `str(exc)` |
| `checks` | object | `{"status": "ran", "codes": ["fact_conflict_warning"]}` | `status`: `ran` \| `not_applicable` (code answers); `codes` from `CHECK_CODES` (§3.1) |
| `latency_ms` | object | `{"total": 1834, "context": 41, "model": 1702, "other": 91}` | from the existing `_stage` timings, integers; `total` always measured |
| `tokens` | object | `{"status": "measured", "prompt": 812, "completion": 140, "calls": 2}` or `{"status": "not_reported"}` / `{"status": "not_applicable"}` / `{"status": "partial", "prompt": 812, "completion": null, "calls": 2, "unreported_calls": 1}` | sums over this message's model calls; never estimated |

Size: about 450–700 bytes per record.

### 3.1 Code lists (all in `decisions.py`, each value a fixed string)

`REASONS` — why a capability was chosen or the message refused:

- `step_matched` — a route step's matcher took it (the step says which);
- `fallback_agent` — no step matched;
- `command_matched` — a command or help;
- `plan_offer_answer` — yes/no right after a plan offer;
- `cloud_sent`, `backup_sent` — gateway passed and the person approved;
- `cloud_kept_local:<code>` — gateway refused, with the first `GATEWAY_CODES` code (`too_long`,
  `handled_locally`, `own_data`, `about_you`, `personal_data:<label>` for each fixed label such as `email`,
  `credential`, `follow_up`, `matches_local_data`, `close_to_local_data`, `empty`);
- `cloud_not_approved`, `cloud_off`, `backup_off`, `backup_text_only`, `cloud_key_missing`;
- `refused_too_long`, and on the hosted app `refused_personal_data`, `refused_session_quota`, `refused_busy`,
  `refused_limit_unverified`, `refused_daily_budget`, `refused_no_backup`;
- `research_search_off`, `verify_no_topic`, `verify_off` — fixed replies with no model call.

`CHECK_CODES` — what the answer checks (G1a) and the shaping did: `phishing_replaced`, `fact_conflict_warning`,
`unknown_todos_flagged`, `extra_structure_dropped`, `sentences_trimmed`, `plan_replaced`, `links_unverified`,
`unsearched_sources_flagged`, `unbacked_claim_flagged`, `unbacked_action_flagged`, `unsupported_terms_noted`. The
memory id that `answer_checks.py` puts in its correction sentence is not recorded.

`FailureKind` values plus `local_error` (an exception on the local model or in code, kind by class only).

### 3.2 Outcome rules

| Outcome | When |
|---|---|
| `success` | an answer, help or command reply was given (`Reply.kind` in answer, help, command) and nothing was refused |
| `refused` | a rule declined the message before any work: length limit, hosted limits, gateway kept it local, cloud/backup off, key missing, text-only backup check |
| `cancelled` | Ctrl-C during the request (`KeyboardInterrupt`), or the person declined the cloud approval, or the web worker stopped while waiting |
| `failure` | an error reply with nothing done and nothing shown |
| `partial` | an error reply after something was done (`completed_actions` non-empty) or after part of the answer was streamed |

A declined tool confirmation (for example "Delete to-do #3?" → no) is not a cancellation of the message: the
agent's reply still arrives, so the outcome is `success` with `confirmation.declined = 1`.

## 4. Storage

**Private app:** `<workspace>/logs/decisions.jsonl` next to `timings.jsonl`. `workspace/` is git-ignored and
already holds the person's data. Appended once per message with one `write` call on a file opened in append mode.

**Hosted app:** `<visitor sandbox>/logs/decisions.jsonl` — the same code, because the sandbox is the session's
workspace. Each visitor's records sit in that visitor's folder only and are deleted with it by `sandbox.sweep`
(TTL) or `remove_sandbox`. Nothing is added to the shared server log: `diagnostics` keeps its per-call lines
there as now.

**Not stored anywhere else:** no record goes to a model, the cloud gateway, memory, history, notes, the memory
backup, or the visitor's "Download my data" zip (see decision 4).

**Bounded growth:** rotation by size, as the timings log does, but kept to a fixed number of files:
`decisions.jsonl` → `decisions.1.jsonl` → `decisions.2.jsonl` at 1 MB each (`MAX_DECISIONS_BYTES`,
`KEEP_DECISION_FILES = 3`). Worst case 3 MB, about 4,000–6,000 records. Each record is capped: `tools.calls`
and `by_code` only registry tool names (at most 14 keys), `checks.codes` at most 12, every string field matched
against its code list or pattern.

**Retention by age:** at session start, delete rotated files whose newest record is older than
`DECISION_RETENTION_DAYS = 30`; the live file is rotated if its first record is older. The hosted app's sandbox
TTL is far shorter, so there the TTL applies.

## 5. Module architecture

```
capabilities.py   (data, unchanged except nothing)      failures.py  (FailureKind, classify: unchanged)
       │ ids, names, tool names                                │ kinds
       ▼                                                       ▼
decisions.py  (new; imports only stdlib, capabilities, failures)
   ├─ REASONS, CHECK_CODES, GATEWAY_CODES, Outcome, TokenStatus     code lists
   ├─ DecisionRecord (frozen dataclass, schema v1) + to_line()      one record
   ├─ validate(record) -> record                                    allowlist check, drops any bad field to null
   ├─ Recorder                                                      one per message; every method swallows errors
   │     capability(id) step(name) reason(code) route(r) model(provider) tool(name, by_code=False)
   │     web(log) confirmation(outcome) usage(prompt, completion) checks(codes) failure(exc, provider)
   │     outcome(kind) timings(dict) finish() -> DecisionRecord | None
   ├─ current() / recording(recorder)                               ContextVar for the llm.py usage hook only
   └─ DecisionLog(path, max_bytes, keep, retention_days, enabled)   write(record) never raises; rotate; prune
```

- `decisions.py` imports nothing from `chat.py`, `agent.py`, `llm.py` or `tools.py`, so no cycle; `chat.py`,
  `llm.py`, `tools.py`, `ui/worker.py` and `demo/session.py` import it.
- No side effect on import (no file, no thread). A `DecisionLog` touches the disk only when a record is written.
- The recorder is an object held by the session, passed explicitly where a callback is needed. The only
  process-wide piece is a `ContextVar` holding "this thread's current recorder" for the token hook in `llm.py`,
  set around one request in the thread that runs it. Usage seen with no current recorder (another thread, no
  request) is dropped, and the record says `not_reported` / `partial` rather than guessing.

## 6. Integration points (each one line or a small wrapper; no routing change)

| # | Where | What |
|---|---|---|
| 1 | `ChatSession.__init__` | `self.decisions = DecisionLog(workspace / DECISIONS_FILE, enabled=…)`; prune old files (never raises) |
| 2 | `ChatSession.reply` and `DemoChatSession.reply` | an outer `_recorded(entry, fn)` wrapper: opens a `Recorder` unless one is already open (the hosted `reply` opens it, the base `reply` inside reuses it), sets the ContextVar, runs, sets the outcome from the `Reply`, `finish()`, `decisions.write()` in `finally`. Any error in recording is swallowed there |
| 3 | `chat.reply()` (module) | an optional `note=None` keyword: help → `command.help`; a matched command → its capability id (a fixed map from command name, e.g. `"memory backup"` → `memory.backup`); too long → `refused_too_long`; `KeyboardInterrupt` → `cancelled`; other exceptions → `failure(exc, provider)` (kind and class only). Callers that pass nothing behave as now |
| 4 | `ChatSession._ask` | after the step that answers: `recorder.step(step)`, `reason("step_matched")` or `"fallback_agent"` |
| 5 | the `_route_*` methods with several capabilities | one line naming the capability from what the matcher already returned: `todos.<action>`, `notes.<kind>`, `about.<kind>`; the others have one capability per step |
| 6 | `_model_call(route)` and `_cloud` | `recorder.model(provider)` (the backup provider when chosen) |
| 7 | `tools.py` `_Tool` | an optional `on_run` callback field (default none); `_Tool.run` calls `on_run(self.name)` before the tool runs. `build_tools(…, on_tool=None)` sets it. The chat's `tools_factory` passes `lambda name: self._recorder_tool(name)`. Only the name is passed |
| 8 | research task and plan-offer code saves | `recorder.tool(name, by_code=True)` next to the existing `CreateNoteTool(...)._run` / `AddTodoTool(...)._run` calls |
| 9 | `_route_agent`, `_researched`, `_research_answer` | `recorder.web(log)` with the `RequestLog` counts, when a log exists |
| 10 | `ChatSession.__init__` confirm | `self.confirm = self._recorded_confirm(confirm)`: counts requested / approved / declined. A confirm implementation that knows more calls `decisions.note_confirmation("timed_out" \| "interrupted")` before returning False; the wrapper reads it (same thread, ContextVar). Used by `ChatWorker._confirm` (wait timed out) and `make_confirm` (EOF / Ctrl-C) |
| 11 | `_checked` and the shaping in `_chat_answer` / `_plan_answer` / `_cloud` | the check results gain a parallel `codes` tuple (additive field on the result; the sentences in `_corrections` stay as they are for the evaluation) and the recorder takes the codes |
| 12 | `cloud_gateway.check` | `Verdict` gains a parallel `codes` tuple; `kept_local_reply` still uses the sentences |
| 13 | `llm.py` usage hooks | next to each `budget.note_usage(...)`: `decisions.note_usage(usage)` (reads the ContextVar). `single_request`'s `prompt_tokens` / `completion_tokens` go to the recorder directly in `_cloud`. Nothing sent changes; `stream_options` is not added |
| 14 | `_log_timings` | adds `"id"` (the correlation id) to the timings line, and hands its stage dict to the recorder. The timings file is otherwise unchanged |
| 15 | `DemoChatSession._limited_reply` | one `recorder.reason("refused_…")` per refusal branch |

Not touched: `agent.py`, `budget.py`, `demo/app.py`, the G0.3 docs and tests (the other session's files), routing
order, matchers, handlers, prompts, provider settings and defaults, `providers.toml`, `.env`.

## 7. Retention and cleanup

- Size rotation at every write (cheap `stat`), 3 files of 1 MB.
- Age pruning at session start, 30 days.
- Hosted: the sandbox TTL removes everything; no separate rule.
- `history clear` stays as it is (decision records hold no conversation). Optional later: a `decisions clear`
  command (decision 5).
- A switch: `PA_DECISIONS=off` turns recording off (no file written, nothing else changes). No change to
  `providers.toml` (decision 2).

## 8. Privacy threat analysis

| # | Threat | Where it could come from | Control | Test |
|---|---|---|---|---|
| T1 | Request or answer text written to the record | a free-text field, a reason built with f-strings, a correction sentence | no free-text field; codes from fixed lists; `validate()` before writing nulls any value not in its list or pattern | canary strings in every corpus request, setup and stand-in answer never appear in `decisions*.jsonl` bytes |
| T2 | Credentials | an exception message with a key, a header, a base URL | never `str(exc)`; provider fields are `ProviderConfig.name` / `model` only | the fake keys of the existing secret tests never appear in the records |
| T3 | Personal data in tool arguments or results | note names ("divorce lawyer"), to-do titles, memory text, memory ids, search queries, URLs | only tool names and counts; web only `searches` / `fetches` numbers; the memory id in the fact-conflict correction is dropped | canaries as note names, to-do titles, memory text, queries and URLs |
| T4 | Sensitive exception text | a provider error echoing the prompt, a path with the user name | `FailureKind` plus a class name matching a strict pattern | an exception whose message holds a canary and a path |
| T5 | Behaviour profiling from metadata | capability, time and counts show what someone does and when | kept in the person's own workspace (or the visitor's own folder), never sent anywhere; seconds-level time only; no message lengths (no fingerprinting); 30-day / TTL limit | — (design review) |
| T6 | Cloud boundary | a record about a cloud message being sent to the cloud, or the gateway's matched data named | records are local files only; a gateway refusal records a code (`personal_data:email`), never what matched or where in the stores beyond the fixed category | the cloud tests assert the request body sent is unchanged with recording on and off |
| T7 | Hosted cross-visitor leak | a shared file, a process-wide recorder, a ContextVar left set | per-sandbox file; recorder per session; ContextVar set and reset around each request in its own thread | two hosted sessions on two threads at once: each file has only its own ids |
| T8 | Logging breaks the assistant | disk full, read-only folder, a bug in a recorder method, a serialisation error | every recorder method and `write` catches `Exception`; the wrapper's `finally` is guarded; replies are produced before the record is finished | fault injection: each recorder method raising, `open` raising, the path being a directory; replies identical to a run with recording off |
| T9 | Uncontrolled growth | a loop, a long session, many visitors | one record per message, field caps, 3 × 1 MB, age pruning, sandbox TTL | 10,000 records written: never more than 3 files, each ≤ 1 MB + one record |
| T10 | Records mistaken for an audit trail | someone trusts them as proof | documented as diagnostics: not signed, editable by the person; no security decision reads them | — |
| T11 | Exposure through exports and backups | "Download my data", `memory backup` | neither includes `logs/` today; unchanged (decision 4) | export zip has no `decisions` entry |

## 9. Test strategy (offline; no live calls)

1. **Schema and validator** (`tests/test_decisions.py`): every field type and value list; `validate` nulls any
   value outside its list; `to_line` round-trips; record size within bounds.
2. **Never in the way:** fault injection per recorder method and per writer step; the reply text, kind, route and
   stores are identical to a run with `PA_DECISIONS=off`, across the routing corpus.
3. **One record per message, right capability:** the 66-request corpus × 3 configurations from
   `routing_baseline.py`: one line per message, `capability` and `step` consistent with the 198 baseline
   observations (`route` equal, capability's step equal to the step that answered); help and commands included.
4. **No behaviour change:** `test_routing_baseline`, `test_registry_routing` (legacy equivalence), the text
   baseline and the full suite pass unchanged with recording on.
5. **Canaries:** unique strings in requests, setups, notes, to-dos, memories, stand-in model answers, tool
   arguments, search queries, URLs, exception messages and fake keys; none appears in any `decisions*.jsonl`.
6. **Paths:** local model, session cloud provider, cloud mode (sent, kept local for each gateway code, not
   approved, off, key missing, failure kinds, empty answer), backup (sent, text-only refusal, failure), the agent
   with tool calls (stand-in calling tools), research with web counts, hosted refusals (each code).
7. **Confirmations:** delete to-do yes / no; memory forget; cloud approval yes / no; web-worker timeout (patched
   `CONFIRM_TIMEOUT_S`); CLI EOF and Ctrl-C.
8. **Outcomes:** success; failure (each `FailureKind` via the existing `test_failures.py` fakes — read only);
   partial (a tool change then an error; a streamed answer then an error); cancelled (Ctrl-C; declined approval).
9. **Tokens:** a stand-in reporting usage → `measured`; reporting none → `not_reported`; a code route →
   `not_applicable`; two calls, one unreported → `partial`.
10. **Hosted isolation:** two `DemoChatSession`s on two threads at once; each sandbox file holds only its session id;
    `sweep` removes the records with the sandbox.
11. **Growth and retention:** rotation at 1 MB to 3 files; age pruning; a corrupt line in an old file does not stop
    pruning or writing.
12. **Correlation:** the timings line and the decision record of one message share `id`.

## 10. Example records (illustrative; no real data)

A calculator request (code, no model):
```json
{"v":1,"id":"6f1c0b2e9a3d4e5f8a7b6c5d4e3f2a1b","session":"0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a","at":"2026-11-04T15:02:11+05:30","app":"private","entry":"chat","capability":"calc.arithmetic","capability_name":"Calculator","step":"calculator","route":"calc","execution":"code","reason":"step_matched","model":null,"tools":{"status":"not_applicable"},"confirmation":{"requested":0,"approved":0,"declined":0,"timed_out":0,"interrupted":0},"outcome":"success","failure":null,"checks":{"status":"not_applicable","codes":[]},"latency_ms":{"total":3},"tokens":{"status":"not_applicable"}}
```

The agent deleting a to-do on the local model, the person declining:
```json
{"v":1,"id":"…","session":"…","at":"2026-11-04T15:04:40+05:30","app":"private","entry":"chat","capability":"agent.general","capability_name":"Agent with tools","step":"agent","route":"agent","execution":"model","reason":"fallback_agent","model":{"provider":"ollama","model":"qwen3.5:2b","local":true},"tools":{"status":"measured","calls":{"list_todos":1,"delete_todo":1},"by_code":{},"web":{"searches":0,"fetches":0}},"confirmation":{"requested":1,"approved":0,"declined":1,"timed_out":0,"interrupted":0},"outcome":"success","failure":null,"checks":{"status":"ran","codes":[]},"latency_ms":{"total":9120,"context":38,"model":9010,"other":72},"tokens":{"status":"measured","prompt":2140,"completion":96,"calls":2}}
```

A `/cloud` message the gateway kept local:
```json
{"v":1,"id":"…","session":"…","at":"2026-11-04T15:06:02+05:30","app":"private","entry":"cloud","capability":"cloud.send","capability_name":"Send one message to the cloud model","step":null,"route":"cloud","execution":"cloud","reason":"cloud_kept_local:personal_data:email","model":null,"tools":{"status":"not_applicable"},"confirmation":{"requested":0,"approved":0,"declined":0,"timed_out":0,"interrupted":0},"outcome":"refused","failure":null,"checks":{"status":"not_applicable","codes":[]},"latency_ms":{"total":12},"tokens":{"status":"not_applicable"}}
```

A `/backup` message after approval, failed on the per-minute limit:
```json
{"v":1,"id":"…","session":"…","at":"2026-11-04T15:07:30+05:30","app":"private","entry":"backup","capability":"backup.send","capability_name":"Send one message to the backup model","step":null,"route":"cloud","execution":"cloud","reason":"backup_sent","model":{"provider":"groq","model":"openai/gpt-oss-120b","local":false},"tools":{"status":"not_applicable"},"confirmation":{"requested":1,"approved":1,"declined":0,"timed_out":0,"interrupted":0},"outcome":"failure","failure":{"kind":"rate_minute","exception":"RateLimitError"},"checks":{"status":"not_applicable","codes":[]},"latency_ms":{"total":640,"model":611,"other":29},"tokens":{"status":"not_reported"}}
```

A hosted visitor over the session quota:
```json
{"v":1,"id":"…","session":"…","at":"2026-11-04T15:09:12+00:00","app":"hosted","entry":"chat","capability":null,"capability_name":null,"step":null,"route":"none","execution":"none","reason":"refused_session_quota","model":null,"tools":{"status":"not_applicable"},"confirmation":{"requested":0,"approved":0,"declined":0,"timed_out":0,"interrupted":0},"outcome":"refused","failure":null,"checks":{"status":"not_applicable","codes":[]},"latency_ms":{"total":1},"tokens":{"status":"not_applicable"}}
```

(Capability names are the registry's `name` values today. Ids, times and token counts are made up.)

## 11. Milestones, migration and rollback

| Milestone | Scope | Proof |
|---|---|---|
| **G1b.6a** | `decisions.py` (schema, code lists, validator, recorder, writer, rotation, pruning); the outer wrapper; commands, help, length limit, code routes, step and capability, outcome, latency, correlation id on the timings line | tests 1–5, 11, 12; full suite |
| **G1b.6b** | model and provider; tool counts (`_Tool.on_run`); web counts; confirmations with timeout / interruption; check codes; token usage through `llm.py` | tests 6–9 for the private app |
| **G1b.6c** | cloud and backup (gateway codes, approval, failures); hosted refusals and isolation | tests 6 (cloud, backup, hosted), 10; full suite |

- **Migration:** additive. A new file appears in `workspace/logs/`; `timings.jsonl` keeps its format plus one
  field (`id`). Schema has `v`; a later version bumps it and readers skip lines they do not know. No database, no
  change to stored data.
- **Rollback:** `PA_DECISIONS=off` (no code change), or revert the milestone's commit. Existing record files are
  inert and can be deleted. Nothing else reads them.
- **Coordination:** `llm.py`'s usage hooks sit next to the G0.3 budget calls. G1b.6b adds one line beside each and
  changes nothing of the budget's; if the G0.3 session is still changing that area then, G1b.6b waits for it.

## 12. Decisions needed

1. **Milestones:** three (6a, 6b, 6c) as above (recommended), or one.
2. **Switch:** on by default with `PA_DECISIONS=off` to disable (recommended), or off by default, or a new
   optional `[logging]` setting read with a default (no edit to `providers.toml` either way).
3. **Retention:** 3 × 1 MB and 30 days (recommended), or other limits.
4. **Download my data:** leave records out of the hosted export (recommended: they are diagnostics, not the
   visitor's content), or add `decisions.json`.
5. **A `decisions clear` command and a `decisions` summary command:** later (recommended), or in G1b.6.
6. **Correlation id on the hosted server-log diagnostics lines:** no (recommended: it would tie a visitor's
   folder to the shared log), or yes.
7. **Timestamps:** to the second (recommended, matches timings), or rounded to the minute for less precision.

## 13. Known limits

- Tool counts cover the 14 registry tools; CrewAI's own internal steps (retries, parsing failures) are not
  counted.
- Local fast-chat token usage is usually `not_reported`, because the stream does not ask for usage and G1b.6 does
  not change what is sent.
- If CrewAI runs a model call on a thread other than the request's, that call's usage is `unavailable` for the
  record (the ContextVar does not cross threads), and the record shows `partial` rather than a guess.
- Records are diagnostic, not tamper-proof.

## G1b.6a as built (2026-11-04)

- `src/personal_agent/decisions.py` (new): schema v1, the reason codes, `Recorder` (every method guarded),
  `validate` (allowlist: any value off its list or pattern becomes null; the capability name is always re-read from
  the registry; unknown fields are dropped), `DecisionLog` (append, 3 × 1 MB rotation, 30-day pruning, never
  raises), `PA_DECISIONS=off`.
- `chat.py`:
  - `ChatSession.recorded(entry, run)` wraps each message: `reply()` uses it for chat, `/cloud` and `/backup`,
    and the CLI's `chat_loop` gets it through `run_chat`;
  - module `reply()` takes an optional `note` (help or a command by name, the length limit, Ctrl-C, a failure);
  - `_ask` records the step that answered; the about, to-do and note steps name their capability; the
    research-off and verify fixed replies and every cloud-gateway branch give their reason;
  - the timings line carries the record's `id`.
- **Adjustments to the design:**
  - every group (`model`, `tools`, `confirmation`, `checks`, `tokens`) is an object with a `status`; in G1b.6a
    it is `not_applicable` when nothing of that kind can have happened (no model on a code route, no tools on
    the cloud, nothing before a refusal) and `unavailable` otherwise, never a guess;
  - a new reason `verify_search_off`;
  - a provider error reaches the record as the class `llm.py` raises (`ProviderUnavailable`), never its text.
- **Not yet recorded (G1b.6c):** the hosted app's help and its refusals before `ChatSession.reply`; there the
  message has no record yet.
- **Tests:** `tests/test_decisions.py` (42). They cover:
  - the schema, the validator and recorder safety;
  - the switch, rotation, pruning and a failed write;
  - one record per message on the routing corpus in both private configurations, agreeing with the baseline
    routes;
  - capability naming, fixed-reply reasons, and the outcomes (cancelled, failure, partial, refused);
  - every cloud and backup branch;
  - canaries and fake keys never in the file;
  - identical replies under five recording faults;
  - the CLI, the hosted folder, and the shared timings id.
- **Offline suite:** 3,371 passed, 17 skipped.

## G1b.6b.1 as built (2026-11-04)

Split from the old G1b.6b on 2026-11-04: G1b.6b.2 (token usage, in `llm.py` next to the G0.3 budget hooks) waits
until G0.3 is committed. The G0.3 session confirmed that `tools.py` is outside its work, and asked that the hook let
every exception through unchanged (it does: `try/finally` only, and a test).

- **Design correction:** CrewAI never calls `BaseTool.run` for the model's tools. Both of its paths, text-parsed
  calls and native function calls, end at the structured tool's `func`, which is the tool's own `_run`. So the hook
  is a decorator on each of the 14 `_run` methods (`tools._counted`), not on `run`.
- **`tools.py`:**
  - `_Tool.on_run` (optional) and `build_tools(..., on_tool=None)` / `build_research_tools(..., on_tool=None)`;
  - a tool with an `on_run` counts as the model's call;
  - a tool code creates itself reports to the current thread's sink (`decisions.code_tools`) as `by_code`;
  - the name only is passed; results and exceptions pass through.
- **`decisions.py`:**
  - the measured shapes: model (provider, model, local); tools (calls, by_code, web, stores_changed);
    confirmation (requested, approved, declined, timed_out, interrupted, by_subject); checks (codes);
  - `in_tools` and `in_confirm` in `latency_ms`;
  - the per-thread confirmation note;
  - the validator keeps only known tool names, subjects, stores and codes, whole bounded counts, and
    name-shaped provider and model values.
- **`chat.py`:**
  - `confirm` is wrapped once in `__init__`, before the tools and commands get it. It returns the answer
    exactly as given, and reads it by truthiness, as the callers do;
  - the model is recorded when `_stage("model")` opens, where every real model call runs (so a code-run
    research search with no page shows no model);
  - web counts come from each research log;
  - check codes come from `CheckedAnswer.codes` and, at the shaping and flag call sites, from whether a step
    changed the answer (links and quotes by their markers);
  - which stores changed comes from the existing before-snapshot and one after-snapshot;
  - an exception with `partial=True` (the G0.3 refusal partway) makes the outcome partial.
- **`answer_checks.py`:** `CheckedAnswer.codes`, parallel to the sentences, which are unchanged.
- **`ui/worker.py`:** a confirmation that times out is noted `timed_out`, and one ended by `stop()` is noted
  `interrupted`. `make_confirm` notes EOF and Ctrl-C as `interrupted`.
- **A declined destructive action:** the tool is counted as run, the confirmation is `declined` for that tool's
  subject, and `stores_changed` does not list the store.
- **Compatibility:** schema v1, same fields; groups gained keys. A G1b.6a record still validates.
- **Tests:** `tests/test_decision_details.py` (30) and the updated `tests/test_decisions.py` (42).
- **Offline suite:** 3,401 passed, 17 skipped.

## G1b.6c as built (2026-11-04)

The G0.3 session confirmed `demo/session.py` is outside its work, with two conditions, both kept and tested:
- an early exit stays free (no quota, ledger, slot or send; "busy" never releases what it never took);
- refusal records hold the exit code only.

- **`demo/session.py`:**
  - `DemoChatSession.reply` runs inside `ChatSession.recorded()`, so every hosted message has one record in
    the visitor's folder;
  - each exit in `_limited_reply` adds one `_decide` line: help, too long, personal data, session quota (both
    checks), busy, daily budget unverified, daily budget used;
  - wording, order and limit logic are unchanged;
  - the record is written in the outer `finally`, after the concurrency slot is released.
- **`chat.py`:**
  - `recorded()` reuses an open record and corrects its entry (`/cloud`, `/backup`), so a message that goes
    on into `ChatSession.reply` still has one record;
  - an exception that escapes is recorded by class (outcome failure) and re-raised;
  - a route step that raises is named in the record, before the exception goes on. Before this, a failing
    agent message had capability null in both apps;
  - a token-budget refusal (`BudgetExhausted`, found by class name in the cause chain, read by `wait_s`,
    `reason` and `partial` with defaults) gets a failure `detail` code and outcome refused, or partial when
    it came partway.
- **`decisions.py`:**
  - the five hosted reason codes, which were missing from the G1b.6a list (the G1b.6c design wrongly said
    they existed);
  - `FAILURE_DETAILS` (`token_budget_full`, `token_budget_too_large`, `token_budget_unavailable`), optional in
    `failure` and allowlisted;
  - explicit outcome precedence: cancelled, partial, refused, failure, success;
  - `set_entry`, `refused`, `escaped`.
- **Compatibility:** schema v1; the only addition is the optional `failure.detail`.
- **Not recorded, by design:**
  - an exit word answered on the page itself (`ui/page.py`, shared with the private app);
  - a message `submit()` refuses while the worker is busy or not ready;
  - a session that fails to start (no visitor folder).
- **Tests:** `tests/test_hosted_decisions.py` (30). They cover:
  - the seven exits and the help;
  - slot, quota and ledger accounting with recording on and off;
  - one record for messages that reach `ChatSession.reply`;
  - the four budget refusals, outcome precedence and allowlisted details;
  - an escaping exception;
  - replies unchanged under six recording faults;
  - three concurrent visitors.
- **Results:** hosted suites and routing baselines 310 passed, 2 skipped; offline suite 3,431 passed, 17
  skipped.

## G1b.6b.2 as built (2026-11-04)

Started after G0.3b was committed (96792d8). The G0.3 session confirmed `llm.py` and `budget.py` are free, with
these conditions:
- the hook must never raise inside `budget.guarded`;
- `counting` is left alone, and a local stream with no usage is recorded as unknown, not 0;
- numbers only.
It also suggested hooks at the single-call and agent sites. Those are covered without hooks (below), so nothing
is counted twice.

- **One source per path, never an estimate:**
  - **agent and research crew** (CrewAI, local or Groq): a snapshot of the model object's own counters
    (`get_token_usage_summary`) before and after each `_stage("model")`. The object is per session;
  - **hosted streams** (chat, planner, summary on Groq): one guarded line in `llm._stream_remote_call`,
    `decisions.note_usage(...)`, beside `budget.note_usage`, into a per-thread sink opened for the stage;
  - **Cloud and Backup:** `single_request`'s result tokens, into the same sink, inside the model stage;
  - **local streams:** no usage is requested (unchanged), so `not_reported`.
- **`tokens` in the record:**
  - `not_applicable` when no model ran;
  - `measured` (prompt, completion, calls that reported) when every stage reported;
  - `partial` with `unreported_stages` when some did not;
  - `not_reported` when none did;
  - `unavailable` when the stage's usage could not be read;
  - measured zeros for a token-budget refusal before the first call, when nothing was sent.
- **`decisions.py`:** the sink (`begin_usage` / `end_usage`), `note_usage` (objects, dicts, Ollama's names; whole
  numbers only; never raises), `counters_delta`, `Recorder.usage`, the status rules and the validator.
- **`chat.py`:** `_stage("model")` opens and closes the sink and takes the snapshots; `_cloud` notes the result's
  tokens.
- **Compatibility:** schema v1; `tokens` gained keys and two statuses (`partial`, `not_reported`).
- **Tests:** `tests/test_decision_tokens.py` (18). They cover:
  - the readers and the status rules;
  - a hosted stream, a hosted agent turn, Cloud and Backup;
  - what is sent and the budget's accounting, identical with recording on and off;
  - a reader failure that changes nothing;
  - a refusal before the first call;
  - three visitors streaming at once;
  - an unchanged local stream request;
  - a failure partway that keeps the tokens already reported.
  Two earlier tests now expect measured tokens: Cloud 40/20 with 1 call; a real CrewAI agent turn 20/10 with 2
  calls.
- **Results:**
  - G0.3 tests, decision tests and token tests: 240 passed;
  - hosted, baseline, cloud, backup and benchmark suites: 293 passed, 2 skipped;
  - offline suite: 3,449 passed, 17 skipped.

