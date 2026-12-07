# W8: shared infrastructure and multi-worker safety (audit and plan)

Date 2026-11-20. Companions: `docs/react-fastapi-architecture.md`, `docs/react-fastapi-migration-roadmap.md`.

**Status:**
- The plan is approved, with the recommended decisions: D1 retire the session quota for signed-in people, D2 usage
  controls mandatory, D3 two workers on one host, D4 database rows for chat progress, D5 no revocation cache.
- **W8a–W8f are built** (§9–§14): the API is tested as several real worker processes on one database, the fixes W8e found are in, and the Streamlit app shares the limits and the account-deletion cut-off (W8f). What remains is the staging run (W9, §14.4).

**Goal:** any number of FastAPI workers, on any number of hosts, plus the Streamlit app, can share one PostgreSQL
database without any of them getting around a shared limit, judging another's running work as dead, or losing a
sign-out.

## 1. Summary

**What already works across processes:**
- the per-person and shared daily usage limits (G3.4 `UsageLedger`, in the database);
- the tasks and every person's data (tenant stores, the G2 task store with per-owner locks).

**What doesn't** (seven things): each lives in one process's memory, or in a file on one host's disk:

| # | State | Where it is now | What goes wrong with 2+ workers or hosts |
|---|---|---|---|
| 1 | Daily message budget (`DailyLedger`) | `usage.json` under a file lock | each host has its own count: N hosts allow N times the budget |
| 2 | Per-minute token window (G0.3 `TokenBudget`) | `tokens.json` under a file lock | each host has its own window, so together they exceed Groq's per-organisation limit and hit 429s |
| 3 | App-wide concurrency (`Concurrency`) | a semaphore in memory | each worker allows `max_concurrent`: N workers allow N times |
| 4 | Open chats (W4 `ChatHub`) | worker threads, the pending question, the reply kept for a disconnected client, and the session quota, all in memory | a question can't be answered from another worker; `GET /api/chat` on another worker sees nothing; each worker allows a person one message at a time (so N at once overall); the quota resets on every worker |
| 5 | Session revocation (W6 `Revocations`) | a dictionary in memory | a sign-out on worker A doesn't stop a copied cookie on worker B, and a restart forgets it |
| 6 | Task runs and recovery (W5 `TaskHub`, G2 `Recovery`) | one thread per person per process; recovery runs when a person's service opens | a second worker opening the same person's tasks judges a step that is really running as cut off, and can mark it interrupted |
| 7 | Session quota (`SessionQuota`) | in memory, per browser session or per API chat | same as 4: per worker |

**The plan:**
- Move each of these into the database, following the pattern G3.4 already proved on Neon: short transactions
  under transaction-scoped advisory locks (safe through PgBouncer's transaction mode), plus conditional single-row
  updates where one row is enough.
- Make every running thing (a concurrency slot, a chat run, a task run) a **lease** with a heartbeat, so a crashed
  worker's claim expires.
- Use the **database's clock** for every window, lease and day boundary.
- Fail closed everywhere: if a limit can't be checked, the request is refused.

**Rollout:** in six steps (W8a–W8f), behind a setting. The schema change is **additive only**: new tables, and no
change to the version of an existing store, so the Streamlit app running today keeps working against a database the
new code has used.

## 2. Audit

### 2.1 Daily shared usage ledger
- **`demo/limits.DailyLedger`:** counts *messages* per UTC day in `usage.json`, with a `filelock` and an atomic
  rename. It is fail-closed (`LimitUnavailable`). The module's own docstring says it is not shared between instances.
  - The Streamlit app gets one per process (`demo/app._shared`, `st.cache_resource`).
  - The API gets one per process (`ChatHub.ledger`) from the same `PA_DEMO_ROOT/usage.json`.
  - The two share a count only when they run on the same disk.
- **G3.4 `UsageLedger`** (`usage_controls.py`): already in the database.
  - `pa_usage_totals(day, scope, key)` holds requests, tokens, cost and neurons per person (`user`), per provider
    and for the whole app (`app`).
  - `pa_usage_active` holds running requests.
  - Every write runs under one transaction-scoped advisory lock (`personal_agent:usage`), and any database error
    refuses (`UNVERIFIED`).
  - It covers **model calls** and **cost**, not messages, and is on only when `PA_USAGE_CONTROLS` is set.
  - Its day is computed from the **worker's** clock.

### 2.2 Per-minute token window (G0.3)
- **`budget.TokenBudget`:** a 60-second sliding window of reservations in `tokens.json`. Its semantics:
  - each entry is an id, a time, tokens, and whether it finished;
  - admission holds room for an agent run's second call;
  - settling moves an entry to its finish time;
  - a 429 blocks every call until Groq's retry-after;
  - Groq's remaining-tokens header can only tighten the window.
- It is enabled **process-globally** (`budget.enable`). Groq's limit is per organisation, so every host and app must
  share one window.

### 2.3 Application-wide concurrency
- **`demo/limits.Concurrency`:** a `BoundedSemaphore` per process.
- **G3.4 `pa_usage_active`:** already caps running requests per person and per provider across processes. A slot
  left by a dead process is dropped after `STALE_SLOT_S` = 15 minutes.
- So, with usage controls on, a shared provider-wide cap exists; the per-process semaphore just sits on top of it.

### 2.4 Open chats (W4)
- **`ChatHub`:** keyed by tenant in one process. Each `Chat` holds:
  - a `ChatWorker` thread that owns a `DemoChatSession` (CrewAI objects);
  - the `SessionQuota`;
  - `last`, the finished reply kept for a client that disconnected.
- Confirmations block the worker thread (`CONFIRM_TIMEOUT_S` = 300 s), and only an in-process call can answer them.
- The SSE stream reads the worker's memory every 50 ms.
- Saved history is already in the database (`pa_turns`).

### 2.5 Session revocation (W6)
- **`api/session.Revocations`:** a dictionary from session id to expiry, per process, lost on restart. W6
  documented this limit.
- The cookie itself is stateless: Fernet-encrypted claims plus a random `sid`.

### 2.6 Background task execution and recovery (W5, G2)
- **`TaskHub`:** one `TaskService` per person per process. A run is a daemon thread on the person's chat session.
- **`TaskStore`:** every change runs under `pg_advisory_xact_lock("…task_store:owner:<tenant>")`, and
  `start_step` claims a step atomically. Two executors therefore never run the *same step* at once, and duplicate
  *starts* are refused by the state machine.
- **Recovery is the real hazard.** `Recovery.reconcile()` (and `TaskService.recover()`, which the Streamlit page also
  calls) treats **every** step marked `running` as cut off. That is correct only when one process runs that owner's
  tasks. With two workers, or with Streamlit and the API on the same database, opening a service on worker B while A
  runs a step makes B mark it interrupted. Its outcome becomes "unknown", the task waits for the person, and A's next
  store call is refused.
- **Version lock:** `TaskStore` refuses a store whose schema version is newer than its code (`migrate`). So a
  version bump by the new code would stop the current Streamlit app opening tasks at all.

### 2.7 Transactions and locking
- **`db.Connection.begin_write(lock)`:**
  - SQLite: `BEGIN IMMEDIATE` (the whole file).
  - PostgreSQL: `BEGIN` then `pg_advisory_xact_lock(hashtextextended(lock))` as the first statement, so COMMIT or
    ROLLBACK releases it. This is safe through Neon's transaction-mode PgBouncer (G3.6).
  - READ COMMITTED: later statements see what the previous lock holder committed.
- **`pg_pool`:** one bounded pool per database per process (default 5, ceiling 20), with prepared statements off
  for the pooler.
- **No LISTEN/NOTIFY:** it isn't usable through a transaction-mode pooler. Coordination has to poll.

### 2.8 The Streamlit app
- **Staging:** it runs on Streamlit Community Cloud against Neon, with its file limits on that host's disk and its
  semaphore in memory.
- **Sessions:** its sign-in is Streamlit's own OIDC cookie, not the API's, so W6's revocation never reaches it.
  Account deletion in Streamlit signs out that browser only.
- **Preview database:** the roadmap gives the preview API its **own Neon branch** until cutover (W10). So until W10,
  Streamlit and the API never share a database, but they **do** share one Groq organisation (G0.3's window).

## 3. Target architecture

### 3.1 Principles
1. **One source of truth, the database.** Nothing that limits or coordinates lives only in a process or on a disk.
2. **Short transactions, explicit locks.** Every check-and-reserve is one transaction. Where it reads several rows,
   it takes a transaction-scoped advisory lock first, as the existing stores do. Where one row is enough, it is a
   single conditional `UPDATE … RETURNING`, so the row lock does the work.
3. **The database's clock.** Windows, leases and UTC days use `now()` from PostgreSQL, so workers with skewed clocks
   agree. SQLite keeps the process clock: one machine, one clock.
4. **Leases with heartbeats.** Anything running (a concurrency slot, a chat run, a task run) is a row that expires
   unless its worker renews it. A dead worker's claim lapses in about a minute, not 15.
5. **Fail closed.** Any database error refuses with the existing `UNVERIFIED` / `LimitUnavailable` wording, and the
   API answers 503. A worker that can't renew its lease stops before its next step.
6. **Additive schema.** New tables only (`CREATE TABLE IF NOT EXISTS`, created under a transaction-scoped lock, as
   G3.4 does). No existing table changes and no store version moves, so the code running today keeps working.
7. **Same interfaces.** Each primitive keeps its current Python interface (`reserve`, `remaining`, `acquire`,
   `release`, `admit`, `settle` …). The engine and both apps change only where the object is built.

**Worker identity:** each process gets `worker_id = "<host>:<pid>:<random>"` at start. It is used only for leases
and never shown.

### 3.2 New tables (all additive)

| Table | Columns | Holds |
|---|---|---|
| `pa_token_window` | `id` PK, `model`, `at` (epoch s, DB time), `tokens`, `finished` | G0.3 reservations; index on (`model`, `at`) |
| `pa_token_state` | `model` PK, `blocked_until`, `groq_remaining`, `groq_reset`, `groq_included` (JSON) | G0.3's 429 block and Groq-header view |
| `pa_slots` | `id` PK, `kind` (`app`, `provider`, `user`), `key`, `tenant_id`, `holder`, `expires_at` | running requests (replaces the semaphore; later absorbs `pa_usage_active`) |
| `pa_session_revoked` | `sid_hash` PK (SHA-256 of `sid`), `expires_at` | ended sessions (W6) |
| `pa_session_floor` | `tenant_id` PK, `not_before`, `expires_at` | "every session of this person issued before" (account deletion, sign-out everywhere) |
| `pa_chat_runs` | `tenant_id` PK, `run_id`, `chat_id`, `holder`, `lease_expires_at`, `status`, `stage`, `partial`, `question`, `answer`, `reply` (JSON), `quota_used`, `updated_at` | one person's chat run: who is answering, its progress, its question, and its reply for a client that disconnected |
| `pa_task_leases` | `task_id` PK, `owner`, `holder`, `fence` (bigint), `lease_expires_at` | which worker runs a task right now |

The **daily message budget** needs no new table: it is `pa_usage_totals` with `scope = 'app_messages', key = 'app'`
(its `requests` column).

### 3.3 Atomic daily budgets and the shared daily cost
- **Messages per day** (today's `DailyLedger`):
  - one statement: `INSERT … ON CONFLICT DO NOTHING`, then
    `UPDATE pa_usage_totals SET requests = requests + 1 WHERE day = :today AND scope = 'app_messages' AND key = 'app'
    AND requests < :budget RETURNING requests`;
  - no row returned means the budget is used up;
  - the row lock makes it race-free with no extra lock, and `:today` comes from the database;
  - `remaining()` is a plain read.
- **Requests, tokens and cost per day** (person, provider, app): G3.4's `admit` / `settle` / `release`, unchanged in
  logic, with the day taken from the database clock instead of `time.time()`.
- **Make G3.4 mandatory for hosted database deployments.** Today the shared daily cost limit
  (`UsagePolicy.daily_cost_usd`) applies only when `PA_USAGE_CONTROLS` is on. **Decision D2.**
- **Lock:** G3.4's single `personal_agent:usage` lock serialises every admission. That is fine at this scale: each
  transaction is a few statements. If it becomes hot, the step-up is row locks in a fixed order (app day row, then
  provider, then person) through `SELECT … FOR UPDATE`, with the same atomicity. Measured in the test plan.

### 3.4 Per-minute token window
- **Split `TokenBudget`** into its pure decision logic, which stays exactly as it is (`_wait`, the admission hold,
  settling to the finish time, the 429 block, Groq's headers), and a **state backend**:
  - `FileState`: today's JSON file, for the local private app and anonymous file-storage demos;
  - `DbState`: `pa_token_window` and `pa_token_state`.
- **Each operation** (`admit`, `settle`, `release`, `rate_limited`, `groq_remaining`) is one transaction under
  `personal_agent:tokens:<model>`:
  1. read the model's entries, after deleting those older than 2 × window;
  2. run the same decision function;
  3. write the change.
- **`now`** is the database time.
- **Per model:** `for_model()` keeps Groq's per-model windows (`model` column).
- **Every app and host on the database shares one window,** the organisation's.
- **Because the logic is shared,** every existing G0.3 test runs unchanged against both backends.

### 3.5 Shared concurrency reservations
- **`acquire(kind, key, tenant, holder)`:** one transaction under `personal_agent:slots`:
  1. delete expired slots;
  2. count the live slots for that `kind` and `key` (and for the person);
  3. insert a slot with `expires_at = now() + 90 s`, or refuse with the existing "busy" text.
- **Renewal:** the holder renews every 30 s while the message or task step runs (a timer on the chat worker or the
  executor).
- **`release`:** deletes the slot.
- **The app-wide cap** (`PA_DEMO_MAX_CONCURRENT`) becomes `kind = 'app'`.
- **G3.4's per-person and per-provider caps** move onto the same table in a later step. Until then
  `pa_usage_active` stays, so nothing changes for G3.4.
- **A crashed worker's slots lapse in at most 90 s** (G3.4 today: 15 minutes).

### 3.6 Server-side session revocation
- **Sign-out** (both routes) inserts `pa_session_revoked(sid_hash, expires_at = iat + session cap)`.
- **Account deletion** also writes `pa_session_floor(tenant, not_before = now)`: every session of that person issued
  before now is refused, on every device, not only the one that deleted.
- **Every request** runs one indexed query in `identity_source`, after the cookie decrypts:
  `EXISTS revoked sid` OR `floor.not_before > cookie.iat`. A match answers 401. A database error answers 503 (fail
  closed: a session that can't be checked isn't trusted).
- **Pruning:** rows past `expires_at` are deleted on the way, in the same transaction as a revocation.
- **Cost:** one extra round trip per request. No positive cache, since a cache would delay a sign-out.
  **Decision D5** if latency matters.
- **Streamlit:** checks `pa_session_floor` after `auth.identify` too. Deleting the account in either app then ends
  the person's sessions in both. Streamlit's own cookie can't be revoked one session at a time, so Streamlit uses the
  floor only.
- **Privacy:** only the hash of `sid` is stored. The tenant id is already a hash. Floor rows expire after the session
  cap (12 h), so nothing outlives the deleted account for long.

### 3.7 Cross-worker chat execution
- **Each person has one row in `pa_chat_runs`.**
- **Starting a message** (`POST /api/chat/messages` on any worker):
  - claim the row: `INSERT … ON CONFLICT (tenant_id) DO UPDATE SET holder = :me, run_id = :new, status = 'running',
    lease_expires_at = now() + 60 s … WHERE pa_chat_runs.status = 'done' OR pa_chat_runs.lease_expires_at < now()
    RETURNING run_id`;
  - no row returned means 409 "busy", now across workers (today: per worker only);
  - the session quota is checked and taken in the same statement (`quota_used`). **Decision D1.**
- **The worker that claims it runs the reply** on its own `ChatWorker`, unchanged. It:
  - renews the lease every 15 s;
  - writes `stage` and `partial` at most once a second;
  - writes `question` when the engine asks;
  - writes `reply` and `status = 'done'` at the end.
- **Its SSE stream** still reads that worker's memory, so W4's streaming is unchanged.
- **Any worker can now answer** `GET /api/chat` (status, progress, question, the reply kept for a disconnected client)
  and `POST /api/chat/confirm`, which writes `answer`.
- **The engine thread waiting on a question** polls its row every 250 ms. That replaces the in-process event, and the
  300 s timeout ("no") stays.
- **A worker that dies mid-reply:** its lease lapses within 60 s and the run shows as `interrupted`. What was saved
  (`pa_turns`) and counted (usage) stays as W4 leaves it: the estimate stays counted and nothing is resent.
- **Continuing a chat:** a person's next message may land on any worker. That worker builds a `DemoChatSession` for
  the run's `chat_id`; context comes from the saved turns, as today. CrewAI objects are never shared.
- **Content in the row:** `partial` and `reply` hold the person's own text, briefly. Both are cleared when the next
  run starts and after one hour, and are deleted with the account (added to `TENANT_TABLES`). **Decision D4**
  (alternative: sticky sessions; see §5).

### 3.8 Durable task execution ownership and recovery
- **Execute:** `POST /api/tasks/{id}/execute` takes `pa_task_leases(task_id, holder = me, fence = fence + 1,
  lease_expires_at = now() + 60 s)`, only when no live lease exists. That happens in the **same transaction** as the
  `ready`/`waiting` → `running` transition, under the existing owner lock, so the task store's check and the lease are
  atomic.
- **The executor** renews the lease every 15 s. Each `start_step` checks, inside its transaction, that the lease is
  still this worker's with this fence (**fencing**). If not, the step isn't started, and the run stops after the step
  it is on.
- **Recovery decides only tasks with no live lease:**
  - `Recovery.reconcile()` skips any task whose lease is live;
  - a step left `running` under an **expired** lease is decided from the person's stores, exactly as today (the G2
    verdicts: applied, not applied, unknown).
- **A sweep finds abandoned tasks without the person opening them:** any worker, at most once a minute, looks for
  `running` tasks whose lease expired, opens that owner's store, and runs the same reconcile.
- **Unchanged:** idempotency keys, the write-ahead intent, verification and per-step attempts.
- **Streamlit's `TaskService`** gets the same runner identity and leases, so a person using both apps can't have one
  app's recovery cut the other's step.
- **Why a separate table:** the leases live in their own table, not as new columns on `tasks`, so the task store's
  schema version doesn't change and the current Streamlit code still opens the store (§2.6).

### 3.9 Locks used (all transaction-scoped)

| Lock | Guards |
|---|---|
| `personal_agent:usage` (existing) | G3.4 admission, settling, slots of `pa_usage_active` |
| `personal_agent:tokens:<model>` | one model's token window |
| `personal_agent:slots` | `pa_slots` |
| `personal_agent:task_store:owner:<tenant>` (existing) | one person's tasks, now also their task leases |
| none (single-row conditional updates) | the daily message budget, `pa_chat_runs` claims, revocations |

Every transaction takes at most one advisory lock, so there is no lock-ordering deadlock. Row locks come only from
single-statement updates.

## 4. Compatibility

| Must keep | How |
|---|---|
| Tenant identity (`Tenant.from_claims(iss, sub)`) | untouched; new tables key on the same tenant id |
| G0.3 per-minute budget | same decision code, new state backend; all G0.3 tests run on both backends |
| G3.4 usage and cost limits | same `UsageLedger` logic; only the day's clock moves to the database |
| G2 recovery and idempotency | same verdicts and keys; recovery only skips tasks someone is still running |
| W4 streaming | the SSE stream still reads the answering worker's memory; only state other workers need goes to the database |
| W5 task execution | same `TaskService` and executor; execute also takes a lease, steps also check it |
| W6 deletion and sign-out | the same transaction for the person's rows; revocation and the floor now persist and cross workers |
| The Streamlit app | it gets the same database-backed limits (both apps then count against one budget) and the session floor; nothing in its pages changes |
| Private (local) app | keeps files and memory: one person, one process; `FileState` remains |

**Streamlit and the API can't get around each other's limits** once both run W8 code against the same database, because
every shared limit is a row in it. Until then they never share a database (§2.8), except for Groq's per-organisation
window: see risk R3.

## 5. Migration strategy

**Setting:** `PA_SHARED_STATE = database | local`.
- `database` is the **default and required** for hosted deployments with database storage.
- `local` keeps today's files and memory: the private app, anonymous file-storage demos, and a rollback.
- Startup refuses `local` when more than one worker is configured (`WEB_CONCURRENCY` > 1) or storage is a remote
  database.

**Steps** (each tested on SQLite and the local PostgreSQL, each leaving the suite green):

| Step | Content | Notes |
|---|---|---|
| W8a | `DbState` token window, database daily message budget, `pa_slots` concurrency; `PA_SHARED_STATE`; DB-clock helper | engine-level; used by the Streamlit app and the API alike |
| W8b | `pa_session_revoked` and `pa_session_floor`; API identity check; Streamlit checks the floor | replaces W6's in-memory list |
| W8c | `pa_task_leases`, fencing in `start_step`, lease-aware recovery, the sweep | one owner lock covers the task and its lease |
| W8d | `pa_chat_runs`: cross-worker busy, `GET /api/chat`, confirm, quota | W4's stream unchanged |
| W8e | multi-worker test harness (spawned workers on loopback, local PostgreSQL) | see §7 |
| W8f | Streamlit switched to `database`; docs; staging verification plan for W9 | Streamlit's pages untouched |

**Order of deployment:**
1. **Preview (W9):** the API with `database` and two or more workers, on its own Neon branch. The Streamlit staging
   app is unaffected (other database).
2. **Before cutover (W10):** deploy the Streamlit app with W8 code and `database` on the main branch **first**.
   - It then counts against the database budgets on its own: the same limits as today's files, now durable.
   - The new tables appear on first use (`IF NOT EXISTS`, under a lock).
3. **Then point the API at the main branch.** From then on both apps share every limit.

**No data migration:** today's `usage.json` and `tokens.json` hold only today's counters and the last minute. The
database starts empty and is correct from the next message. A day's count may restart once at the switch; that is a
staging budget.

**Rollback:** set `PA_SHARED_STATE=local` and one worker. The new tables are ignored; nothing to undo or delete.

**Alternative considered: sticky sessions.** A load balancer pins a person to one worker, so chat state could stay in
memory. Rejected as the only mechanism: few hosts guarantee affinity, a restart breaks it, and it doesn't help Streamlit
plus API, the token window, or recovery. It can still be added later to save database writes.

## 6. Risks

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| R1 | One global usage lock becomes a hot spot | slower admissions under load | transactions are a few statements; measured in the tests (§7); step up to ordered row locks if p95 rises |
| R2 | Per-request revocation query adds latency (Neon round trip; the G3.6 trial measured ~1.45 s per *new connection* from far away, pooled queries far less) | slower API | pooled connection; host the API next to Neon (W9); no cache, since a cache delays sign-out (D5) |
| R3 | Before W10, Streamlit staging and the preview API use different databases but one Groq organisation | together they can still exceed Groq's per-minute limit | Groq's 429 is still handled (G0.3 blocks and nothing is retried); keep preview traffic low; W10 unifies the window |
| R4 | Old Streamlit code and new API code on one database | old code ignores leases and the floor: its recovery could cut an API task step; it doesn't check the session floor | deploy Streamlit W8 code first (§5); nothing breaks it, since there are no version bumps, but full safety needs both on W8 |
| R5 | Clock skew between workers | inconsistent windows and day boundaries | database clock everywhere (principle 3) |
| R6 | Connection budget: N workers × pool size + Streamlit | pool exhaustion → refusals (fail closed) | size pools from Neon's pooled limit (e.g. 3 workers × 5 + Streamlit 5 = 20); `PoolExhausted` already refuses cleanly |
| R7 | In-progress reply text kept in `pa_chat_runs` | personal content in one more place | the person's own row, cleared after the run or an hour, deleted with the account; or sticky sessions instead (D4) |
| R8 | A lease expires while a slow model call is still running (a missed heartbeat) | the task could be reconciled under it | lease 60 s, renewal every 15 s; fencing stops the old runner before its next step; G2's write-ahead intent decides the cut step correctly |
| R9 | No LISTEN/NOTIFY behind the pooler | confirm answers arrive by polling (≤ 250 ms) | acceptable; the confirmation timeout stays 300 s |
| R10 | Database outage | every message and task refused | intended (fail closed), with the existing plain messages; reads of saved data fail the same way already |

## 7. Test plan

All offline: disposable local PostgreSQL schemas (`pgtest.fresh_schema`) and SQLite, with the fake model. No Neon,
Groq or Cloudflare.

**Primitives** (each on SQLite and PostgreSQL):
- **Daily message budget:** 8 threads × 50 reservations against a budget of 137 accept exactly 137; a day change
  (DB clock) starts again; a closed database refuses (`LimitUnavailable`).
- **Token window:** every existing G0.3 test parametrised over `FileState` and `DbState`. Concurrent admissions from
  threads never sum above the limit at any instant; a 429 block is seen by every worker; per-model windows stay
  apart.
- **Concurrency slots:** never more than the cap under 32 concurrent acquirers; an unrenewed slot lapses after its
  lease; a released one frees at once.
- **Session revocation:** sign-out on instance A, cookie replayed on instance B → 401; after the session cap the row
  is pruned; account deletion ends every session of that person and no other person's.
- **Task leases:**
  - two instances executing the same task → one 202, one 409;
  - a fenced runner stops when its lease is taken;
  - recovery skips a live lease and decides an expired one with the G2 verdicts.
- **Chat runs:**
  - one message at a time per person across instances;
  - confirm on B answers A's question;
  - `GET /api/chat` on B shows A's progress and the final reply;
  - a holder that stops renewing → `interrupted`, never resent.

**Multiple real workers** (the W8e harness): 2–3 uvicorn processes spawned on 127.0.0.1, each with the fake model,
sharing one PostgreSQL schema; the socket guard allows loopback for these marked tests only.
- **Shared daily limits:** 3 workers × parallel messages never exceed the daily message budget, the per-person
  request limit or the app's cost limit (exact counts in `pa_usage_totals`).
- **Per-minute limit:** parallel calls across workers never exceed the window, and a 429 on one worker blocks all.
- **Concurrency:** the app-wide cap holds across workers.
- **Session revocation across workers:** sign-out on worker 1, then the same cookie on workers 2 and 3 → 401.
- **Task ownership and recovery:**
  - execute on worker 1, status on worker 2;
  - **kill worker 1 mid-step** (process kill): after the lease lapses, worker 2's sweep reconciles (applied → not
    repeated; unknown → waits for the person), and execution resumes on worker 2;
  - verification as in W5.
- **Restarts:** restart every worker → no limit resets, revoked sessions stay revoked, abandoned tasks are recovered,
  in-flight chats show `interrupted`.
- **Tenant isolation:** two people driven at once across all workers; every new table's rows are scoped and deleted
  with the account; nobody's limits, runs or leases affect another person's beyond the shared caps.
- **Streamlit + API:** a headless `DemoChatSession` (as `test_g35_app` builds one) and the API on one schema count
  against one daily budget and one token window.

**Failure and fail-closed:**
- the database unreachable (closed port) → every limit refuses, the API answers 503, nothing is sent to the model;
- a failure mid-transaction → rollback (no half-counted reservation);
- pool exhausted → refusal;
- a lease that can't be renewed → the runner stops before its next step.

**Clock:** two instances with skewed process clocks (±90 s injected) agree on windows, leases and the day.

**Contention measurement** (informational): 50 concurrent admissions through the usage lock; p50 and p95 recorded in
the report (R1).

**Regression:** the complete offline suite, the PostgreSQL suites, the W2–W7 API and web tests.

## 8. Decisions for the owner

| # | Decision | Recommendation |
|---|---|---|
| D1 | The session quota (`PA_DEMO_MAX_MESSAGES_PER_SESSION`): today per browser session (Streamlit) or per process (API). Keep it as a per-person count in `pa_chat_runs`, or retire it for signed-in people in favour of G3.4's daily requests (G3.7 R2)? | Retire it for signed-in people; keep it for anonymous Streamlit visitors |
| D2 | Make G3.4 usage controls (and so the shared daily cost limit) mandatory for hosted database deployments | Yes |
| D3 | Workers per host and hosts for the preview (W9); this sets pool sizes against Neon's pooled connection limit | 2 workers, 1 host, pool 5 each |
| D4 | Keep in-progress reply text in `pa_chat_runs` (any worker can show progress and answer questions), or require sticky sessions | Database rows (§3.7); sticky routing as an optional extra |
| D5 | Revocation check: one query on every request (no delay), or a cache of up to N seconds | No cache |

**Estimated size:** W8a–W8d about 4–6 working sessions of the kind W4–W6 took; W8e–W8f about 2.

## 9. W8a as built

**Code:**
- `src/personal_agent/shared_state.py`:
  - `SharedDailyLedger`: messages per UTC day as one conditional `UPDATE … RETURNING` on G3.4's `pa_usage_totals`
    (scope `app_messages`).
  - `SharedConcurrency`: leased `pa_slots`, lease 90 s, renewed every 30 s by a thread while slots are held; one
    stack per thread, so `acquire` and `release` pair as with the semaphore.
  - `DbTokenBudget`: G0.3's `TokenBudget` with its window in `pa_token_state`.
  - `database_now` (the database's clock), `ensure_schema` (additive tables under a lock) and `transaction`.
- **G0.3:** `budget.TokenBudget`'s parsing moved into `_parse` and `_dump`, shared by the file and the database; no
  decision changed.
- **G3.4:** `usage_controls.UsageLedger` takes the database's clock when no clock is injected (the UTC day and the
  stale-slot cut-off).
- **Fail closed:**
  - `demo/session.py` and `task_service.hosted_admission` refuse when the shared slots can't be checked;
  - the file-backed limits never raised there, the database-backed ones can.
- **Settings:** `demo/config.load_shared_state` reads `PA_SHARED_STATE` and `WEB_CONCURRENCY` and refuses:
  - `database` without database storage;
  - `database` without usage controls (D2);
  - `local` with more than one worker.
- **API:** `shared_state` defaults to `database` on PostgreSQL and `local` on a SQLite file. `ChatHub` uses the
  shared ledger, slots and window when it is `database`.
- **Streamlit:** `PA_SHARED_STATE` defaults to `local` until W8f, so staging is unchanged unless the setting is
  given. (W8f: now `database` by default on PostgreSQL with usage limits on: §14.) `_shared` and `_token_budget` build the database-backed ones when it is `database`.

**Deviation from §3.2:** the token window is one row per model in `pa_token_state`, holding exactly the JSON the file
held, rather than a table of entries. It is read and written in one transaction under the model's lock. This keeps
the decision code byte-for-byte the file's: the parity test runs one scenario on both and compares every decision.
The table `pa_token_window` is not used.

**Tests** (`tests/test_w8a_shared_state.py`, `tests/w8_workers.py`): 20 tests on SQLite, 15 of them again on a local
PostgreSQL 16, all passing. They cover:
- **the daily budget:** exact under 8 threads against 4 instances, starting again on the next day by the clock, and
  the day taken from the database clock;
- **every primitive refusing when the database can't be used;**
- **concurrency slots:** never over the cap across 32 threads and 3 instances, lapsing after the lease when nothing
  renews them, and kept while renewed;
- **the token window:**
  - never over the limit across 8 threads and 4 instances;
  - a 429 on one worker blocks every worker;
  - each model has its own window;
  - **the same decisions as the file version;**
  - a damaged row refuses for one window and is then replaced;
- **three spawned processes** sharing one daily budget, one window and one concurrency cap, with exact counts;
- **the settings' refusals;**
- **two API workers** sharing one daily budget and one window, and one concurrency cap;
- **Streamlit and the API on one database sharing one daily budget:** the page's message uses the day's budget, and
  the API's is refused without reaching the model.

The W2–W6 API suites (W5 and W6 on PostgreSQL now run on the database-backed limits), the web contract and the
existing PostgreSQL suites all pass: 449 tests on PostgreSQL.

**Found while building (follow-up, not changed):** G3.4's `pa_usage_active.started` and the `cost_usd` and `neurons`
columns of `pa_usage_totals` are `REAL`. On PostgreSQL that is a 4-byte float:
- an epoch-seconds `started` is accurate only to about ±64 s (the stale-slot cut-off is 15 minutes, so this is
  harmless today);
- cost keeps about 7 significant digits.

A later additive step (or W8's slot merge, which retires `pa_usage_active`) should use `DOUBLE PRECISION`. W8a's new
tables already do. (W8e: the slots moved to `pa_usage_running`, `DOUBLE PRECISION`; see §13. `cost_usd` and `neurons`
are still `REAL`.)

**Not yet:** session revocation (W8b), task leases (W8c), chat runs (W8d), the multi-worker server harness (W8e),
switching Streamlit to `database` (W8f).

## 10. W8b as built: session revocation in the database

**Code** (`src/personal_agent/api/session.py`, `account.py`, `oidc.py`, `app.py`):
- **`Revocations`** now lives in the shared database (W8a's `shared_state`: `ensure_schema`, `transaction`, the
  database clock), in two additive tables:
  - **`pa_session_revoked(sid_hash, expires_at)`:** one ended session, kept until it would have expired anyway
    (`iat` + session cap + 60 s).
  - **`pa_session_floor(tenant_id, not_before, expires_at)`:** account deletion. Every API session of that person
    issued before `not_before` is refused until the cap passes.
- **Never stored or logged:** the session id or the cookie. The store keeps
  `sid_hash = SHA-256("personal-agent|sid|v1|" + sid)`. Logs carry only the request id and an error type.
- **Every authenticated request** (`identity_source`):
  1. decrypt the cookie, as before (the encrypted HttpOnly cookie is unchanged);
  2. one read: is this `sid_hash` revoked, and is there a floor for this tenant later than the session's issue time;
  3. if the store can't be read: **503 `session_unverified`**. The session is never let through.
  - A cookie with no `sid` is refused.
- **Sign-out** (`POST /api/account/logout` and `POST /auth/logout`, both still behind the CSRF and Origin check):
  - records the revocation, then clears the cookies;
  - if the revocation can't be recorded: the cookies are still cleared, and the reply is **503
    `signout_not_recorded`**, which says a copy of the session could still work until it expires.
- **Account deletion** (`DELETE /api/account`):
  - after the one-transaction deletion, writes the person's floor and revokes the current session;
  - if either write fails: logged, and the deletion still reports success, since the data is gone and the cookie is
    cleared.
- **Issue time:** the cookie now carries `at`, the time this server issued the session, which the floor compares
  with.
  - Not Google's `iat`: that can be earlier than a sign-in made just after the deletion, which would then be refused
    wrongly. A test caught this.
  - A cookie issued before W8b (no `at`) falls back to its `iat`.
- **Clean-up:** rows past `expires_at` are deleted whenever a revocation is written, and by `Revocations.prune()`.
  Expired rows are ignored by the check either way.

**Tests** (`tests/test_w8b_revocation.py`): 11 on SQLite, 10 of them again on a local PostgreSQL 16, all passing.
Each runs two or three independent app instances on one database, signing in through W3's real OIDC flow (a fake
Google):
- a session works on every instance;
- sign-out on one (both routes) ends it on all, including a copied cookie and **a new instance (restart)**;
- sign-out still needs the CSRF header and Origin;
- one person's sign-out never affects another;
- account deletion ends **every** session of that person (another device's, on another instance) and nobody
  else's, while signing in again afterwards works on any instance;
- expired records stop counting and are pruned;
- an expired cookie is refused whatever the store holds;
- **a store that can't be read refuses with 503**, and a sign-out it can't record says so;
- no session id, cookie, secret or email in the tables or the logs;
- a cookie issued before W8b still works and is still ended by a deletion.

Also changed: W6's unit test of the old in-memory list now runs against the database store, and W3's cookie-contents
test expects the new `at`. The W2–W6, web-contract, W8a and existing PostgreSQL suites all pass on PostgreSQL (484).

**Remaining limits:**
- **One more database read on every authenticated request** (decision D5: no cache).
- **The Streamlit app** has its own sign-in cookie and doesn't read `pa_session_floor` yet (planned for W8f). Until
  then, deleting the account in the API doesn't end a Streamlit session, and the other way round. (Done in W8f: §14.)
- **A failed write after a deletion:** if the revocation write fails after a successful deletion, a copied cookie
  could still sign in (to a now-empty account) until it expires. It is logged.
- **Clock comparison:** the floor compares the worker's clock (`at`) with the database's (`not_before`). A worker
  clock running behind the database could, for that many seconds, refuse a sign-in made just after a deletion. The
  person signs in again. (W8e: `at` now comes from the database's clock: §13.)

## 11. W8c as built: durable task ownership and recovery

**Code:**
- **`task_store.TaskStore`:**
  - takes an optional `runner`, the process's `shared_state.WORKER_ID`;
  - `SqlStore` passes one, so every task on the shared database, from the API or the Streamlit app, runs under a
    lease;
  - the private app's own `tasks.db` gets no runner and behaves exactly as before.
- **`pa_task_leases(task_id, owner, holder, fence, lease_expires_at)`:** a new additive table in `shared_state`'s
  schema, created outside the task store's versioned migrations. The store's schema version doesn't change, so code
  running today still opens it.
- **`start()`:**
  - refuses while another worker holds a live lease on the task;
  - otherwise takes the lease in the **same transaction** as the move to `running`, under the owner's existing lock,
    with a **fence one higher than the last** (the lease row is kept on release, so fences only grow);
  - records a `lease_taken:<fence>` event.
- **`start_step()` (fencing):** a step starts only if this runner still holds the task's live lease with its own
  fence. A runner whose lease lapsed or was taken over can't start another step, and `renew_lease()` refuses it too.
- **`keeping_lease()`:** wraps every `TaskService.run`. A thread renews the lease every `RENEW_S` (15 s) against
  `LEASE_S` (60 s), and the lease is released (marked lapsed) when the run ends. A run whose process dies releases
  nothing, so its lease lapses within 60 s.
- **Recovery is lease-aware:**
  - **`abandoned()`:** under the owner's lock, returns the running steps and tasks **nobody holds a live lease on**.
    `Recovery.reconcile` and `recover_interrupted` use it, so a step another worker is running is never judged cut
    off.
  - G2's verdicts (applied, not applied, unknown) and its idempotency keys are unchanged.
- **API (`api/tasks.TaskHub`):**
  - **`sweep()`:** finds running tasks with no live lease in anybody's store and recovers them. It runs once when an
    instance starts serving, then every `SWEEP_S` (60 s), on every worker; concurrent sweeps are safe (W9: by an
    explicit guard against stale readings, see the architecture doc, "The sweeper at startup"; and started by the
    app's lifespan, not by the first request).
  - **`execute` on a task marked running:** 409 while its lease is live; if it was abandoned, it is recovered there
    and resumed at once.
  - The app's lifespan stops the sweep (W9: and starts it, and waits for the thread).
- **Found and fixed while building:**
  - **A W8a bug:** `shared_state.ensure_schema` cached by `id()` of the database object. A freed object's id can be
    reused by a new one, which would skip setting up a different database (a test caught it). It now caches by the
    database's identity: its file, or its URL and schema.

**Tests** (`tests/test_w8c_task_leases.py`): 14 on SQLite, 13 of them again on a local PostgreSQL 16, all passing.

Store level, with two runners on one database and an injected lease clock:
- a start takes a lease with fence 1;
- a worker without the lease can't start a step;
- recovery never judges a step whose lease is live;
- a lapsed lease is recovered, the task resumes under fence 2, and the old runner can neither start a step nor
  renew;
- renewals keep a four-minute run alive;
- the keeper renews from its thread with a one-second lease, then releases;
- a stale runner's release never removes the new lease;
- a task can't be started while another worker still holds it;
- the private app's store is unchanged;
- the lease table holds ids and times only.

Through the API, with two instances on one database:
- instance B opening the person's tasks, sweeping and trying to execute never touches A's running task (409), and it
  completes on A;
- **a worker that stops mid-step** (its process "dies": nothing released) leaves a task that looks running until the
  lease lapses. Then B's sweep recovers it (the write that happened is recognised), B resumes it, and it completes
  with nothing repeated;
- the same recovery happens directly from an execute on B;
- a new instance's first request starts a sweep that recovers what a stopped worker left.

**Changed tests:**
- `tests/test_postgres.py`: one expectation reflects the new rule. A store's own live lease keeps its step from
  being judged cut off until the lease is released.

The PostgreSQL run covers W2–W6, the web contract, W8a, W8b, the existing PostgreSQL suites, task recovery and task
tenancy.

**Remaining limits:**
- **Recovery delay:** a stopped worker's task waits up to `LEASE_S` (60 s) plus the next sweep (up to 60 s) before
  it is recovered, unless someone executes it, which recovers it as soon as the lease lapses.
- **Long stalls:** a step whose run stalls for longer than the lease without the keeper renewing (a stuck process,
  not a slow model: the keeper renews from its own thread) is judged cut off. When its old runner wakes, its next
  store call is refused and G2's verdict decides the cut step from the stores.
- **Streamlit:** the app now takes leases through `SqlStore`, but has no sweep of its own. It recovers when its
  Tasks view opens; the API's sweep covers the shared database.
- **Still to do:** chat runs across workers (W8d), so the API stays single-worker until then.

## 12. W8d as built: chat runs shared across workers

**What stays as it was:**
- each reply is written by one worker's own engine (W4's `ChatWorker` running `DemoChatSession`);
- its SSE stream reads that worker's memory, so W4's streaming, its events and `done` being final are unchanged.

What other workers need now lives in **one row per person, `pa_chat_runs`** (`src/personal_agent/api/chat_runs.py`),
used when the limits are shared (`PA_SHARED_STATE=database`, the default on PostgreSQL). In local mode (one process)
nothing changes.

**Starting a message on any worker:**
- **`claim()`** takes the row: one `INSERT … ON CONFLICT (tenant_id) DO UPDATE … WHERE` no live run holds it
  `RETURNING run_id`. The row lock decides, so a person has **one message at a time across every worker**.
- If another worker is answering: 409, the same wording as W4's.

**While it runs, a publisher thread on the answering worker** (independent of the browser, so a disconnect changes
nothing):
- mirrors the run into the row: the stage, the reply so far and the question, all in the hosted app's words with
  secrets removed, at most twice a second;
- renews the run's lease (60 s) at least every 15 s;
- passes an answer given on another worker to the local engine within a quarter of a second;
- marks the run done with its final reply.
- The stream also marks it done just before it sends `done`, so whatever the client does next, on any worker, sees
  it finished.
- A run is finished only once: a later finish changes nothing, so a reply cleared by deleting the chat history
  stays cleared. A test caught that race.

**Any worker:**
- **`GET /api/chat`** shows the run (busy, stage, the reply so far, the question) or hands over its finished reply.
  This works for a client that disconnected, and after a restart. A new field, **`interrupted`**, is true when the
  answering worker stopped before the reply was finished (its lease lapsed).
- **`POST /api/chat/confirm`** answers a question asked on another worker (204), or 409 when none is asked.
- **`POST /api/chat/new`**, deleting the chat history and deleting the account are refused (409) while the person's
  run is live anywhere.
- Deleting the chat history clears the row's reply; deleting the account deletes the row.
- A row store that can't be read refuses with **503 `chat_unavailable`** (fail closed).

**A worker that stops mid-reply:**
- its lease lapses within 60 s, and the run then shows as interrupted: never resent and never shown as done;
- what was saved (`pa_turns`) and counted (usage) is as W4 leaves it;
- the person's next message is taken by any worker.

**Decision D1:**
- **API in database mode:** the per-session message count is retired (`demo/limits.UnlimitedQuota`). Each person's
  own G3.4 daily limits (requests, tokens, cost), mandatory in that mode (D2), take its place.
  - `GET /api/chat` gives `messages_left` and `messages_limit` as `null`;
  - the hosted help says "your own daily limits".
- **Unchanged:** local mode, and the Streamlit app (W8f decides there).

**Web client:**
- `ChatState.interrupted` added;
- after a dropped stream, an interrupted run is reported as such ("the server answering it stopped … nothing was
  sent twice") instead of the general "could not be read".

**Tests** (`tests/test_w8d_chat_runs.py`): 10 on SQLite, 9 of them again on a local PostgreSQL 16, all passing, three
runs in a row. Each uses two or three app instances in database mode on one database:
- one message at a time per person across workers (the second worker answers 409, a new chat too);
- another worker shows the reply so far, then hands over the final reply, and so does a new instance (a restart);
- a reply whose client left at once (no stream at all) is saved once and handed over by another worker;
- a question asked on worker A is answered on worker B, both yes and no, with the to-do deleted or kept accordingly;
- a worker that stops renewing leaves the run interrupted, never resent, and the next message is taken by another
  worker;
- D1: past the old per-session count, the counts read `null`, the help names the daily limits, and the person's own
  daily request limit still refuses;
- deleting the history clears the reply on every worker, and deleting the account deletes the row;
- another person is never blocked and never sees the run;
- an unreadable row store answers 503 with no model call.

The web suite has 39 tests, including the interrupted case. On PostgreSQL, W2–W6, the web contract, W8a–W8c and the
existing suites all pass (545).

**Remaining limits:**
- **The engine's in-memory state is per worker:** a pending plan offer or a confirmation's own context stays on the
  worker that made it. A person's next message may land on another worker, which builds its own session.
  Conversation context comes from the saved turns, as on a reload.
- **Database writes:** one small write per active run every 0.5 s while it changes, and every 15 s otherwise.
- **Interruption delay:** a run whose worker stopped shows as interrupted only once its lease lapses (up to 60 s).
- **Still to do:** W8e, the multi-worker server harness (several real uvicorn processes). Until it passes, run the API
  with more than one worker only in staging. Then W8f. (Done: §13.)

## 13. W8e as built: the API as several real worker processes

**The harness** (`tests/test_w8e_multiworker.py`, with `tests/w8e_server.py` as each worker):
- each worker is a separate **uvicorn process** on 127.0.0.1 running the whole API (`create_app`) in database mode:
  real sign-in handshake, cookies, CSRF and Origin checks, chat engine, task engine and every shared limit;
- the workers share only the database: a SQLite file, or a fresh schema of a throwaway local PostgreSQL 16;
- fake inside each worker only: the model (a short reply; "slowly" answers slowly; "trigger429" is refused as Groq's
  429), Google (a stand-in whose code carries the person and the nonce, so whichever worker receives the callback
  finishes the sign-in), and the timings (leases 2 s, sweep 1 s). Every outgoing HTTP request is refused;
- the test talks HTTP like a browser behind a load balancer: one cookie, any worker. Workers are stopped **the hard
  way** (the process is killed, as when a machine dies), restarted, and given clocks 90 s fast and slow;
- the suite's socket guard now allows a test marked `loopback` to connect to 127.0.0.1 only; every other address
  stays blocked for it, and every other test is unchanged.

**Results:** 10 tests on SQLite and 12 on PostgreSQL (the same 10, plus the unreachable database and the skewed
clocks), all passing:

| Scenario | What was shown |
|---|---|
| Daily limits, 3 workers | 6 people × 3 messages, each on the next worker, all at once: exactly 7 counted against a budget of 7 (18 tried); nobody over their own 2 requests; the provider total equals the answers; every refusal is the day's budget, the person's limit or the concurrency cap |
| 429 | a 429 on worker 1 blocks workers 2 and 3: nothing is sent from them |
| Per-minute window | 6 messages at once across 3 workers: some answered, the rest refused; the shared window never over its limit |
| Concurrency cap | 6 slow replies at once across 3 workers with a cap of 2: never more than 2 model calls at the same moment (from the workers' own call logs) |
| Sign-out | started on one worker, finished on another; signing out on worker 1 → 401 on all three; another person unaffected; deleting the account ends both of that person's devices on every worker |
| Worker killed mid-step | a task runs on worker 1, which is killed inside a step; worker 2 shows it running (and refuses to run it twice) while worker 1 lives, then its sweep recovers it once the lease lapses: a write that happened is recognised and not repeated, one cut off before its write runs again, one that can't be told apart waits for the person; it then finishes on worker 2 |
| Restart every worker | after killing all workers mid-reply and mid-task: limits unchanged, a signed-out session still refused, the interrupted reply shown as interrupted (never resent), the abandoned task recovered and finished, and the person's next message answered |
| Two people at once | chats and tasks across 3 workers at once never see or block each other; deleting one account removes that person's rows from every shared table and nobody else's |
| Database unreachable (PostgreSQL) | a worker whose database is a closed port answers 503 (`session_unverified`) to a valid cookie; nothing reaches the model; the healthy worker is unaffected |
| Clocks ±90 s (PostgreSQL) | one day's totals; a reply on either worker shows as live (not lapsed) on the other; a session from the fast worker still ends with an account deletion; a 429 seen by one blocks the other |

**What W8e found, and the fixes:**
1. **A task running on another worker showed as not running.** `GET /api/tasks/{id}` and `/status` looked only at
   the local thread, so a page polling another worker saw `running: false` mid-run. Now a live task lease on any worker
   counts (`api/tasks._running`); the lease is released after the run's last write, so "not running" still means the
   state read after it is final. A lease store that can't be read counts as running (poll again).
2. **A killed worker blocked its people for 15 minutes.** G3.4's running-request slot (`pa_usage_active`) was only
   dropped after 15 minutes, so after a crash or a redeploy mid-reply that person's next message was refused
   ("You have a request running") on every worker. The process holding a slot now renews it every 30 s, and a slot not
   renewed for 120 s is dropped (`usage_controls.SLOT_RENEW_S`, `STALE_SLOT_S`). The provider-wide count frees the same
   way. The slots moved to a new table, **`pa_usage_running`** (`renewed_at DOUBLE PRECISION`): `pa_usage_active`
   kept its time as `REAL`, a 4-byte float on PostgreSQL that rounds a timestamp by about a minute (the W8a follow-up
   above), which the PostgreSQL run caught as a slot dated a minute ahead. Additive: `pa_usage_active` is left as it
   was and no longer written; account deletion clears both.
3. **Account deletion left the person's task leases.** `pa_task_leases` rows (task ids and times under the person's
   id) now go with the account.
4. **Skewed clocks broke sessions.** A cookie issued by a worker whose clock ran 90 s fast was refused by a worker
   90 s slow (Fernet's own check allows 60 s), and its issue time came from the worker's clock while an account
   deletion's cut-off comes from the database's, so a fast worker's session could outlive a deletion. Now the cookie's
   age is checked with the sign-in's own 300 s allowance (`auth.CLOCK_SKEW_S`), and a session's issue time is read from
   the shared database's clock at sign-in (`Revocations.now()`; sign-in fails closed when it can't be read).

**Not covered here:**
- **Streamlit and the API on one database** (one daily budget, one window): W8a's test covers it in one process;
  the Streamlit side switches to the shared limits in W8f.
- **Contention measurement** (p50/p95 through the usage lock): not measured.
- **Approval expiry and the hosted 10-minute deadline** use each worker's own clock (G2's task store); with clocks
  90 s apart an approval can last up to 90 s more or less than its 15 minutes on another worker.
- **After a worker is killed,** its task shows `running: false` with status `running` between the lease lapsing (60 s
  in production) and the sweep (at most 60 s later); the web page shows the stored state until then.
- **Real deployment** (a load balancer, a host's process manager, a managed PostgreSQL, pool sizes under load) is
  still to be tried in staging.

**Recommendation:** the API may run with 2 workers on 1 host (D3) on the shared PostgreSQL in staging. Production
stays single-worker until a staging run under that configuration is checked.

## 14. W8f as built: the Streamlit app on the shared state

### 14.1 What changed

**The default** (`demo/config.default_shared_state`, used by `demo/app.py`):
- when `PA_SHARED_STATE` is unset, the Streamlit app now uses `database` on **PostgreSQL with per-person usage limits
  on**: the daily message budget, the per-minute window and the app-wide concurrency cap are the same rows the API
  uses, so both apps, and every server of each, count against one set of limits;
- otherwise it stays `local`, as before W8: a SQLite file (one machine), folder storage (the anonymous demo), and
  PostgreSQL **without** usage limits. The last is deliberate: decision D2 refuses `database` without usage limits,
  and a default that stopped a running deployment would be worse than one that keeps it as it was. Setting
  `PA_SHARED_STATE = "database"` there is still refused, with the reason;
- an explicit `PA_SHARED_STATE` wins, and is checked as before (W8a).

**Sessions across the two apps** (`shared_state.SessionFloor`, `ui/auth_gate.refuse_if_ended`, `demo/app.py`):
- `SessionFloor` holds the account-deletion cut-off (`pa_session_floor`) in `shared_state`, so the Streamlit app uses
  it without importing FastAPI. The API's `api.session.Revocations` now uses it too: one copy of that SQL;
- **every Streamlit run** in database storage checks whether the signed-in person's session was ended by an account
  deletion: Google's issue time (`iat`) before the cut-off ends it. The page then drops everything of the person from
  the tab, signs out of Streamlit's own cookie and shows the sign-in view: "This sign-in ended when the account was
  deleted. Sign in again to start afresh.";
- the check runs before anything of the person is opened. **When it can't be read, the page stops** ("Your sign-in
  can't be checked right now…"): fail closed, as in the API (503);
- **deleting the account in Streamlit** now sets the cut-off, so the person's API sessions end on every worker, and
  removes their task leases (`pa_task_leases`), as the API's deletion does since W8e;
- so deleting in either app ends the person's sessions in both; signing in again afterwards works in both.

**Unchanged:**
- **Streamlit's pages:** no view, wording or layout changed. The only new text is the two messages above, shown by
  the sign-in gate;
- **The per-session message count stays in Streamlit** (decision D1 retired it in the API only). A Streamlit session
  is one browser tab on one server process, so the count still means what it says, and its sidebar and help text stay
  as they are. Each person's own daily limits (G3.4) apply in both apps;
- **Signing out in Streamlit** (`st.logout`) ends Streamlit's own cookie; there is no server session id to record.
  An API sign-out, likewise, ends only that API session. Only an account deletion ends a person's sessions in both;
- the private (local) app: unchanged.

### 14.2 Tests

`tests/test_w8f_streamlit.py`: 7 tests, the Streamlit page (AppTest) and the API (real sign-in cookies) on one
shared database:
- the default and its refusals;
- deleting the account in the API ends that person's Streamlit session and nobody else's; signing in again works in
  both apps;
- deleting it in Streamlit ends both of the person's API sessions, not another person's; a new sign-in works;
- a session that can't be checked stops the page with nothing of the person kept;
- the cut-off itself: before it ended, after it not, another person not, and the row ages out;
- deleting the account in Streamlit removes that person's task leases only;
- one person's daily request limit counts what they did in either app: a message in Streamlit uses the day's one
  request, and the API refuses the next before the model.

One existing test changed: an unusable database now stops the page at the session check (the first read of that
database) rather than at opening the store, with the same result: the page stops and nothing falls back.

### 14.3 Remaining limits

- **Issue-time precision:** Google's `iat` is whole seconds, and the cut-off is the database's clock. A sign-in in the
  same second as a deletion (or within the few seconds Google's clock and the database's may differ) can be ended
  with it; the person signs in again.
- **One more database read per Streamlit run** (as in the API, decision D5: no cache).
- **Streamlit and the API on one database** count against one daily budget, window and cap only when both run W8
  code with `database`. Until the Streamlit deployment is updated, the two never share a database (§2.8), so nothing
  is double-counted in the meantime; Groq's per-organisation window remains the known exception (risk R3).

### 14.4 Staging verification plan (W9)

The exact commands, settings, expected results and rollbacks: **`docs/w9-staging-runbook.md`** (it is the current
version; where it differs from this summary, follow it). Changed 2026-11-26: checks 7, 7b and 8 stop the app only when
`scripts/preview_interrupt.py` sees work in progress, check 9 runs last, and the daily budget is 100 for the
sequence. Also changed 2026-11-26: the preview database is new and empty (a
schema-only copy doesn't work); the Streamlit app runs on the owner's computer at port 8502, not on the host; check 3
ends at the sign-in screen; check 6 sets the budget to what is used plus 3; check 8 kills the machine.

Run on a **separate Neon branch** created for the preview, never the main branch; synthetic test accounts only;
nothing deployed publicly; no credential changes beyond the preview's own. Each step needs the owner's approval
first, as it reaches Neon, Groq or Cloudflare.

**Setup:**
1. A Neon branch for the preview; the API with `PA_SHARED_STATE=database`, 2 workers on 1 host (D3), pool 5, the
   real Google client for the preview URL, usage controls on with the hosted limits, Groq's demo key.
2. The current Streamlit app run **locally** at `http://localhost:8502` on the **same preview database** (`scripts/preview_streamlit.py`). The existing Streamlit staging app is not changed.
3. Record: the tables created on first use (`pa_slots`, `pa_token_state`, `pa_task_leases`, `pa_chat_runs`,
   `pa_session_revoked`, `pa_session_floor`, `pa_usage_running`), and that no existing table changed.

**Checks** (each with what to record):
| # | Check | Pass when |
|---|---|---|
| 1 | Sign in on the API; make requests until the server log shows both workers answering | one session works on both |
| 2 | Sign out on the API; replay the old cookie with curl against the preview URL | 401 |
| 3 | Delete a synthetic account in the API while it is signed in to Streamlit | the Streamlit tab shows the "ended" message on its next action |
| 4 | Delete a synthetic account in Streamlit while it is signed in to the API | the API answers 401 |
| 5 | Two synthetic people send messages in both apps at once | `pa_usage_totals` counts match the messages; nobody over their own limit |
| 6 | Set the preview's daily budget low (e.g. 3); send 5 messages across both apps | exactly 3 answered |
| 7 | Start a slow task; restart one worker (the host's restart, not a kill) mid-step | the task is recovered within about 2 minutes (lease 60 s + sweep 60 s) and finishes with nothing repeated |
| 8 | Restart the API while a reply is streaming | the chat shows "interrupted", never a repeated message; the next message is answered within about 2 minutes (the slot lapses after 120 s) |
| 9 | Make the database unreachable for the preview (pause the branch's compute, with approval) | the API answers 503 and Streamlit stops with its message; nothing reaches Groq; both recover when it returns |
| 10 | Watch the pool and lock waits during checks 5–6 (Neon's monitoring) | no exhausted pool; lock waits short (R1) |

**Exit:** all ten pass, and the logs hold no session id, cookie, secret, email or message text. Then W10 (cutover) as
in §5: the Streamlit app with `database` on the main branch first, then the API.

## 15. W8 completion: the database clock for tasks, precise totals, contention

### 15.1 Tasks on the database's clock
The G2 task store on the shared database (any store with a runner: the API and the Streamlit app in database storage)
now takes "now" from **`shared_state.DatabaseClock`**:
- what it controls: approval expiry (15 minutes), the hosted 10-minute deadline, and the task's own timestamps;
- how: this process's clock plus the database's offset from it, re-measured at most every 30 s, so workers agree
  without a query per timestamp. On SQLite (one machine) the offset is 0 and nothing is queried;
- a failed re-measurement keeps the last offset (the operation around it fails on the database anyway); with no
  offset yet it refuses rather than guess;
- the private app's task store (no runner) keeps its own clock, as before.

Before this, with two workers 90 s apart, an approval given on the fast one lapsed 3 minutes early on the slow one.

### 15.2 Cost and neurons in full precision
`pa_usage_totals.cost_usd` and `neurons` are `REAL`, a 4-byte float on PostgreSQL (about 7 significant digits), so a
day's running cost drifted by part of each small call: at $3.00 a day, adding 400 calls of $0.0000123 left the old
column off by more than $0.000001; the new one is exact to 1e-9 (test).

**Migration** (`usage_controls._add_precise_totals`, run with the ledger's schema setup, under its lock):
- **additive:** two nullable `DOUBLE PRECISION` columns, `cost_usd_dp` and `neurons_dp`. On PostgreSQL adding a
  nullable column without a default is a catalogue change: no table rewrite, no row changed;
- **idempotent:** `ADD COLUMN IF NOT EXISTS` on PostgreSQL; on SQLite, only when `PRAGMA table_info` lacks it;
- **existing records kept:** a row's precise copy starts from its old value the first time new code adds to it
  (`COALESCE(cost_usd_dp, cost_usd) + delta`); until then readers fall back to the old column;
- **backward compatible:** new code still writes the old columns, so code from before this change reads what it always
  did. Only if old and new code wrote the same row at the same time (a rolling deploy) would the precise copy miss the
  old code's additions; the rollout order (§5) keeps one version per database.
- **Not changed:** the per-call records `pa_usage.cost_usd` (single values, where 7 significant digits are enough) and
  G3.4's unused `pa_usage_active`.

### 15.3 Contention (plan risk R1)
`scripts/w8_contention_benchmark.py`: N message admissions started together on a fresh schema of the local
PostgreSQL 16, each going through every shared lock a hosted message takes (app slot, daily budget, the person's
running-request slot, the usage check, admission and settling under the one usage lock, and the token window's
reserve and settle). Whole admission (ms); 50 at once was run three times (the range is shown), the others once:

| Admissions at once | p50 | p95 | slowest | errors |
|---|---|---|---|---|
| 1 | 39 | 39 | 39 | 0 |
| 2 (the hosted cap) | 38 | 42 | 43 | 0 |
| 8 | 134 | 141 | 142 | 0 |
| 50 | 779–939 | 788–957 | 789–957 | 0 |

The slowest single steps at 50 at once were the usage admission and the window reservation (p95 about 150–175 ms),
both serialised by design. At the hosted cap of 2 there is no measurable queueing. Local numbers: on Neon each
statement adds the network round trip (about 15 statements per admission), so W9 check 10 measures the real figure.

### 15.4 Tests
`tests/test_w8_completion.py`: 15 on PostgreSQL, 7 of them also on SQLite:
- the database clock ignores a process clock 600 s off either way, reads nothing on SQLite, re-measures at most every
  refresh, keeps its offset through a failure and refuses with none;
- with workers 90 s fast and 90 s slow, the deadline and the approval expiry are 10 and 15 minutes by the database's
  clock, and the slow worker doesn't lapse the fast one's approval;
- the task store uses the database clock with a runner, and its own without;
- the migration on a database as G3.4 left it: the columns are added, the existing row is kept and carried over, a
  second run changes nothing, and the old columns are still written;
- 400 small costs add up exactly (and, on PostgreSQL, the old column alone drifts);
- totals never go below zero;
- the benchmark runs with nothing refused or failed, and its percentiles are right.

