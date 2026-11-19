# React + FastAPI architecture (W1 audit and design)

Date 2026-11-19. Repository state audited: branch `hosted-parity` at `4442ffe` (= `main` = `demo-staging`).
**Design only.** No code, database, credential or deployment change was made. Companion:
`docs/react-fastapi-migration-roadmap.md`.

Decisions taken by the owner: a **FastAPI** backend, a **React + TypeScript** frontend, a **gradual** migration, and
the Streamlit staging app stays in service until the new app replaces it. (This supersedes the G3 roadmap line
"no React/Next.js replacement".)

**Scope.** The migration replaces the **hosted, multi-user app** (`demo/app.py` and the `ui/` pages it uses): Google
sign-in, the shared database, per-person usage limits. The single-user private app (`ui/app.py`, Ollama on
`127.0.0.1`) keeps its Streamlit UI for now; the same API could serve it later.

---

## 1. Audit summary

The engine is already UI-independent. Streamlit code is confined to seven modules, and the hosted page's wiring
(`demo/app.py`) is the only place where configuration, sign-in, storage and limits are assembled.

```mermaid
flowchart LR
  subgraph Streamlit-bound
    P[ui/page.py<br/>chat page] --- W[ui/worker.py<br/>ChatWorker thread]
    T[ui/tasks.py] --- A[ui/account.py<br/>Memory, Usage, Account]
    G[ui/auth_gate.py<br/>st.login / st.user] --- D[demo/app.py<br/>DemoProfile wiring]
    TH[ui/theme.py]
  end
  subgraph Reusable engine
    S[demo/session.py<br/>DemoChatSession: admission + reply]
    C[chat.py ChatSession<br/>routing, code routes, agent]
    AU[auth.py identify] --> TE[tenancy.py Tenant.from_claims]
    SQ[sql_store.py SqlStore] --> DB[db.py + pg_pool.py]
    TS[tenant_storage.py] --> SQ
    U[usage_controls.py UsageLedger] --> DB
    TK[task_service.py + task_*] --> SQ
    L[llm.py / agent.py<br/>CrewAI + LiteLLM + Groq]
    F[failures.py / action_claims.py<br/>answer_checks.py / allergy_guard.py]
  end
  D --> S --> C
  D --> AU
  D --> SQ
  D --> U
  W --> S
```

### 1.1 Streamlit-specific code and dependencies

| Module | Lines | Streamlit use | Replaced by |
|---|---|---|---|
| `ui/page.py` | 653 | the whole chat page: sidebar, chat list, chips, source cards, approval card, composer, views | React chat screen |
| `ui/tasks.py` | 171 | Tasks view (list, preview, approve, step confirmation) | React Tasks screen |
| `ui/account.py` | 207 | Memory, Usage, Account views | React Memory, Usage, Account screens |
| `ui/auth_gate.py` | 114 | `st.login`, `st.user`, `st.logout`, the sign-in view | FastAPI OIDC routes + React sign-in page |
| `ui/theme.py` | 761 | CSS injected into Streamlit | React styling (design system) |
| `ui/app.py` | 117 | the private app's profile | unchanged (stays Streamlit for now) |
| `demo/app.py` | 412 | `DemoProfile`: reads `st.secrets` into the environment, wires sign-in, storage, limits, worker | FastAPI app factory and dependencies |
| `ui/worker.py` | 257 | no Streamlit import; a thread per browser tab, polled by page reruns | per-request execution + server-sent events |

Dependency: `streamlit==1.66.1` (with `Authlib`/`joserfc` for `st.login`), installed from `demo/requirements.txt`.
`auth.py` and `tenancy.py` mention `st.user` only in comments; they import nothing from Streamlit.

### 1.2 Reusable business logic (no change needed)

| Area | Modules | Notes |
|---|---|---|
| Chat engine | `chat.py` (`ChatSession.reply`, code routes for to-dos, notes, "remember that", calculator, planner, research), `routing.py`, `capabilities.py` | `reply(request, before_model, on_text)` streams through `on_text` and returns `Reply(kind, text)` |
| Hosted admission | `demo/session.py` (`DemoChatSession`) | in order: help, input length, personal-data refusal, session quota, concurrency slot, per-person usage (`usage_controls.enter`), daily budget, then the G0.3 token window inside `llm.py`; hosted wording (`hosted_words`) and saved chats (`earlier_chats`) |
| Agent and model | `agent.py`, `llm.py` (`build_crewai_llm`, `stream_reply`, `single_request`), `cloud_gateway.py`, `model_selection.py`, `model_profiles.py` | CrewAI 1.15.28 + LiteLLM 1.106.1; Groq `qwen/qwen3.8-27b` only, no fallback |
| Tools and checks | `tools.py`, `todo_commands.py`, `note_commands.py`, `action_claims.py`, `answer_checks.py`, `allergy_guard.py` and `allergy_*`, `food_policy.py`, `item_text.py`, `research*.py`, `web.py`, `search.py` | tools run with the session's confirmation callback; deletes ask first |
| Tasks (G2) | `task_service.py`, `task_store.py`, `task_validation.py`, `decomposition.py`, `task_permissions.py`, `task_executor.py`, `task_runners.py`, `task_recovery.py`, `task_verification.py` | `TaskService(store=tenant_store.tasks())`, owner = tenant id |
| Memory, notes, to-dos | `tenant_storage.py` (`storage_for(store)`), `memory.py`, `memory_service.py`, `notes.py`, `todos.py` | the chat sees the tenant's database store through the same interfaces as the local files |
| Records and errors | `decisions.py`, `diagnostics.py`, `failures.py` (`classify`, `message(..., hosted=True)`), `bounded_context.py` | provider error text is never shown (`fb14b4c`) |
| Export | `demo/export.py` (`export_tenant(store)`) | returns the zip bytes |

### 1.3 Authentication and tenant identity

- `auth.load_auth_settings(env)` → `AuthSettings` (issuers, max session hours, verified email).
- `auth.identify(claims, settings)` → `AuthUser(tenant, issuer, display_name, email, signed_in_at, expires_at)`. It
  requires `is_logged_in`, `iss`, `sub`, an allowed issuer, a fresh `iat` (≤ the session cap, default 12 h) and,
  when configured, `email_verified`.
- **Tenant id:** `Tenant.from_claims(iss, sub)` = SHA-256 of `"{iss}|{sub}"` (stripped), 64 lower-case hex. This is
  the only derivation, and it is server-side only.
- `auth.bind_session(state, user)` drops every per-person key (`USER_STATE_KEYS`) when the person changes.
- What is Streamlit-specific: obtaining verified claims (`st.login` / `st.user`, Authlib under the hood) and the
  session cookie (`_streamlit_user`, signed with `cookie_secret`). Everything after the claims is reusable.

### 1.4 Database stores and pool

- `db.py`: `Database.sqlite(path)` / `Database.postgres(url)`, row access by name and position, transaction-scoped
  locks (safe behind a transaction pooler).
- `pg_pool.py`: one bounded `psycopg_pool.ConnectionPool` per (URL, schema) per process (`pool_for`, `lease`,
  `stats`, `close_all`); settings from `PA_DB_POOL_*`.
- `sql_store.SqlStore(connector, tenant)`: every statement filters on `tenant_id` (a static test checks it); history,
  facts, to-dos, notes, settings, usage records, tasks (`tasks()`), `delete_account()`.
- `tenancy.LocalStore`: the per-tenant file layout (not used with database storage).

### 1.5 Usage controls and shared budget

| Control | Where | Scope today |
|---|---|---|
| Per-person and app daily requests/cost, running-request slots | `usage_controls.UsageLedger` (tables `pa_usage_totals`, `pa_usage_active`) | **shared** (database) |
| Daily message budget for the app | `demo/limits.DailyLedger` (`usage.json` in the app folder) | per instance (file) |
| Concurrent conversations | `demo/limits.Concurrency` | per process (in memory) |
| Session message quota | `demo/limits.SessionQuota` | per browser session (resets on reload) |
| G0.3 tokens-per-minute window | `budget.TokenBudget` (`tokens.json`), enabled process-wide by `budget.enable` | per instance (file) |

### 1.6 CrewAI and Groq

`llm.build_crewai_llm(provider)` builds the CrewAI LLM (LiteLLM client, budget hook `budget.guarded`, diagnostics).
`agent.Assistant` runs the crew; `llm.stream_reply` streams plain chat. Groq is configured in `demo/config.py`
(`demo_provider()`); the key comes from `GROQ_DEMO_API_KEY`. All calls are synchronous (blocking threads).

### 1.7 Tool execution and permission checks

Tools (`tools.build_tools`) act on the session's stores. Destructive tools (to-do delete, memory forget) call the
session's `confirm(question)` and do nothing unless it returns yes. `ChatWorker._confirm` turns that into a pending
question the page answers. Task steps use `task_permissions` (fingerprinted approval, per-step confirmation for
destructive steps) and `task_validation` (registry checks, no private data to a web step).

### 1.8 Error handling and sanitisation

`failures.classify` + `failures.message(..., hosted=True)` produce visitor-safe text (no provider name, key or raw
provider message); `chat.describe_error` wraps it; `DemoChatSession` refusals are codes plus fixed sentences;
decision records hold codes and counts only (`decisions.py`).

### 1.9 Tests to reuse

About 120 of 133 test files exercise the engine without Streamlit and carry over unchanged, notably: `test_auth`,
`test_tenancy`, `test_sql_store`, `test_storage_integration`, `test_postgres`, `test_pg_pool`, `test_pgbouncer`,
`test_usage_controls`, `test_budget*`, `test_task_*`, `test_g2_end_to_end`, `test_chat*`, `test_todo_commands`,
`test_note_commands`, `test_remember_fastpath`, `test_allergy_guard*`, `test_failures`, `test_decisions*`,
`test_hosted_*`, `test_suite_guards`. Streamlit-page tests (`test_ui`, `test_demo`, `test_task_ui`, `test_g35_app`,
`test_g36_postgres_app`, parts of `test_auth`) define the behaviour the API and React app must keep; they are ported as
API tests and React tests, and stay in place while Streamlit runs.

---

## 2. Feature mapping

| Feature | Streamlit today | Business logic | Database operations | FastAPI endpoint | React component | Existing tests |
|---|---|---|---|---|---|---|
| Sign-in / sign-out | `ui/auth_gate.py` | `auth.identify`, `Tenant.from_claims`, `bind_session` | none (tenant rows appear on first write) | `GET /auth/login`, `GET /auth/callback`, `POST /auth/logout`, `GET /api/me` | `SignInPage`, `AuthProvider` | `test_auth`, `test_g35_app` |
| Chat message | `ui/page.py` + `ui/worker.py` | `DemoChatSession.reply` | `pa_turns`, `pa_facts`, `pa_todos`, `pa_notes`, usage tables | `POST /api/chat/messages` (SSE stream) | `ChatScreen`, `Composer`, `MessageList` | `test_chat*`, `test_demo`, `test_hosted_*` |
| Confirmation (delete, etc.) | approval card in `ui/page.py` | session `confirm` callback | the action's own | `POST /api/chat/confirmations/{id}` | `ConfirmationCard` | `test_ui`, `test_todo_commands` |
| Chat list / earlier chats | sidebar in `ui/page.py` | `demo.session.earlier_chats(turns)` | read `pa_turns` | `GET /api/chats`, `GET /api/chats/{session_id}` | `ChatList` | `test_g35_app` |
| Clear history | Account view | `TenantStore.clear_history` | delete `pa_turns` | `DELETE /api/history` | `AccountScreen` | `test_g35_app` |
| To-dos | via chat | `todo_commands`, `TenantTodos` | `pa_todos` | `GET /api/todos` (read-only list) | `TodoPanel` | `test_todos`, `test_todo_commands` |
| Notes | via chat | `note_commands`, `TenantNotes` | `pa_notes` | `GET /api/notes`, `GET /api/notes/{name}` | `NotesPanel` | `test_notes`, `test_note_commands` |
| Memory | `ui/account.render_memory` | `TenantStore.list_facts/search_facts/forget_fact` | `pa_facts` | `GET /api/memory?q=`, `DELETE /api/memory/{id}` | `MemoryScreen` | `test_memory*`, `test_g35_app` |
| Tasks | `ui/tasks.py` | `TaskService` | `tasks`, `task_steps`, `task_events` | `GET/POST /api/tasks`, `GET /api/tasks/{id}`, `POST /api/tasks/{id}/approve|reject|cancel`, `POST /api/tasks/{id}/steps/{step}/confirm` | `TasksScreen`, `TaskPanel` | `test_task_*`, `test_g2_end_to_end` |
| Usage | `ui/account.render_usage` | `UsageLedger.today`, `UsagePolicy` | `pa_usage_totals` | `GET /api/usage` | `UsageScreen` | `test_usage_controls` |
| Account, export, delete | `ui/account.render_account` | `export_tenant`, `SqlStore.delete_account`, `UsageLedger.forget_user` | all tenant rows | `GET /api/account`, `GET /api/account/export`, `DELETE /api/account` (typed confirmation) | `AccountScreen` | `test_g35_app`, `test_storage_integration` |
| Settings | Account view | `get_settings` / `update_settings` (`tenancy.validate_settings`) | `pa_settings` | `GET/PATCH /api/settings` | `SettingsForm` | `test_tenancy` |
| Help / about | chat command | `DemoChatSession.help_text`, `about.py` | none | `GET /api/help` | `HelpPanel` | `test_about` |
| Health | badge | `worker.check_health`, `pg_pool.stats` | none | `GET /healthz` (no data) | status badge | `test_doctor` |

---

## 3. Target architecture

```mermaid
flowchart LR
  B[Browser<br/>React + TypeScript] -- HTTPS, same origin<br/>HttpOnly session cookie --> F[FastAPI<br/>uvicorn]
  F -- OIDC code flow --> GO[Google]
  F --> ENG[Engine: DemoChatSession / ChatSession<br/>TaskService / UsageLedger]
  ENG --> PG[(Neon PostgreSQL<br/>branch per environment)]
  ENG --> GR[Groq]
  ST[Streamlit staging<br/>unchanged] --> PG2[(Neon main branch)]
```

### 3.1 FastAPI application structure

```
src/personal_agent/api/
  __init__.py
  app.py            # create_app(settings): middleware, routers, static React build, lifespan (pool open/close)
  config.py         # reads the same env/secret names as demo/config.py; refuses unsafe combinations (as setup() does)
  security.py       # session cookie, CSRF check, security headers, request ids
  auth.py           # /auth/login, /auth/callback, /auth/logout (Authlib Starlette client) -> claims -> auth.identify
  deps.py           # current_user, tenant_store, usage_scope, task_service, chat_session (FastAPI dependencies)
  sessions.py       # per-(tenant, chat) DemoChatSession cache with idle eviction; never shared across tenants
  streaming.py      # runs reply() in a worker thread; bridges on_text/progress/confirm to server-sent events
  errors.py         # exception handlers -> {"error": {"code", "message"}}; never provider text
  routes/ chat.py  memory.py  todos.py  notes.py  tasks.py  usage.py  account.py  settings.py  health.py
```

Engine modules are imported, not copied. `demo/app.py`'s `setup()` checks (sign-in required for database storage,
database required for usage limits, no backup mode, the Groq key present) move into `api/config.py` unchanged in
meaning.

### 3.2 React application structure

Start from the existing Astryx prototype (`ui-astryx/`, React 19 + TypeScript + Vite), replacing its simulated store
with API calls.

```
web/                      # renamed from ui-astryx when it becomes the real client
  src/api/                # typed client: fetch wrappers, SSE reader, error envelope
  src/auth/               # AuthProvider (GET /api/me), SignInPage
  src/screens/            # Chat, Tasks, Memory, Usage, Account, Help
  src/components/         # MessageList, Composer, ConfirmationCard, TaskPanel, SourceCard, ChatList
  src/state/              # server state with TanStack Query; no tenant id anywhere in the client
```

### 3.3 API routes

All under `/api`, JSON, same origin. Every route except `/healthz`, `/auth/*` and `/api/me` requires a signed-in
session; `/api/me` answers 401 when signed out.

| Method and path | Request | Response |
|---|---|---|
| `GET /api/me` | | `{display_name, email, signed_in_at, expires_at}` (no tenant id) |
| `POST /api/chat/messages` | `{chat_id, text}` | `text/event-stream`: `progress{stage}`, `delta{text}`, `confirm{id, question}`, `done{kind, text, chips, sources, facts}`, `error{code, message}` |
| `POST /api/chat/confirmations/{id}` | `{yes: bool}` | `204`; the waiting stream continues |
| `GET /api/chats` / `GET /api/chats/{chat_id}` | | saved chats (titles, then messages) |
| `DELETE /api/history` | | `{deleted: n}` |
| `GET /api/todos` | `?include_done=` | list |
| `GET /api/notes`, `GET /api/notes/{name}` | | list, content |
| `GET /api/memory` | `?q=` | facts |
| `DELETE /api/memory/{id}` | | the forgotten fact |
| `GET /api/tasks`, `POST /api/tasks` | `{text, client_token}` | tasks / the new task with its preview and fingerprint |
| `GET /api/tasks/{id}` | | `TaskView` (steps, preview, approvals) |
| `POST /api/tasks/{id}/approve` | `{fingerprint}` | response |
| `POST /api/tasks/{id}/reject`, `/cancel` | | task |
| `POST /api/tasks/{id}/steps/{step_id}/confirm` | `{yes}` | result |
| `GET /api/usage` | | today's numbers and limits |
| `GET /api/account`, `GET /api/account/export` | | details / zip download |
| `DELETE /api/account` | `{confirm: "delete my account"}` | `204`, then signed out |
| `GET/PATCH /api/settings` | validated changes | settings |

Writes to to-dos, notes and memory go through the chat (code routes and the agent), exactly as today; the API adds no
second write path for them except memory forget and the account actions that the Streamlit views already offer.

### 3.4 Authentication and session architecture

```mermaid
sequenceDiagram
  participant B as Browser
  participant F as FastAPI
  participant G as Google
  B->>F: GET /auth/login
  F->>B: 302 to Google (state, nonce, PKCE)
  B->>G: sign in
  G->>B: 302 /auth/callback?code
  B->>F: GET /auth/callback
  F->>G: exchange code, verify ID token (Authlib)
  F->>F: claims -> auth.identify() -> AuthUser (tenant derived here)
  F->>B: Set-Cookie pa_session (HttpOnly, Secure, SameSite=Lax), 302 /
  B->>F: GET /api/... (cookie)
  F->>F: read session -> auth.identify() again on every request
```

- **Library:** Authlib's Starlette client (already a dependency) with `server_metadata_url`, PKCE, `state` and
  `nonce`. Only the verified claims (`iss`, `sub`, `iat`, `email`, `email_verified`, `name`) are kept.
- **Session:** a signed (and encrypted) server cookie holding those claims, `HttpOnly`, `Secure`, `SameSite=Lax`,
  `Path=/`, max age = the session cap. `auth.identify` runs on **every request**, so expiry, issuer and verified-email
  rules are enforced exactly as today. Cookie key from a new secret (`PA_SESSION_SECRET`), not Streamlit's.
- **CSRF:** `SameSite=Lax` plus a required `X-Requested-With`/custom header on every state-changing request, and
  `Origin` checked against the app origin.
- **Sign-out:** clears the cookie and drops that tenant's cached sessions (the equivalent of `bind_session`).
- **Allowlist** (G3.7 S3) slots in after `identify`.

### 3.5 Tenant identity preservation

- The tenant id is computed **only** by `Tenant.from_claims(iss, sub)` inside `auth.identify`, from claims Authlib
  verified. The same Google client and issuer give the same `iss`/`sub`, so **existing users map to their existing
  rows unchanged**.
- No endpoint accepts a tenant id, user id or owner from the browser; paths carry only object ids (fact, task, note
  name), and every store call is already scoped to the tenant (`SqlStore(connector, tenant)`, `TaskStore(owner=...)`).
- The API never returns a tenant id (it is not needed by the client).
- Test: a request with a forged `tenant_id` anywhere (query, body, header) changes nothing; two users cannot reach each
  other's ids (port `test_g36_postgres_app` cross-user tests to the API).

### 3.6 Data-access strategy

- The API uses the **same store classes** (`SqlStore`, `TaskStore`, `UsageLedger`) and the **same schema**; no new
  tables in the first milestones, no migrations beyond what the engine already runs.
- Connections come from `pg_pool` (one pool per process, opened at startup, closed at shutdown).
- One database per environment: the preview app uses its **own Neon branch**; it never connects to the Streamlit
  staging branch, so nothing is written twice.

### 3.7 AI agent integration

- One `DemoChatSession` per (tenant, chat), built by the same factory `demo/app.start_worker` uses, cached in
  `api/sessions.py` with idle eviction and a per-tenant cap. The database is the source of truth, so any instance can
  rebuild a session.
- `reply()` runs in a worker thread (`anyio.to_thread` / a bounded executor). Thread-local state the engine relies on
  (`decisions` usage sink, `usage_controls` scope, the G0.3 budget guard) stays per call, as in `ChatWorker`.
- No model, provider or prompt change. Groq stays the only model; no fallback.

### 3.8 Streaming chat

- `POST /api/chat/messages` returns server-sent events. The worker thread's `on_text` callback, progress stages and
  confirmation questions are pushed into an asyncio queue and written as events; the stream ends with `done` or
  `error`.
- **Confirmations:** the thread blocks in `confirm(question)` (as `ChatWorker._confirm` does), the stream emits
  `confirm{id}`, and `POST /api/chat/confirmations/{id}` resolves it; no answer within the existing timeout means "no".
- **Disconnects:** if the browser goes away, the reply still finishes and is saved (as today); the next load shows it.
- One message at a time per chat (409 if busy), matching today's composer lock.

### 3.9 Error handling

- Engine `Reply("error", text)` and refusals are returned as `done{kind:"error"}` with the existing visitor-safe text.
- Unexpected exceptions go through one handler: `failures.message(classify(exc), provider, exc, hosted=True)` for
  provider errors, a fixed sentence otherwise; a request id is logged; no traceback, key, URL or provider text reaches
  the client.
- API errors use one envelope: `{"error": {"code": "...", "message": "..."}}` with the right status (401, 403, 404,
  409, 413, 422, 429, 503).

### 3.10 Shared budget and concurrency

- **Phase 1 (preview):** one uvicorn worker process, so the file and in-memory limits (`DailyLedger`, `Concurrency`,
  `TokenBudget`) behave exactly as on Streamlit. The per-person limits are already in the database.
- **Before more than one process or instance:** move the daily message budget, the concurrency slots and the G0.3
  token window into the database (G3.7 I1), reusing `UsageLedger`'s atomic upserts.
- **Session quota:** replaced by the per-person daily figure for signed-in users (G3.7 R2); the API applies it per
  tenant, not per browser tab.
- Per-IP and per-tenant request rate limits on the API (a small middleware) in addition to the model limits.

---

## 4. Dependencies (new)

| Side | Package | Why |
|---|---|---|
| Backend | `fastapi`, `uvicorn[standard]` | API server |
| Backend | `itsdangerous` (or `starlette` sessions) | signed session cookie |
| Backend | `httpx` (tests), `pytest-asyncio` or `anyio` | API tests |
| Backend | already present: `authlib`, `psycopg[binary]`, `psycopg-pool`, `crewai`, `litellm` | unchanged versions |
| Frontend | already in `ui-astryx`: React 19, TypeScript, Vite, `@astryxdesign/*` | UI |
| Frontend | `@tanstack/react-query`, `react-router` | server state, routing |
| Frontend | `vitest`, `@testing-library/react`, `playwright` | tests |
| Hosting (approval) | a container host near Neon US East (e.g. Render, Fly.io, Railway, Cloud Run) | Streamlit Community Cloud can't run FastAPI |

All versions pinned in `constraints.txt` / `package-lock.json`, as today.

## 5. Testing strategy

1. **Engine:** the existing offline suite runs unchanged on every change.
2. **API contract tests** (`tests/api/`, FastAPI `TestClient`, SQLite and the local PostgreSQL): one per endpoint,
   signed-in and signed-out, wrong method, wrong owner, malformed input; the SSE event order; confirmation round trip;
   error envelope never containing provider text.
3. **Security tests:** forged tenant id ignored; cross-tenant ids return 404; CSRF header and Origin enforced; cookie
   flags; session expiry via `iat`; sign-out drops cached sessions; no secret in any response or log line.
4. **Parity tests:** the same message through `DemoChatSession` directly and through the API gives the same stored
   rows and reply kind (fake model).
5. **Frontend:** component tests (Vitest) and end-to-end tests (Playwright) against the API with a fake model.
6. **PostgreSQL:** the existing PostgreSQL suites plus the two-person API flows on the local server.
7. **Preview:** the G3.6 checklist repeated on the preview environment with synthetic accounts, read-only database
   checks, and approved Groq checks only.

## 6. Outstanding security risks

| Risk | Severity | Mitigation |
|---|---|---|
| Secrets reported exposed (Google client secret, cookie secret; Groq key and Neon password suspected) are not yet rotated; the old Neon password is confirmed still valid | High | G3.7 P0 rotation (`docs/g3.7-p0-security-remediation.md`) before any preview deployment |
| No allowlist: any Google account could sign in once the consent screen leaves Testing mode | High for production | G3.7 S3 before inviting anyone |
| New attack surface: a public API (CSRF, CORS, session fixation, rate abuse) | Medium | same-origin, SameSite cookie, CSRF header + Origin check, rate limits, security headers |
| Session theft (cookie) | Medium | HttpOnly, Secure, short max age, rotation on sign-in |
| Long-running SSE + thread per reply could exhaust workers | Medium | bounded executor, per-tenant one-at-a-time, the existing concurrency slots |
| Per-instance limits if scaled out | Medium | single worker until G3.7 I1 lands |
| Preview environment pointed at the wrong database | Medium | separate Neon branch, `staging_check`-style startup check that refuses the main branch's host |
| Groq "Preview" model | Medium (product) | G3.7 M1 |
| Staging app privacy not verified | Low (Google sign-in still gates data) | G3.7 S1 |
