# React + FastAPI architecture (W1 audit and design)

> **Historical design record.** The Streamlit pages and the Docker deployment it mentions have since been removed;
> they, and the other documents it names, are kept at the git tag `archive/pre-cleanup`. The app now runs natively
> on Windows: see [deploy/native/README.md](../deploy/native/README.md).

Date 2026-11-19. Repository state audited: branch `hosted-parity` at `4442ffe` (= `main` = `demo-staging`).
**Design only.** No code, database, credential or deployment change was made. Companion:
`docs/react-fastapi-migration-roadmap.md`.

**Implementation status (2026-11-20):** W2 (read-only API), W3 (Google sign-in) and W4 (streamed chat) are built and
committed (`b04ff4f`). W5 (tasks, §3.11), W6 (account, §3.12) and W7 (the React client, §3.2) are built and tested,
not yet committed. §3.3 shows the routes as built where they differ from this design.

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
| Per-person and app daily requests/cost, running-request slots | `usage_controls.UsageLedger` (tables `pa_usage_totals`, `pa_usage_running`; W8e: replaces `pa_usage_active`) | **shared** (database) |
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
| Clear history | Account view | `TenantStore.clear_history` | delete `pa_turns` | `DELETE /api/account/chats` (W6) | `AccountScreen` | `test_g35_app`, `test_api_w6` |
| To-dos | via chat | `todo_commands`, `TenantTodos` | `pa_todos` | `GET /api/todos` (read-only list) | `TodoPanel` | `test_todos`, `test_todo_commands` |
| Notes | via chat | `note_commands`, `TenantNotes` | `pa_notes` | `GET /api/notes`, `GET /api/notes/{name}` | `NotesPanel` | `test_notes`, `test_note_commands` |
| Memory | `ui/account.render_memory` | `TenantStore.list_facts/search_facts/forget_fact` | `pa_facts` | `GET /api/memory?q=`, `DELETE /api/memory/{id}` | `MemoryScreen` | `test_memory*`, `test_g35_app` |
| Tasks | `ui/tasks.py` | `TaskService` | `tasks`, `task_steps`, `task_events` | built in W5: see §3.11 | `TasksScreen`, `TaskPanel` | `test_task_*`, `test_g2_end_to_end`, `test_api_w5` |
| Usage | `ui/account.render_usage` | `UsageLedger.today`, `UsagePolicy` | `pa_usage_totals` | `GET /api/usage` | `UsageScreen` | `test_usage_controls` |
| Account, export, delete | `ui/account.render_account` | `export_tenant`, `SqlStore.delete_account`, `UsageLedger.forget_user` | all tenant rows | built in W6: see §3.12 | `AccountScreen` | `test_g35_app`, `test_storage_integration`, `test_api_w6` |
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

**As built (W7):** `web/` holds the client. It uses the prototype's toolchain, lockfile and neutral theme, and pages
scaffolded from Astryx templates (`shell-side-nav`, `ai-chat`, `login-sso`, `settings`) or adapted from the
prototype. `ui-astryx/` is left as it was, for reference.

```
web/
  src/api/        client.ts (fetch, CSRF header, error envelope, no retries), sse.ts (SSE parser), types.ts
  src/auth.tsx    GET /api/me; any 401 shows the sign-in page; sign-in is a visit to /auth/login
  src/router.tsx  a small path router (no dependency)
  src/chat/       ChatProvider: the open chat, shared by every page
  src/tasks/      TaskPanel (preview, steps, decisions, verification), labels
  src/pages/      Login, Chat (and saved chats), Tasks, Memory, Notes, To-dos, Usage, Account
  src/shell/      the side navigation (a drawer on phones)
  src/test/       Vitest setup, a fake backend, the app renderer
  dev/fake_api.py DEV ONLY: the real API on 127.0.0.1 with a fake Google and a fake model
```

**Design rules kept:**
- **No business logic in the client.** Which buttons a task shows comes from its `actions` and `needs`; refusals
  and limits are shown in the backend's words.
- **No retries.** One click sends one request. A chat stream that breaks is never sent again: the client waits for
  `GET /api/chat` to hand over the finished reply, which is W4's own recovery path.
- **No identity in the client.** No tenant id, owner or user id is held or sent, and nothing is kept in
  `localStorage`, `sessionStorage` or a readable cookie.
- **Writes carry the CSRF header.** `X-PA-CSRF: 1` goes with every write; the browser adds the Origin.

**Dependencies:**
- **No new runtime dependency.** TanStack Query and react-router were planned but not needed: there is a small
  fetch hook and a small router.
- **Development only:** Vitest, Testing Library and jsdom.

**Serving:** in development, Vite forwards `/api`, `/auth` and `/healthz` to FastAPI with the Host header kept. So
the page and the API share one origin, `PA_API_PUBLIC_URL=http://localhost:5173`. In production FastAPI will serve
the built `web/dist` from the same origin (**W9 stage 1, built**: `src/personal_agent/api/web.py`, below).

**Serving the build (W9 stage 1).** Off unless `PA_WEB_DIR` names the build folder (it must hold `index.html` and
`assets/`, or the API refuses to start). Then:
- `/` and every client-side route (`/chat`, `/tasks`, `/chat/history/0`, a reload or a deep link) answer with the
  index. This is a **404 handler**, not a catch-all route, so a wrong method on a real route is still 405 and nothing
  under `/api`, `/auth`, `/healthz` or `/assets` changes: an unknown path there stays the JSON 404 envelope. A path
  whose last segment has a file extension is a 404 too, never the page;
- `/assets/...` through Starlette's `StaticFiles` (no listing, no symlinks, a path outside the folder is a 404, 304 on
  conditional requests); Vite's hashed files are cached for a year (`immutable`), others revalidated;
- the page is **public** (it is the login page too, and holds no personal data); every data route still needs the
  session;
- headers: the API keeps `default-src 'none'; frame-ancestors 'none'` and `no-store` on every reply, which would stop
  the page running a single script, so the index carries its own policy and `no-cache` (`security.py` leaves a policy
  a handler already set). The page policy: scripts from this origin only (no inline script, no `eval`, checked on the
  real build), inline styles allowed (components set style attributes), `connect-src 'self'`, own images and fonts,
  no `<base>`, no foreign form target, no plug-ins, never framed. No external host: the system font stack replaces
  Google Fonts (see below). Assets keep the strict default policy: only the page document has the page policy.

**Fonts (W9 stage 2).** The Astryx theme's `fonts.css` is one `@import` of Google Fonts (Figtree): another origin on
every visit (Google would see each visitor's address), blocked by the page policy. `web/vite.config.ts` aliases that
import to `web/src/system-fonts.css`, which sets `--font-family-body` and `--font-family-heading` to the system UI
stack, so nothing generated (`astryx-themes.ts`) or installed is edited. The theme sets those variables on `<html>`
inside its own `@layer`; a rule outside every layer beats a layered one whatever its specificity, so a plain
`[data-astryx-theme]` selector is enough (a first attempt, `:root [data-astryx-theme]`, matched only descendants and
did nothing: found in a real browser, not by the unit tests). Tests: the alias exists for every fonts import in the
generated theme file, and the production build has no `@import`, no absolute `url()` and no host but XML-namespace and
documentation strings.

**Checked in a real browser (W9 stage 2, a throwaway local server with the real policy plus `report-uri`):** sign-in
through the fake-Google redirect chain, then a fresh full load of `/tasks`, `/memory`, `/notes`, `/todos`, `/usage`,
`/account` and `/chat/history/0`: **zero violation reports**; the reporter itself was proven by a deliberate violation
(reported). A stricter policy without `'unsafe-inline'` in `style-src` is violated once per page load
(`style-src-elem`, an inline `<style>` element injected at run time), so that allowance is required. It permits styles,
never scripts. Hardening option for later: a hash of that element if its content is static.

**Request log (W9 stage 2, `src/personal_agent/api/access_log.py`).** One JSON line per request:
`{"t","pid","worker","method","path","status","ms","request_id"}`. `pid` and `worker` (the random part of
`shared_state.WORKER_ID`) say which process answered, `request_id` is the `X-Request-ID` the client received, and `ms`
runs to the last byte (a streamed reply is timed in full). **Never logged, by construction** (the module reads only the
method, route, path, status, clock and the response's request id): the query string (an OAuth callback's code and
state), any header (cookies, Authorization, Origin, Referer), any body (messages, notes), the client address, any
identity (email, name, tenant id). `path` is the route template when a route matched (`/api/notes/{name}`, never the
note's name), the constant `[page]` for a client-side route the page serves, the names of the build's own top-level
files, and for a request nothing matched only one of the app's own prefixes (`/api/*`, `/auth/*`, `/assets/*`,
`/healthz/*`), else `[unmatched-file]` for a file-like path such as `/name.txt`, else `[other]`: never a segment the
caller made up. `method` is a standard method or `OTHER`. The error lines use the same rules. Off with `PA_ACCESS_LOG=off`. The lines go to stdout when nothing else configured logging
in the process (a container), else to the host's setup. uvicorn's own access log (which prints the full request line,
query included) must stay off: the production command (stage 3) passes `--no-access-log`.

**The sweeper at startup, and recovery that is safe with several workers (W9 stage 2).** The app's lifespan starts the
task sweep (`TaskHub.start()`), so a restart recovers what a stopped worker left (once at once, then every minute)
without anyone opening a task page; it stops it and waits for the thread at shutdown (`close()`: idempotent, a closed hub
starts nothing, a sweep in progress finishes the person it is on, a sweep that won't stop is reported). The lazy start
on the first task request remains for an app built without a lifespan. Recovery decides a cut-off step from a
reading, and a reading can be old when applied. Two workers deciding the same step at once was already safe (the
second finds it no longer running). What was not safe: a worker's stale reading applied after another worker recovered
the step, the person resumed it, and a new run held a live lease: the stale decision would have marked a live step cut
off, or a later attempt of it, with a verdict computed for the earlier one (and a wrongly failed step with an unknown
effect risks a duplicate write on retry). Every recovery decision is now applied only if the step is still on the attempt
that was read and nobody holds a live lease on its task, checked inside the owner's transaction, the lock every task
write takes (`TaskStore._stale_recovery`; `succeed_step` and `fail_step` take `recovering_attempt`, `pause` takes
`only_if_abandoned`). A decision refused for that reason is skipped, never forced. There is deliberately no elected
sweeper: a leader that stalls would stop everyone's recovery, and a repeated sweep of a few indexed rows costs less.

**The container image (W9 stage 4; built and smoke-tested locally, 2026-11-25; rebuilt and re-tested 2026-11-26).** `Dockerfile` has three stages: Node 22 builds the web app
(`npm ci --ignore-scripts` from the lockfile); Python 3.12 installs `.[api,postgres]` with `constraints.txt` into a
virtual environment; the runtime copies that environment and the built page, and runs as user 10001, which owns only its
home and `/var/lib/personal-agent`. `.dockerignore` is an allow-list. The settings that are the same everywhere are in
the image (two workers, request log on, the preview database guard on, CrewAI telemetry and first-run trace collection
off); every secret comes from the host. The entrypoint (`api/preflight.py`) checks the settings once and exits 3 on a
refusal, then becomes `uvicorn … --workers 2 --no-access-log --timeout-worker-healthcheck 30 --loop asyncio`. The
package declares `demo/seed.json` as package data: without it an installed (not editable) copy can't seed a person's
engine. Checked without Docker by `tests/test_w9_docker.py`, and run locally with fakes (`tests/w9_container/`).

### 3.3 API routes

All under `/api`, JSON, same origin. Every route except `/healthz`, `/auth/*` and `/api/me` requires a signed-in
session; `/api/me` answers 401 when signed out.

| Method and path | Request | Response |
|---|---|---|
| `GET /api/me` | | `{display_name, email, signed_in_at, expires_at}` (no tenant id) |
| `POST /api/chat/messages` (W4, as built) | `{text}` | `text/event-stream`: `start{chat_id}`, `status{stage, model}`, `delta{text}` / `replace{text}`, `confirm{question}`, `done{kind, text, route, model, seconds, notes, sources, facts}` (authoritative) |
| `POST /api/chat/confirm` (W4) | `{answer: bool}` | `204`; the waiting stream continues; `409 nothing_to_confirm` |
| `GET /api/chat`, `POST /api/chat/new`, `GET /api/chat/history` (W4) | | the chat's state (and a reply finished after a disconnect) / a fresh chat / saved chats. W8d: served by any worker from the shared run; adds `interrupted`; `messages_left`/`messages_limit` are `null` with shared limits (D1) |
| `GET /api/todos` | `?include_done=` | list |
| `GET /api/notes`, `GET /api/notes/{name}` | | list, content |
| `GET /api/memory` | `?q=` | facts |
| `DELETE /api/memory/{id}` | | the forgotten fact |
| `/api/tasks/...` (W5, as built) | see §3.11 | list, create, detail, preview, approve, reject, execute, status, cancel, results, step confirm / retry / give-up, delete |
| `GET /api/usage` | | today's numbers and limits |
| `/api/account/...` (W6, as built) | see §3.12 | profile and storage summary, export, sessions, logout, delete chat history, delete account |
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
- **Sign-out:** clears the cookie and drops that tenant's cached sessions (the equivalent of `bind_session`). As built in W6, it also ends the session in this process, so a copy of the cookie stops working (§3.12).
- **Allowlist** (G3.7 S3) slots in after `identify`.

#### Guest demo mode (`api/guests.py`, `api/guest_routes.py`, built 2026-11-27)

One click on "Try Demo" gives a temporary account with the made-up to-dos and notes of `demo/seed.json`. **Off** unless
`PA_GUEST_MODE=on`; off, the app's routes and behaviour are exactly as before.

**The same session system, not a second one.** `POST /auth/guest` makes the identity on the server (issuer
`urn:personal-agent:demo-guest`, a random subject), derives the tenant with `Tenant.from_claims`, and seals the claims
into the same `pa_session` cookie (HttpOnly, SameSite=Lax, Secure over https, max age = the guest lifetime).
`auth.identify` checks it on every request with the guest issuer and lifetime; revocation and sign-out are unchanged.
The `pa_guests` row is the authority on expiry (the database's clock): no row, no session; an unreadable registry
refuses (503). No request body or parameter is read.

**CSRF and Origin** apply to every write whenever any session can exist (Google sign-in or the demo), signed in or
not, starting a demo included.

**What a guest can't do:** export, delete chats or delete an account (403); web search or fetching (off for their
chat); more than their own day's messages, tasks, task runs, model calls and tokens.

**Guests together never take what signed-in people keep.** `PA_GUEST_DAILY_SHARE_PERCENT` is the most all guests may
use of each shared allowance: model requests, tokens and estimated cost per day (a "pool" row beside the person,
provider and app totals, checked in the same locked transaction), answers being given at once (their own slots as well
as the app's), open chats and task services per worker, and the daily message budget
(`PA_GUEST_TOTAL_DAILY_MESSAGES`, which may not exceed that share; task model calls count in it too). In the
per-minute token window, guests' own calls together may use at most `PA_GUEST_TOKENS_PER_MINUTE`; the window also
counts everybody. Counted apart, somebody else's calls never cut a guest's agent turn short partway (seen on the
local model before this was changed). The rest is the reserve for signed-in people: at least 1,000 with Groq (one chat
reply), at least 7,500 with a local model (a whole agent turn). Counts are in the shared database, so every worker
agrees. Removing a guest gives nothing back to the pool.

**Creating accounts is limited per visitor and for everybody**, over rolling windows (no clock-hour reset), under one
database lock, so any number of workers give the same answer. A visitor is the connection's own address; the last
entry of `X-Forwarded-For` is believed only when the connection comes from an address in `PA_GUEST_TRUSTED_PROXIES`
(IPv6 is grouped by /64). Only a keyed hash of it is stored (`pa_guest_creations`, kept at most a day); no address is
logged. The server must run with `--no-proxy-headers` (the image does; the settings check refuses guest mode without
it), or uvicorn rewrites the address from the header by itself. Nothing in a request chooses a tenant.

**Sign-up attempts are limited too** (`PA_GUEST_ATTEMPTS_PER_MINUTE`, counted in `pa_guest_attempts`, which keeps only
times). A refusal (429 with `Retry-After`) is remembered in the worker until it can change: for that visitor when it is
their limit, for everybody when the demo is busy or full (a full demo is looked at again after 5 s). Further attempts
are answered from memory, so however often somebody asks, a worker looks them up once per refusal.

**A temporary refusal gives the message back** (2026-12-01). When a guest's chat message is refused because the model,
the guest's own work or the limits are busy or unreadable, their daily count is given back; when the per-minute
budget was full and nothing was sent or changed, the guests' and the app's counts too (`GuestLedger.refund`: one
transaction, at most `PA_GUEST_DAILY_REFUNDS` per guest per UTC day, never below zero, nothing for an earlier day).
So a guest sends at most their messages plus their refunds a day. Daily limits, over-long or personal messages and
"help" still count. Instant commands (answered by code) don't depend on the model's daily requests or tokens, only on
the message limits; a model call inside one is still refused.

**Settings** (all required when on; a missing or unfair value refuses to start). `PA_API_PUBLIC_URL` and
`PA_SESSION_SECRET` are the sign-in's own. Guest mode also needs `PA_USAGE_CONTROLS=on`, `PA_SHARED_STATE=database`,
and on PostgreSQL `PA_ENVIRONMENT=preview` (the database guard). The examples assume `PA_DEMO_DAILY_BUDGET=100`, two
answers at once and the default 5,800-token window.

| Setting | Meaning | Example |
|---|---|---|
| `PA_GUEST_TTL_MINUTES` | lifetime of a guest account (10 to 1440) | 120 |
| `PA_GUEST_MAX_ACTIVE` | guest accounts alive at once | 20 |
| `PA_GUEST_CREATE_PER_HOUR` | new accounts in any 60 minutes, everybody together | 30 |
| `PA_GUEST_CREATE_PER_VISITOR` / `PA_GUEST_VISITOR_WINDOW_MINUTES` | new accounts one visitor may start in that window | 3 / 60 |
| `PA_GUEST_ATTEMPTS_PER_MINUTE` | sign-up attempts looked at in any minute, everybody together | 30 |
| `PA_GUEST_TRUSTED_PROXIES` | `none`, or the proxy's addresses/networks (see below) | 172.30.0.1 |
| `PA_GUEST_DAILY_SHARE_PERCENT` | all guests' share of the app's limits (1 to 90) | 60 |
| `PA_GUEST_TOKENS_PER_MINUTE` | guests' own part of the per-minute window | 4800 (local model: 8000 of 16000) |
| `PA_GUEST_DAILY_MESSAGES` | chat messages per guest per UTC day | 15 |
| `PA_GUEST_DAILY_REFUNDS` | messages given back per guest per day after a temporary refusal (1 to 500) | 10 |
| `PA_GUEST_TOTAL_DAILY_MESSAGES` | all guests together, per UTC day | 60 |
| `PA_GUEST_DAILY_TASKS` / `PA_GUEST_DAILY_TASK_RUNS` | tasks created / started or resumed | 5 / 8 |
| `PA_GUEST_DAILY_MODEL_REQUESTS` | model calls per guest (within the share rule) | 30 |
| `PA_GUEST_DAILY_INPUT_TOKENS` / `PA_GUEST_DAILY_OUTPUT_TOKENS` | tokens per guest | 20000 / 4000 |

**Trusted proxy behind Docker.** Through a port published on `127.0.0.1`, a container sees every connection coming
from its network's gateway, and passes `X-Forwarded-For` unchanged (checked on this PC). In the local demo the
published port is the gate's, which copies the bytes to the app, so the app trusts the gate's fixed address. Give the
networks fixed subnets and publish the port on `127.0.0.1` only. A port published on all interfaces would let
others arrive as the gateway and claim any address. Programs on the host itself can always claim one. Which Funnel
mode keeps the header honest: [how a visitor's address reaches the app](w9-funnel-visitor-ip.md).

#### The model: Groq, or a local model on Ollama (`PA_MODEL_PROVIDER`, built 2026-11-27)

`groq` (default, as before) or `ollama` with `PA_OLLAMA_BASE_URL` (only `ollama`, `localhost` or `127.0.0.1`; in the
local demo `ollama` is the gate, which passes one request to the Ollama on this PC) and
`PA_OLLAMA_MODEL` (a name with its tag; Ollama's "-cloud" models are refused). No Groq key is needed. The model is
reached through Ollama's OpenAI-compatible endpoint with LiteLLM and marked **remote**, so every usage, guest and
per-minute limit applies exactly as for Groq; the hosted app refuses a model marked "local", which would skip them.
Usage is recorded under provider `ollama` and priced from `PA_USAGE_PRICE_*` (0 for a local model, so the spending
limit then never binds; request and token limits still do). Web pages, help and account say messages are processed on
the demo's own computer. The window ceiling is 16,000 here (7,500 with Groq).

**Reasoning markers** (`reasoning.py`). Thinking is off, but the model sometimes writes a draft closed by a bare
`</think>`. The remote model path removes reasoning from every answer and from the model's tool arguments. With a local
model a draft can't be told apart until the answer ends, and a claim can't be checked before then, so **nothing of its
answer is shown until it is complete and checked**: it arrives in the final message, with progress shown meanwhile.
Groq answers stream as they arrive, with markers held back.

**Data replies from the stores** (`verified_reply.py`, local model). After an agent turn the to-dos, notes and memories
are compared with what they were: a change is reported from that comparison; a change asked for and not made says
"Nothing was changed" with the tools' own answers or the phrasing code carries out; a list asked for and never read is
written from the store. The model's words are kept only for answers that touch no data. Task execution keeps its own
verification. Groq replies are checked as before.

**Guest accounts only** (2026-11-30; signed-in people are handled as before):

- **Everyday commands** (`everyday_commands.py`): natural wording to add, list, complete or delete a to-do, save, read
  or list notes, and remember or look up a fact is carried out by code inside the same route steps, after the same
  limits. Success is said only once the store is read back.
- **Short agent wording** (`agent.COMPACT_TASK`, local model): the same CrewAI agent and tools; the long task prompt
  made `qwen3.5:2b` say it had no access to the data ([measurement](w9-zero-cost-demo.md)).
- **In the page** (`web/src/chat/guest.tsx`): example messages, shortcuts, the time waited, and a button that puts a
  refused message back in the box.
- **No model slot for code-handled messages** (`ChatSession.instant_step`, `UsageLedger.acquire(model=False)`): they
  take the person's own turn only. All daily limits still apply; a model call inside one is refused.

With Google sign-in also configured, a preview still requires `PA_API_ALLOWED_EMAILS` for Google accounts; guests are
admitted by the demo itself. A preview with the demo and no Google sign-in needs no list.

**Removal.** After each task sweep (every minute, on every worker), guests expired for more than 2 minutes are claimed
(one UPDATE each), checked for a live task lease, chat run or running message (left for later if so), re-derived from
the guest issuer (a row that doesn't match is never deleted) and removed with the account-deletion code, their usage
and chat run included. Signed-in people's data is never touched. **Removal runs whether or not the demo is on**, so
turning it off leaves nothing behind; on a database that never had a guest it only looks (one query per sweep).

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

### 3.11 Tasks (W5, as built)

`src/personal_agent/api/tasks.py`, tests in `tests/test_api_w5.py`.

**Same engine, no second one.** Every rule stays the G2 engine's, reached through the `TaskService` the Streamlit
Tasks view uses:
- decomposition (code templates);
- the permission preview and the plan fingerprint (`task_permissions`);
- approval by the person only (`person_ui`), and the approval's 15-minute expiry;
- the executor and its retry policy, the write-ahead intent and recovery (`task_recovery`);
- read-after-write verification (`task_verification`);
- each task's own limits (`HOSTED_LIMITS`) and the five-open-tasks limit;
- the store's state transitions.

The API only says who is asking and turns the engine's answers and refusals into HTTP.

**Where a task runs.**
- **Store:** each person's tasks are in their tenant store (`SqlStore(...).tasks()`, owner = tenant id). A
  `TaskHub` keeps one `TaskService` per person in the process.
- **Session:** creating and running use the person's **own W4 chat session** (`services_for(session)`,
  `conditions_for(session)`), exactly as the hosted page does. So every model call a task makes passes the same
  admission as a chat message: the session quota, the app-wide concurrency slot, the person's usage limits (recorded
  with cost), the daily budget and the G0.3 per-minute token budget.
- **One run at a time per person**, on the service's own thread. While it runs, that chat session is kept: it isn't
  evicted, and `POST /api/chat/new` answers 409.
- **Recovery on open:** opening a person's service decides any step a previous process left running (applied, not
  applied or unknown, from their stores), before anything can run.

**Contracts.**
- Every route needs a signed-in session (401 otherwise), and every write route passes the CSRF and Origin check.
- Errors use the W2 envelope `{"error": {"code", "message"}}`.
- Request bodies forbid extra fields (422), so no tenant id, owner, source or limits can be sent.
- Another person's task or step answers 404, the same as one that doesn't exist.

| Method and path | Request | Success | Refusals (code) |
|---|---|---|---|
| `GET /api/tasks` | | `{tasks: [TaskSummary], open, max_open}` (newest first) | |
| `POST /api/tasks` | `{request: 1-2000 chars, client_token: [A-Za-z0-9_-]{8,64}}` | `201 TaskDetail`. The same token again returns the same task. | 422 `not_a_task`, `refused` (e.g. needs the web), `invalid_request`; 409 `too_many_open`; 503 `chat_unavailable` |
| `GET /api/tasks/{id}` | | `TaskDetail` | 404 |
| `GET /api/tasks/{id}/preview` | | `Preview` | 404 |
| `POST /api/tasks/{id}/approve` | `{fingerprint: 64 hex}` | `TaskDetail` (`ready`, `approval_expires_at`) | 409 `plan_changed`, `not_allowed_now` |
| `POST /api/tasks/{id}/reject` | | `TaskDetail` (`cancelled`, outcome `rejected`) | 409 `not_allowed_now` |
| `POST /api/tasks/{id}/execute` | | `202 Status` (the run started, or resumed from `waiting`) | 409 `not_approved`, `approval_expired`, `plan_changed`, `already_running`, `finished` |
| `GET /api/tasks/{id}/status` | | `Status` (poll this). W8e: `running` is true while any worker runs the task (its lease is live) | 404 |
| `POST /api/tasks/{id}/cancel` | | `TaskDetail`. A running step finishes first; nothing else starts. | 409 when finished |
| `GET /api/tasks/{id}/results` | | `Results` | 404 |
| `POST /api/tasks/{id}/steps/{step}/confirm` | `{answer: bool}` | `TaskDetail` | 409 when that step isn't asking; 404 |
| `POST /api/tasks/{id}/steps/{step}/retry` | | `TaskDetail` (the step is `ready`; then execute) | 409 unless it was cut off with an unknown outcome; 409 `budget_exhausted` |
| `POST /api/tasks/{id}/steps/{step}/give-up` | | `TaskDetail` | 409 |
| `DELETE /api/tasks/{id}` | | `204` (to-dos and notes stay) | 409 while open |

**Shapes.**
- `TaskSummary`: `id`, `objective`, `status`, `outcome_code`, `template`, `created_at`, `updated_at`, `finished_at`,
  `verification`, `approval_expires_at` (only while `ready`), `tokens_used`, `token_ceiling`.
- `TaskDetail`:
  - `task`: a `TaskSummary`;
  - `running`;
  - `actions`: what the person can do now, from `approve`, `reject`, `execute`, `cancel` and `delete`;
  - `steps`: each with `id`, `ref_id`, `position`, `description`, `purpose`, `capability`, `status`, `confirm`,
    `confirmation`, `attempts`, `max_attempts`, `effect`, `error_class`, `error_code`, `depends_on`, `started_at`,
    `finished_at`, and `needs`, which is `null`, `"confirmation"` or `"decision"`;
  - `approvals`: codes only;
  - `resume_plan`.
- `Preview`:
  - every step, with what it reads and writes, whether it uses the web, what leaves the server, its confirmation and
    its side effects;
  - `fingerprint`, `needs_task_approval`, `asks_separately`;
  - `text`: the same preview the Streamlit page shows, as Markdown.
- `Status`: `status`, `outcome_code`, `running`, `finished`, step counts, `waiting_for`, `needs_decision`, tokens and
  attempts used against their limits, `approval_expires_at`, `verification`, `actions`. `running` is read before the
  store, so `running: false` means everything in the same response is the run's final state.
- `Results`:
  - `report`: Markdown, as on the page;
  - `verification` with its `checks` (`name`, `passed`, `detail`);
  - for each step, its `output`, using a fixed list of keys: `plan`, `by`, `tasks`, `items`, `summary`, `sources`,
    `saved`, `changed`, `already`, `title`, `refused`, `reconciled`.
- **Never returned:** step arguments, the write-ahead intent, idempotency keys, a tool's raw reply, the client token,
  the tenant id, or a provider's own text. A tool exception shows only its class name (for example `RuntimeError`).

**Differences from the W1 design.**
- The preview is a `GET`: it only reads the stored plan.
- Running is an explicit `POST /execute` followed by polling `/status`, instead of a stream. A task runs for seconds
  to minutes, and a poll can't be lost on a disconnect.
- The step answer field is `answer`, as in W4's chat confirm.
- Added routes: `/status`, `/results`, step `retry` and `give-up` (the page's "Run it again" and "Leave it"), and
  `DELETE` (the page's "Delete this task's record").

**Behaviours worth knowing.**
- **Retries:** the task engine retries a *transient* provider failure (503, timeout) once more, on the same model,
  within the step's attempts. This is the existing G2 policy on the hosted page, not new. It never retries a failure
  that may have changed something, and it never uses another model. After a 429, the G0.3 budget refuses the retry
  before it is sent.
- **Deadline:** a hosted task's deadline is 10 minutes from its **creation** (`HOSTED_LIMITS`), and an approval lasts
  15 minutes. A plan left unapproved, or approved and not run, for more than 10 minutes therefore stops with
  `budget_exhausted` when run, before any step starts. This is the engine's existing rule; the client should offer to
  plan the request again.
- **Code-only plans:** "plan my day" is planned by code (no model call) only when every task has a duration the
  planner reads ("for 1 hour", "for 30 minutes"). Otherwise the plan step makes one model call. "Research ... and save
  it in my notes" needs web research, which the API's session doesn't have, so it is refused with `refused`.

### 3.12 Account (W6, as built)

`src/personal_agent/api/account.py`, tests in `tests/test_api_w6.py`.

**Same logic as the hosted Account view** (`demo/app.py`):
- the counts it shows;
- `export_tenant` for "Download my data";
- `clear_history` for "Delete my chat history";
- `SqlStore.delete_account` for "Delete my account": every row of the person, their tasks included, in **one
  transaction**;
- then the usage ledger's `forget_user`, and removal of the person's content-free log folder.

Every read and deletion goes through the person's own `SqlStore(connector, tenant)`, so nothing can reach another
person's rows. No route takes a tenant id; bodies forbid extra fields.

| Method and path | Request | Success | Refusals (code) |
|---|---|---|---|
| `GET /api/account` | | `{display_name, email, signed_in_at, expires_at, model, provider, where, data_location, memory_facts, history_messages, storage}`. `storage`: `memory_facts`, `history_messages`, `todos_open`, `todos_done`, `notes`, `tasks`, `tasks_open` (each `null` if it can't be read). | 401; 503 `data_unavailable` |
| `GET /api/account/export` | | `200 application/zip`, `Content-Disposition: attachment; filename="personal-agent-my-data.zip"`, `Cache-Control: no-store`. Holds `README.txt`, `todos.json`, `notes/*.md`, `memory.json`, `history.json`, `settings.json`, `usage.json` (today). | 401; 503 `export_failed`, `data_unavailable` |
| `GET /api/account/sessions` | | `{current: {signed_in_at, expires_at, provider, ends_on_sign_out}, others_listed: false, others_can_be_ended: false, note}` | 401 |
| `POST /api/account/logout` | | `204`, cookies cleared; this session ended. Always succeeds, signed in or not. | 403 without the CSRF header and Origin |
| `DELETE /api/account/chats` | `{confirm: "DELETE"}` | `{deleted_messages: n}`. Facts, notes, to-dos, tasks and usage stay. The reply kept for a disconnected client is dropped too. | 401; 422 `confirmation_required`; 409 `busy` (a reply is being written); 503 `delete_failed` |
| `DELETE /api/account` | `{confirm: "DELETE"}` | `204`: everything under the account deleted, the session ended, cookies cleared | 401; 422 `confirmation_required`; 409 `busy` (a reply is being written or a task runs); 503 `delete_failed` (nothing was deleted), `data_unavailable` |

`confirm` must be exactly `DELETE`, the word typed on the hosted page.

**Sessions: what the server can and can't do.** Sign-ins aren't stored on the server. Each one is an encrypted
cookie in its own browser, with a random session id (W3). So:
- **The current session** is ended by `POST /api/account/logout`, by W3's `POST /auth/logout`, and by
  `DELETE /api/account`:
  - its id goes on a list of ended sessions until it would have expired, so a copy of that cookie is refused (401);
  - the cookie is cleared in the browser;
  - the person's open chat and task service in this process are closed, unless one is working; that work finishes
    and is saved.
- **Other devices' sign-ins** can't be listed or ended. `GET /api/account/sessions` says so instead of pretending.
- **The list of ended sessions is in memory:** it covers one process and is forgotten on restart. After a restart, a
  cookie copied before sign-out works again until its own expiry (at most the 12-hour cap). W8 moves the list into
  the database.

**Deletion details.**
- Deletion is refused (409) while the person's reply is being written or a task runs, so nothing is half-saved.
- If the deletion transaction fails, nothing is deleted (503). The test forces a failure at the last table and checks
  every row is still there, on SQLite and PostgreSQL.
- `forget_user` runs after the transaction, as on the hosted page. If it fails, the totals (numbers under a hashed id)
  age out on their own.
- **Deleting again** with the same cookie gives 401 (the session ended). Signing in again starts a new, empty account
  under the same tenant id, as on the hosted page.
- **Logs:** only that an action happened, with the request id, or the type of an error. Never who, and never content.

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
| The neutral theme loads its font (Figtree) from an external font service, so a visitor's browser contacts that service | Low | self-host the font files with the build before the preview deployment (W9) |
| The API's Content-Security-Policy (`default-src 'none'`) is for JSON; the built pages need their own policy when FastAPI serves them | Medium | **Built in W9 stage 1** (`api/web.py`): the index has its own tight policy; the API's replies keep the strict one. Still to check in a browser (stage 5): zero violations, and `'unsafe-inline'` for styles only |
| ~~Ended sessions remembered in memory only~~: fixed in W8b (the shared database; every worker; survives restarts) | — | see `docs/w8-shared-infrastructure-plan.md` §10 |
| Long-running SSE + thread per reply could exhaust workers | Medium | bounded executor, per-tenant one-at-a-time, the existing concurrency slots |
| Per-instance limits if scaled out | Medium | single worker until G3.7 I1 lands |
| Task recovery assumes one process per tenant: opening a person's task service decides any step left `running` as interrupted, so a second process (another API worker, or the Streamlit app on the same database) running that person's task at the same moment would have its step judged early | Medium | single API worker, and don't run the Streamlit app and the API on the same database at once until W8 adds a lease or heartbeat on running steps |
| Background task threads stop with the process | Low | by design: recovery decides the cut-off step on the next start, from the person's own stores; an unknown outcome waits for the person |
| Preview environment pointed at the wrong database | Medium | **built (W9 stage 3):** `api/database_guard.py`. With `PA_ENVIRONMENT=preview` the API refuses to start unless `PA_DATABASE_URL` is a PostgreSQL URL naming exactly the host in `PA_PREVIEW_DATABASE_HOST` and not one in `PA_MAIN_DATABASE_HOSTS` (Neon hosts compared by endpoint id, so pooler/cluster variants of the main endpoint are caught; libpq `host`/`hostaddr`/`service` overrides refused). Missing or malformed settings fail closed; messages name settings only. Local test databases are untouched. Startup/shutdown are logged as JSON lifecycle lines. A multi-worker run also refuses `PA_SHARED_STATE=local`. Tested in-process and with real `uvicorn --workers 2` processes |
| Groq "Preview" model | Medium (product) | G3.7 M1 |
| Staging app privacy not verified | Low (Google sign-in still gates data) | G3.7 S1 |
