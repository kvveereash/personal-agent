# G3.0: multi-user architecture for the existing Streamlit application

Date 2026-11-11. Committed to `main` on 2026-11-11. Status: **design**, written before G3.1 to G3.3 were built; `docs/g3-roadmap-checklist.md` says what exists now. The decisions
that create an account or a cost are listed in §12 and need your approval.

**Fixed by the roadmap:** the existing Streamlit application stays the only user-facing frontend, on its current
hosting (Streamlit Community Cloud). There will be no React/Next.js and no automatic hosting migration. A small backend
service is added only if genuinely required (§3).

## 1. The application today (from the code, 2026-11-11)

| Area | Today | Source |
|---|---|---|
| Frontends | The private app (`ui/app.py`, bound to `127.0.0.1`); the hosted demo (`demo/streamlit_app.py` → `personal_agent.demo.app`, on Streamlit Community Cloud); the CLI. Both apps share `ui/page.py`. | `ui/launch.py`, `demo/app.py` |
| Identity | **None.** A hosted "visitor" is one browser session (`st.session_state.sandbox`); a reload is a new visitor. Access control is the Community Cloud viewer allow-list. | `demo/app.py`, `demo/sandbox.py` |
| Storage | Everything keyed by a **workspace directory**: `memory_backup.db` (chat turns and facts), `todos.db`, `notes/*.md`, `tasks.db`, `logs/`, and LanceDB semantic memory (private app only). Hosted: a temporary folder per visitor, swept after 2 h. | `memory.py`, `todos.py`, `notes.py`, `task_store.py`, `semantic.py` |
| Ownership | Only `tasks.owner` (`"local"`, or the visitor folder's name), filtered in every task query; a label, not a verified identity | `task_store.py` |
| Models | Local Ollama (default), Groq (Cloud mode, manual Backup; the hosted demo's model), Cloudflare (gateway-only Cloud mode). No fallback anywhere. | `config.py`, `llm.py` |
| Cost controls | G0.3 token window (5,800 tokens/min, global, file plus lock); hosted limits: 2,000-character input, 600 output tokens, 20 messages per session, 2 concurrent, 50 messages a day for the whole server; task budgets; the Cloudflare usage ledger. All global to one process or instance. | `budget.py`, `demo/limits.py`, `task_service.py`, `cloudflare_ledger.py` |
| Secrets | The hosted Groq key from `st.secrets` into server-side `os.environ`; never sent to the page (tested) | `demo/app.py` |
| Safety | Privacy gateway, capability registry, answer checks, allergy guard and food-choice restriction, G2 permission previews and verification | |

## 2. Hosting constraints (Streamlit docs, read 2026-11-11)

- **Local files are not durable:** "Community Cloud apps do not guarantee the persistence of local file storage, so
  the platform may delete data stored using this technique at any time." SQLite files, notes and LanceDB on the app's
  disk can't hold user data.
- **Resources:** about 0.078–2 CPU cores, 690 MB–2.7 GB memory, up to 50 GB storage ("as of February 2024", may
  change). Apps sleep after 12 hours without traffic. Replicas, horizontal scaling and concurrent-user limits are
  **not stated**, so the design must be correct with more than one process.
- **Secrets:** `st.secrets`, set in the app settings, never committed.
- **Authentication:**
  - `st.login` / `st.user` / `st.logout` with **OIDC** providers (Google, Microsoft, Okta, Auth0…). It needs
    `streamlit[auth]` (Authlib ≥ 1.3.2) and an `[auth]` secrets section (`redirect_uri`, `cookie_secret`,
    `client_id`, `client_secret`, `server_metadata_url`).
  - The identity cookie lasts 30 days, which can't be configured, and Streamlit does **not** check the token's
    `exp`.
  - `st.logout` doesn't end the provider's session unless the provider has an end-session endpoint (Google doesn't).
  - OIDC "supports authentication, but not authorization."
  - **An authentication-configured app counts as the workspace's single private app.**
- **Sessions and caches:**
  - `st.session_state` is per browser tab, isn't persisted, and is wiped if the server restarts.
  - `st.cache_data` and `st.cache_resource` are **shared by all users** by default (`scope="session"` exists).
- **XSRF:** the docs conflict. The authentication page says XSRF protection is enabled automatically with `[auth]`,
  but Community Cloud's status page sets `enableXsrfProtection = false` and says it overrides app settings. This must
  be tested on staging.
- **Terms:** the docs read state no production or commercial-use policy and no concurrent-user limit. Before a public
  launch, **the Terms of Use have to be checked** (not done here).

## 3. Target architecture

```
Browser ──HTTPS──▶ Streamlit app (Community Cloud; the existing ui/page.py, extended)
                     │  st.login (OIDC) → verified identity → tenant id (server side only)
                     ▼
                   Application layer (in the Streamlit process, existing modules)
                     ├─ ChatSession, capability registry, privacy gateway, answer checks, allergy guard
                     ├─ G2 task engine (owner = tenant id, re-checked before every operation)
                     ├─ per-user admission (G3.4) → existing G0.3 window → provider (LiteLLM)
                     └─ TenantStore: every read and write takes the tenant id (G3.2)
                     ▼
                   Managed PostgreSQL (external; via SQLAlchemy / st.connection)
                     tenants, chat turns, facts (+ full-text search), notes, to-dos, tasks, settings,
                     usage records, rate-limit counters, provider ledgers
                   Providers: Groq, Cloudflare (keys only in st.secrets, server side)
```

**Why no separate backend service (for now).**
- Streamlit runs the Python application server-side already. Secrets never reach the browser, and every request is
  handled by our own code.
- What a separate service would add is shared state across processes. A managed database gives us that.
- **Revisit** if Community Cloud's limits (memory, sleeping, unknown concurrency) prove too small for real users. A
  backend would then be a move of the application layer above, not a rewrite.

**Why an external database.** Local files aren't durable on the host (§2), and limits must hold across processes.
PostgreSQL is a standard choice that SQLAlchemy and `st.connection` support directly:
- full-text search covers the hosted app's keyword memory (it uses the `sqlite` engine today);
- row-level ownership is a column on every table;
- `pgvector` exists if semantic memory is wanted later.

**The private local app keeps its SQLite and LanceDB workspace.** The same `TenantStore` interface gets a local
implementation with the single tenant `local`, so nothing that works today changes.

## 4. Authentication design (G3.1)

- **Sign-in:** OIDC through `st.login`, using an established provider. Recommendation: Google, because private-app
  viewers already sign in with Google, or Auth0 if email/password sign-up is wanted without our own password storage.
  **We store no passwords.**
- **Registration:** the first verified sign-in creates the account row, after accepting the terms. A registration
  limit (§8) applies.
- **Tenant id, derived on the server only:** `tenant = sha256(iss + "|" + sub)` from the verified `st.user` claims.
  Never a value from the browser, a query string or `st.session_state`. The email is kept only for display and
  contact.
- **Every rerun** reads `st.user`, re-derives the tenant, checks token `exp` (log out when expired, since Streamlit
  doesn't) and the account's status (active, deleted, blocked), then builds that user's session objects.
  - `st.session_state` holds only per-tab conveniences.
  - It is **never** the security boundary: a cached object is reused only if its stored tenant equals the re-derived
    one.
- **Logout:** `st.logout` plus clearing the tab's session objects. Where the provider supports it, its end-session
  endpoint is used.
- **Caches:** no `st.cache_data` or `st.cache_resource` holds user data unless it takes the tenant id as an argument
  or uses `scope="session"`. A static test enforces this.
- **Settings:** per-user model preference (from the models that user is allowed), display name, and data
  export/delete.

## 5. Storage and memory design (G3.2)

- **`TenantStore` interface** (new, small), with operations for turns, facts, notes, to-dos, settings and usage.
  - Every method takes `tenant` and every SQL statement filters on `tenant_id`.
  - Every table has `tenant_id NOT NULL` and indexes leading with it.
  - Resource ids aren't trusted alone: a fetch by id is `WHERE tenant_id = ? AND id = ?`, so a guessed id returns
    nothing.
- **Implementations:**
  - `LocalStore`: wraps today's SQLite, notes and LanceDB, with tenant `local`. Behaviour is unchanged.
  - `PostgresStore`: for the hosted multi-user app.
- **Memory:**
  - Chat history and facts go in Postgres, with keyword search through `tsvector`, the equivalent of today's FTS.
  - The memory budget, relevance threshold, `share_with_remote` and allergy-guard reads stay as they are, scoped by
    tenant.
  - Semantic (vector) memory stays private-app only until a reviewed `pgvector` step.
- **Notes:** a table (`tenant_id`, `name`, `body`) instead of files. Path rules become name validation.
- **Retention and deletion:** account deletion removes every row for that tenant, in one transaction, with a test.
  Today's retention rules apply per tenant: history retention, decision-record retention, and the 30-day purge of
  finished tasks.

## 6. Task design (G3.3)

- `tasks.owner` already exists and every query filters on it. It becomes the **tenant id**, moved to Postgres with the
  same schema and state machine.
- **Workers re-check ownership immediately before every operation** (a step's tool call, a recovery action,
  cancellation) by re-reading the task with `WHERE owner = tenant`. A mismatch stops it.
- **Recovery** scans only the signed-in tenant's running steps. There is no global sweep that could resume another
  user's task.
- Per-tenant limits: at most 5 active tasks (as today) and per-user task budgets (§8).
- Idempotency, permission previews, step confirmations and verification are unchanged.

## 7. Provider design

- Keys only in `st.secrets` and server-side environment variables, never rendered.
- The existing models and rules:
  - Groq is the hosted chat model.
  - Cloudflare stays gateway-only Cloud mode (G2.15).
  - The local model is unavailable on the host.
  - No fallback and no silent switch.
- A model a user may select comes from the capability decision (G2.15) and the hosted profile. A restricted capability
  is not shown.

## 8. Usage and cost controls (G3.4)

Order of admission for every model request (each step in deterministic code):
1. **Per-user limits**, from a Postgres row per tenant and UTC day, updated atomically: requests a day, input and
   output tokens a day, an estimated-cost budget, concurrent requests (1–2), input length and `max_tokens`.
2. **Global limits** (shared rows): messages a day for the whole app, concurrency, and per-provider daily budgets.
   This includes Cloudflare's neuron ledger, moved from the local file to the database.
3. **The existing G0.3 token window**, unchanged. Its state moves to the shared database only if more than one process
   is confirmed (§2).
4. **The provider call:** one try, with timeouts, failures classified, and no fallback.

- **Usage record per request:** tenant, provider, model, time, input and output tokens, estimated cost, outcome.
  Never the prompt or the answer.
- **A refused admission is a clear message**, never a silent switch.
- **Provider limits are not user limits:** Cloudflare's 300 requests per minute and Groq's free-plan limits are
  capacity, and our own limits stay well below them.

## 9. Security risks and mitigations

| Risk | Mitigation |
|---|---|
| Cross-tenant read or write | `tenant_id` on every query, ids never trusted alone, isolation tests (two users, guessed ids, concurrency, search) as a **release blocker** |
| Identity spoofing | The tenant comes only from verified OIDC claims on the server; `exp` checked; nothing from the browser |
| Shared Streamlit caches leaking data | A rule plus a static test: no user data in global caches |
| XSS through `unsafe_allow_html` | Already escaped (`_plain`, `html.escape`); review every use; prefer plain `st.markdown` |
| XSRF | Verify on staging whether Community Cloud disables it (§2); state-changing actions behind Streamlit widgets only |
| SQL injection | SQLAlchemy with bound parameters only; a test lints for string-built SQL |
| Cost abuse | Per-user, global and provider limits (§8); a registration limit; the existing input caps |
| Secrets | `st.secrets` only; existing tests that keys never reach the page; extended to the database URL |
| Error disclosure | Hosted error rewording (already done); task-store messages reworded (today they are shown verbatim) |
| Data loss | The managed database's backups and point-in-time restore; an export per user |

## 10. Migration strategy

1. **G3.2a:** `TenantStore` interface plus `LocalStore` (wrapping today's code). The private app and the hosted demo
   run unchanged, and the full offline suite stays green.
2. **G3.2b:** `PostgresStore` tested offline against SQLite, through SQLAlchemy, with the same tests; then against a
   staging database (approval).
3. **G3.1:** `st.login` on a **staging** app (approval: the OIDC client and secrets).
4. **G3.3 and G3.4:** tasks and usage on the store.
5. **G3.5:** the UI pages.
6. **Existing local data:** the private app keeps its workspace, and nothing is migrated or deleted. An optional,
   explicit, reversible export/import script can copy a local workspace into a tenant, with a dry run first. Hosted
   visitors' temporary folders hold no lasting data, so there is nothing to migrate.

## 11. Operating-cost estimate (planning figures)

| Item | Estimate |
|---|---|
| Streamlit Community Cloud | $0 (the resource limits in §2; the authenticated app uses the single private-app slot) |
| Managed PostgreSQL | $0 on a provider's free tier for a small beta (typically about 0.5 GB). Paid tiers start around $10–25 a month. **Provider not chosen** (§12). |
| OIDC provider | $0 (Google), or the free tier of Auth0 or Okta for a small number of users |
| Groq | Free plan: shared, rate-limited. Our per-user and global limits keep the app inside it. |
| Cloudflare Workers AI | 10,000 neurons a day free; our ceiling is 8,000. About 55 Qwen or 225 GPT-OSS Cloud-mode messages a day. |

## 12. Decisions that need your approval (nothing created yet)

1. The managed PostgreSQL provider, and creating its account. It must have a free tier, backups, and SQLAlchemy
   support.
2. The OIDC provider (Google or Auth0), and creating the client and redirect URI.
3. Using the workspace's **single private Community Cloud app** for the authenticated staging app.
4. Reading and accepting Streamlit Community Cloud's Terms of Use for multi-user and commercial use.
5. Later: public deployment, and any live data migration.

Until then: G3.2a (`TenantStore` plus `LocalStore`) and the offline tests for tenant isolation, ownership checks,
per-user limits and the cache rule can all be built and tested **without any external service**.

## 13. G3.2a: built (2026-11-11, offline; not yet wired into the apps)

`src/personal_agent/tenancy.py`:

- **`Tenant`**: a validated tenant id.
  - `Tenant.local()` is the private app's single user, `"local"`.
  - `Tenant.from_claims(issuer, subject)` is a signed-in user: SHA-256 of the verified OIDC `iss` and `sub`, so
    64 hex characters.
  - Any other string is refused. There is no constructor that takes an unchecked id from a browser.
- **`TenantStore`**: the interface for every storage operation, always for one tenant. It covers chat history,
  facts and keyword search, to-dos, notes, the G2 task store, settings (a fixed, validated schema), usage (numbers
  only) and account deletion. 23 operations.
- **`LocalStore`**: wraps today's stores (`BackupStore`, `TodoStore`, `NoteStore`, `TaskStore`).
  - The **local tenant is today's workspace layout, unchanged**: same files, task owner `"local"`, no extra folders.
  - Any other tenant gets `<root>/tenants/<id>/`, with a `.tenant` marker holding its id. The marker is checked on
    every open, so a directory mix-up is refused.
  - Account deletion removes only that tenant's directory, and never the local workspace.

**Nothing in the running apps uses it yet.** The private app and the hosted demo behave exactly as before. Wiring it
into `ChatSession` comes with G3.1 (sign-in) and G3.2b (PostgreSQL).

**Found while testing:** with several users created at the same moment, the "inside the root" check could wrongly
refuse a valid tenant. On Windows `resolve()` expands short (8.3) folder names only once a folder exists, so a path
resolved before another thread created a folder differed from one resolved after. Folders are now created first and
then compared.

**Tests** (`tests/test_tenancy.py`, 34; two synthetic users, Alice and Bob):
- **Identity:** stable ids derived from claims; a different issuer gives a different tenant; malformed ids refused,
  including `../`, upper-case and wrong length; bad or missing claims refused; a store needs a `Tenant`, not a string.
- **Isolation:** Bob can never see or change Alice's chat history, facts, memory search, to-dos, notes, tasks,
  settings or usage. A guessed to-do, fact or task id behaves exactly like a missing one. Bob can't cancel, submit,
  start or recover Alice's task.
- **Account deletion:** removes only that tenant; the local workspace can't be deleted this way.
- **Concurrency:** four users writing at the same time, with no item in the wrong place.
- **Backward compatibility:** the local tenant keeps today's layout and task owner.
- **The cache rule:** every `st.cache_data` / `st.cache_resource` must be reviewed and listed. Today there is one,
  `demo/app.py::_shared`, the per-process ledger and limiter, which holds no user data.

## 14. G3.2b: built (2026-11-11, offline on SQLite; not yet wired into the apps)

`src/personal_agent/sql_store.py`: **`SqlStore`**, the `TenantStore` for **one database shared by every user**.

- **How users are kept apart:**
  - Every table starts with `tenant_id`, and every primary key leads with it.
  - **Every statement filters on `tenant_id`.** A static test reads the module's SQL and fails on any statement that
    doesn't.
  - A guessed id from another user is just "not found".
- **Numbers per user:** a small counter table, updated in the same transaction, gives each user their own #1, #2, …
- **Same rules as today.** It reuses the existing validators: to-do titles, note names, fact text and categories, the
  credential refusal, settings and usage.
  - Duplicate facts are not added.
  - Forgotten facts are tombstoned.
  - Notes are never overwritten.
  - Chat history is trimmed **per user**.
- **All or nothing:** each write is one transaction. SQLite takes its write lock up front (`BEGIN IMMEDIATE`), so two
  writers can't both take the same number.
- **No new dependency.** It uses Python's standard DB-API.
  - SQLite (built in) runs the tests now.
  - PostgreSQL needs only a DB-API driver (for example psycopg) and a connection: the `postgres` dialect turns `?`
    into `%s`. Installing a driver and connecting to a real database are **approval steps**.
- **Deliberate differences from `LocalStore`:**
  - Memory search is the keyword match, without SQLite FTS5 ranking.
  - Tasks stay in the G2 `TaskStore`: one shared file, filtered by `owner = tenant id`. G3.3 moves them into the
    database.
  - The local tenant is refused: the private app keeps `LocalStore`.

**Found while testing:** when several users opened the shared task file for the first time at the same moment, G2's
`TaskStore` ran its setup on the new file in parallel, and SQLite reported the clash as a damaged file. `SqlStore` now
opens it one at a time within a process. Across processes, the file should be created once at deployment, and G3.3
removes the issue.

**Tests:**
- `tests/test_tenancy.py`: the isolation tests now run on **both** backends (`LocalStore`, and `SqlStore` with both
  users in one database). 43 in total.
- `tests/test_sql_store.py`, 17:
  - rows really share one table;
  - per-user numbering and per-user retention;
  - SQL-injection payloads stay data;
  - notes and memory follow today's rules;
  - a failed transaction leaves nothing half-written;
  - the "every statement names `tenant_id`" guard;
  - the PostgreSQL placeholders;
  - the local tenant and raw ids refused;
  - the schema is versioned and safe to create twice;
  - a guessed id from another user reaches only your own row.

## 15. G3.3: tasks in the shared database (2026-11-11, offline on SQLite; not wired into the apps)

**Approach: reuse the G2 engine, don't rewrite it.** An audit of `task_store.py` found it already built for several
owners in one file:
- **Tasks:** every row has `owner`, and every task lookup is `WHERE id = ? AND owner = ?`.
- **Steps:** looked up by joining to their task's owner.
- **Public methods:** every one checks ownership inside its transaction **before** any update by id. The private
  helpers run only after that check (checked method by method).
- **Ids:** random (`uuid4`), so they can't be guessed.
- **Cascade:** steps, dependencies and the event history belong to their task (`ON DELETE CASCADE`).
- **Idempotency:** client tokens are unique per owner, `(owner, client_token)`.

So G3.3 puts those tables **into the same shared database** as the other per-user tables:
- **`SqlStore`:** with the SQLite dialect, the G2 `TaskStore` opens the shared database file, bound to
  `owner = tenant id`. It creates its own tables there (`tasks`, `task_steps`, `task_step_deps`, `task_events`) and
  keeps its own schema version (`PRAGMA user_version`; `SqlStore` keeps `pa_meta`).
  - Account deletion removes the user's rows **and** tasks in **one transaction**, with foreign keys on so steps,
    dependencies and events go too.
  - `tasks_path=` still allows a separate SQLite file.
- **`TaskService`:** one new optional parameter, `store=` (a tenant's `TaskStore`). A store of another owner is
  refused. Without it, the service opens the workspace's `tasks.db` exactly as before.
- **Nothing else in the G2 engine changed:**
  - state transitions, write-ahead intent and recovery;
  - verification;
  - budgets, deadlines, retry limits;
  - confirmations and permission previews;
  - idempotency;
  - the per-owner active-task limit;
  - retention.
- **PostgreSQL:** the G2 `TaskStore` is SQLite-only (`sqlite3`, `PRAGMA`, `BEGIN IMMEDIATE`). Asking `SqlStore` for
  PostgreSQL tasks fails with a clear error. Porting it is a later, separate step, as is switching the app to
  PostgreSQL.

**Migration:** none is needed and nothing is moved.
- The private app keeps `workspace/tasks.db` with owner `local`.
- The hosted demo keeps its per-visitor folders.
- The shared database starts empty.
- When multi-user sign-in exists (G3.1), new users' tasks go to the shared database.
- Copying a local workspace's tasks into a tenant would be an explicit, optional export/import with a dry run. It is
  not built.

**Tests** (`tests/test_task_tenancy.py`, 16; several synthetic users on one shared SQLite file):
- the tasks really share one table;
- the service refuses another owner's store; without a store the private app's file is unchanged;
- tasks, steps and dependencies persist across sessions;
- a task runs to a **verified** outcome on the shared database;
- **another user gets "not found" for 28 service and store operations** (view, run, cancel, report, delete, approve,
  every step transition, confirmation, retry), and nothing changes;
- recovery after a crash touches only the owner's running step: write-ahead intent finds the step already applied,
  and nothing is repeated;
- cancellation, idempotency tokens and the active-task limit are per user;
- budget exhaustion stops only that user's task, before the model is asked;
- a destructive step still waits for its own yes, and another user can't give it;
- an approval must match the plan shown;
- four users create and submit 20 tasks at the same moment with no error, no mix-up and `PRAGMA integrity_check` ok;
- account deletion leaves no orphan steps or events and doesn't touch the other user;
- a separate task file still works.

**Limits:**
- **Shared write lock.** SQLite lets one writer at a time use the whole file, so busy multi-user use would queue
  writes. The task store waits up to 5 seconds and the other tables 30 before failing. Fine for a beta; PostgreSQL
  removes it.
- **Setup across processes.** The shared database should be created once at deployment, because first-time setup
  from several processes at once isn't guarded.
