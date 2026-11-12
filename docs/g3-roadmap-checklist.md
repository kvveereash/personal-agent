# G2.13 → G3 roadmap: consolidated checklist

Date 2026-11-11 (updated 09:00 UTC for the G2.14.2 → G3 roadmap). Committed to `main` on 2026-11-11
(G2, Cloudflare, G3 storage and sign-in).

**Decided by the roadmap:** the existing Streamlit application stays the user-facing frontend and its hosting is kept.
There will be no React/Next.js replacement and no automatic hosting migration. A separate backend or API service may
be added only if genuinely required, behind Streamlit. This maps what exists
today against every milestone of the G2.13–G3 roadmap. Each claim comes from the code; file references are given
where it matters.

Legend: **done** · **partial** (some of it exists) · **none** (nothing exists) · **gate** (needs your approval
before it can go on).

## Phase gates and where we are

| Phase | Milestone | State | Next action |
|---|---|---|---|
| 1 | G2.13 Track B benchmark route | **done** (offline) | none |
| 2 | G2.14 pre-flight | **done** (2026-11-11 08:24 UTC, all 12 checks passed) | none |
| 2a | G2.14.1 usage accounting | **done** (ledger, per-hour max, reservations, per-run hard limit) | none |
| 2b | G2.14.2 live Track B | **GPT-OSS deferred** (owner decision; batch 1 stopped, `ABORTED.json`); Qwen **gate** | First verify the Cloudflare follow-up fix live (about 2 requests), then Qwen's 4 batches, each approved |
| 3 | G2.15 Cloud agent capabilities | **decided: nothing promoted** (`docs/g2.15-cloud-agent-capabilities.md`); follow-up fix built offline | Promotion only after verified evidence |
| 4 | G3.0 architecture | **done** (`docs/g3-architecture.md`) | Approvals in §12 (database, OIDC provider, private-app slot, terms) |
| 4 | G3.0 Multi-user architecture | **none** (this map is its input) | `docs/g3-architecture.md`: can be written without spending anything |
| 5–10 | G3.1–G3.6 | **none** | After G3.0 is agreed |

## What exists, by roadmap area

### Providers and models (G2.13–G2.15)
- **Local Ollama:** the default (`providers.toml` `active = "ollama-local"`). **done**
- **Groq:** Cloud mode and manual Backup, each per-message approved. Used by the hosted demo. **done**
- **Cloudflare (G2.11–G2.13):**
  - Gateway-only in the app: one approved message, no tools or memory. **done**
  - Track A run (G2.12). **done**
  - Benchmark-only Track B agent route. **done offline**
  - Agent, tools and tasks in the product. **none** (G2.15)
- **No automatic fallback** anywhere (`config.check_backup`, failures never retried elsewhere). **done**
- **Model profiles and advisory selection:** evidence-gated, advisory only. Cloudflare IDs are unprofiled. **done**

### Agent, tools, tasks (G2.15, G3.3)
- **Tools:** to-dos, notes, memory, web read (`tools.py`). **done** for the local model.
- **G2 task engine:**
  - Deterministic decomposition (2 templates), permission preview with a fingerprinted approval.
  - Executor with retries and budgets, recovery, verification read back from the stores.
  - **done**, with two limits:
    - Model steps (`plan.day`, `research.answer`) run on the session's model through `stream_reply`. A remote model
      may run them only with `remote_routes`, which only the hosted demo session sets.
    - Cloud entries are refused as steps (`task_validation.py`: `entry_not_local`, `cloud_not_a_step`).
- **The LLM proposes, code decides:**
  - Permissions (`task_permissions.py`, `capabilities.py`), budgets (`task_executor.py`, `budget.py`) and
    verification (`task_verification.py`) are all code.
  - A model's approval is refused.
  - **done.** G2.15 must keep this for cloud models.
- **Task ownership:**
  - `tasks.owner` with every query filtered on it (`task_store.py`), and a unique `(owner, client_token)`.
  - The owner is `"local"` in the private app and the visitor's folder name on the hosted demo.
  - **partial.** The owner is a label, not an authenticated identity.

### Users, auth, isolation (G3.1–G3.3)
- **Accounts, login, password hashing, sessions:** **none.**
  - `bcrypt` is pinned in `constraints.txt` but unused.
  - The hosted "visitor" is one Streamlit browser session; a reload means a new visitor.
  - Access control is the Community Cloud viewer list.
- **Isolation today is by directory.**
  - Private app: everything is under `workspace/`.
  - Hosted: a per-visitor temporary folder (`demo/sandbox.py`), swept after 2 h.
  - There is no `user_id` anywhere except `tasks.owner`.
- **Stores, all keyed by workspace directory:**
  - Chat history and memory facts: `memory_backup.db` (`turns`, `facts`).
  - Semantic memory: LanceDB, private app only.
  - To-dos: `todos.db`. Notes: `notes/*.md`. Tasks: `tasks.db`.
  - Logs and decision records: `logs/`.
  - **partial:** separate per folder, but with no authenticated owner.
- **Settings:** global (`providers.toml`, `.env`, demo env). **none** per user.
- **Uploads:** no file upload exists. **none**

### Usage and cost controls (G3.4)
- **G0.3 token budget:** one global 60 s window of 5,800 tokens/min, in a file with a lock. Admission holds and
  retry-after handling. Hosted app only. **done (global).**
- **Hosted limits (`demo/config.py`, `limits.py`):**
  - Input of 2,000 characters; output of 600 tokens.
  - 20 messages per browser session (reset by a reload).
  - 2 concurrent requests per process.
  - 50 messages per UTC day for the whole server.
  - **partial:** there are no per-user limits, because there are no users.
- **Task budgets:**
  - Private: 20 steps, 20,000 tokens, 30 minutes.
  - Hosted: 10 steps, 8,000 tokens, 10 minutes.
  - At most 5 active tasks per owner.
  - **done (per task).**
- **Per-request usage record:**
  - The decision records are content-free and per workspace.
  - Diagnostics write one stderr line per Groq call.
  - **partial:** no per-user ledger.
- **Limits only hold within one process or instance** (budget and limits files under one root). **gap for multi-instance.**

### Backend, frontend, secrets (G3.0, G3.5)
- **There is no API server.** Streamlit is the only frontend: the private app (binds `127.0.0.1`) and the hosted demo
  on Streamlit Community Cloud. The CLI is the other interface. **gap:** the roadmap's "backend API" doesn't exist.
- **Secrets:** the hosted Groq key comes from Streamlit secrets into server-side `os.environ` and never reaches the
  page (tested). Cloudflare credentials come only from the environment. **done**
- **UI already shows:**
  - the active model;
  - local versus cloud;
  - the cloud approval text;
  - task progress and verification state (`ui/tasks.py`).

  **partial:** no landing, registration or settings pages.

### Security (G3.6)
- **`unsafe_allow_html`:** used in `ui/page.py`, with interpolated text escaped (`_plain`, `html.escape`). **partial:**
  needs a review.
- **CSRF and CORS:** Streamlit defaults; no `[server]` settings. **none** set explicitly.
- **Rate limiting:** only the hosted limits. No IP- or account-based limits. **partial**
- **Error leakage:**
  - Worker failures show the exception type only.
  - Hosted replies are reworded.
  - Task-store exception messages are shown verbatim (`ui/tasks.py`).
  - **partial**
- **Backups:** memory snapshots in `workspace/backups`. **none** for a multi-user database.

## The decisions G3.0 must make first (not made here)

1. **Backend.** Streamlit stays the frontend (roadmap decision). Open question: whether the multi-user storage,
   authentication and usage controls can live inside the Streamlit server process, or need a small backend service
   behind it. That depends on the hosting provider's persistence, concurrency and instance model (decision 4).
2. **Database.** Today each store is a per-folder SQLite file or set of files. Multi-user needs either one database
   with owner keys on every table, or one store per user. The choice decides how isolation, backup and migration work.
3. **Authentication.** Use an established provider: OIDC through Streamlit's `st.login`, which
   `docs/hosted-parity.md` already plans as H2, rather than our own passwords. `st.session_state` must never be the
   security boundary.
4. **Hosting.** Streamlit Community Cloud's durability and instance count are undocumented
   (`docs/phase-2.3-public-demo.md`). Per-user budgets need shared state across instances.

## Checklist (✓ done here; ☐ not yet)

- ✓ G2.13 benchmark-only Cloudflare agent route, offline tests, docs (`docs/cloudflare-track-b-plan-g213.md` §10)
- ✓ G2.14 account usage check: a read-only `CLOUDFLARE_ANALYTICS_TOKEN`; the plan is still unreadable (no
  *Billing: Read*), which doesn't matter under a ceiling below the free allocation
- ✓ G2.14 pre-flight: both models, all checks passed (§12 of the Track B plan)
- ✓ G2.14.1 conservative usage accounting: ledger, reservations, hard per-run limit (§13)
- ⏸ G2.14.2 GPT-OSS 120B Track B: **deferred** (not passed, not approved); batch 1 stopped and marked aborted
- ☐ G2.14.2 verify the Cloudflare follow-up fix live (gate, about 2 requests), then Qwen Track B batches 1–4 (each a gate)
- ✓ G2.15 capability decision: no promotion without evidence; follow-up fix built offline
- ☐ G2.14 review, then separate evidence registration (gate)
- ☐ G2.15 per-model capability decision from the evidence
- ☐ G2.15 cloud agent integration with end-to-end tests
- ✓ G3.0 `docs/g3-architecture.md`: Streamlit kept; external PostgreSQL (local files aren't durable on Community
  Cloud); OIDC through `st.login`; tenant id from verified claims; `TenantStore`; approvals listed in §12
- ✓ G3.2a `TenantStore` and `LocalStore` plus 34 isolation tests (`tenancy.py`; not yet wired into the apps)
- ✓ G3.2b `SqlStore` (`sql_store.py`): one shared database, `tenant_id` on every row and in every statement; tested offline on SQLite
- ✓ G3.3 tasks in the shared database: the unchanged G2 TaskStore bound to owner = tenant id, `TaskService(store=)`; 16 multi-user tests
- ☐ G3.2c PostgreSQL: a driver, a staging database and a connection (approval); then wire the stores into the apps with G3.1
- ✓ G3.3b TaskStore on PostgreSQL (plumbing ported through db.py; logic unchanged)
- ✓ G3.2a/b and G3.3 storage, tested offline on SQLite (not wired into the apps)
- ✓ G2.15 capability document in four categories: verified / implemented, not verified / restricted / deferred
- ✓ G3.1 sign-in (`auth.py`, `ui/auth_gate.py`, hosted app gate **off by default**); 41 offline tests (`docs/g3-authentication.md`)
- ☐ G3.1 live: Authlib install, a Google OAuth client, `[auth]` secrets, a staging app (approval)
- ✓ G3.2c database readiness (`docs/g3-database.md`): `db.py` layer; PostgreSQL in SqlStore and the G2 task store; psycopg optional extra; 85 tests passed on a local PostgreSQL 16 (3 runs); 2 concurrency bugs fixed
- ☐ G3.2c managed PostgreSQL provider + staging URL (approval)
- ✓ G3.3 integration (`docs/g3.3-integration.md`): `ChatSession(storage=)`, `tenant_storage.py` adapters, hosted `PA_STORAGE=database` (sign-in required, **off by default**), the Tasks view on the person's tenant tasks; 16 two-person tests
- ✓ G3.4 per-person usage and cost limits (`docs/g3-usage-controls.md`): `usage_controls.py`; each person's daily
  requests, tokens, cost, requests at once and output size; shared provider, neuron and spending limits, with one
  person held to at most a quarter of any shared allowance; checked before every model call, ahead of the unchanged
  G0.3 window; no fallback; numbers-only records per call; 51 offline tests. Hosted app, **off by default**
- ☐ G3.4 live: the hosted model's real price, the account's real daily limits, and the 2 PostgreSQL ledger tests on a
  test database (approval to turn it on)
- ☐ G3.5 the Streamlit multi-user application (memory, tasks, usage, settings views)
- ☐ G3.1 to G3.6 as in the roadmap
- ☐ Final acceptance criteria 1–14: none can be claimed yet
