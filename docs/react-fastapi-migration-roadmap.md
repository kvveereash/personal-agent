# React + FastAPI migration roadmap

Date 2026-11-19. **Plan only, for approval.** Companion to `docs/react-fastapi-architecture.md`. Items marked
**approval** need the owner's explicit OK first.

**Progress (2026-11-20):** W1–W4 done (W2–W4 committed as `b04ff4f` on `hosted-parity`). W5, W6 and W7 are built
and tested, not yet committed (§3.1, §3.2, §3.3). Nothing is deployed, and nothing has connected to Neon, Groq or Cloudflare.

## 1. Principles

1. **Streamlit keeps working** on `personal-agent-preview.streamlit.app` (branch `demo-staging`, Neon main branch)
   until the new app has passed the same acceptance checks.
2. **One database per environment, no dual writes.** The preview app gets its own Neon branch. It never connects to
   the database the Streamlit app uses, and no request writes to two databases.
3. **Same engine, same schema.** The API calls the existing modules; no table is changed. Existing rows keep working
   because the tenant id derivation (`Tenant.from_claims(iss, sub)`) is untouched.
4. **Every milestone is reversible** and leaves Streamlit untouched.
5. **Security first:** the G3.7 P0 items (secret rotation, allowlist) come before any preview deployment.

## 2. Environments

```mermaid
flowchart TB
  subgraph Today
    S[Streamlit staging<br/>demo-staging] --> M[(Neon main branch)]
  end
  subgraph Preview
    PF[FastAPI + React preview<br/>Fly.io, own URL] --> PB[(Neon branch: web-preview<br/>new empty database)]
    LS[Streamlit, on this computer<br/>localhost:8502] --> PB
  end
  subgraph Local
    LF[FastAPI + React on this computer] --> LP[(local PostgreSQL / SQLite)]
  end
```

| Environment | App | Database | Sign-in | Model |
|---|---|---|---|---|
| Local | FastAPI + Vite dev server | local PostgreSQL 16/18 or SQLite | fake claims in tests; Google with `http://localhost:<port>/auth/callback` for manual trials | fake model; Groq only with approval |
| Preview (**approval**) | FastAPI serving the React build, on a container host near US East | **Neon branch `web-preview`** with a new, empty database (not a copy, not schema-only: see the runbook §1.1) | the same Google client with an added redirect URI, Testing mode, synthetic accounts | Groq with the existing per-person and app limits |
| Staging (today) | Streamlit | Neon main | unchanged | unchanged |

The preview's start-up check refuses to run if its database host is the main branch's host (same idea as
`staging_check.py`).

## 3. Milestones

| # | Milestone | Content | Exit criteria | Needs approval |
|---|---|---|---|---|
| **W1** | Architecture audit | this document and the architecture doc | owner approves the design | done when approved |
| **W2** | **Backend foundation (first implementation milestone)** | `api/` package: app factory, config checks (ported from `DemoProfile.setup`), error envelope, security headers, `GET /healthz`, `GET /api/me` with **test-only** claims injection, read-only `GET /api/todos`, `/api/notes`, `/api/memory`, `/api/usage`, `/api/account` on the existing stores | API contract and security tests pass on SQLite and local PostgreSQL; the full offline suite still green; nothing deployed | no |
| W3 | Real sign-in | Authlib Starlette OIDC routes, encrypted session cookie, CSRF and Origin checks, sign-out, allowlist hook | sign-in round trip on localhost with a synthetic account; expiry, issuer and verified-email rules identical to `auth.identify`; same tenant id as Streamlit for the same account | a localhost redirect URI on the Google client (owner) |
| W4 | Chat with streaming | `POST /api/chat/messages` (SSE), confirmations, session cache, busy handling, saved chats | parity tests against `DemoChatSession`; fake-model streaming; confirmation round trip; disconnect saves the reply | none (fake model); live Groq checks need approval |
| W5 | Tasks (**built**) | task endpoints over `TaskService` (`api/tasks.py`; contracts in the architecture doc §3.11) | the G2 lifecycle through the API: plan, preview with fingerprint, approve, expiry, execute, verify, cancel, duplicate-run refusal, recovery after a stop, two-person isolation, shared limits. **Met:** 48 tests on SQLite and the same 45 on a local PostgreSQL 16, all passing | no |
| W6 | Account actions (**built**: profile, export, sessions, sign-out, clear history, delete account; contracts in the architecture doc §3.12) | memory forget, clear history, export, delete account (typed confirmation), settings | port of `test_g35_app` account flows; deletion leaves other tenants untouched (PostgreSQL). **Met:** 20 tests on SQLite and 16 of them again on a local PostgreSQL 16, all passing. Memory forget and settings were not in the W6 brief: still to do | no |
| W7 | React client (**built**, §3.3) | turn `ui-astryx` into `web/`: real API client, sign-in page, chat, tasks, memory, usage, account | Vitest + Playwright against the local API with a fake model; accessibility check. **Met in part:** 38 Vitest tests, a contract test against the real API, and a browser run of every page against the local API with a fake model; Playwright and a full accessibility audit not done | no |
| W8 | Shared limits (plan: `docs/w8-shared-infrastructure-plan.md`; **W8a–W8f built**) | daily budget, concurrency and G0.3 window in the database (G3.7 I1); retention scheduling (I2); then session revocation, task leases and chat runs (W8b–W8d) | two processes share one limit in tests. **W8a met:** three spawned processes and two API instances share one daily budget, window and concurrency cap; Streamlit and the API on one database share one daily budget. **W8b met:** sign-out and account deletion on one instance end the session on every instance and after a restart; a store that can't be read refuses. **W8c met:** another instance never interrupts a running task; a task left by a stopped worker is recovered by the sweep or an execute and finishes with nothing repeated. **W8d met:** one message at a time per person across instances; progress, questions and replies served by any instance; a stopped worker's run shows as interrupted, never resent. **W8e met:** real uvicorn workers on one SQLite file and one PostgreSQL schema keep every limit exact, end sessions everywhere, recover a task whose worker was killed mid-step, survive restarting every worker, keep people apart, refuse when the database is unreachable and agree with clocks 90 s apart; four fixes it found are in. **W8f met:** Streamlit shares the limits by default on PostgreSQL with usage limits on; an account deletion in either app ends the person's sessions in both; one person's daily limits count both apps. Staging verification plan for W9 written (plan §14.4) | no |
| W9 | Preview deployment (**stages 1 and 2 built locally 2026-11-24: the API serves the React build with a page CSP and system fonts; a structured request log with the worker id; the task sweeper starts with the app and recovery is safe with several workers. Stage 3 built locally and accepted: the production command `uvicorn … --factory --workers 2 --no-access-log` tested with two real worker processes, and the preview database guard that refuses the main endpoint. Stage 4 accepted (2026-11-25): the image is built and smoke-tested locally with fakes. `fly.toml` written and checked offline (2026-11-26), not validated by flyctl. Nothing is pushed or deployed; the preview needs a named allowlist, and Streamlit runs locally on port 8502 against the preview database (2026-11-26). The image was rebuilt from the working folder and re-tested locally the same day, allowlist rule included (runbook §0.2)**) | container image, host, `web-preview` Neon branch, secrets, redirect URI | the G3.6 checklist on preview with two synthetic accounts; read-only DB checks; logs clean | **yes** (host, Neon branch, secrets, Groq checks) |
| W10 | Cutover | point the new app at Neon main, switch users over, Streamlit read-only, then retired | a week of preview with no blocker; rollback rehearsed | **yes** |

### 3.1 W5 status

- **Built:**
  - `src/personal_agent/api/tasks.py`: 14 routes over the unchanged G2 engine;
  - `TaskHub`: one `TaskService` per person, recovery when it opens, and runs on the person's own W4 chat session,
    so the hosted admission applies to every model call;
  - two small hooks in `api/chat.py`: a person's chat isn't evicted, and can't be replaced by a new chat, while one
    of their tasks runs on it.
- **Tests:** `tests/test_api_w5.py`:
  - 48 tests on SQLite;
  - 45 of them also on a throwaway local PostgreSQL 16, started for the run and deleted afterwards;
  - the W2 and W3 route-list tests updated for the new write routes;
  - the W2–W5 API suites and the existing PostgreSQL suites pass together.
- **Ready for React (W7):** yes, for tasks. The contracts are stable, every refusal has a code, and `actions` on each
  task says which buttons to show. Polling `/status` is enough to show progress.
- **Not covered:**
  - live Groq;
  - more than one API process (W8);
  - a step that asks on its own (`confirm: "step"`): neither current template has one, so only the refusal paths of
    `/steps/{step}/confirm` are tested; the engine's own tests cover the rest.

### 3.2 W6 status

- **Built:**
  - `src/personal_agent/api/account.py`: `GET /api/account` (moved from W2's `routes.py`, with the same fields plus
    a storage summary), `/export`, `/sessions`, `POST /logout`, `DELETE /chats`, `DELETE /api/account`;
  - `api/session.py`: an in-process list of ended sessions, used by both sign-out routes and by account deletion;
  - small hooks in `api/chat.py` and `api/tasks.py`, so a person's open chat and task service can be closed, and
    refused while working.
- **Tests:** `tests/test_api_w6.py`:
  - 20 tests on SQLite;
  - 16 of them again on a throwaway local PostgreSQL 16;
  - the W2 and W3 route-list tests updated;
  - the W2–W6 API suites (249 tests on both databases), the existing PostgreSQL suites and the Streamlit account
    tests (`test_g35_app`) all pass.
- **Ready for React (W7):** yes, for the Account screen.
- **Not done:**
  - memory forget (`DELETE /api/memory/{id}`) and settings (`GET/PATCH /api/settings`), which the roadmap had under
    W6 but the W6 brief didn't include;
  - ended sessions stored in the database (W8);
  - tasks in the export: `export_tenant` doesn't include them, the same as on the hosted page.

### 3.3 W7 status

- **Built:** `web/`, the React + TypeScript + Vite client on Astryx (see the architecture doc §3.2):
  - sign-in through the backend's Google flow;
  - chat with SSE streaming, status, the engine's confirmation questions, recovery after a dropped connection
    without resending, and saved chats in the sidebar;
  - Tasks: plan, preview, approve with the fingerprint, run with live progress, the person's decisions, cancel,
    results and verification, delete;
  - Memory and Notes (read); To-dos (read); Usage; Account (export, sign-out, delete chat history, delete account
    with DELETE typed).
- **Shown as pending, not faked:** memory forget and settings, which have no API yet.
- **Tests:**
  - 38 Vitest tests on the API client, the SSE parser, the router, sign-in and routing, chat streaming and recovery,
    the task workflow, the account, and error handling;
  - `tests/test_web_contract.py` runs the real API through a whole session and checks every field the client
    declares is in the real responses, every path it calls exists, and it never sends or keeps an identity;
  - a browser run of each page against the real API with a fake Google and a fake model (`web/dev/fake_api.py`),
    at desktop and phone width.
- **Not done:**
  - Playwright end-to-end tests and an accessibility audit;
  - FastAPI serving the build, with a page CSP (W9);
  - self-hosting the theme font;
  - code splitting: the main bundle is one 1.3 MB chunk before compression.

## 4. Data and cutover

- **Preview data:** a new, empty database on the `web-preview` branch; synthetic test accounts only (decided
  2026-11-24). Writes on preview stay on that branch and are **discarded** at cutover (the branch is deleted, with approval); they
  are never merged back.
- **No dual-write:** at no point does one request write to two databases. Before cutover, Streamlit writes to main
  and preview writes to its branch.
- **Cutover (W10):** with the shared limits in the database (W8), the new app is pointed at main. For a short window
  both apps may serve users against main; they use the same store code and transactions, so this is safe only after
  W8 (otherwise each app keeps its own concurrency and budget counters). Then Streamlit is switched to a read-only
  notice and retired.
- **Schemas:** unchanged throughout. Any future schema change follows the existing migration pattern (additive,
  versioned, transaction-scoped locks) and is approved separately.

## 5. Rollback

| Stage | Rollback |
|---|---|
| W2–W8 (local only) | discard the branch of code; nothing deployed |
| W9 (preview) | stop the preview service; delete its host config; the `web-preview` Neon branch can be deleted (approval). Streamlit unaffected. |
| W10 (cutover) | point users back to the Streamlit URL (still deployed until retirement), and `demo-staging-rollback` (`1ef92bc`) remains as Streamlit's own rollback. Data written by the new app is in main with the same schema, so Streamlit reads it. |

## 6. Testing per milestone

- Every milestone: the full offline suite (fresh TEMP/TMP) plus the new API tests; the PostgreSQL suites on the local
  server for anything touching storage.
- Security tests are written with the endpoints, not after: forged tenant id, cross-tenant ids, CSRF and Origin, cookie
  flags, expiry, no secret or provider text in responses or logs.
- Live checks (Groq, Neon, Google) only on approval, with synthetic accounts and read-only database checks.

## 7. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Unrotated secrets (G3.7 P0) | a leaked client secret or DB password would carry over to the new app | rotate before W3/W9 |
| Behaviour drift between Streamlit and API | users see different answers or limits | parity tests on the same engine; admission order kept by reusing `DemoChatSession` |
| Thread-based engine under an async server | worker exhaustion, stuck confirmations | bounded executor, one message per chat, confirmation timeout as today |
| Per-instance limits | budget overrun if scaled out | single worker until W8 |
| Task recovery across processes | a second process running the same person's task could have its step judged interrupted | one API worker, and the API and Streamlit not on the same database at once, until W8 adds a lease on running steps |
| Ended sessions remembered per process only (W6) | after a restart, a cookie copied before sign-out or deletion works again until it expires | single worker; W8 stores ended sessions in the database |
| Hosted task deadline (10 min from creation) is shorter than the approval (15 min) | a plan approved late stops with `budget_exhausted` before any step | the React client shows the deadline and offers to plan again; changing the limits is a separate decision |
| Wrong database for preview | preview writes into real data | separate branch + start-up check refusing main's host |
| Session handling bugs | account mix-up | `identify` on every request, no tenant id from the client, cache keyed by tenant |
| Hosting cost and region | latency (today 8–9 s for code-only replies from far away) | host in US East next to Neon; measure in W9 |
| Scope creep (private local app) | delay | private app stays on Streamlit until after W10 |

## 8. First implementation milestone: W2 (awaiting approval)

**Deliverable:** `src/personal_agent/api/` with the app factory, configuration checks, error envelope, health
endpoint, `GET /api/me` and the five read-only endpoints, plus `tests/api/` (contract and security tests). Sign-in in
W2 uses an injected test identity only; real OIDC arrives in W3. No React code, no deployment, no Neon or Groq
connection, no change to Streamlit or to any table. New dependencies (`fastapi`, `uvicorn`, `httpx`) pinned in
`constraints.txt`.
