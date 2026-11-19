# React + FastAPI migration roadmap

Date 2026-11-19. **Plan only, for approval.** Companion to `docs/react-fastapi-architecture.md`. Nothing here has
been built, deployed or connected. Items marked **approval** need the owner's explicit OK first.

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
    PF[FastAPI + React preview<br/>own host, own URL] --> PB[(Neon branch: web-preview<br/>copied from main)]
  end
  subgraph Local
    LF[FastAPI + React on this computer] --> LP[(local PostgreSQL / SQLite)]
  end
```

| Environment | App | Database | Sign-in | Model |
|---|---|---|---|---|
| Local | FastAPI + Vite dev server | local PostgreSQL 16/18 or SQLite | fake claims in tests; Google with `http://localhost:<port>/auth/callback` for manual trials | fake model; Groq only with approval |
| Preview (**approval**) | FastAPI serving the React build, on a container host near US East | **Neon branch `web-preview`**, created from main (copy-on-write) | the same Google client with an added redirect URI, Testing mode, synthetic accounts | Groq with the existing per-person and app limits |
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
| W5 | Tasks | task endpoints over `TaskService` | the G2 lifecycle tests ported to the API (approve with fingerprint, step confirmation, cancel, recovery) | no |
| W6 | Account actions | memory forget, clear history, export, delete account (typed confirmation), settings | port of `test_g35_app` account flows; deletion leaves other tenants untouched (PostgreSQL) | no |
| W7 | React client | turn `ui-astryx` into `web/`: real API client, sign-in page, chat, tasks, memory, usage, account | Vitest + Playwright against the local API with a fake model; accessibility check | no |
| W8 | Shared limits | daily budget, concurrency and G0.3 window in the database (G3.7 I1); retention scheduling (I2) | two processes share one limit in tests | no |
| W9 | Preview deployment | container image, host, `web-preview` Neon branch, secrets, redirect URI | the G3.6 checklist on preview with two synthetic accounts; read-only DB checks; logs clean | **yes** (host, Neon branch, secrets, Groq checks) |
| W10 | Cutover | point the new app at Neon main, switch users over, Streamlit read-only, then retired | a week of preview with no blocker; rollback rehearsed | **yes** |

## 4. Data and cutover

- **Preview data:** the `web-preview` branch starts as a copy of main, so existing accounts and their rows are there.
  Writes on preview stay on that branch and are **discarded** at cutover (the branch is deleted, with approval); they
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
