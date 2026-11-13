# G3 release readiness: the multi-user Personal Agent

Date 2026-11-12 (G3.6). **Verdict: not production-ready.** It is ready for an approved **staging** trial with
synthetic accounts. Production readiness can't be claimed without the real-service evidence listed in §5.

## 1. Evidence so far

| Area | Offline | Real service |
|---|---|---|
| Sign-in (OIDC gate, tenant from issuer + subject, expiry, sign-out) | ✓ G3.1, G3.5 | ✓ **real Google sign-in, two accounts at once** (local trial, G3.6); session expiry seen in the UI, not waited out |
| Tenant-scoped storage (chat, memory, notes, to-dos, settings, usage) | ✓ SQLite | ✓ local PostgreSQL 16.14; ✓ **Neon PostgreSQL 18.6** (local trial: two people, refresh and restart) |
| G2 tasks per person, recovery, verification | ✓ | ✓ local PostgreSQL; on Neon a task was prepared and waited for approval (not run: needs the model) |
| Per-person and shared usage limits | ✓ | ✓ ledger on local PostgreSQL; **no real model calls** |
| The page's two-person flows (views, sign-out, deletion) | ✓ | ✓ local PostgreSQL |
| Managed database, TLS, pooling, restore | — | ✓ Neon over TLS (direct endpoint); ✗ **pooled endpoint hangs** (session locks); restore **not tested** |
| Model calls (Groq) under per-person limits | ✓ fake provider | **none in G3** |

## 2. Security review

| Area | State | Finding |
|---|---|---|
| Authentication | OIDC through Streamlit, which verifies the ID token with Authlib. The identity cookie is signed. Our gate checks issuer, `iat` freshness and a 12 h cap, then `st.logout`. Nothing identity-related is read from the browser. **Fixed in G3.5:** the gate fell through when `st.stop()` couldn't stop. | Not exercised with a real provider. **High until verified on staging.** |
| Authorization | Every store call is scoped by tenant id (a static test checks every SQL statement). Tasks are owner-checked; a guessed id behaves like a missing one. | Tested on SQLite and PostgreSQL. **No finding.** |
| Who may sign in | Any account at a trusted issuer can sign in and use the model, up to its own limits. **There is no allowlist of people.** | **Medium. Blocks a public release.** Staging: Google's Testing mode limits sign-in to listed test users. Production needs an allowlist or invitations (not built). |
| Tenant isolation in the UI | Per-tab state, cleared when the person changes. No cache holds a person's data. Workers are per tab. | Tested (G3.5). **No finding.** |
| Secrets | The Groq key, OAuth secrets, cookie secret and database URL live in Streamlit secrets and are copied into the server's environment only. Config errors name settings, never values. `staging_check.py` never prints a value. | Tested. **No finding.** |
| Database security | Parameterised SQL everywhere; least-privilege role (instructions); `sslmode=require` enforced by the checker; TLS verified by `--connect`. | Encryption at rest and operator access depend on the provider. **Review its terms (approval).** |
| API and spending limits | Per person: requests, tokens, cost and requests at once. Shared: per provider and the app's daily cost. G0.3 per-minute window. No fallback model. | **Medium:** the G0.3 window, the demo's daily message ledger and the concurrency limit are **files and process memory on one host**. With several app instances they're per instance. The per-person and shared **usage ledger is in the database**, so it holds across instances. |
| File handling | No uploads. Notes are named and size-checked. A person's folder holds only content-free logs in database mode. The export is built in memory from the person's own store. | **No finding.** |
| Task permissions | Unchanged G2 rules: a fingerprinted plan approval, confirmations for steps that ask, code-decided permissions, verification read back from the stores. | **No finding.** |
| Data deletion | One transaction removes every row of the person (tasks included), plus their usage totals and log folder; then sign-out. | **Medium (disclosure):** provider backups and point-in-time restore keep deleted data until their window ends (Neon free: 6 h; paid: up to 7 days). The privacy notice must say so. |
| Backup and recovery | The managed provider's backups and point-in-time restore, plus a per-person export. | **Not built or tested here:** test one restore on staging. |
| Cross-site requests | Streamlit's defaults (XSRF protection on; no `[server]` overrides). HTML is rendered only for the app's own escaped markup, and saved facts are shown as plain text. | **No finding.** |
| Error details | Task-store messages are shown as written (owner-scoped, no other person's data); provider errors are reworded. | **Low.** |
| Retention | Usage totals are numbers by tenant id, pruned by `UsageLedger.prune` (35 days), which **nothing schedules yet**. Per-call usage records stay until account deletion. | **Low:** schedule pruning before production. |

**No unresolved critical cross-person issue is known.**

## 3. Hosting limitations (Streamlit Community Cloud)

- **Sleeps when unused.** The first visit wakes it, and a woken app has an empty local disk. That's why the database
  must be external.
- **Undocumented instance count and resources.** File-based limits (the G0.3 window, the daily message ledger) are per
  host; see §2.
- **No uptime guarantee and no staging/production split of its own.** Staging should be a separate app with its own
  secrets.
- **Every database operation opens a new connection.** Measured in the G3.6 trial from outside the US: about 1.45 s per
  encrypted connection to Neon US East and about 20 connections a message, so **30–37 s per message**. From a US host,
  expect about 1–2 s. **The provider's pooled endpoint can't be used** (it leaves the schema step's session lock held),
  so the app needs **its own connection pool** before production.
- **Neon Free scales to zero after 5 minutes,** so the first request after idle waits for a cold start.

## 4. Estimated operating costs (approximate; confirm on each provider's site)

| Item | Staging | Small production (tens of people) |
|---|---|---|
| Streamlit Community Cloud | $0 | $0 (or a paid host if uptime matters) |
| Google OAuth | $0 | $0 |
| PostgreSQL | Neon Free: $0 | Neon Launch: about 50 CU-h × $0.106 + 1 GB × $0.35 ≈ **$6/month** (pay as you go; depends on activity). Or Supabase Pro: $25/month. |
| Groq model calls | Free plan: $0 within its limits | **Capped by our own limits:** at most `PA_USAGE_DAILY_COST_USD` a day (default $0.25, so at most about $7.50/month), and per person `PA_USAGE_USER_DAILY_COST_USD` (default $0.06). The shared daily tokens (160,000) sit inside Groq's own 200,000 (`docs/g3-usage-controls.md` §6). The real price must be set from Groq's pricing page. |
| **Total** | **$0** | **about $6–33/month**, bounded by the configured spending cap |

## 5. Remaining blockers before production

1. **Approvals and real-service evidence:**
   - ~~Authlib, a Google OAuth client, a managed PostgreSQL~~: approved and set up 2026-11-12; local trial done
     (`docs/g3.6-staging-verification.md` §9);
   - a staging deployment;
   - the §6 Groq checks in `docs/g3.6-staging-verification.md`.
2. **On staging:**
   - real sign-in, expiry and sign-out;
   - two or more synthetic accounts through every flow;
   - `staging_check.py --connect` reports TLS;
   - one point-in-time restore tested.
3. **An allowlist or invitation flow** for who may sign in (not built).
4. **The real model price and the Groq account's real daily limits,** in the usage settings.
5. **Commit the G3.4 startup fix.** `origin/main` has the bug, which matters only when usage limits are on.
6. **A privacy notice:**
   - what goes to Groq;
   - where data is kept;
   - how long backups keep deleted data.
7. **Shared limits across instances:** move the G0.3 window and the daily message ledger to the database, if the host
   runs more than one instance.
8. **Schedule usage-total pruning.**
9. **Schema setup behind a transaction pooler:** session locks replaced by transaction-scoped ones. **Passed against a
   real local PgBouncer 1.26.1 in transaction mode and PostgreSQL 18.6** (`docs/g3-database.md` §8; 200 tests each
   way, plus 8 pooler tests). **Still open:** Neon's own pooled endpoint (a staging check, needs approval). Until
   then, staging uses the direct endpoint.
10. **App-side connection pool: built and measured locally.** 69 → 2 new connections for the trial's message mix
    (11–19 per message → 0) on PostgreSQL 16, PostgreSQL 18.6 and through PgBouncer. **Still open:** measurement
    on staging.
11. ~~Remove the synthetic test rows~~ from the staging database: **done 2026-11-12** (owner's OK). The test suite
    is now guarded against this (`tests/conftest.py`).
12. **Groq marks `qwen/qwen3.8-27b` as a Preview model,** not for production use: a production model choice is
    needed.
