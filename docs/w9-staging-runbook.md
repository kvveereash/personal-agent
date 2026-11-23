# W9: multi-worker staging preview (runbook)

Prepared 2026-11-23. **Nothing here has been run.** Every step that reaches Neon, Google, Groq, a host or Streamlit is
for the owner to run (or to approve one at a time), after the blockers in §0 are cleared. The assistant never sees or
types a credential value: commands read values from environment variables the owner sets in their own shell, and no
command prints one.

Plan and background: `docs/w8-shared-infrastructure-plan.md` §14.4 (the ten checks) and §13–§15 (what W8 built).

## 0. Before anything: blockers and prerequisites

### 0.1 Security blockers (from the project's own records; the owner must confirm each)
The last recorded state is `docs/g3.7-p0-security-remediation.md`, 2026-11-19: **nothing rotated**; nothing later in
the repository records a rotation or a sharing change. The roadmap requires these before any preview (§"Security
first").

| Item | Last recorded state | Needed for W9 | Blocks W9? |
|---|---|---|---|
| Google OAuth client secret | confirmed exposed; not rotated | a new secret in use, the old one deleted in the Google console | **yes** (the preview uses this client) |
| Streamlit cookie secret (`[auth] cookie_secret`) | confirmed exposed; a new value was recommended on 2026-11-19, but whether it was saved can't be verified | a new value confirmed in the staging app's secrets | **yes** for the Streamlit preview; the API uses its own new `PA_SESSION_SECRET` |
| Groq API key (`GROQ_DEMO_API_KEY`) | suspected exposed; not rotated | a new key; the old one revoked | **yes** (the checks make real Groq calls) |
| Neon database password | suspected; **the old password still connected** on 2026-11-19 | reset; every user of it updated | **yes** (the preview branch inherits the project's roles) |
| Streamlit staging app private | reported public, not verified | "Only specific people can view this app", owner + synthetic accounts | **yes** before W9 touches anything Streamlit-side |
| Google consent screen | Testing mode, listed test users (G3.6) | still Testing, test users = owner + the two synthetic accounts | confirm |

When done, record the **dates only** (never values) in `docs/g3-release-readiness.md` §5.

### 0.2 Code prerequisites (local work, before deploying; not built yet)
1. **The API serves the web build** (the React app from `web/dist`) on the same origin, with a page Content Security
   Policy (architecture §"Phase 1", roadmap W9). Today the API serves only `/api`, `/auth` and `/healthz`.
2. **A container image** (`Dockerfile`): Python 3.12, `pip install .` with `constraints.txt`, the built `web/dist`,
   `uvicorn personal_agent.api:create_app --factory --workers 2`.
3. **The worker's process id in the access log** (a uvicorn `--log-config` with `%(process)d`), so check 1 can see
   both workers answering. Logs must still hold no cookie, query string with a code, email or message text.
4. **Host choice** (approval): a container host in US East next to Neon (Render, Fly.io, Railway or Cloud Run). The
   commands below use Fly.io as the worked example; each has a direct equivalent elsewhere.

### 0.3 Approvals needed, in order
1. The host account and the preview app on it (cost: the smallest instance).
2. A Neon preview branch (§1.1) on the existing project.
3. The Google OAuth client: the preview's redirect URIs (§1.3).
4. Groq calls on the demo key: at most about 30 small calls across all checks.
5. A Streamlit preview **as a separate app on the host** (§1.5); the existing Streamlit staging app is not changed.
6. Check 9 (making the preview database unreachable for a few minutes).

## 1. Setup

Shell variables the owner sets (values never pasted into chat, never committed):
```
NEON_PROJECT_ID      the Neon project id
NEON_API_KEY         a Neon API key (only for check 9, option A)
PREVIEW_HOST         e.g. pa-api-preview.fly.dev
STREAMLIT_HOST       e.g. pa-streamlit-preview.fly.dev
```

### 1.1 The Neon preview branch, with synthetic data only
The preview must never hold a copy of real data. A normal Neon branch copies its parent's data, so:

```bash
neonctl branches create --help
```
Confirm the `--schema-only` option exists in the installed `neonctl`. **If it does** (preferred: tables, no rows):

```bash
neonctl branches create --project-id "$NEON_PROJECT_ID" --name web-preview --schema-only
```

**If it doesn't:** create the branch, then a **new, empty database** on it, owned by a new role that can't reach the
copied one. The app connects only to that database:

```bash
neonctl branches create --project-id "$NEON_PROJECT_ID" --name web-preview
neonctl roles create --project-id "$NEON_PROJECT_ID" --branch web-preview --name pa_preview_app
neonctl databases create --project-id "$NEON_PROJECT_ID" --branch web-preview --name pa_preview --owner-name pa_preview_app
```
Then in the Neon SQL editor, on branch `web-preview`, database `neondb` (the copy): `REVOKE CONNECT ON DATABASE neondb
FROM PUBLIC;`. **Better still:** delete the copied database from the branch (`neonctl databases delete neondb --branch
web-preview`), since nothing on the preview needs it.

**Verify it's empty** (read-only, on the preview database):
```sql
SELECT relname, n_live_tup FROM pg_stat_user_tables WHERE relname LIKE 'pa_%' ORDER BY 1;
```
Expected: no `pa_` tables, or every count 0. **Stop if any count is above 0.**

Connection string for the app (pooled endpoint; W8's locks are transaction-scoped, built for it):
```bash
neonctl connection-string web-preview --project-id "$NEON_PROJECT_ID" --database-name pa_preview \
  --role-name pa_preview_app --pooled
```
The owner copies it straight into the host's secret store (§1.4), never into a file in the repository.

**Rollback:** `neonctl branches delete web-preview --project-id "$NEON_PROJECT_ID"`.

### 1.2 Synthetic accounts
The two synthetic Google accounts already used in G3.6 ("A" and "B"), and the owner. No real person's account.

### 1.3 Google OAuth client
Google Cloud console → APIs & Services → Credentials → the OAuth client:
- **Authorized redirect URIs:** add `https://$PREVIEW_HOST/auth/callback` and `https://$STREAMLIT_HOST/oauth2callback`;
- **Authorized JavaScript origins:** add `https://$PREVIEW_HOST`;
- **OAuth consent screen:** stays in **Testing**, test users = the owner and A and B.

**Rollback:** remove the two URIs and the origin.

### 1.4 The API: settings (host secrets) and deploy
| Setting | Value |
|---|---|
| `PA_STORAGE` | `database` |
| `PA_DATABASE_URL` | the preview branch's pooled connection string (§1.1) |
| `PA_SHARED_STATE` | `database` (the default on PostgreSQL; set it explicitly) |
| `WEB_CONCURRENCY` | `2` (2 workers on 1 host, decision D3) |
| `PA_DB_POOL_MAX_SIZE` | `5` per worker (2 × 5 + Streamlit 5 = 15, within Neon's pooled limit) |
| `PA_AUTH_MODE` / `PA_AUTH_ISSUERS` | `oidc` / `https://accounts.google.com` |
| `PA_API_PUBLIC_URL` | `https://$PREVIEW_HOST` |
| `PA_OIDC_CLIENT_ID` / `PA_OIDC_CLIENT_SECRET` | the (rotated) Google client |
| `PA_OIDC_METADATA_URL` | `https://accounts.google.com/.well-known/openid-configuration` |
| `PA_SESSION_SECRET` | **new**, 64 random characters, used nowhere else |
| `PA_API_ALLOWED_EMAILS` | the owner's, A's and B's addresses only |
| `GROQ_DEMO_API_KEY` | the (rotated) demo key |
| `PA_USAGE_CONTROLS` | `on`, with the hosted prices `PA_USAGE_PRICE_INPUT_PER_M` / `_OUTPUT_PER_M` |
| `PA_DEMO_DAILY_BUDGET` | `20` for the preview (check 6 lowers it to 3 for a while) |

Fly.io example (the owner types each value at the prompt or pipes it from their own shell; never on the command line
history if avoidable):
```bash
fly apps create pa-api-preview
fly secrets set --app pa-api-preview PA_STORAGE=database PA_SHARED_STATE=database WEB_CONCURRENCY=2 \
  PA_AUTH_MODE=oidc PA_AUTH_ISSUERS=https://accounts.google.com PA_API_PUBLIC_URL="https://$PREVIEW_HOST" \
  PA_OIDC_METADATA_URL=https://accounts.google.com/.well-known/openid-configuration PA_USAGE_CONTROLS=on \
  PA_DEMO_DAILY_BUDGET=20 PA_DB_POOL_MAX_SIZE=5
fly secrets import --app pa-api-preview < /path/outside/the/repo/preview-secrets.env   # the secret ones
fly deploy --app pa-api-preview --ha=false --vm-size shared-cpu-1x --primary-region iad
```
**Expected:** `curl -s https://$PREVIEW_HOST/healthz` → `{"status":"ok"}`; the log shows two worker processes
starting and no setting value.

**Rollback:** `fly apps destroy pa-api-preview` (removes the service and its secrets).

### 1.5 The Streamlit preview (a separate app; the existing staging app is not touched)
Streamlit Community Cloud allows one private app per workspace, and that slot is the staging app. So the preview runs
Streamlit on the host, from the same image, as a second app on the same preview database:
- command: `streamlit run demo/streamlit_app.py --server.port 8080 --server.address 0.0.0.0`;
- settings: the same `PA_STORAGE`, `PA_DATABASE_URL`, `PA_USAGE_*`, `GROQ_DEMO_API_KEY`, `PA_AUTH_*` as §1.4
  (`PA_SHARED_STATE` defaults to `database` there: W8f), and a `.streamlit/secrets.toml` built at start from host
  secrets: `[auth] redirect_uri = "https://$STREAMLIT_HOST/oauth2callback"`, a **new** `cookie_secret`, the Google
  client id, secret and metadata URL;
- who can sign in: Google's Testing mode (test users only). Streamlit has no email allowlist of its own.

**Rollback:** `fly apps destroy pa-streamlit-preview`.

### 1.6 The browser cookies for the curl checks
Sign in as A in a browser at `https://$PREVIEW_HOST`, open the developer tools → Application → Cookies, copy
`pa_session` into the shell as `COOKIE_A` (and `COOKIE_B` for B, in another browser profile). They are session
credentials: never paste them into chat, a ticket or a file in the repository; they expire in 12 h at most.
```bash
api() { curl -s -H "Cookie: pa_session=$1" "https://$PREVIEW_HOST$2" "${@:3}"; }
w()   { curl -s -H "Cookie: pa_session=$1" -H "X-PA-CSRF: 1" -H "Origin: https://$PREVIEW_HOST" "https://$PREVIEW_HOST$2" "${@:3}"; }
```

## 2. The ten checks

Each: what to do, what passes, what to record, and how to undo it. Record results in a copy of this table in
`docs/w9-staging-results.md` (results only: no values, cookies or message text).

### Check 1: one session on both workers
```bash
for i in $(seq 1 20); do api "$COOKIE_A" /api/me -o /dev/null -w "%{http_code}\n"; done | sort | uniq -c
fly logs --app pa-api-preview | grep "GET /api/me"     # the access log's process ids
```
**Pass:** 20 × `200`; the log shows both worker process ids. **Rollback:** none.

### Check 2: sign-out ends a copied cookie on every worker
```bash
COPY="$COOKIE_A"
w "$COOKIE_A" /auth/logout -X POST -o /dev/null -w "%{http_code}\n"          # 204
for i in $(seq 1 10); do api "$COPY" /api/me -o /dev/null -w "%{http_code}\n"; done | sort | uniq -c
```
**Pass:** `204`, then 10 × `401` (both workers). Sign A in again for the next checks. **Rollback:** none.

### Check 3: deleting an account in the API ends its Streamlit session
1. Sign A in on the Streamlit preview; send "show my to-dos".
2. `w "$COOKIE_A" /api/account -X DELETE -H "Content-Type: application/json" -d '{"confirm":"DELETE"}' -w "%{http_code}\n"`
3. In the Streamlit tab, click anything.

**Pass:** `204`; the tab shows "This sign-in ended when the account was deleted…" and no data. Signing in again works
(an empty account). **Record:** `SELECT count(*) FROM pa_session_floor;` → 1. **Rollback:** none (synthetic account).

### Check 4: deleting an account in Streamlit ends its API sessions
1. Sign B in on the API (two browsers: `COOKIE_B`, `COOKIE_B2`) and on the Streamlit preview.
2. In Streamlit: Account → type `DELETE` → Delete my account.
3. `api "$COOKIE_B" /api/me -w "%{http_code}\n"; api "$COOKIE_B2" /api/me -w "%{http_code}\n"`

**Pass:** both `401`; a new API sign-in works. **Rollback:** none.

### Check 5: two people in both apps at once (usage and isolation)
A and B (signed in again) each send 2 short messages in the API and 1 in Streamlit, at the same time.
```sql
SELECT scope, requests, input_tokens, output_tokens FROM pa_usage_totals ORDER BY scope, key;
SELECT tenant_id, count(*) FROM pa_turns GROUP BY tenant_id;
```
**Pass:** `scope='user'` rows: one per person with `requests` equal to that person's model calls; `scope='app'`
equals their sum; exactly two tenants in `pa_turns`; neither person's page shows the other's chat, to-dos or usage.
**Groq calls:** about 6. **Rollback:** none.

### Check 6: one daily budget across both apps
Set `PA_DEMO_DAILY_BUDGET=3` on both preview apps (`fly secrets set --app … PA_DEMO_DAILY_BUDGET=3`; each restarts),
note `SELECT requests FROM pa_usage_totals WHERE scope='app_messages'` (call it N), then send 5 messages, alternating
apps and people.

**Pass:** exactly `max(0, 3 − N)` answered; the rest refused with the day's-limit message; nothing more reached Groq
(the Groq request count in the diagnostics log equals the answers). **Rollback:** `PA_DEMO_DAILY_BUDGET=20` on both.

### Check 7: a restart during a task
```bash
TOKEN=$(python -c "import uuid; print(uuid.uuid4().hex)")
w "$COOKIE_A" /api/tasks -X POST -H "Content-Type: application/json" \
  -d "{\"request\":\"plan my day: email Sam, buy milk\",\"client_token\":\"$TOKEN\"}"     # its id: TASK
FP=$(api "$COOKIE_A" /api/tasks/$TASK/preview | python -c "import json,sys; print(json.load(sys.stdin)['fingerprint'])")
w "$COOKIE_A" /api/tasks/$TASK/approve -X POST -H "Content-Type: application/json" -d "{\"fingerprint\":\"$FP\"}"
w "$COOKIE_A" /api/tasks/$TASK/execute -X POST && fly machine restart --app pa-api-preview
for i in $(seq 1 30); do api "$COOKIE_A" /api/tasks/$TASK/status; echo; sleep 10; done
```
**Pass:** within about 2 minutes (lease 60 s, then the next sweep) the task is no longer `running`: either finished
(the step completed before the restart) or `waiting`, with a step reconciled, never repeated. Executing it again
finishes it; `GET /api/todos` shows each to-do once. **Groq calls:** 1–2. **Rollback:** none.

### Check 8: a restart during a reply
```bash
w "$COOKIE_B" /api/chat/messages -N -X POST -H "Content-Type: application/json" \
  -d '{"text":"write a 300-word story about a lighthouse"}' &
sleep 2; fly machine restart --app pa-api-preview
for i in $(seq 1 15); do api "$COOKIE_B" /api/chat; echo; sleep 10; done
```
**Pass:** within about 60 s `GET /api/chat` shows `"interrupted": true`, `"busy": false`; the message is never
answered twice. A new message is answered within about 2 minutes (the dead worker's running-request slot lapses after
120 s). **Groq calls:** 2. **Rollback:** none.

### Check 9: the database unreachable, then back
**Option A (if the Neon API supports it; confirm in Neon's API reference first):** disable the preview branch's
compute endpoint (`PATCH /projects/{id}/endpoints/{endpoint_id}` with `{"endpoint": {"disabled": true}}`), and
re-enable it afterwards. **Option B (always available):** point the preview apps at an address where nothing listens:
`fly secrets set --app pa-api-preview PA_DATABASE_URL=postgresql://nobody@127.0.0.1:1/pa_preview` (and the same on the
Streamlit preview), then restore the real string.

While unreachable:
```bash
api "$COOKIE_A" /api/me -w " %{http_code}\n"                                   # 503 session_unverified
w "$COOKIE_A" /api/chat/messages -X POST -H "Content-Type: application/json" -d '{"text":"hi"}' -w " %{http_code}\n"
```
**Pass:** `503` with code `session_unverified`; Streamlit shows "Your sign-in can't be checked right now…"; Groq's
request count doesn't move. After restoring: both work again with no restart beyond the settings change. **Rollback:**
re-enable the endpoint (A) or restore `PA_DATABASE_URL` (B), and confirm `/api/me` → 200.

### Check 10: pool and lock waits under load
Generate load for 2 minutes (A and B, both apps, about 20 requests at once to `/api/usage`, `/api/todos`, `/api/chat`
and a few messages), and sample from the Neon SQL editor every 10 s:
```sql
SELECT wait_event_type, wait_event, count(*) FROM pg_stat_activity WHERE datname = 'pa_preview' GROUP BY 1, 2 ORDER BY 3 DESC;
SELECT count(*) FILTER (WHERE granted) AS held, count(*) FILTER (WHERE NOT granted) AS waiting
  FROM pg_locks WHERE locktype = 'advisory';
```
**Pass:** no `PoolExhausted` or 503 in the API log during the load; `waiting` advisory locks at most a few and never
growing; Neon's monitoring shows connections within the pooled limit. **Record:** the largest `waiting`, the API's
p95 latency for `/api/usage` (from the access log), and the error count (0). **Rollback:** stop the load.

## 3. After the checks
**Exit:** all ten pass, and `fly logs` for both apps hold no session id, cookie, secret, email or message text
(`grep -iE "pa_session|@|gsk_|postgresql://"` finds nothing).

**Teardown (approval):**
```bash
fly apps destroy pa-api-preview
fly apps destroy pa-streamlit-preview
neonctl branches delete web-preview --project-id "$NEON_PROJECT_ID"
```
Then remove the two redirect URIs and the origin from the Google client, and clear `COOKIE_*` from the shell.
Nothing on the main branch, the existing Streamlit staging app or its secrets was touched at any point, so there is
nothing else to roll back.
