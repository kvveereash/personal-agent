# W9: multi-worker preview (runbook)

Prepared 2026-11-23, revised 2026-11-26. **Nothing in §1–§3 has been run against Neon, Google, Fly or Groq.** Those
steps are for the owner to run, or to approve one at a time. The assistant never sees or types a credential value:
commands read values from the owner's own shell or files, and no command prints one.

**Shells:** blocks marked `bash` are for Git Bash (installed with Git), blocks marked `powershell` for PowerShell.

**The shape of the preview:** the API with its React app runs on Fly.io (one machine, two server processes). The
Streamlit app runs **on the owner's computer** at `http://localhost:8502`, with the current (W8) code. Both use **one
new, empty preview database** on Neon. The existing Streamlit staging app and its database are not touched.

Background: `docs/w8-shared-infrastructure-plan.md` §14.4 (the ten checks) and §13–§15 (what W8 built).

## 0. Before anything

### 0.1 Security items (confirm each)
The last written record is `docs/g3.7-p0-security-remediation.md` (2026-11-19: nothing rotated yet). On 2026-11-24 the
owner reported all of them done; **that has not been independently verified.**

| Item | Needed | Status to confirm |
|---|---|---|
| Google OAuth client secret (was exposed) | a new secret in use, the old one deleted in the Google console | reported done 2026-11-24 |
| Streamlit cookie secret (was exposed) | a new value in the staging app's secrets | reported done 2026-11-24 |
| Groq API key (suspected) | a new key; the old one revoked | reported done 2026-11-24 |
| Neon database password (suspected) | old credential revoked | a new Neon project, `personal-agent-staging`, is in use (verified 2026-11-24); revoking the old one reported done |
| Streamlit staging app | "Only specific people can view this app" | reported done 2026-11-24 |
| Google consent screen | **Testing** mode; test users = the owner, A and B | confirm |

Record the **dates only** (never values) in `docs/g3-release-readiness.md` §5.

### 0.2 What is built (on this computer, uncommitted)
- **The API serves the React build** on the same origin with a page Content Security Policy; system fonts only
  (nothing loads from another site).
- **One log line per request** with `pid` and `worker`, no query string, cookie, email or message text; uvicorn's own
  access log is off.
- **Error lines without contents** (`api/error_log.py`, added 2026-11-26): the exception's class, the route template,
  the request id and the code's file and line; never its text, a path someone typed, a note's name or a header. A
  failure after a streamed reply has started, a dying background thread and Python warnings follow the same rule.
- **Pool totals on each process's shutdown line** (`pool_wait_max_ms` and others, for check 10).
- **Tools for the checks** (not in the image): `scripts/preview_interrupt.py` (checks 7, 7b and 8) and
  `scripts/preview_db_sample.py` (check 10). Rehearsed 2026-11-26 in a container of the image with the new code mounted
  over it (preview settings, throwaway PostgreSQL, a slow fake model): checks 7, 7b, 8 and 10 behaved as written below.
- **The production command**, two worker processes, task recovery safe with several workers.
- **Preview rules** (`PA_ENVIRONMENT=preview`): the API **refuses to start** unless `PA_DATABASE_URL` names the host in
  `PA_PREVIEW_DATABASE_HOST` and none of `PA_MAIN_DATABASE_HOSTS` (Neon hosts are compared by endpoint id, so pooled and
  direct forms count as the same), and unless `PA_API_ALLOWED_EMAILS` names who may sign in (added 2026-11-26: without a
  list any Google account that could sign in would have been let in). A refusal names the setting, never a value.
  Limits kept in files and memory are refused with more than one process.
- **The container** (`Dockerfile`, `.dockerignore`): a Node 22 stage builds the web app, a Python 3.12 stage installs
  `.[api,postgres]` with `constraints.txt`; it runs as user 10001, listens on 8080, and sets `WEB_CONCURRENCY=2`,
  `PA_ENVIRONMENT=preview`, `PA_ACCESS_LOG=on`, `PA_WEB_DIR=/app/web` and the telemetry switches. Its entrypoint checks
  the settings (exit 3 on a refusal), then becomes:
  ```
  uvicorn personal_agent.api:create_app --factory --workers 2 --no-access-log \
      --timeout-worker-healthcheck 30 --timeout-graceful-shutdown 15 --loop asyncio --host 0.0.0.0 --port 8080
  ```
  `--timeout-worker-healthcheck 30`: uvicorn kills a worker that doesn't answer its ping (default 5 s), even one still
  starting. `--loop asyncio`: the event loop that is tested (Linux would otherwise pick the untested `uvloop`).
  Build from the working folder, never from `git archive`: the changes are uncommitted.
- **Host settings** in `fly.toml`, checked offline (`tests/test_w9_fly.py`); not validated by `flyctl`.
- **The local Streamlit launcher** `scripts/preview_streamlit.py` (§1.5).

**The image was rebuilt from the working folder and tested locally on 2026-11-26, allowlist rule included** (local image
`sha256:c06fcdf77f149e65de2fd09b73e4b70fbc8ae37c8e7b700fc1224fb5b376869f`, 1.25 GB, never pushed). All with made-up
values, a fake model and a fake Google:
- the package files and the web build inside the image were identical to the working folder's;
- a missing or invalid `PA_API_ALLOWED_EMAILS` stopped the start (exit 3, the setting named, nothing served);
- 15 of 15 smoke checks passed with no network, and 16 of 16 in preview mode against a throwaway local PostgreSQL
  (1 GB and 1 CPU), including an unlisted account refused at sign-in; both processes started and served requests;
- no secret, cookie, address or message text in the logs; no Streamlit library and none of the project's private
  documents in the image (the Streamlit screens' own source files are part of the Python package, and unused);
- memory: 136 MiB idle; after test traffic 560 MiB, peak 609 MiB, of 1 GB.

Rebuild and repeat after any later change (made-up values: `tests/w9_container/fake.env`):
```powershell
docker build -t personal-agent-w9:local .
docker run -d --name smoke --network none --cap-drop ALL --security-opt no-new-privileges `
  --env-file tests/w9_container/fake.env -e PA_ENVIRONMENT=local `
  -e PA_DATABASE_PATH=/var/lib/personal-agent/shared.db -e PA_SMOKE_FAKES=1 -e PYTHONPATH=/smoke `
  -e W9_NETGUARD_LOG=/tmp/netguard.log -v "${PWD}/tests/w9_container:/smoke:ro" `
  -v "${PWD}/tests/w9_netguard:/netguard:ro" personal-agent-w9:local
docker exec smoke python /smoke/smoke.py http://127.0.0.1:8080 http://localhost:18080
docker stop -t 25 smoke
docker rm smoke
```
To check a refusal too, add `-e PA_API_ALLOWED_EMAILS=alice@example.test,bob@example.test` to `docker run` and
`--refused mallory` to the client.

### 0.3 Approvals needed, in order
1. Rebuild the image and repeat the local smoke test (downloads base images and packages). Done 2026-11-26 for the
   code of that morning; **the error-logging change since needs another rebuild and smoke test.**
2. Neon: the preview branch and its new empty database (§1.1).
3. Google client: two redirect URIs (§1.3).
4. A Fly account (the owner creates it and enters payment details).
5. Install `flyctl`, `fly auth login`, `fly config validate` (as far as we know, validation needs a signed-in
   flyctl: unverified).
6. The app: `fly apps create`, the secrets. Cost: one `shared-cpu-1x` machine with 1 GB, **running all the time**.
7. The first deploy (it uploads the build context to Fly's builder).
8. Running the local Streamlit app against the preview database.
9. Groq calls on the demo key: about 30 small calls across all checks.
10. Stopping the app mid-work (checks 7, 7b, 8) and, last, making the preview database unreachable (check 9).

## 1. Setup

Shell variables the owner sets (never pasted into chat, never committed):
```
NEON_PROJECT_ID   the Neon project id of personal-agent-staging
NEON_API_KEY      a Neon API key (only for check 9, option A)
PREVIEW_HOST      pa-api-preview.fly.dev (must match PA_API_PUBLIC_URL in fly.toml)
```

### 1.1 The preview database: new and empty
The preview must never hold a copy of anyone's data, and the staging app keeps using the project's main branch. So the
preview gets its own **branch** (its own endpoint, which the database guard tells apart from the main one) with a
**new, empty database** on it:

```bash
neonctl branches create --project-id "$NEON_PROJECT_ID" --name web-preview
neonctl roles create --project-id "$NEON_PROJECT_ID" --branch web-preview --name pa_preview_app
neonctl databases create --project-id "$NEON_PROJECT_ID" --branch web-preview --name pa_preview --owner-name pa_preview_app
```
The branch also holds a copy of the staging database. Delete that copy from the branch, since nothing here needs it
(confirm the syntax first with `neonctl databases delete --help`; the copy is usually `neondb`).

**Do not use a schema-only branch.** It was the first choice, but the app doesn't work on one (tested 2026-11-26 on a
schema-only copy): its schema versions are rows, so a copy of the tables without rows makes it try to create them again,
and every data request answers 503.

**Verify it's empty** (Neon SQL editor, branch `web-preview`, database `pa_preview`; exact counts, not estimates):
```sql
SELECT table_name,
       (xpath('/row/c/text()', query_to_xml(format('SELECT count(*) AS c FROM %I.%I', table_schema, table_name),
                                            false, true, '')))[1]::text::bigint AS rows
  FROM information_schema.tables WHERE table_schema = 'public' AND table_type = 'BASE TABLE' ORDER BY 1;
```
**Expected: no rows at all** (no tables). Stop if any table exists. The app creates its tables on first use.

**Connection string:** the **direct** one (decided 2026-11-24), not pooled:
```bash
neonctl connection-string web-preview --project-id "$NEON_PROJECT_ID" --database-name pa_preview --role-name pa_preview_app
```
Copy it straight into the files and secret store below, never into a file in the repository. It needs `sslmode=require`
(Neon's strings include it). Its host name is `PA_PREVIEW_DATABASE_HOST`; the main branch's endpoint host (and the old
project's, if it still exists) is `PA_MAIN_DATABASE_HOSTS`.

If this computer's DNS refuses the Neon host (seen on 2026-11-17), fix the DNS: the guard refuses a `hostaddr=`
workaround.

**Rollback:** `neonctl branches delete web-preview --project-id "$NEON_PROJECT_ID"`.

### 1.2 Synthetic accounts
The two synthetic Google accounts used in G3.6 ("A" and "B"), and the owner. No real person's account. Their three
addresses are `PA_API_ALLOWED_EMAILS` and the consent screen's test users.

### 1.3 Google OAuth client
Google Cloud console → APIs & Services → Credentials → the OAuth client → **Authorized redirect URIs**, add:
- `https://$PREVIEW_HOST/auth/callback` (the API);
- `http://localhost:8502/oauth2callback` (the local Streamlit app).

Keep the staging app's URI. No JavaScript origin is needed (the sign-in is server-side). Consent screen: **Testing**.

**Rollback:** remove the two URIs.

### 1.4 The API: settings and deploy
| Setting | Value | Set in |
|---|---|---|
| `PA_ENVIRONMENT` | `preview` | image, `fly.toml` |
| `WEB_CONCURRENCY`, `PA_ACCESS_LOG`, `PA_WEB_DIR` | `2`, `on`, `/app/web` | image |
| `PA_API_PUBLIC_URL` | `https://pa-api-preview.fly.dev` | `fly.toml` |
| `PA_STORAGE`, `PA_SHARED_STATE` | `database`, `database` | `fly.toml` |
| `PA_DB_POOL_MAX_SIZE` | `5` per process: 2 × 5 for the API plus 5 for the local app = 15 direct connections | `fly.toml` |
| `PA_AUTH_MODE`, `PA_AUTH_ISSUERS`, `PA_OIDC_METADATA_URL` | Google sign-in | `fly.toml` |
| `PA_USAGE_CONTROLS`, prices | `on`, $0.80 / $4.00 per million tokens (confirm before deploying) | `fly.toml` |
| `PA_DEMO_DAILY_BUDGET` | `100`: the whole sequence uses about 30, up to about 45 with repeats (check 6 changes it for a while) | `fly.toml` |
| `PA_DATABASE_URL` | the preview database's direct connection string (§1.1) | **secret** |
| `PA_PREVIEW_DATABASE_HOST`, `PA_MAIN_DATABASE_HOSTS` | §1.1 | **secret** |
| `PA_API_ALLOWED_EMAILS` | the owner's, A's and B's addresses | **secret** |
| `PA_OIDC_CLIENT_ID`, `PA_OIDC_CLIENT_SECRET` | the (rotated) Google client | **secret** |
| `PA_SESSION_SECRET` | **new**, 64 random characters, used nowhere else | **secret** |
| `GROQ_DEMO_API_KEY` | the (rotated) demo key | **secret** |

`fly.toml` also sets the region (`iad`), one `shared-cpu-1x` machine with 1 GB kept running, `SIGTERM` with 30 s before a
kill (measured 2026-11-26: stopping during a 30 s streamed reply took 15.2 s; the reply is cut off and shown as
interrupted), and an HTTP check on `/healthz` with a 90 s grace period.

Put the secrets (`NAME=value` lines) in a file **outside the repository**, then:
```bash
fly config validate                                            # first, once flyctl is installed
fly apps create pa-api-preview                                 # another name: change PA_API_PUBLIC_URL too
fly secrets import --app pa-api-preview < /path/outside/the/repo/preview-secrets.env
fly deploy --app pa-api-preview --ha=false                     # from this folder (the working tree)
```
**Expected:** `curl -s https://$PREVIEW_HOST/healthz` → `{"status":"ok"}`; `fly logs` shows two `"event":"startup"` lines
with `"database_guard":"passed"` and no setting value. A refused start prints `The API can't start: <setting>` and exits 3.
Untested: memory with a real model (1 GB is an estimate from a fake one) and start-up time on a shared CPU.

**Rollback:** `fly apps destroy pa-api-preview` (removes the service and its secrets).

### 1.5 The local Streamlit app, on the same preview database
Streamlit Community Cloud allows one private app (the staging app), and the preview uses no second host app, so the
current Streamlit app runs here. Rehearsed on this computer on 2026-11-26 with a local database and a stand-in for
Google: it shared the API's database, and checks 3–6 behaved as written below.

Make a secrets file **outside the project folder** (never `.streamlit\secrets.toml`, which is the staging app's):
```toml
PA_ENVIRONMENT = "preview"
PA_STORAGE = "database"
PA_DATABASE_URL = "REPLACE: the same connection string as the API's"
PA_PREVIEW_DATABASE_HOST = "REPLACE"
PA_MAIN_DATABASE_HOSTS = "REPLACE"
PA_AUTH_MODE = "oidc"
PA_AUTH_ISSUERS = "https://accounts.google.com"
PA_USAGE_CONTROLS = "on"
PA_USAGE_PRICE_INPUT_PER_M = "0.80"
PA_USAGE_PRICE_OUTPUT_PER_M = "4.00"
PA_DEMO_DAILY_BUDGET = "100"
PA_DB_POOL_MAX_SIZE = "5"
GROQ_DEMO_API_KEY = "REPLACE"

[auth]
redirect_uri = "http://localhost:8502/oauth2callback"
cookie_secret = "REPLACE: new, at least 48 random characters, used nowhere else"
client_id = "REPLACE"
client_secret = "REPLACE"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```
Keep the limits, prices and budget the same as the API's. Check it, then start:
```powershell
.\.venv\Scripts\python.exe scripts\preview_streamlit.py --check-only C:\path\outside\the\project\pa-preview-secrets.toml
.\.venv\Scripts\python.exe scripts\preview_streamlit.py C:\path\outside\the\project\pa-preview-secrets.toml
```
The launcher starts nothing unless the file points at the preview database (never a main one), shares the limits, has
usage limits on and the local callback; it passes only this file to Streamlit and none of the shell's `PA_*` or `GROQ*`
variables. It listens on `localhost` only. Streamlit has no email allowlist: who can sign in is Google's test users.

**Before checks 3–6, confirm the two share the database:** as A, add a to-do "shared check" in the API (the web page),
then send "show my to-dos" in the local app. It must be there.

**Rollback:** Ctrl+C; delete the secrets file.

### 1.6 The browser cookies for the curl checks
Sign in as A in a browser at `https://$PREVIEW_HOST`, open the developer tools → Application → Cookies, copy
`pa_session` into the shell as `COOKIE_A` (and `COOKIE_B` for B, in another browser profile). They are session
credentials: never paste them into chat, a ticket or a file in the repository; they expire in 12 h at most.
```bash
api() { curl -s -H "Cookie: pa_session=$1" "https://$PREVIEW_HOST$2" "${@:3}"; }
w()   { curl -s -H "Cookie: pa_session=$1" -H "X-PA-CSRF: 1" -H "Origin: https://$PREVIEW_HOST" "https://$PREVIEW_HOST$2" "${@:3}"; }
export MSYS_NO_PATHCONV=1   # Git Bash would otherwise rewrite paths such as /api/me
```

## 2. The ten checks

Each: what to do, what passes, what to record, and how to undo it. Record results in `docs/w9-staging-results.md`
(results only: no values, cookies or message text). The `fly` commands are not validated yet: confirm flags with
`--help`.

**Order:** 1, 2, 3, 4, 5, 6, 7, 7b, 8, 10, and **9 last** (it breaks the database on purpose; nothing runs after it
but the teardown).

**Message budget:** every chat message (code-answered ones too) and every model call a task makes counts toward
`PA_DEMO_DAILY_BUDGET`, in both apps together. The sequence uses about 30, up to about 45 if checks 7, 7b or 8 are
repeated; the budget is 100. Each person's own limits (150 model calls, 34,000 input tokens a day) are not reached.
Spending stays capped at $0.25 a day. Days are UTC.

**Before check 1,** record the day's counters, so check 5 and 6 can be read as differences:
```sql
SELECT scope, key, requests FROM pa_usage_totals WHERE day = (now() AT TIME ZONE 'utc')::date::text ORDER BY scope, key;
```

### Check 1: one session on both workers
```bash
for i in $(seq 1 20); do api "$COOKIE_A" /api/me -o /dev/null -w "%{http_code}\n"; done | sort | uniq -c
fly logs --app pa-api-preview --no-tail | grep '"path":"/api/me"'      # look at "pid" and "worker"
```
**Pass:** 20 × `200`; the `/api/me` lines show two different `pid` and `worker` values. **Rollback:** none.

### Check 2: sign-out ends a copied cookie on every worker
```bash
COPY="$COOKIE_A"
w "$COOKIE_A" /auth/logout -X POST -o /dev/null -w "%{http_code}\n"          # 204
for i in $(seq 1 10); do api "$COPY" /api/me -o /dev/null -w "%{http_code}\n"; done | sort | uniq -c
```
**Pass:** `204`, then 10 × `401`. Sign A in again for the next checks. **Rollback:** none.

### Check 3: deleting an account in the API ends its Streamlit session
1. Sign A in on the local app; send "show my to-dos".
2. `w "$COOKIE_A" /api/account -X DELETE -H "Content-Type: application/json" -d '{"confirm":"DELETE"}' -w "%{http_code}\n"`
3. In the Streamlit tab, click anything.

**Pass:** `204`; the tab goes back to the sign-in screen and shows none of A's data. (The app's "ended because the
account was deleted" message doesn't stay: Streamlit's sign-out reloads the page.) `SELECT count(*) FROM
pa_session_floor;` goes up by 1. Signing in again works, with an empty account. **Rollback:** none (synthetic account).

### Check 4: deleting an account in Streamlit ends its API sessions
1. Sign B in on the API in two browsers (`COOKIE_B`, `COOKIE_B2`) and on the local app.
2. In the local app: Account → Delete my account → type `DELETE` → Delete my account.
3. `api "$COOKIE_B" /api/me -w " %{http_code}\n"; api "$COOKIE_B2" /api/me -w " %{http_code}\n"`

**Pass:** the local app returns to the sign-in screen; both API cookies get `401`; a new API sign-in works.
**Rollback:** none.

### Check 5: two people in both apps at once (usage and isolation)
First record today's counters. Then, in three rounds, A and B send one short question each **at the same time**: round
1 in the API, round 2 in the local app, round 3 in the API (one browser profile per person, or sign out and in). **Wait
for both replies before the next round:** a person may have one request running, the apps two together, and the model
5,800 tokens a minute, so anything more is refused (if one is refused for the minute's limit, wait a minute and send it
again). Use questions the model must answer ("tell me a short joke"): to-do commands are answered by code and don't
count as model requests.
```sql
SELECT scope, key, requests FROM pa_usage_totals WHERE day = (now() AT TIME ZONE 'utc')::date::text ORDER BY scope, key;
SELECT tenant_id, count(*) FILTER (WHERE role = 'user') AS messages FROM pa_turns GROUP BY tenant_id;
```
**Pass** (compared with before): each person's `user` requests +3; `app` +6 and `provider` +6; `app_messages` +6; turns
only under A's and B's tenant ids (and the owner's, if the owner chatted); neither person's page shows the other's chat,
to-dos or usage. **Groq calls:** about 6. **Rollback:** none.

### Check 6: one daily budget across both apps
The day's budget counts every message (code-answered ones too), so set it **above what is already used**:
```sql
SELECT requests FROM pa_usage_totals WHERE scope = 'app_messages' AND day = (now() AT TIME ZONE 'utc')::date::text;   -- N
```
Set `PA_DEMO_DAILY_BUDGET` to **N + 3** on both: `fly secrets set --app pa-api-preview PA_DEMO_DAILY_BUDGET=<N+3>` (it
restarts; a secret overrides `fly.toml`), and edit the local file and restart the local app. Then send 5 short questions,
one at a time, alternating apps and people.

**Pass:** exactly 3 answered; the other 2 refused with "today's message limit"; `app_messages` = N + 3; `provider`
requests rose by exactly 3. **Rollback** (before any other check): `fly secrets unset --app pa-api-preview
PA_DEMO_DAILY_BUDGET` (back to `fly.toml`'s 100); set the local file back to 100 and restart the local app. Days are
UTC: don't cross midnight UTC during this check.

### The tool for checks 7, 7b and 8
A restart typed by hand arrives after a task step or a reply has finished (Groq takes about a second), so the check
would pass without testing anything. `scripts/preview_interrupt.py` runs **inside the machine**, watches the database
every 50 ms and, the moment a task step or a reply is live, kills the app (`--scope machine`) or only the process
doing the work (`--scope worker`). It refuses to run outside a preview and prints no value. It is not in the image:
copy it in, **again after every machine restart or start** (the machine's disk is reset), with `export
MSYS_NO_PATHCONV=1` in that shell too:
```bash
fly ssh sftp shell --app pa-api-preview          # then:  put scripts/preview_interrupt.py /tmp/preview_interrupt.py
interrupt() { fly ssh console --app pa-api-preview -C "/opt/venv/bin/python /tmp/preview_interrupt.py $*"; }
interrupt reply --scope machine --timeout 5 --dry-run     # proves it finds the app and the database; kills nothing
```
The last line must print `watching ... (server N, processes [..])` and then `NOT CAUGHT`. If it prints `Refused`, stop.

Run the watching command in a **second shell**, wait for `watching`, then do the action in the first. Its `CAUGHT` and
`killed` lines are the evidence; the console session itself drops when the machine stops. **If it prints `NOT CAUGHT`,
or the work finished anyway, the check is inconclusive: repeat it, never record a pass.** A killed machine should be
started again by Fly's restart policy; if not within a minute: `fly machine start <machine-id>`.

### Check 7: the machine stops during a task
```bash
TOKEN=$(python -c "import uuid; print(uuid.uuid4().hex)")
TASK=$(w "$COOKIE_A" /api/tasks -X POST -H "Content-Type: application/json" \
  -d "{\"request\":\"plan my day: email Sam, buy milk\",\"client_token\":\"$TOKEN\"}" | python -c "import json,sys; print(json.load(sys.stdin)['task']['id'])")
FP=$(api "$COOKIE_A" /api/tasks/$TASK/preview | python -c "import json,sys; print(json.load(sys.stdin)['fingerprint'])")
w "$COOKIE_A" /api/tasks/$TASK/approve -X POST -H "Content-Type: application/json" -d "{\"fingerprint\":\"$FP\"}"
echo "$TASK"
# second shell:   interrupt task --scope machine --task-id <TASK>
w "$COOKIE_A" /api/tasks/$TASK/execute -X POST -w " %{http_code}\n"   # 202, or no answer: the stop can come first
for i in $(seq 1 18); do api "$COOKIE_A" /api/tasks/$TASK/status; echo; sleep 10; done
w "$COOKIE_A" /api/tasks/$TASK/execute -X POST -w " %{http_code}\n"   # resume it
```
The request has no durations, so the first step (`plan.day`) calls the model: that is the moment the tool catches.
**Pass:** `CAUGHT a live task ... (step plan.day)` and `killed machine`; within about 2 minutes of the restart (lease
60 s, then the next sweep) the task is `waiting` with the cut-off step `failed`; executing it again completes it;
`GET /api/todos` shows each to-do once. (Rehearsed locally: `waiting` after 64 s, completed on the second execute.)
**Groq calls:** 2. **Rollback:** none.

**Check 7b (one worker, not the machine):** the same with a new task and `interrupt task --scope worker --task-id <TASK>`.
**Pass:** `killed worker`; `/healthz` stays `200` and the machine keeps running; the server starts a replacement (a new
`"event":"startup"` line); the task is `waiting` within about 2 minutes. (Rehearsed: 64 s.)

### Check 8: the machine dies during a reply
```bash
# second shell:   interrupt reply --scope machine
w "$COOKIE_B" /api/chat/messages -N -X POST -H "Content-Type: application/json" \
  -d '{"text":"write a 300-word story about a lighthouse"}'           # the stream breaks off
for i in $(seq 1 15); do api "$COOKIE_B" /api/chat; echo; sleep 10; done
```
**Pass:** `CAUGHT a live reply` and `killed machine`; the stream ended without a `done` event; within about 60 s of the
restart `GET /api/chat` shows `"interrupted": true`, `"busy": false`; the message is never answered twice. A new
message is answered within about 2 minutes (the dead worker's running-request slot lapses after 120 s). (Rehearsed:
`interrupted: true` after 53 s.) **Groq calls:** 2. **Rollback:** none.

### Check 10: pool and lock waits under load (before check 9)
Two measurements, because they see different things: the database sees connections and locks; **waiting for a free
connection happens inside the app**, which reports it when a process stops.

1. Restart the machine once so each process's totals start from zero: `fly machine restart <machine-id>`.
2. In PowerShell on the owner's computer, start the sampler (every second for 150 s; it prints the highest of each):
```powershell
.\.venv\Scripts\python.exe scripts\preview_db_sample.py C:\path\outside\the\project\pa-preview-secrets.toml --seconds 150
```
3. At once, generate load for 2 minutes (and have A and B use the web page and the local app by hand meanwhile):
```bash
for round in $(seq 1 40); do
  for i in $(seq 1 7); do
    api "$COOKIE_A" /api/usage -o /dev/null -w "%{http_code}\n" &
    api "$COOKIE_B" /api/todos -o /dev/null -w "%{http_code}\n" &
    api "$COOKIE_A" /api/chat  -o /dev/null -w "%{http_code}\n" &
  done; wait; sleep 1
done | sort | uniq -c
```
4. Restart the machine again and read the two shutdown lines:
```bash
fly logs --app pa-api-preview --no-tail | grep '"event":"shutdown"'      # pool_wait_max_ms, pool_wait_total_ms, ...
fly logs --app pa-api-preview --no-tail | grep -E '"status":503|PoolExhausted'      # expect nothing
```
**Pass:** every load request `200`; no 503 or `PoolExhausted`; connections from `personal-agent` at most 15 (2 × 5 for the
API, 5 for the local app); `advisory_locks_waiting` and `sessions_waiting_on_a_lock` at most a few and 0 at the end;
each process's `pool_wait_max_ms` under 2000 (proposed: a fifth of the pool's 10 s limit). **Record:** the sampler's
summary, the pool totals, the p95 of `ms` for `/api/usage` in the request log, and the error count. (Rehearsed locally:
10 connections, no lock waits, `pool_wait_max_ms` about 60, every request 200. A Neon compute that was asleep adds its
wake-up time to the first wait.) **Rollback:** stop the load.

### Check 9: the database unreachable, then back (run last)
**Option B** (recommended: no new credential): give both apps the preview connection string with only the **database
name** changed to one that doesn't exist, e.g. `/pa_unreachable_check9` (rehearsed locally). Keep the same host: any
other host is refused by the guard, and the app wouldn't start at all. Put that one line (`PA_DATABASE_URL=...`) in a
file outside the repository and load it with `fly secrets import --app pa-api-preview < file` (never typed on a command
line); change the local file the same way. **Option A** (needs a Neon API key; confirm in Neon's API reference first):
disable the preview endpoint (`PATCH /projects/{id}/endpoints/{endpoint_id}` with `{"endpoint": {"disabled": true}}`)
and re-enable it afterwards.

While unreachable:
```bash
api "$COOKIE_A" /api/me -w " %{http_code}\n"                                   # 503 session_unverified
w "$COOKIE_A" /api/chat/messages -X POST -H "Content-Type: application/json" -d '{"text":"hi"}' -w " %{http_code}\n"
```
**Pass:** `503` with code `session_unverified`; the local app shows "Your sign-in can't be checked right now…" (after
a wait of up to about 20 s for the database); `/healthz` stays `200` (it doesn't use the database, so Fly leaves the machine running);
Groq's request count doesn't move. After restoring, both work again. **Rollback:** restore `PA_DATABASE_URL` in both
places (B: import the original line, then delete both files), or re-enable the endpoint (A), and confirm `/api/me` → 200.

## 3. After the checks
**Exit:** all ten pass (a check recorded as inconclusive is not a pass), and neither `fly logs` nor the local app's
terminal holds a session cookie, secret, email or message text
(`grep -iE "pa_session=|gsk_|postgres(ql)?://|[a-z0-9._-]+@[a-z0-9.-]+\.[a-z]{2,}"` finds nothing). Error lines
("unhandled …") hold a class name, a route template and code places only.

**Between sessions,** stop the machine (`fly machine stop <machine-id>`, and `fly machine start` before the next):
while it runs, the task sweep keeps the database's compute awake (`docs/w9-neon-compute.md`).

**Teardown (approval):**
```bash
fly apps destroy pa-api-preview
neonctl branches delete web-preview --project-id "$NEON_PROJECT_ID"
```
Then stop the local app and delete its secrets file and the API's, remove the two redirect URIs from the Google client,
and clear `COOKIE_*` from the shell. The staging database, the Streamlit staging app and its secrets are not touched at
any point.
