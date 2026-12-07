# Native Windows release: findings and roadmap (2026-12-07)

Direction: finish a recruiter-facing demo at ₹0 a month, without Docker, without new frameworks, without a rewrite.
Docker files, test volumes and backups are kept as they are. The ten-guest Docker load test is stopped.

Phase 1 (private native run) is done: `deploy/native/README.md`. Provider chosen: Groq, with Ollama optional.

Phase 2 done 2026-12-07: items 1-4 below (research hidden from guests, guest help, to-do actions on the page, correct
Groq wording), the plan-my-day task checked with Groq, and the phone layout. Still open: items 5-8 and 11-13.

## Verdict

The React + FastAPI app already runs directly on Windows. What stands between it and a recruiter is a handful of product
defects, a start script, and replacing the protections the containers were giving.

## Evidence (measured 2026-12-07)

| Check | Result |
|---|---|
| Native run: uvicorn, one worker, built React page, a NEW throwaway PostgreSQL 16 database, stand-in model | 31 of 32 checks passed; ready in 10 s; about 500 MB working set; listens on 127.0.0.1 only |
| The one failure | a request with a foreign `Host` header is accepted |
| Covered by that run | guest sign-in, all read pages, to-do/note/memory/calculator commands, a model reply, help, a plan task from preview to completion, CSRF refusal, export refused to guests, preview database guard |
| Backend tests (all except the Docker load-test file) | 7715 passed, 318 skipped (PostgreSQL and live-model tests), 0 failed |
| Web tests and type check | 53 passed; `tsc` clean |

Not verified: a real model on this path (Groq or Ollama) in this run, PostgreSQL-marked tests, a real browser walk-through,
a phone, any tunnel, the host PostgreSQL service itself.

## The seven questions

1. **Run without Docker?** Yes (above).
2. **Host PostgreSQL?** Yes, with its own database and its own non-superuser role. The service (16, running, starts with
   Windows) listens on all interfaces (0.0.0.0:5432); its config files need administrator rights to read, so I have not
   seen who may connect. No firewall allow rule names PostgreSQL.
3. **Ollama or Groq?** Both work by one setting (`PA_MODEL_PROVIDER`). For the public demo use **Groq**: this PC was down to
   0.5–1 GiB available during this review while the local model needs about 2.3 GiB more, answers take 20–30 s on the CPU,
   and one is answered at a time. Costs: visitors' messages go to Groq; check the current free-tier limits; use a separate
   demo key (`GROQ_DEMO_API_KEY`). Keep Ollama as the private/offline mode.
4. **Incomplete features:** below (from reading the code; the starred ones I also checked myself).
5. **What assumes Docker:** the settings baked into the Dockerfile (`PA_ENVIRONMENT`, `PA_WEB_DIR`, `PA_DEMO_ROOT`,
   `PA_ACCESS_LOG`, CrewAI's folder and pre-answered trace consent), the database service, `backup.ps1`, `restore.ps1`,
   `e2e.py`, and the gate (single published port, model allow-list, egress firewall). `api/preflight.py` ends with
   `os.execvp`, which does not replace the process on Windows, so a native script should not use it as a wrapper. The app
   itself needs no Docker: it never loads `.env`, and the package switches CrewAI telemetry off on import.
6. **Protections to replace:** see "Must fix", deployment.
7. **Shortest safe path:** see "Roadmap".

## Already working

- One-click guest entry with sample data; each guest sees only their own data.
- Chat with confirmations; to-do, note, memory and calculator commands answered by code.
- Plan-my-day task: preview, approve, run, delete.
- Read pages for to-dos, notes, memory, usage and account; loading, empty and error states mostly present.
- Limits: sign-up, per-guest and shared daily message budgets, one model reply at a time.
- Security in the app: CSRF and origin check, strict headers and CSP, API docs off, HTTPS required for a non-local public
  URL, secure cookies, content-free logs, no web access for guests, database guard.

## Must fix before release

Product (what a recruiter hits first):

1. Research and verify are advertised but cannot work for guests, and reply with developer text*
   (`chat.py:138`, `research_save.py:128`, Tasks page suggestion). Remove the offers for guests; one plain sentence instead.
2. Guest help names "Download my data" and "Reset" controls React does not have, and memory backup commands database
   storage refuses* (`demo/session.py:55-63`). Rewrite it short; check it renders as lines, not one paragraph.
3. To-dos cannot be added, ticked or deleted on the page (API routes are read-only*). Add those three. Hide the greyed-out
   delete icons on Memory.
4. With Groq, guests are still told a small model on the demo's computer takes a minute (`web/src/chat/guest.tsx`).
5. Limits: 50 messages a day for all guests together* is about three recruiters. Raise `PA_GUEST_TOTAL_DAILY_MESSAGES`
   (and `PA_DEMO_DAILY_BUDGET`, which caps it) within the provider's free tier.
6. README does not describe the React app or guest demo: add what it is, screenshots, the link and the privacy note.

Deployment and security:

7. Run the app under a separate standard Windows account that can read the code and write only its data folder. Without
   this, a flaw in the app reaches your files and keys. Needs administrator rights.
8. Own database and role on the host PostgreSQL; confirm from another device that port 5432 is not reachable.
9. ~~Add a `Host` header allow-list.~~ Done in Phase 1 (`api/security.py`, `RequestGuard`).
10. ~~Add a request body size limit, and a concurrency limit.~~ Done in Phase 1 (256 KB; 40 in `deploy/native/run.py`).
11. Visitor identity behind the tunnel (`PA_GUEST_TRUSTED_PROXIES`). With `none`, all visitors share 3 new demos an hour;
    set wrongly, the limit can be spoofed. Check it privately with the real tunnel before sharing the link.
12. A native start script: only the needed settings, 127.0.0.1, one worker, `--no-proxy-headers`, logs to a file, start at
    boot. Keep the PC on and plugged in (sleep is already off).
13. Commit the work: about 100 changed and new files exist only in the working tree.

## Optional improvements

Notes and memory editing; show a guest's remaining messages; keep the current chat after a reload; say "your demo has
ended" instead of "sign in again"; "Memory used" cards; mobile polish (Tasks table); the Notes page's own example creates
a note called "trip with"; "local model" wording in task previews on Groq; add examples for Tasks and the calculator; a
`pg_dump` backup script.

## Deferred infrastructure

Docker, Compose, the gate and egress firewall; memory limits and WSL settings; two workers; the ten-guest ramp and soak;
Neon; restore drills; Fly or other hosting; retiring Streamlit.

## Roadmap

Effort is a rough estimate.

| Step | Work | Who | Effort |
|---|---|---|---|
| 1. Run it privately | start script, own database and role, demo Groq key, one real-model walk-through in a browser | script: me; database and key: you | half a day |
| 2. Fix what recruiters see | items 1–5, with tests | me | 1–2 days |
| 3. Harden | items 9, 10; Windows account (7); port check (8) | me; account: you with my steps | half a day |
| 4. Publish | tunnel, visitor identity check (11), walk-through from a phone, README, commit | you approve each | half a day |

Done means: a stranger on a phone opens the link, presses "Try the demo", chats, adds and ticks a to-do, runs a plan task,
and never sees a developer message.

### Database and role (you run these; the password is typed at a prompt, not stored in history)

```
psql -U postgres -h 127.0.0.1
CREATE ROLE pa_demo LOGIN;
\password pa_demo
CREATE DATABASE pa_demo OWNER pa_demo;
```

The app connects to `127.0.0.1` with `PA_ENVIRONMENT=preview`, `PA_PREVIEW_DATABASE_HOST=127.0.0.1` and
`PA_MAIN_DATABASE_HOSTS` set to your main database's host, so it refuses to start on the wrong one.

## Decisions needed

1. Provider for the public demo: Groq (recommended) or local Ollama.
2. Tunnel: Tailscale Funnel (stable address, already studied in `w9-funnel-visitor-ip.md`) or Cloudflare Tunnel. Neither
   is installed. The demo is up only while this PC is on.
