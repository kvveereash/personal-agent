# A public recruiter demo at ₹0 a month: assessment and plan

Status: **assessment only** (2026-11-27). Nothing was installed, exposed, deployed or changed on any service. It
replaces the 2026-11-26 proposal.

## Recommendation

| Question | Recommendation |
|---|---|
| Where it runs | This PC: Docker with the app and a PostgreSQL 18 container |
| Public address | Tailscale Funnel, one port only |
| How recruiters get in | A new **guest demo mode**: one click, a fresh synthetic account with made-up data. No Google sign-in on the public demo |
| Which AI | **Groq's free plan** by default; Ollama as an optional local mode, added later |
| The link on the résumé | A small always-on static page: a recorded demo, plus whether the live demo is up right now |

```
résumé ─► static page (video, "live demo is up / down")
                 │ link
recruiter ─► Tailscale Funnel (HTTPS) ─► 127.0.0.1:8080 only
                 ─► app container: React + FastAPI, 2 workers
                        ├─► PostgreSQL 18 container (no published port, named volume)
                        └─► Groq free API   (optional mode: Ollama on the PC, 127.0.0.1)
```

Two decisions are yours: the AI (below) and whether to allow guest sign-in at all, which changes who may use the app.

## Local integration with the installed Ollama (2026-12-01)

The model now runs in the Ollama already installed on this PC; no Ollama container or image is used.

```
127.0.0.1:8080 ─► gate ─(internal network)─► app ─(internal network)─► PostgreSQL
                   ▲                          │
                   └──── "ollama:11434" ──────┘
                   └──► Ollama on this PC (host.docker.internal:11434)
```

- **The gate** (`deploy/local-demo/gate/gate.py`, on the Python image the app is built on) is the only container with a
  published port or a way out. It passes browser connections to the app unchanged, and passes one model request to
  Ollama: `POST /v1/chat/completions`, for `qwen3.5:2b-8k`, with only the fields the app sends. Everything else is
  refused before anything is sent. It runs unprivileged, with a read-only filesystem and no capabilities.
- **Its way out is firewalled** (`gate/egress.py`): at start, as root, it sets nftables rules in its own network
  namespace (over netlink, no download) that let out only answers, this PC's Ollama port and the app; then it becomes
  an unprivileged user and checks the rules hold, or refuses to start. Other ports on this PC, other containers, the
  internet, IPv6 and DNS are all dropped. Compose grants `NET_ADMIN`, `SETUID`, `SETGID` for those first moments.
- **The app** has no route to this PC or the internet (checked from inside the container: no host address, no
  internet, no outside DNS). The database as before.
- **The firewall limits where, not who:** a compromised gate could still use any part of Ollama's API on this PC
  (its own code allows only the one chat request).
- **The model tag**: `ollama create qwen3.5:2b-8k -f deploy/local-demo/Modelfile` (done on this PC). It shares the
  original's files (2 KB added) and sets an 8,192-token context. With Ollama's default (4,096 here) a longer request is
  refused with HTTP 400.
- **Ollama Cloud** is still on in this PC's Ollama; see below. The gate refuses every cloud model name, so the demo
  can't use it either way.

### Turning Ollama Cloud off (not done; the owner's choice)

In Ollama 0.40.19, any one of: Ollama's Settings, Cloud off; `%USERPROFILE%\.ollama\server.json` containing
`{"disable_ollama_cloud": true}`; or the environment variable `OLLAMA_NO_CLOUD=1` (then the Settings switch can't
turn it back on). Check with `http://127.0.0.1:11434/api/status`. It applies to every program on this PC that uses
this Ollama, the private Personal Agent included:

- seen on throwaway servers: cloud models (`-cloud` / `:cloud`) and web search are refused (HTTP 403), and local chat
  and embeddings still work (`qwen3.5:2b-8k`, `mxbai-embed-large`);
- from the program's own messages: web fetch is unavailable too; `ollama launch` integrations can't use cloud models;
  model recommendations and cloud model details stop refreshing; requests signed for ollama.com fail;
- not checked: whether model downloads or app updates change. No model installed here is a cloud one, and the
  project's settings name none.

### What a refused message costs a guest

| Refused because | Guest's 15 a day | All guests' and app's day |
|---|---|---|
| the model or the guest's own work is busy, or the limits can't be read | given back | not counted |
| the per-minute budget is full (nothing sent, nothing changed) | given back | given back |
| a daily limit is used up, the message is too long or holds personal data, "help" | counted | as before |

At most `PA_GUEST_DAILY_REFUNDS` (10) are given back per guest per day, in one database transaction, so a guest sends at
most 25 messages a day. Instant commands (answered by code) now work when the day's model tokens or requests are used
up; they still count against every message limit. The guests' shared model budget is unchanged at 80,000 tokens a day.

### Measured through the gate (2026-12-01, this PC, `qwen3.5:2b-8k`, Docker running)

| What | Result |
|---|---|
| A streamed answer, Ollama asked directly / through the gate | first piece 1.12 / 1.07 s; 120 pieces over 8.6 s both ways |
| The app drops a long answer | generation stops: the next request started after 1.1 s, not 40 s |
| Guest instant command | 0.5 s (4.7 s for the first message after a start) |
| Guest chat reply | 10 to 13 s (17.8 s for the first, with the model loading) |
| Guest tool turn (add a to-do, said in a roundabout way) | 25.6 s, saved |
| Another guest's model message meanwhile | refused as busy in 0.2 s, given back; their instant command 0.5 s |
| Memory | model 2.32 GB (2.21 GB at 4,096 context); app 154 MB, database 57 MB, gate 19 MB |
| Free memory with all of it running | 1.5 GB of 15.7 GB |

Seen once: "what makes a good day?" was answered "I cannot provide advice ... there are no tools available".
The word "day" sends it to the guest's short agent wording (2026-11-30), not to the chat route. Not changed here.

### Rebuilding and checking end to end (prepared, not run)

```
docker build -t personal-agent-demo:local .
.venv\Scripts\python.exe deploy\local-demo\e2e.py
```

The build downloads the Python packages again (the base images and the web packages are already here). `e2e.py`
starts the whole stack on `127.0.0.1:8080` under new project names, checks sign-in, chat, to-dos, isolation, limits,
restarts, backup and restore and what each container can reach, and stops it; each run leaves two new volumes.

## Cost: what is really free

| Service | Card or billing account | Past the free limit | Verdict |
|---|---|---|---|
| Tailscale Personal + Funnel | not stated | bandwidth limit exists, unpublished | free; "only suitable for non-commercial use"; Funnel is beta |
| Groq free plan | apparently none: its billing page asks for one only to upgrade | refused with 429 | free **only while the account stays on the free plan** |
| Ollama, PostgreSQL, Docker Desktop, React, FastAPI | none | not applicable | free (Docker Desktop's personal-use terms not re-checked) |
| GitHub Pages for the static page | none | not applicable | free for a public repository (not re-checked today) |
| ngrok free | not stated for HTTP | stops, no overage | **limited credit**: a $5 one-time credit lasting a year, 1 GB and 20,000 requests |
| Neon free (existing staging) | no card | compute suspends, no bill | free, 100 compute-hours a month |
| Render free | not stated | bandwidth is billed if a payment method is on file | free tier too small (below) |
| Google Cloud Run | **billing account required** | **billed**; budgets only warn | rejected: can produce a bill |
| Hugging Face Docker Spaces | **paid plan** ($9 a month) to create one | not applicable | rejected: not free |
| Cloudflare named tunnel | needs a domain you own | not applicable | rejected: not ₹0 |
| Oracle Cloud Always Free | not checked (the page refused automated reading) | not checked | not assessed |

Not free in any plan: the PC's electricity and wear. Before using Groq, **check in its console that the account is on
the free plan with no payment method**; I did not look.

## Hosting options compared

| Option | Up when the PC is off | Fits the app as built | Verdict |
|---|---|---|---|
| **PC + Tailscale Funnel** | no | yes: 2 workers, local PostgreSQL, SSE through a TCP proxy | **recommended**; streaming through it is untested |
| PC + ngrok free | no | yes | fallback: credit-limited, a warning page on the first visit |
| PC + Cloudflare Quick Tunnel | no | **no**: Quick Tunnels do not support Server-Sent Events, and the address changes every start | rejected |
| Render free + Neon free | yes, after about a minute of waking | no: 512 MB against a measured 654 MiB peak; sleeps after 15 idle minutes; its own free database expires in 30 days | not recommended |
| Cloud Run + Neon free | yes | no local database or Ollama | rejected (billing) |
| The existing Streamlit staging app | yes | not React or FastAPI | leave it as it is |

## Ollama or Groq

Measured on this PC (i7-13620H, 15.7 GB, no discrete graphics):

| `qwen3.5:2b` on Ollama | Result |
|---|---|
| Short chat reply | 10 to 27 s |
| A turn that uses a tool (two model calls) | 43 s |
| Project's earlier benchmark, agent turns | median 57 s; Groq under 1 s |
| Project's earlier benchmark, tools | often did not call the tool (15 of 37 correct) |
| Project's earlier benchmark, safety | suggested shellfish to a person saved as allergic in 3 of 4 trials |
| At once | effectively one reply at a time |

A recruiter who waits half a minute for a reply from a weak model is unlikely to wait for a second one. So: **Groq
free for the live demo, Ollama as a switch you can show** (in the video, or on request). Under that choice the
recruiter's typed messages go to Groq; the page must say so. The app's own records show Groq's limits for this model
as 8,000 tokens a minute and 200,000 a day (checked 2026-11-13; today's page did not show the free-plan column), so a
few visitors at a time is realistic, not a crowd.

If you want Ollama only, everything else here stays the same; add changes C below.

## The twelve questions

1. **Docker image.** Works locally, but the built image predates the latest code: rebuild before use. Publish as
   `127.0.0.1:8080:8080` (Docker's default publishes on all interfaces). Memory: app up to 654 MiB, database 26 MiB,
   plus 2.4 GB if the Ollama model is loaded.
2. **React + FastAPI.** One origin, served by FastAPI. No change needed beyond guest sign-in.
3. **PostgreSQL.** `postgres:18.6` is already on this PC. Mount the volume at **`/var/lib/postgresql`**. Checked: the
   app created its tables, and every table kept its rows after the database container was destroyed and recreated.
   Your installed PostgreSQL 16 service is not used (it listens on all network interfaces).
4. **Ollama.** Containers reach it through `host.docker.internal` while it listens on `127.0.0.1` only. Not usable
   today: provider, key and labels are fixed to Groq.
5. **CrewAI tools and tasks.** Tried today through the hosted app with Ollama swapped in (made-up text, one run each,
   nothing in the repository changed):

   | Mode | Result |
   |---|---|
   | Ollama as a "remote" OpenAI-compatible endpoint through LiteLLM | chat worked; the agent called `add_todo` and the to-do was saved; usage recorded all 3 requests (3,379 tokens in, 132 out) |
   | The same with a one-call daily limit | second message refused, nothing sent |
   | Ollama simply marked "local" | 2 requests sent, **0 recorded: the per-person limits are off** |
   | A "plan my day" task | 4 steps completed by code, no model call |

   Also found: the per-minute token window (made for Groq) refused a second tool turn within the minute; the demo
   refuses to start unless its backup model matches the provider (skipped for this trial); research tasks need web
   search, which should stay off for strangers. No connection beyond `127.0.0.1` was attempted.
6. **Two workers and recovery.** Unchanged: both workers share the local PostgreSQL, so shared limits, task leases,
   fencing and the 60-second sweep behave as tested. The sweep costs nothing on a local database.
7. **Tunnel.** Funnel: ports 443, 8443 or 10000; TLS ends on your PC; a `<machine>.<tailnet>.ts.net` address; visitors
   need nothing installed. Name the machine neutrally before turning on HTTPS, because the name becomes public.
8. **Streaming.** The app streams over `POST` with a keep-alive every 15 s. Funnel is a TCP proxy, but its pages say
   nothing about streaming: **untested, and the first thing to test**. If a stream is cut, the web app already fetches
   the finished reply without sending the message again.
9. **Google OAuth.** Guest mode needs **no change to any OAuth client**. Only if you also want Google sign-in on the
   public demo: add `https://<machine>.<tailnet>.ts.net/auth/callback` to a separate client.
10. **Recruiter access.** Guest sign-in creates a random identity, so a separate tenant with the existing per-tenant
    storage; seed it with made-up to-dos and notes; delete it after about 2 hours with the existing account-deletion
    code. Cap guests created per hour, messages per guest and per day, and concurrent replies. Web research off.
    A visible notice: do not type personal information. Never put guest mode and real sign-in on one database.
11. **PC off or offline.**
    - Off, asleep or rebooting: the address does not answer. The static page says so and shows the video.
    - A task in progress: its lease lapses in 60 s; at the next start the sweep marks it "waiting" (rehearsed with a
      killed app: 64 s). A reply in progress is shown as interrupted. Nothing is sent or done twice.
    - Internet lost, PC on: visitors cannot reach it, Groq calls would fail with an error; data is unaffected.
    - After a reboot, expect to sign in to Windows before Docker Desktop starts (not verified). The power plan never
      sleeps; what closing the lid does was not checked.
12. **Backup and recovery.** Guest data is made-up and disposable. Still, see [backup and restore](#backup-and-restore).

## Security notes

- Only port 8080 is given to the tunnel. Database, Ollama and other ports are not.
- The app container has no route to your PC or the internet; the gate's is firewalled to Ollama and the app
  (2026-12-01, above). Keep local services password-protected all the same.
- Account creation is limited per visitor and for everybody (rolling windows); all guests together have a share of
  every limit, so signed-in people keep the rest. Many addresses can still use up the guests' share for the day:
  the demo then refuses until tomorrow, and the owner is unaffected.
- Compose: fixed subnets, `PA_GUEST_TRUSTED_PROXIES` the gate's address once approved, publish
  `127.0.0.1:8080:8080` only. See [the guest settings](react-fastapi-architecture.md#guest-demo-mode-apiguestspy-apiguest_routespy-built-2026-11-27).
- Set the demo database to log little: `log_error_verbosity=terse`, `log_min_error_statement=panic` (PostgreSQL's own
  log can otherwise quote row values).
- The app's logs hold no paths, methods or text a caller chose. One operator switch would break that:
  `OPENAI_LOG=debug` makes the OpenAI library print message text (confirmed). Nothing sets it.

## Required code changes

**A. Guest demo mode: built 2026-11-27**, in the working tree, not committed or deployed. It reuses the sign-in's own
cookie, origin, secret and checks, and can run **beside Google sign-in** (a change from the separate `demo`
environment proposed here earlier: the owner asked for both buttons). Guests are separate tenants, and removal only ever
deletes guests, and runs also with the demo off. Strengthened before exposure (per-visitor limits, a share of every
limit for all guests together). Settings and rules: [architecture, "Guest demo mode"](react-fastapi-architecture.md#guest-demo-mode-apiguestspy-apiguest_routespy-built-2026-11-27).

**B. Deployment files** (`deploy/local-demo/`): compose file, settings template, backup and restore scripts. Still
needed: the static page. **Rehearsed 2026-11-27** with images already on this PC (the older app image with the current
code mounted, and a stand-in for Ollama): healthy start with the database guard; only the app published, on
`127.0.0.1`; app reaches database and model; model and database reach neither each other nor the PC; gateway
`172.30.0.1`; models mounted read-only; a demo added a to-do through the stand-in; data kept across `down`/`up`;
backup made, restore refused without `-Overwrite`, and replaced the data with it. The model container can reach the
app (they share a network). **Not yet:** the Ollama image (a download needing approval) and a rebuilt app image.

**C. Ollama mode: built 2026-11-27** (`PA_MODEL_PROVIDER=ollama`), with the usage, guest and per-minute limits kept.
See [the model settings](react-fastapi-architecture.md#the-model-groq-or-a-local-model-on-ollama-pa_model_provider-built-2026-11-27).

### Calibration (2026-11-27, `qwen3.5:2b` on this laptop, product code, real model)

Settings: window 16,000, guests' part 8,000, two answers at once (one of them a guest's), temperature 0.2. All 8
tool turns saved their to-do; no reply held a reasoning marker; nothing outside this computer was contacted.

| Operation | Reserved in the window | Time |
|---|---|---|
| Guest chat (first, model loading) | 799 | 18 s |
| Guest adds a to-do (2 model calls) | about 4,450 | 43 s |
| Guest adds and lists | about 4,550 | 32 s |
| The same, referring back to earlier messages | 7,206 | 60 s |
| Second guest while one is being answered | none | refused as busy in 0.4 s |
| Owner chat while a guest's tool turn runs | about 800 | 57 s |
| Guest tool turn and owner tool turn at once | about 4,500 each | 129 s and 172 s |
| Guest two-step and owner two-step at once | about 4,550 each | 134 s and 178 s |

What the numbers mean:

- The window is not the machine's capacity: the model answers one request at a time. **Two answers at once, one of them
  a guest's**, bounds what waits; the window is wide enough for a guest's largest turn and always leaves the owner a
  whole agent turn.
- **Overlap costs time.** Alternating conversations lose the model's prompt cache, so two tool turns at once each take 2
  to 3 times as long. The 180 s timeout is per model call, not per turn.
- **Temperature is not a fix.** At the model's default (1) it often skipped the tool and claimed success anyway. At
  0.2 and 0 it still skips often: across 12 differently worded add-to-do requests it called the tool 8 times in 24 at
  0.2 and 4 in 12 at 0 (one prompt repeated at 0 is one sample, not many). 0.2 is kept.
- The first calibration run showed guest turns cut off partway when the owner was active; fixed (guests' calls are now
  counted apart).

### Tool use on the local model (2026-11-27, same model)

Each hosted tool, through the product, twice on fresh data (web search and page reading left out: they call outside
services). "Called" means the model ran the tool the request needed.

| Request | Called / correct result | Notes |
|---|---|---|
| add a to-do | 0 of 2 (about 1 in 3 across many wordings) | |
| list to-dos | 0 of 2, correct anyway | list written from the store |
| complete a to-do by name | 0 of 2 | needs list then number |
| delete a to-do by name | 0 of 2 (0 of 48 replays) | says it can't |
| save a note | 1 of 2 | |
| read or list notes | 1 of 2 each, answers correct | |
| remember a fact | 0 of 2 (0 of 20 replays) | |
| list or search memories | 0 of 2 each | search answered from context; one list answer gave a note as a memory |
| change or forget a memory | not reached (test account ran out of input tokens) | |

**The model's word is never taken for a change.** With a local model, data replies come from the stores: "Done: ..."
from what changed, "Nothing was changed" otherwise, with the phrasing code carries out itself (`add X to my to-dos`,
`complete #3`, `delete #3`, `save a note called ...`, `remember that ...`), which never needs the model. Since
2026-11-30 a guest's everyday wording is carried out by code too (below).

### Why the model missed tools, and what changed (2026-11-30)

Direct calls to the same local model, with the tools the product offers, changing one thing at a time (add, complete
and delete by name, save a note, remember; temperature 0.2; thinking off unless said):

| What was sent | Right first tool |
|---|---|
| The product's agent request (a ~3,000-character task prompt, ~1,400 tokens) | 5 of 15 |
| The same tools, a four-line prompt | 15 of 15 |
| The same, with only the one tool needed | 10 of 10 |
| The product's request with the model's thinking left on (30 to 47 s a call) | 5 of 5 |
| The short wording inside CrewAI's wrapper, and the second step (list, then complete or delete) | 15 of 15 and 9 of 9 |

The misses were not about which tool: the model answered "I don't have access to your to-do list" and called none. The
long prompt (written for larger models: web research rules, answer formats, "write only your reply") reads to this one
as having nothing to act with.

**Two changes, both for guest accounts only** (signed-in people are handled exactly as before):

- **Everyday commands are carried out by the app** (`everyday_commands.py`): add, list, complete and delete a to-do,
  save, read and list notes, remember a fact and look one up, in natural words, with no model call. An exact title is
  acted on, part of a title asks first, two matches ask which, a delete always asks, reminders and "all of them" change
  nothing and say why, and success is said only after the store shows the change. Every message is still counted by the
  same limits.
- **What is left goes to the same CrewAI agent and tools with a short wording** (`agent.COMPACT_TASK`). The long
  wording stays for Groq and for signed-in people.

**Through the product as a guest** (2026-11-30, real model, compose limits, a fresh account for each case; requests
phrased so that code leaves them to the model unless said):

| Request | Result | Time |
|---|---|---|
| Everyday commands (add, list, complete, delete, note, remember, look up) | all done, by code | 0.3 to 0.6 s (2 to 3 s for a visitor's first message) |
| Add a to-do, said in a roundabout way | 2 of 2 | 9 to 12 s |
| Complete a to-do by name, with some talk before it | 2 of 2 | 10 s |
| Delete, said passively ("that task can be removed") | **0 of 2**; says nothing was changed and how to say it | 7 to 10 s |
| Save a note, said in a roundabout way | 2 of 2 | 6 to 14 s |
| Remember, as "please keep that in memory" | **0 of 2**: the existing guard doesn't count it as asking | 4 to 9 s |
| A question a saved fact answers | 2 of 2, by code | 0.4 s |
| Add, then show the list | by code | 0.4 s |

Earlier versions of the short wording made the model save a note five times over (22 to 53 s), title a to-do "Add milk
to my list", and, once, say a listed task was not on the list; the wording, one more compound command taken by code and
a wider "was a change asked for" check fixed those three. Failed model turns are reported as nothing changed.

**The per-minute guest budget** (8,000 tokens) is used up by about three model turns within a minute, all guests
together; the next is refused with the time to wait. Code-handled requests spend no tokens.

### Several visitors at once: what limits them today, and a proposal

With the compose settings, in order of what a recruiter would hit first:

| Limit | Effect |
|---|---|
| Trust `none`: every visitor is one visitor; 3 new demos per visitor per 60 minutes | **3 new demos an hour for everybody together** |
| One guest model reply at a time (half of 2) | while it runs (often 10 to 30 s), another guest's message that needs the model is refused as busy and not counted (2026-12-01); code-handled ones are answered (below) |
| 15 messages per guest a day; 50 guest messages a day in all | about three visitors using the demo fully, per day |
| 10 demo accounts alive at once, each for 120 minutes | the eleventh visitor in two hours is told the demo is full |

Proposed, nothing of it applied:

1. **Tell visitors apart by Funnel's own forwarding, after the live check** ([the check](w9-funnel-visitor-ip.md)):
   trust exactly `172.30.1.2`, the gate. Funnel (HTTP mode) removes the browser's `X-Forwarded-For` and writes its own, so nothing
   a browser sends is believed. This gives each visitor their own 3 an hour; the overall caps stay as they are. Do the
   check before the demo is left on, so there is never a public period with one shared visitor.
2. **Never tell visitors apart by something the browser holds or sends** (a cookie, a header, a fingerprint): anyone can
   drop or change it to get a fresh allowance.
3. **If the check fails**, keep `none`. A fallback that does not rest on addresses: invitation codes in the résumé link,
   each with its own allowance, unknown or missing codes sharing the strict one, all overall caps unchanged, and a code
   revocable by removing it. Not built.
4. **Your call, since it loosens a ceiling:** raise `PA_DEMO_DAILY_BUDGET` and `PA_GUEST_TOTAL_DAILY_MESSAGES` for
   more visitors a day (the model is still bounded by the token limits).

**Instant commands (approved and built 2026-11-30, guests only).** A message code will answer (to-dos, notes,
memories, "yes/no" to a plan, the calculator, who-are-you, the allergy restriction) takes none of the model's answer
slots: not the app's, not the provider's, not the guests'. The decision is made by reading only, with the same matchers
and order as the routing (`ChatSession.instant_step`), and such a message is then held to the code steps: a model call
inside it is refused before it is sent. Everything else is unchanged: the guest's daily messages, every guests-wide and
app-wide daily limit and the per-person limits; the person's own turn, so their work never runs beside itself on any
worker; and signed-in people, whose code commands wait their turn as before. A waiting delete question no longer holds
a model slot either. Anything uncertain waits its turn like a model message.

**Long messages (fixed 2026-11-30).** Two of the command patterns added that day could be made to run for ever (a few
dozen "please" in a row doubled the work with each one), and "add" followed by thousands of spaces took over 7
minutes; either would have stalled a whole server worker. The patterns can now be read one way only, a message with a
long gap is not a command, and a test runs the long inputs with a time limit.

The owner's reserve (at least 7,500 of the 16,000 tokens a minute, and one of the two answers at once) is unaffected by
any of these.

### Queueing and the prompt cache (2026-11-27)

One model slot: an agent prompt of about 1,400 tokens takes about 36 s to read; repeated it takes 4 s from the cache.
Another conversation in between evicts it. With two slots, two requests at once keep their caches. Through the app, an
owner and a guest tool turn together: owner 73-81 s with one slot, 58-63 s with two; guest 39-42 s and 60-66 s; both
done after 75-83 s and 60-66 s. Compose sets `OLLAMA_NUM_PARALLEL=2`, as many as the app admits at once.

**D. Small hardening (optional).** Refuse to start when `OPENAI_LOG` is set.

## Backup and restore

What holds data: the compose volume `pgdata` (accounts, chats, to-dos, notes, memories, tasks, usage). The models stay
in this PC's Ollama folder (they can be pulled again). The app container holds only content-free logs. Dumps keep
guest data after the app has removed it, so delete them when they are no longer needed.

| Task | Command (PowerShell, from the repository folder) |
|---|---|
| Back up (keeps the newest 7) | `powershell -File deploy\local-demo\backup.ps1` |
| Restore, replacing the current data | `powershell -File deploy\local-demo\restore.ps1 -Dump deploy\local-demo\backups\pa-<time>.dump -Overwrite` |
| Stop, keeping data | `docker compose --env-file deploy\local-demo\.env.demo -f deploy\local-demo\compose.yaml down` |

- `down` keeps the volumes. **`down -v`, "remove volumes" in Docker Desktop, or a Docker Desktop reset deletes them.**
- Take a backup before an image rebuild or a Docker Desktop update, and nightly while the demo is live (Windows Task
  Scheduler; not set up).
- Both scripts check that a dump can be read before using it. A restore runs in one transaction: one that fails leaves
  the data as it was.
- Restore once into a throwaway copy before launch: `down` the demo, then `COMPOSE_PROJECT_NAME` picks another project
  with its own, empty volumes (the fixed subnets allow only one copy up at a time).
- Run again 2026-12-01 with the gate: restored into an empty copy, all 25 tables identical to the source.
- Rehearsed 2026-11-30 (current code, stand-in model): only the app published a port (`127.0.0.1:8080`); database and
  Ollama on internal networks, Ollama unable to reach the database or this PC's gateway (it can reach the app); app as
  an unprivileged user with every capability dropped; Ollama's models mounted read-only; data kept across `down` and up;
  backup made; restore refused without `-Overwrite`, refused an unreadable dump without stopping the app, and gave
  exactly the backed-up data in an empty copy while the original stayed as it was.
- Keep `.env.demo` (its secrets) in a password manager, never in the repository; a restore needs the same
  `PA_DB_PASSWORD` only for new volumes.
- Dumps are in `deploy/local-demo/backups/` (git-ignored). Never mount your private `workspace/` into the demo.

## Safe sequence

Each step stops for your approval.

1. Decide: Groq or Ollama. (Guest mode and Ollama mode: built.)
2. Commit the current W9 work, so the next changes have a base.
3. Review guest mode as a security change.
4. Add the deployment files (B); take a backup and restore it.
5. Rebuild and smoke-test the image (downloads packages).
6. Rehearse on `http://localhost:8080` only: guests, limits, kill and recover.
7. You create the Tailscale account, install it and name the machine.
8. Turn Funnel on privately; from a phone on mobile data test streaming, guest isolation, limits and that no other
   port answers; turn it off.
9. Record the video, publish the static page, leave Funnel on while you want the demo live.

## Limitations

- The live demo exists only while the PC is on, awake and online. There is no uptime promise.
- Funnel is beta with unpublished bandwidth limits; the free plan is for non-commercial use.
- Groq's free limits allow a few visitors, not many; Ollama allows about one.
- Anyone can create a guest. That is acceptable only because there is no real data and every cap is enforced.
- Home upload speed and your internet provider apply.

## Not verified

Anything through a real tunnel ([the Funnel path, from source](w9-funnel-visitor-ip.md)); a rebuilt app image (the
compose stack ran the older image with the current code mounted); Groq's free-plan limits and terms today; your Groq
account's plan; the Windows sign-in and lid behaviour; Oracle's free tier.

Sources read on 2026-11-26 and 27:
[Tailscale Funnel](https://tailscale.com/docs/features/tailscale-funnel),
[Tailscale pricing](https://tailscale.com/pricing), [ngrok pricing](https://ngrok.com/pricing),
[ngrok free limits](https://ngrok.com/docs/pricing-limits/free-plan-limits),
[Cloudflare Quick Tunnels](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/),
[Google Cloud free tier](https://docs.cloud.google.com/free/docs/free-cloud-features),
[Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-overview),
[Render free](https://render.com/docs/free), [Groq rate limits](https://console.groq.com/docs/rate-limits),
[Groq billing](https://console.groq.com/docs/billing-faqs), [Neon pricing](https://neon.com/pricing),
[Google OAuth](https://developers.google.com/identity/protocols/oauth2/web-server),
[Docker Desktop networking](https://docs.docker.com/desktop/features/networking/).
