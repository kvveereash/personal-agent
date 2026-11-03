# Phase 2.3: the public demo (staging), updated for Phase H1

Status: Phase 2.3 built the demo; Phase H1 (branch `hosted-parity`, see [hosted-parity.md](hosted-parity.md))
gave it the private app's features. H1 and the G0.3 work are on the `demo-staging` branch, which the staging app
runs; they were checked live on 2026-11-03 ([g0.3-staging-research-test.md](g0.3-staging-research-test.md)).
Public launch waits for your approval of the staging results.

## What it is

A separate Streamlit entry point, `demo/streamlit_app.py`. It runs Personal Agent on Groq (`qwen/qwen3.8-27b`,
shown to visitors as "Qwen 3.8 27B on Groq"). Each visitor gets their own temporary folder, seeded with made-up
to-dos and notes, and everything they add stays in that folder **for the browser session only** (until the tab
closes, a reset, or the sweeper). Nothing is stored long term: there are no accounts and no durable database yet.
Durable storage is phase H2.

**Same design and logic as the private app.** Both apps draw the same page, `src/personal_agent/ui/page.py`,
through its `render(profile)` function, and answer through the same `ChatSession`, routes, tools and checks:

- **Shared:** the sidebar with New chat and Chat, the chat list and its search, Help, the welcome screen and cards,
  the model badge, the message chips, the approval card, streaming text, source cards and the message box. The
  theme in `.streamlit/config.toml` is generated from `ui/theme.py`, and a test keeps the two identical.
- **The private app's profile** (`ui/app.py`) adds what only it has: `.env`, settings, `workspace/`, the local
  health check and the Local/Cloud switch.
- **The hosted profile** (`demo/app.py`):
  - a "Qwen 3.8 27B · Cloud" badge and "Cloud model ready";
  - a notice saying what is sent to Groq and to Wikipedia, shown before the first message;
  - the private app's cards (add a to-do, research a topic, save a note, remember something) and shortcuts (Help,
    Memory status, Memory backups);
  - the hosted help, built from what the session has (it says when web search is off);
  - **Download my data** and **Reset demo data** under Settings and help;
  - no Local/Cloud switch.

**Remote routes.** The daily planner, research run by code (and saved to notes or to-dos), the research route's
fallback and the fast chat route run on Groq here (`ChatSession.remote_routes`). The private app keeps them local:
`remote_routes` is off there. Plain questions stream with the private app's chat rules, with only the location
changed ("running in the cloud").

It shares code with the private app, but none of its data:

- `page.py` loads no settings, `.env`, workspace or memory;
- the demo never loads `.env`;
- the demo never reads `config/providers.toml`, `GROQ_API_KEY`, `PERSONAL_AGENT_WEB_CONTACT` or `workspace/`.

| Enabled (per visitor, for the browser session) | Disabled |
|---|---|
| To-dos: add, list, complete; delete asks the visitor first | The local model, the cloud gateway (`/cloud` says everything already runs in the cloud), the command line |
| Notes: create, read, list (never overwritten) | Semantic memory search: the host has no embedding model, so memory search uses keywords |
| Memory: remember, recall, change and forget (change and forget ask first), chat history given to the model, `memory status`, `memory backup`, `memory backups`, `memory restore` | Importing a backup from outside, durable history across visits (H2) |
| Daily planning: "plan my day: ..." (code builds plans with durations; the model's plans are checked by code) | Any path outside the visitor's temporary folder |
| Web research and verification: Wikipedia search and page reads, link and quote checks, source cards, research saved to notes or to-dos | Web search when `PA_DEMO_WEB_CONTACT` is not set (research and help say so) |
| Plain questions answered by Groq, streamed | Accounts, sign-in, long-term storage (H2) |
| **Download my data** (zip) and **Reset demo data** (fresh copy, same message count) | |

## Security boundaries (all enforced in code and tested)

1. **Separate entry point.**
   - `demo/streamlit_app.py` runs `personal_agent.demo.app` only.
   - The private `ui/app.py` does not import the demo.
2. **No real data.**
   - Each browser session gets `<demo root>/visitor-XXXX`, seeded from `src/personal_agent/demo/seed.json`.
   - The demo root (`PA_DEMO_ROOT`, or the system temporary folder, plus `personal-agent-demo`) may not be, contain
     or sit inside the project folder or `workspace/`. Otherwise the page stops.
   - Deletion and sweeping only touch `visitor-*` folders directly inside the root.
3. **Capabilities by construction.** The hosted session is the private `ChatSession` given the visitor's folder as
   its workspace and the hosted settings (`demo/config.py`):
   - memory is a keyword-search memory service on `memory_backup.db` **inside the visitor's folder**;
   - research uses the hosted app's own contact (`PA_DEMO_WEB_CONTACT`); without it there is no web search;
   - the agent's tools are only the allowlisted ones: `add_todo`, `list_todos`, `complete_todo`, `delete_todo`,
     `create_note`, `read_note`, `list_notes`, `remember_fact`, `search_memory`, `list_memories`, `update_memory`,
     `forget_memory`, `search_web`, `fetch_webpage` (web tools only for research requests), all on the visitor's
     folder. Delete, change and forget still need the visitor's Yes;
   - the only commands are the memory commands; a backup name cannot point outside the visitor's folder.
4. **Visitor isolation.** Two visitors never share a folder, memory, history or backups (tested). Replies say
   "your hosted storage" instead of any server path, and never mention the private app's files or settings.
5. **Secrets, server-side only.**
   - Groq is called only with `GROQ_DEMO_API_KEY`, from Streamlit Community Cloud secrets (copied into the server
     process's environment) or the environment. Without it, the page stops. It never falls back to the
     development key.
   - `PA_DEMO_WEB_CONTACT` is the hosted app's own Wikimedia contact (a project email or URL), never the owner's.
   - Errors are redacted. Tests check that the key is not in replies or the rendered page.
6. **Limits before anything is processed**, in this order. A refused message reaches no model, no memory and costs
   nothing.

   | Order | Check | Value |
   |---|---|---|
   | 1 | Input length | 2,000 characters |
   | 2 | Obvious personal data: email, phone or account number, link, file path, credential | refused (before anything is remembered) |
   | 3 | Messages per browser session | 20 |
   | 4 | App-wide concurrency | 2 |
   | 5 | Daily budget, all visitors | 50 messages per UTC day |

   Also: one active request per session (the worker), 600 output tokens per model call, a 30 s timeout, no
   provider retries, and no CrewAI rate-limit retries in the demo. `help` and the capability answers are built by
   code and cost nothing.
7. **Fail closed.**
   - A daily ledger that is missing its lock, corrupt or unwritable refuses every message ("usage limit cannot be
     checked").
   - A limit secret that is not a whole number within its ceiling stops the page.

The limits are staging values. Each can be changed with a secret named `PA_DEMO_<NAME>`, within a fixed ceiling:

| Secret | Default | Ceiling |
|---|---|---|
| `PA_DEMO_MAX_MESSAGES_PER_SESSION` | 20 | 200 |
| `PA_DEMO_MAX_INPUT_CHARS` | 2000 | 4000 |
| `PA_DEMO_MAX_OUTPUT_TOKENS` | 600 | 2000 |
| `PA_DEMO_DAILY_BUDGET` | 50 | 5000 |
| `PA_DEMO_MAX_CONCURRENT` | 2 | 8 |
| `PA_DEMO_SANDBOX_TTL_S` | 7200 | 86400 |

## What is sent where (the visitor's privacy)

- **Groq (United States):** the visitor's messages, and the to-dos, notes, saved memories and recent history a
  request needs. Groq's documentation says it does not retain inference data by default, may keep logs up to 30
  days for abuse or reliability work, and offers Zero Data Retention in the console.
- **Wikipedia and the pages it reads:** research questions (search terms) and page requests, when web search is on.
- **Nobody else.** The visitor's data stays in their temporary folder on the host for the browser session, and
  **Download my data** gives them a copy. It is not kept after the session; it is not a backup service.

## Can Streamlit Community Cloud enforce a durable global limit? No

From the official documentation, read 2026-10-30:

- Whether the app's files survive a reboot, redeploy or sleep is **not documented**. "All apps without traffic for
  12 hours go to sleep", and a reboot is the documented way "to clear your app's memory".
- The number of instances or replicas is **not documented**. There is no documented durable storage.
- Client IP addresses are not available to the app, and no per-viewer rate limiting is offered.

So in this build:

- **The daily budget** (`usage.json` with a file lock) holds across visitors and page reloads while one app process
  runs on one disk. It probably resets on a reboot, redeploy or wake from sleep. If the platform ever ran two
  instances, each would count separately.
- **The concurrency limit** is in memory and covers one process.
- **The session quota** is per browser session. A visitor who reloads the page gets a new session and a new 20.
- **Visitor data** lasts for the browser session; a reload starts a new session with a fresh copy.

These are staging limits, not abuse control. Before a public launch, the real backstops should be:

1. **Groq's own limits on the demo key:** a separate Groq project or key with its spending and rate limits set in
   the Groq console. This is the only limit the demo cannot bypass.
2. **A durable shared counter,** if a hard global budget is needed: an external store behind the same `DailyLedger`
   interface, still failing closed. Planned with the H2 database (Supabase); not built yet.

Rate limiting does not use IP headers. They are not available, and forwarded headers cannot be trusted.

## Deploying privately (staging)

Pushing H1 needs your approval. The steps:

1. Push the code to the private repository's `demo-staging` branch (`kvveereash/personal-agent`), never `main`. A
   private repository gives a private app. Community Cloud allows one private app at a time.
2. Community Cloud: **Create app** (or use the existing staging app), then choose:
   - repository `kvveereash/personal-agent`, branch `demo-staging`;
   - **Main file path** `demo/streamlit_app.py`;
   - **Advanced settings**: Python 3.12.
3. **Secrets**, pasted as TOML in Advanced settings and never committed:
   ```toml
   GROQ_DEMO_API_KEY = "<the demo key from the Groq console>"
   PA_DEMO_WEB_CONTACT = "<a project email or URL for Wikimedia, not a personal address>"
   # Optional staging overrides:
   # PA_DEMO_DAILY_BUDGET = "50"
   # PA_DEMO_MAX_MESSAGES_PER_SESSION = "20"
   ```
4. **Sharing:** keep the app private and add only your own email (and the interview reviewers', when you choose)
   to the viewer list.
5. Dependencies come from `demo/requirements.txt`. Community Cloud looks next to the entry file first. Expect a
   first build of several minutes, because CrewAI is large.
6. **Staging checks to run before approving a public launch:**
   - the page stops without `GROQ_DEMO_API_KEY`;
   - the made-up to-dos and notes work, and "Reset demo data" gives a fresh copy;
   - memory: "remember that ...", "what do you remember about me?", forget (asks first), `memory status`, a backup
     and a restore;
   - the planner: "plan my day: ..." with and without durations;
   - research: "research ..." returns source cards with real excerpts; "verify that ..." checks claims; without
     `PA_DEMO_WEB_CONTACT`, research and help say search is off;
   - **Download my data** holds only this visitor's to-dos, notes, memories and history;
   - two browsers (or a private window) see different copies, memories and histories;
   - a plain question is answered by Groq; "what can you do?" names "Qwen 3.8 27B on Groq" and offers planning;
   - an email in a message is refused;
   - the session limit shows after 20 messages (set `PA_DEMO_MAX_MESSAGES_PER_SESSION = "3"` to test quickly);
   - the daily budget refuses after the limit (`PA_DEMO_DAILY_BUDGET = "5"`);
   - the key never appears in the page.

Platform behaviour outside the code: Community Cloud forces `browser.gatherUsageStats=true` (Streamlit's own
anonymous usage statistics) and hosts apps in the United States.

## Limitations

- **Browser-session data only.** Memories, notes, to-dos and history disappear when the session ends. Durable
  accounts and storage are phase H2 (Supabase with Google sign-in).
- **Keyword memory search.** Without an embedding model on the host, recall matches words, not meaning (H3).
- **Global limits** are not durable or shared across instances (see above). Groq console limits are the backstop.
- **Groq's limits.** The account's headers report 8,000 tokens a minute and 1,000 requests a day for this model
  (checked 2026-11-02 on the development key; the demo key's organisation may differ). An agent call with memory
  and web tools sends more than the 1,500 tokens it did in Phase 2.3, so a few visitors at once hit Groq's own
  limit, which shows as "rate limit ... Wait a minute". Token budgeting is planned in G0.3.
- **The personal-data check** catches obvious patterns only. It also refuses some harmless messages: the word
  "secret" counts as a possible credential.
- **No end-of-visit cleanup.** Streamlit does not tell the app when a visitor leaves, so copies are removed by the
  sweeper after `PA_DEMO_SANDBOX_TTL_S`, when the next visitor arrives or someone resets.
- **The CrewAI rate-limit workaround** uses a CrewAI-internal flag. A test fails if CrewAI changes it.
- **Not checked in a real deployment yet:** H1 on Community Cloud, the dependency install and build time, memory
  use within the documented 690 MB to 2.7 GB, and behaviour after sleep.
