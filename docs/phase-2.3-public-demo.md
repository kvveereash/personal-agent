# Phase 2.3: the public demo (staging)

Status: built and tested offline; **not deployed**. Public launch waits for your approval of the staging results.

## What it is

A separate Streamlit entry point, `demo/streamlit_app.py`. It runs Personal Agent on Groq (`qwen/qwen3.8-27b`)
with made-up data, one copy per visitor.

**Same design as the private app.** Both apps draw the same page, `src/personal_agent/ui/page.py`, through its
`render(profile)` function:

- **Shared:** the sidebar with New chat and Chat, the chat list and its search, Help, the welcome screen and cards,
  the model badge, the message chips, the approval card, streaming text and the message box. The theme in
  `.streamlit/config.toml` is generated from `ui/theme.py`, and a test keeps the two identical.
- **The private app's profile** (`ui/app.py`) adds what only it has: `.env`, settings, `workspace/`, the local
  health check, the memory shortcuts and the Local/Cloud switch.
- **The demo's profile** (`demo/app.py`):
  - a "Qwen 3.8 27B · Cloud" badge and "Cloud model ready";
  - a demo-mode notice;
  - cards for what works here: add a to-do, see your to-dos, save a note, ask a question;
  - its own help text;
  - **Reset demo data** under Settings and help;
  - no Local/Cloud switch and no memory shortcuts.

**Streaming.** Plain questions stream from Groq on the demo's fast chat route. It uses a demo-specific prompt with
no tools and nothing from memory (there is none), at about 350 tokens instead of the agent's 1,500. The private app
keeps that route local-only (`ChatSession.chat_on_remote` is off there).

It shares code with the private app, but none of its data:

- `page.py` loads no settings, `.env`, workspace or memory;
- the demo never loads `.env`;
- the demo never reads `config/providers.toml`, `GROQ_API_KEY` or `workspace/`.

| Enabled | Disabled |
|---|---|
| To-dos: add, list, complete; delete asks the visitor first | Memory: no file, history, saved facts, memory tools or memory commands |
| Notes: create, read, list (never overwritten) | Web research and verification |
| Plain questions answered by Groq, streamed | The local model, the cloud gateway, the command line |
| A "Reset demo data" button: a fresh copy, same message count | Any path outside the visitor's temporary folder |

## Security boundaries (all enforced in code and tested)

1. **Separate entry point.**
   - `demo/streamlit_app.py` runs `personal_agent.demo.app` only.
   - The private `ui/app.py` does not import the demo.
2. **No real data.**
   - Each browser session gets `<demo root>/visitor-XXXX`, seeded from `src/personal_agent/demo/seed.json`.
   - The demo root (`PA_DEMO_ROOT`, or the system temporary folder, plus `personal-agent-demo`) may not be, contain
     or sit inside the project folder or `workspace/`. Otherwise the page stops.
   - Deletion and sweeping only touch `visitor-*` folders directly inside the root.
3. **Capabilities by construction.** The demo session has no memory service and no research session, so the
   agent's tools are exactly `add_todo`, `list_todos`, `complete_todo`, `delete_todo`, `create_note`, `read_note`
   and `list_notes`, on the visitor's copy. Delete still needs the visitor's Yes.
4. **One key, server-side.**
   - Groq is called only with `GROQ_DEMO_API_KEY`, from Streamlit Community Cloud secrets (copied into the server
     process's environment) or the environment.
   - Without it, the page stops. It never falls back to the development key.
   - Errors are redacted. Tests check that the key is not in replies or the rendered page.
5. **Limits before anything is processed**, in this order. A refused message reaches no model and costs nothing.

   | Order | Check | Value |
   |---|---|---|
   | 1 | Input length | 2,000 characters |
   | 2 | Obvious personal data: email, phone or account number, link, file path, credential | refused |
   | 3 | Messages per browser session | 20 |
   | 4 | App-wide concurrency | 2 |
   | 5 | Daily budget, all visitors | 50 messages per UTC day |

   Also: one active request per session (the worker), 600 output tokens per model call, a 30 s timeout, no
   provider retries, and no CrewAI rate-limit retries in the demo.
6. **Fail closed.**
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

These are staging limits, not abuse control. Before a public launch, the real backstops should be:

1. **Groq's own limits on the demo key:** a separate Groq project or key with its spending and rate limits set in
   the Groq console. This is the only limit the demo cannot bypass.
2. **A durable shared counter,** if a hard global budget is needed: an external store (for example a hosted Redis
   or a database table) behind the same `DailyLedger` interface, still failing closed. Not built yet: it needs an
   account and a second secret.

Rate limiting does not use IP headers. They are not available, and forwarded headers cannot be trusted.

## Deploying privately (staging)

Not done: it needs a commit and push, which wait for your approval. The steps:

1. Push the code to a branch of the private repository `kvveereash/personal-agent`, for example `demo-staging`. A
   private repository gives a private app. Community Cloud allows one private app at a time.
2. Community Cloud: **Create app**, then choose:
   - repository `kvveereash/personal-agent`, branch `demo-staging`;
   - **Main file path** `demo/streamlit_app.py`;
   - **Advanced settings**: Python 3.12.
3. **Secrets**, pasted as TOML in Advanced settings and never committed:
   ```toml
   GROQ_DEMO_API_KEY = "<the demo key from the Groq console>"
   # Optional staging overrides:
   # PA_DEMO_DAILY_BUDGET = "50"
   # PA_DEMO_MAX_MESSAGES_PER_SESSION = "20"
   ```
4. **Sharing:** keep the app private and add only your own email (and the interview reviewers', when you choose)
   to the viewer list.
5. Dependencies come from `demo/requirements.txt`. Community Cloud looks next to the entry file first. It has not
   been installed on Community Cloud yet. Expect a first build of several minutes, because CrewAI is large.
6. **Staging checks to run before approving a public launch:**
   - the page stops without the secret;
   - the made-up to-dos and notes work, and "Reset demo data" gives a fresh copy;
   - two browsers (or a private window) see different copies;
   - a plain question is answered by Groq;
   - an email in a message is refused;
   - the session limit shows after 20 messages (set `PA_DEMO_MAX_MESSAGES_PER_SESSION = "3"` to test quickly);
   - the daily budget refuses after the limit (`PA_DEMO_DAILY_BUDGET = "5"`);
   - the key never appears in the page.

Platform behaviour outside the code: Community Cloud forces `browser.gatherUsageStats=true` (Streamlit's own
anonymous usage statistics) and hosts apps in the United States.

## Limitations

- **Global limits** are not durable or shared across instances (see above). Groq console limits are the backstop.
- **Groq's free tier** allows 7,000 input tokens a minute for this model. One agent call sends about 1,500, so a
  few visitors at once hit Groq's own limit, which shows as "rate limit ... Wait a minute".
- **The personal-data check** catches obvious patterns only. It also refuses some harmless messages: the word
  "secret" counts as a possible credential.
- **No end-of-visit cleanup.** Streamlit does not tell the app when a visitor leaves, so copies are removed by the
  sweeper after `PA_DEMO_SANDBOX_TTL_S`, when the next visitor arrives or someone resets.
- **The CrewAI rate-limit workaround** uses a CrewAI-internal flag. A test fails if CrewAI changes it.
- **Not checked in a real deployment yet:** the dependency install on Community Cloud, the build time, memory use
  within the documented 690 MB to 2.7 GB, and behaviour after sleep.
