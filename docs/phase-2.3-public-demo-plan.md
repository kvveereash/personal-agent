# Phase 2.3 plan: an isolated public demo

Status: superseded. Your decisions of 2026-10-30 (Streamlit Community Cloud, `GROQ_DEMO_API_KEY`, to-dos and notes
only, the staging limits) are built as described in [phase-2.3-public-demo.md](phase-2.3-public-demo.md). This
first plan is kept for its reasoning; where the two differ, the newer document is right.

## Goal

A public web demo of Personal Agent that anyone can try, which:

- runs on Groq (there is no Ollama on a hosting server);
- works only on synthetic data, a fresh copy per visitor;
- can never reach the real workspace, `.env` or any real file;
- keeps the Groq key on the server only;
- limits requests, so one visitor or a script cannot use up the quota or the bill.

The local app stays exactly as it is: local model by default, the privacy gateway for one approved message at a time.

## What exists to build on

- `cloud_gateway.py`: the generic cloud payload and the privacy check. It needs no workspace, and `PrivateContext`
  can be built from synthetic data.
- `ChatSession(workspace=...)`: every store (to-dos, notes, memory, history, timings) lives under the workspace it
  is given. The browser verification already ran the real UI on a seeded temporary workspace.
- `llm.single_request`: one request, no tools, no retries. `build_crewai_llm` makes Groq tool calls work through
  CrewAI (the `_skip_mcp_handler` workaround), checked live with synthetic to-dos.
- `ui/app.py` and `ui/worker.py`: one worker thread and one session per browser tab.
- The offline test style: fake LiteLLM responses, a DNS watch and real-data fingerprints.

## Design

### 1. A separate entry point and demo mode

- `python -m personal_agent demo` starts the demo, not `ui`. It sets the mode at process start; nothing on a page
  can switch it.
- In demo mode:
  - `active` is the Groq provider and no local provider is configured;
  - web research, memory backups and restore, `clear history` and the CLI are off;
  - the semantic index is off (it needs Ollama), so memory uses keyword search only.
- Start-up refuses to run when:
  - the default `workspace/` exists in the process's directory;
  - a workspace path is not inside the demo's temporary root;
  - `.env` is present in the image (the key must come from the host's secret store).

### 2. Synthetic data, isolated per visitor

- `demo/seed/` holds the synthetic to-dos, notes and saved facts, in the repository and read-only.
- Each browser session gets its own temporary workspace, seeded from `demo/seed/`, under one demo root.
- It is deleted when the session ends, and a sweeper removes anything older than 1 hour. Nothing is shared between
  visitors, and nothing survives a restart.
- Every page shows a notice: "Demo with made-up data. Don't type personal information." The privacy check from
  2.2 still runs on each message. In the demo, a message with an email, phone number, address or other personal
  data is refused with that notice, not sent.

### 3. Inference on Groq

- **Plain questions:** `single_request` with the generic system prompt and nothing else.
- **To-do and note actions:** the existing agent with only the to-do and note tools, on the visitor's sandbox.
  The memory tools are optional. No web tools in the first version.
- Groq's free tier allows 7,000 input tokens a minute for `qwen/qwen3.8-27b`, and one agent call sends about
  1,500. So:
  - plain questions take the small payload (about 75 tokens);
  - the agent is used only for requests that need a tool, through the code paths that already handle plain
    commands without a model;
  - a separate demo key, or a paid developer tier, is needed before public launch.
- Limits per request: `max_tokens` 400, a 30 s timeout and no retries. On a rate limit, show a clear "busy, try
  again in a minute" message and do not queue.

### 4. Secrets on the server only

- `GROQ_API_KEY` comes only from the host's secret store, as an environment variable at run time. It is never in
  the image, the repository, `st.secrets` files or the page.
- Errors already redact the key (`describe_error`, `redact`). A test will scan the rendered page HTML, the
  timings log and the server log for it.
- The demo uses its own Groq key, with its own limits and alerts, separate from the personal key.

### 5. Request limits

| Limit | First value | Where |
|---|---|---|
| Message length | 500 characters | app: before any model call |
| Requests in flight | 1 per session | app: the worker already enforces this |
| Requests per session | 20 | app: a counter in session state |
| Requests per IP | 10/min, 100/day | reverse proxy (Streamlit does not see client IPs reliably) |
| Global tokens | below Groq's per-minute and daily limits, with a margin | app: a shared counter; over it, a "demo busy" message |
| Session lifetime | 30 min idle, then the sandbox is deleted | app plus the sweeper |

### 6. Packaging and hosting

- A `Dockerfile` with only `src/`, `config/` (a demo `providers.toml`) and `demo/seed/`.
- A `.dockerignore` that excludes `workspace/`, `.env*`, `evals/results/`, `tests/` and `.venv/`.
- A CI check that builds the image and fails if any excluded path or a `gsk_` string is inside it.
- Host: a container platform with a secret store and HTTPS (for example Fly.io, Render or Hugging Face Spaces),
  behind a proxy that rate-limits by IP. Streamlit listens only on the container's port, never on a public
  address directly.
- Logs keep only timings and route names, never message text.

## Steps

1. **2.3a, demo mode and seed data:** the `demo` entry point, the start-up refusals, `demo/seed/`, per-session
   sandboxes and the sweeper. Offline tests:
   - the demo cannot open the real workspace;
   - two sessions never see each other's data;
   - the sandbox is deleted at the end.
2. **2.3b, limits:** message length, per-session count, the global token budget and the busy message. Offline
   tests with fake Groq responses, including rate limits and timeouts.
3. **2.3c, packaging:** the `Dockerfile`, `.dockerignore`, demo config and the CI image scan. A local container
   run with a test key.
4. **2.3d, private staging:** deploy to an unlisted URL with the demo key. Browser checks:
   - the notice is shown;
   - synthetic data only;
   - limits trigger;
   - the key is never in the page or logs;
   - a personal message is refused.
5. **2.3e, public:** only after 2.3d passes and you approve.

Nothing is deployed, committed or made public without your go-ahead at each step.

## Decisions needed from you

- **Hosting:** the platform, and whether you want your own domain.
- **Groq:** a separate demo key or account, and whether the free tier is enough or a paid tier is needed.
- **Limits:** whether the numbers in the table are right for your expected traffic.
- **Agent on Groq:** whether the demo agent may use to-do and note tools on the visitor's sandbox (recommended)
  and memory tools (keyword search only).
- **Research:** whether web research stays off in the first version (recommended).

## Risks

- **Groq rate limits.** The free tier's per-minute token limit allows only a few agent calls a minute across all
  visitors. Mitigation: small payloads for plain questions, a global budget, and a paid tier before launch.
- **Prompt injection and abuse.** The data is synthetic and the tools reach only the visitor's own sandbox, so
  the impact is limited to that session. Web tools stay off.
- **Visitors typing real personal data** despite the notice. The privacy check refuses obvious personal data, but
  not every case; the notice and the refusal message say so.
- **Accidental exposure of the real workspace through packaging.** The start-up refusals, the `.dockerignore` and
  the CI image scan cover it.
