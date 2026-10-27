# Changelog

## 0.1.1 (Unreleased)

Changes since `v0.1.0`. Not released yet: `v0.1.0` is still the latest release.

### Added
- An optional local web UI (Streamlit 1.66.1, the new `ui` extra): `python -m personal_agent ui`, then
  <http://127.0.0.1:8501>; Ctrl+C in that terminal stops it. A chat screen with the conversation, progress
  while a request runs (elapsed time and the current research step), readable error messages, the
  "Sources checked" list with a summary of verification markers, Yes/No confirmations in the page (no
  answer within 5 minutes counts as No), and the `doctor` readiness check in the sidebar. It listens on
  127.0.0.1 only, refuses to run on a network address, and turns Streamlit's usage statistics off. Each
  browser tab is its own chat session. Install with `python -m pip install -c constraints.txt -e ".[dev,ui]"`;
  the command-line chat is unchanged and does not need Streamlit.
- A fast chat route on the local model for small talk and general questions. In the web UI, "hi" took
  50-58 s with `qwen3.5:2b` on a CPU: about 40 s of that was the model reading the full agent's ~2,800-token
  prompt, 64% of which is the 14 tool definitions. The route sends a ~260-token prompt with no tools (~355
  tokens with 3 short exchanges and 2 saved facts; at most ~560 with the 1,200-character context limit),
  at most the last 3 exchanges, and at most 300 output
  tokens, streamed from Ollama; the web UI shows the reply as it is written, the command line prints the
  finished answer. A cautious rule (`routing.py`) sends anything that mentions to-dos, notes, memories, the
  user, commands, links, or current or online information to the full agent; remote providers always use
  the full agent. Links in a fast-route answer are still marked `[unverified link]`. Estimated from offline
  measurements: a few seconds before the first words instead of ~40; not yet checked with a live model.
- Fixed answers to "who are you?" and "what can you do?" / "what can you help me do?" / "what features do
  you support?" (and close variants in any letter case, with trailing punctuation or "please", after a
  greeting; `about.py`), with no model call. Only the whole question matches: "research what can you do",
  "add a to-do: what can you do" or "who are you? also add milk" keep their usual routes. In the web UI, `qwen3.5:2b` had given a generic AI introduction
  and claimed recipes and games. The answers name Personal Agent and the model that answers chat (the local
  model, or the hosted provider), list only what the tools and
  commands implement (chat; to-dos; notes; memory and its commands; read-only web research) with their
  limits, say what is switched off right now (memory, web research, web search without a contact, memories
  not shared with a remote model), and list what it cannot do (email, games, recipes, calendars, programs,
  files). They are saved to conversation history like other answers.

### Changed
- Python 3.12 or 3.13 is now required (`requires-python = ">=3.12,<3.14"`). 0.1.0 declared 3.11 to 3.13,
  but its pinned numpy 2.5.4 needs Python 3.12, so `constraints.txt` could not be installed on 3.11.
  Tested on Python 3.12.10; Python 3.13 has only passed dependency resolution, not a full runtime test.
- `chat.py`: what `run_chat` built and the way it handled a request moved into `ChatSession` (`reply`
  answers one message), used by both the command-line chat and the web UI. The command-line behaviour
  and output are unchanged.
- `constraints.txt`: seven new pins for the UI (streamlit 1.66.1, altair 6.3.0, itsdangerous 2.2.0,
  narwhals 2.27.1, pandas 3.1.0, pydeck 0.9.3, watchdog 6.0.0); the 149 existing pins are unchanged.

### Fixed
- Web UI: "Working on it" said "Thinking with the local model..." for every request, including `help`,
  commands and the fixed answers, which never call a model. It now says "Handling your request..." until a
  model is actually answering (`ChatSession.using_model`). Help and command replies were shown as code
  blocks that wrapped mid-column in the chat bubble; they are now Markdown (bold labels, lists, `name`:
  description), with nothing left out.
- The main assistant's prompt now tells the model to write only its reply to the user, never its reasoning
  or a description of the instructions, and to answer greetings and small talk briefly without tools; the
  "say you don't know it yet" rule now applies only to questions about the user. In the web UI,
  `qwen3.5:2b` had answered "hello" with its own reasoning about that rule. The prompt is about 500
  characters longer. Not yet checked with a live model.
- LiteLLM no longer tries to download its model price list from GitHub (`raw.githubusercontent.com`).
  It did this when first imported, which happened on every `ping` (for any provider, including the local
  one) and when a hosted provider's client was built; chat on the default local model did not load LiteLLM.
  The package now sets `LITELLM_LOCAL_MODEL_COST_MAP=True` during initialization, so LiteLLM uses the
  price list bundled with it. No provider, model, timeout or retry settings changed. (`ccfa064`)

### Testing
- Two offline regression tests (`tests/test_startup_network.py`) each run in a fresh Python process
  without the variable, with every name lookup and connection refused and recorded: importing the app and
  then LiteLLM (as `ping` does), and building a Groq client with a fake key. Both failed before the fix.
- Offline suite at `ccfa064`: 927 passed, 15 opt-in live tests skipped, with no non-local DNS lookups.
- `tests/test_ui.py` (23 tests): `ChatSession.reply` routes messages through the existing pipeline and turns
  failures into secret-free error replies; the chat thread reports progress, waits for a person's Yes/No
  and treats no answer as No; the launcher binds 127.0.0.1 with usage statistics off; the page (Streamlit
  AppTest, in-process, fake model) shows answers, errors without secrets, verification markers and doctor
  problems, keeps two browser sessions' conversations apart, and refuses a network address. The 8 page
  tests are skipped without the `ui` extra. `tests/conftest.py` now also stops the UI from loading the
  real `.env`.
- Offline suite with the UI: 950 passed, 15 opt-in live tests skipped, with no non-local DNS lookups.
- Five prompt-text tests in `tests/test_agent.py` (reply only to the user, no reasoning, short replies to
  small talk without tools, the narrowed "don't know" rule, rule order, the expected output). All five
  fail on the previous prompt.
- `tests/test_chat_route.py` (53 tests): the router on 38 example messages, the compact prompt and its
  context labels, the streaming request (local Ollama, no tools, `max_tokens` 300, reasoning off, no
  retries, the provider's time limit, never a remote provider), routing in `ChatSession` (fast route
  streams and saves history, tools and remote providers use the full agent, only the last 3 exchanges,
  invented links marked, safe errors, the command line prints only the final answer), and the UI worker
  and page showing the reply while it streams. With the router switched off, 7 of them fail.
- `tests/test_about.py` (109 tests): which questions get the fixed answers, including the four main questions
  in 10 case and punctuation variants each, and requests that only contain them; the answers name Personal Agent,
  make no model call, are saved to history, match the real tool set and commands, mention games, email,
  recipes and calendars only as things it cannot do, never claim a search, and reflect what is switched off;
  research, to-do, note and memory requests keep their routes; the compact prompt's capability contract; and
  the page showing the answers. With the fixed answers switched off in `ChatSession`, 13 of them fail.
- Offline suite with the fixed answers: 1121 passed, 15 opt-in live tests skipped, with no non-local DNS lookups.

## 0.1.0 (2026-10-23)

The first release of Personal Agent: a local-first assistant built on CrewAI, developed between
2026-10-21 and 2026-10-23. This entry describes the code tagged `v0.1.0`.

### Implemented

**Models and providers**
- Local chat through Ollama by default (`qwen3.5:2b`), with reasoning turned off so the small model answers.
- Optional free hosted models: Groq and OpenRouter (`:free` models only). Paid providers are refused unless
  `allow_paid = true`, and the chat never switches provider on its own.
- `max_retries = 0` and a 120-second limit per call on the local model; `ping` sends exactly one request.
- Remote models get no saved memories or earlier conversations unless `share_with_remote = true`.

**To-dos and notes**
- Allowlisted tools only: add, list, complete and delete to-dos (SQLite); create, read and list Markdown notes
  in `workspace/notes` (never overwritten, never outside that folder). No shell or general file access.
- Deleting asks the person to type `yes`; a model can never confirm.

**Memory**
- Saved facts in a SQLite backup (the source of truth) plus a CrewAI Memory semantic index with local
  embeddings (`mxbai-embed-large`), rebuildable with `memory reindex`. CrewAI is not allowed to merge or
  delete facts by itself.
- "Remember that ..." saves directly; simple questions about saved facts are answered from them with no
  model call; the model is told not to guess personal details that are not saved.
- Forget and update ask for confirmation. Conversation history is kept (`clear history` asks first).
- Chat commands: `memory status`, `memory backup`, `memory backups`, `memory restore NAME`,
  `memory reindex`, `clear history`.

**Web research**
- Read-only `search_web` (Wikipedia by default, Marginalia optional) and `fetch_webpage`: GET only, public
  addresses only (SSRF checks, the checked IP is pinned, redirects re-checked), size and time limits,
  `robots.txt` respected. Page text is wrapped as untrusted data.
- Obvious research requests go to a separate two-tool research agent with no memory or history.
- Page extraction drops menus, sidebars, link lists, `[edit]` labels and footnote markers, then selects
  the introduction plus the passages relevant to the request from the whole page (3,000-character budget).
- On the local model: 3 search results, 1 page read and a 250-token answer per research request.

**Citation and quotation checks**
- Links the tools did not return are marked `[unverified link]` (Markdown links, URLs with parentheses,
  queries, fragments and any letter case are handled). Answers list "Sources checked".
- Quotations are compared with the retrieved text and marked `[unverified quote]`,
  `[quote not on the cited page]`, `[quote only in a search snippet]` or `[quote not checked]`. A quote's
  source is never guessed. Quoting the user's own request, notes or memories is not flagged, unless a link
  directly after the quote presents it as a page's words.

**Diagnostics**
- `python -m personal_agent doctor` reports the providers (keys only as set or missing), the local assistant
  (Ollama reachable, chat model pulled), memory search (embedding model) and web research (contact set or
  missing). Keys and the contact are never printed. Exit code 0 when everything required is ready (a missing
  web contact is a warning), 1 when Ollama, the chat model or the embedding model is missing, 2 for an
  invalid configuration.

**Testing**
- An offline test suite (925 passed, 15 opt-in live tests skipped, at commit `d538bbc`) that blocks every
  network connection, never loads the real `.env`, and checks that the real `workspace/`, `.env` and
  `config/providers.toml` are unchanged; end-to-end acceptance tests run the real chat, CrewAI crew, tools and
  stores with a scripted model.
- Opt-in live tests: `RUN_LIVE=1` (local Ollama) and `RUN_LIVE_WEB=1` (real read-only web requests).
- Fresh install verified at commit `d538bbc`: a new Python 3.12.10 environment, the documented
  `pip install -c constraints.txt -e ".[dev]"` with no cached packages, all 149 pinned packages installed
  without conflicts; `--help`, `doctor` and the offline suite passed in it. Ollama and the models were not part
  of that check: the CLI ran with the network blocked, so `doctor` reported Ollama as unreachable (exit code 1),
  as documented.

**Setup**
- README with setup, usage, configuration, data and backup, troubleshooting and limitations;
  `constraints.txt` with the exact tested package versions; Python 3.11 to 3.13 (tested on 3.12.10).

**License**
- MIT License (`LICENSE`), also declared in the package metadata (`license = "MIT"` in `pyproject.toml`).

### Model choice

- `qwen3.5:2b` stays the default chat model.
- `qwen3.5:4b` is an optional alternative for better research answers. It is larger (about 3.1 GB against
  about 2.5 GB) and slower; web research was validated live with it. Switch by changing `model` under
  `[providers.ollama-local]` in `config/providers.toml`.

### Known limitations

- Local web research is slow on a CPU: one live request with `qwen3.5:4b` took 168 seconds, with the answer
  call at 84 of its 120 seconds. Research was not validated live with the default `qwen3.5:2b`.
- A small model can pick a weak search query or page (in the last live run it searched for the instruction
  words too) and can quote text that is not on the page; the quotation markers flag those, but claims made
  without quotation marks are not checked word for word.
- The quotation check ignores single-quoted text, can flag a quoted page title or HTML/Markdown title
  attribute, and treats an opening quotation mark right after a digit as an inch mark.
- Links written as `www.example.org` or `//example.org` are not checked.
- To-dos and notes cannot be edited in place; notes cannot be deleted from the chat.
- `memory backup` covers memory only; to-dos and notes are backed up by copying `workspace/`.
- Setup instructions cover Windows PowerShell only; the pinned versions were tested on Windows 11 with
  Python 3.12.10. The build tool (`setuptools`, version 77 or later) is not pinned.
