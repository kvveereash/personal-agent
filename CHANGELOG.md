# Changelog

## 0.1.1 (Unreleased)

Changes since `v0.1.0`. Not released yet: `v0.1.0` is still the latest release.

### Fixed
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
