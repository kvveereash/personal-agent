# Personal Agent

A local-first personal assistant built on CrewAI. It keeps your to-dos, notes and memories on your own
computer, and it can research public web pages read-only. By default it runs entirely on a local model
through [Ollama](https://ollama.com); free hosted models (Groq, OpenRouter `:free`) are optional, and
paid providers are blocked.

## Requirements

- Windows with PowerShell (the commands below are for Windows; tested on Windows 11).
- Python 3.12 or 3.13. Tested on Python 3.12.10; Python 3.13 has only passed dependency resolution, not a
  full runtime test. (Python 3.11 cannot install the pinned versions: numpy 2.5.4 needs 3.12.)
- [Ollama](https://ollama.com/download), running on this computer.
- Room for the model in RAM: `qwen3.5:2b` (the default) is about 2.5 GB and `qwen3.5:4b` about 3.1 GB,
  plus `mxbai-embed-large` (about 0.6 GB) for memory search.

## Setup

1. Install Ollama from <https://ollama.com/download>, start it (the Ollama app, or `ollama serve`), then
   download the models:

   ```powershell
   ollama pull qwen3.5:2b          # the default chat model
   ollama pull mxbai-embed-large   # embeddings for semantic memory search
   ollama pull qwen3.5:4b          # optional: the model web research was tested with (see below)
   ```

   `ollama list` shows what is pulled. Models are never downloaded automatically.

2. Create a virtual environment and install the exact tested versions:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -c constraints.txt -e ".[dev]"
   .\.venv\Scripts\crewai.exe traces disable   # once per machine: decline CrewAI's first-run trace upload
   ```

   `constraints.txt` pins every package to the version the test suite passed with. For the optional web UI,
   install the `ui` extra as well (with the virtual environment's Python, as above):

   ```powershell
   python -m pip install -c constraints.txt -e ".[dev,ui]"
   ```

   Always run Personal Agent with the virtual environment's Python (`.\.venv\Scripts\python.exe`). A plain
   `python` may be another Python installation without Personal Agent, which fails with
   `No module named personal_agent`.

3. Optional settings go in `.env` (copy `.env.example`; `.env` is git-ignored and never committed):
   - `PERSONAL_AGENT_WEB_CONTACT`: an email or URL, required for web search (Wikipedia asks every client
     for contact details). You can also set it for your Windows user instead of in `.env`:
     `setx PERSONAL_AGENT_WEB_CONTACT "you@example.com"`, then open a new terminal.
   - `GROQ_API_KEY`, `OPENROUTER_API_KEY`: only for the optional free hosted models.
   - `AGENT_PROVIDER`: use a different provider from `config/providers.toml` by default.

   The local model needs no keys. Keys and the contact are never printed or logged.

4. Check the setup (no remote model is called):

   ```powershell
   .\.venv\Scripts\python.exe -m personal_agent doctor
   ```

## Usage

```powershell
.\.venv\Scripts\python.exe -m personal_agent                               # chat with the local model
.\.venv\Scripts\python.exe -m personal_agent chat --provider groq          # chat on Groq (uses free quota)
.\.venv\Scripts\python.exe -m personal_agent ping --provider ollama-local  # one tiny request to the local model
.\.venv\Scripts\python.exe -m personal_agent ping                          # one request to the active provider
```

In the chat, type a request and press Enter. Type `help` for examples and commands, `exit` or `quit` to leave.

On the local model, small talk and general questions ("hi", "who are you?", "what is a black hole?") take a
fast route: a short prompt without the tool definitions, so the model starts writing after a few seconds
instead of reading for about 40. That route cannot use tools: anything that mentions your to-dos, notes,
memories or yourself, or current or online information, goes to the full agent as before. The web UI shows
the fast route's reply as it is written.

"Who are you?" and "What can you do?" (and close variants) get a fixed answer, with no model call, that
lists only what Personal Agent implements and says what is switched off (for example web search without a
contact).

### To-dos and notes

- `add "buy milk" to my to-dos`, `show my to-dos`, `complete #1`, `delete #1`.
- `save a note called ideas: ...`, `read note ideas`, and listing your notes. Notes are Markdown files;
  an existing note is never overwritten.
- Deleting asks you first: only typing `yes` (or `y`) deletes. The model can never confirm for you.

### Memory

- `remember that I prefer tea` saves a fact directly (no model call).
- Simple questions about yourself (`what do I prefer to drink?`, `what do you remember about me?`) are
  answered from your saved facts, with nothing added. If nothing relevant is saved, the model is told not to guess.
- `forget memory #2` and changing a memory ask you to type `yes` first.
- Recent conversation is kept so follow-up questions work.
- Remote models (Groq, OpenRouter) get no saved memories or earlier conversations unless you set
  `share_with_remote = true` under `[memory]` in `config/providers.toml`.

Chat commands, handled by code and never sent to a model:

| Command | What it does |
|---|---|
| `memory status` | where memory is stored and whether semantic search is on |
| `memory backup` | save a copy of `memory_backup.db` in `workspace/backups` |
| `memory backups` | list saved copies |
| `memory restore NAME` | restore a saved copy (asks first; forgotten facts stay forgotten) |
| `memory reindex` | rebuild the semantic index from the backup |
| `clear history` | delete saved conversation history (asks first) |

### Web research

Requests that start with `research ...`, `search the web ...`, `web search ...`, `look ... up online`,
`find online ...` or `browse the web ...` (one line, and not about your own notes, to-dos or memories)
go to a small research agent that only has two tools: a search (Wikipedia by default) and a page
reader. It gets no memories or conversation history. Other requests can also use these two tools.

- Read-only: only GET requests to public addresses; `robots.txt` is respected; page text is treated
  as untrusted data, never as instructions.
- Search needs `PERSONAL_AGENT_WEB_CONTACT` (or `contact` under `[web]` in `config/providers.toml`).
- On the local model a research request sees 3 search results, reads 1 page, and its answer is limited
  to 250 tokens. The page reader gives the model the page's introduction plus the passages most relevant
  to your request (up to 3,000 characters).
- Answers end with "Sources checked". Links the tools never returned are marked `[unverified link]`.
  Quotations are compared with the retrieved text and marked when they fail: `[unverified quote]`,
  `[quote not on the cited page]`, `[quote only in a search snippet]` or `[quote not checked]`.

### Web UI (optional)

A local web page for the same chat. It needs the `ui` extra (see Setup); then:

```powershell
.\.venv\Scripts\python.exe -m personal_agent ui              # or: ui --port 8600
```

Open <http://127.0.0.1:8501> in your browser. **To stop it, press Ctrl+C in that terminal**; closing the
browser tab does not stop it.

- Every message goes through the same code as the command-line chat: commands such as `help` and
  `memory status`, to-dos, notes, memory, and web research with its "Sources checked" list. Verification
  markers are summarised under the answer.
- While a request runs, the page shows how long it has taken and what it is doing (for example the web
  search it ran); the input is disabled until the answer arrives. Each model call keeps its 120-second limit.
- Deleting, forgetting, restoring and clearing history ask you in the page (Yes / No). Nothing changes unless
  you click Yes; no answer within 5 minutes counts as No. The model can never confirm.
- The sidebar shows whether the local model is ready (the `doctor` checks, without keys or your contact).
- The page listens on 127.0.0.1 only, so it is not reachable from other computers, and refuses to run if
  Streamlit was started on a network address. Streamlit's usage statistics are turned off.
- Each browser tab is its own chat: the conversation on screen is not shared between tabs. Saved memories
  and conversation history are shared, as they are between command-line sessions.
- Use either the web UI or the command-line chat at a time: the same `workspace/` used by both at once is
  not tested.

## Configuration

`config/providers.toml` holds every setting, with comments: the providers and models (`active`,
`fallback`, `allow_paid = false`), `[memory]` and `[web]`. The default chat model is `qwen3.5:2b`.
`qwen3.5:4b` is an optional alternative for research quality (web research was validated live only with
it); it needs more memory and answers more slowly. To use it, change `model` under
`[providers.ollama-local]`. Each model call has a 120-second limit (`timeout_s`) and is never retried
on the local model (`max_retries = 0`).

## Your data

Everything is stored locally in `workspace/` (git-ignored):

| Path | Contents |
|---|---|
| `workspace/todos.db` | to-dos (SQLite) |
| `workspace/notes/` | notes (Markdown files) |
| `workspace/memory_backup.db` | saved facts and conversation history; the source of truth for memory |
| `workspace/crewai_memory/` | semantic search index, rebuilt from the backup by `memory reindex` |
| `workspace/backups/` | copies made by `memory backup` |

`memory backup` covers memory only. To back up everything, copy the whole `workspace/` folder while the
chat is closed.

## Troubleshooting

| Message | What to do |
|---|---|
| `Ollama is not reachable at http://localhost:11434. Start it with: ollama serve` | Start the Ollama app or run `ollama serve`. |
| `Model '...' is not pulled. Run: ollama pull ...` | Run the `ollama pull` command it shows. |
| `Memory: on - semantic search OFF: ...` | Usually the embedding model is missing: `ollama pull mxbai-embed-large`. Memory still works, with keyword search. |
| `warning> Memory disabled: ...` | `workspace/memory_backup.db` could not be opened; the chat works without memory (and without the memory commands). With the chat closed, keep the damaged file aside and copy one from `workspace/backups/` in its place. |
| `Web research: fetch_webpage on; search_web (wikipedia) OFF - ...` | Set `PERSONAL_AGENT_WEB_CONTACT` (see Setup). |
| `error> ollama-local: no answer within 120s ...` | The model was too slow; see Known limitations. |
| `Config error: ...` | `config/providers.toml` has an invalid value; the message names it. |
| `Unknown provider '...'` | Use a provider name from `config/providers.toml`. |
| `No module named personal_agent` | Use the virtual environment's Python: `.\.venv\Scripts\python.exe -m personal_agent`. |
| `The web UI needs Streamlit` | Install the `ui` extra: `python -m pip install -c constraints.txt -e ".[dev,ui]"`. |

`python -m personal_agent doctor` shows the active provider, whether paid providers are blocked and
whether each provider's key is set (never the key itself). It then checks, in three parts: the local
assistant (required: Ollama reachable, chat model pulled), memory search (required: the embedding model;
until it is pulled, memory falls back to keyword search) and web research (optional: the contact Wikipedia
search needs, reported as set or missing, never shown). It ends with a result line and exits with code 0
when everything required is ready (a missing web contact is only a warning), 1 when something required is
missing, and 2 when `config/providers.toml` is invalid.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest      # offline suite
```

The offline suite never touches the network (every connection is blocked), never loads your real `.env`,
and checks that your real `workspace/`, `.env` and `config/providers.toml` are unchanged afterwards. The web
UI's page tests run in-process (no server) and need the `ui` extra; without it they are skipped.

Live tests are opt-in:

```powershell
$env:RUN_LIVE="1"; .\.venv\Scripts\python.exe -m pytest -m live          # calls the local Ollama models
$env:RUN_LIVE_WEB="1"; $env:PERSONAL_AGENT_WEB_CONTACT="you@example.com"
.\.venv\Scripts\python.exe -m pytest tests/test_web_live.py -v            # a few real read-only web requests
```

## Known limitations

- Web research on a CPU is slow: a research request takes about three minutes with `qwen3.5:4b`, and the
  answer call can come close to the 120-second limit. Research was tested live with `qwen3.5:4b`, not with
  the default `qwen3.5:2b`.
- A small local model can still choose a weak search query or page, or put words in quotation marks that
  are not on the page; the quotation markers flag those, but claims written without quotation marks are
  not checked word for word.
- The quotation check does not check single-quoted text, and can flag a quotation of a page title, of
  your own words when a link directly follows it, or of text the assistant did not read in that request.
  Links written as `www.example.org` (without `https://`) are not checked.
- To-dos and notes cannot be edited in place, and notes cannot be deleted from the chat.
- The setup commands are for Windows PowerShell only.

## Layout

```
config/providers.toml          providers, models, [memory] and [web] settings
constraints.txt                exact package versions of the tested environment
src/personal_agent/
  __main__.py                  command line: chat, doctor, ping, ui
  config.py                    loads and validates the config (paid block, limits)
  llm.py                       the only place that builds model clients
  agent.py                     the assistant and the research agent (CrewAI)
  chat.py                      ChatSession (one chat), chat loop, routing, confirmations, memory commands
  routing.py                   which requests may take the fast chat route (no tools)
  about.py                     the fixed "who are you?" / "what can you do?" answers
  tools.py                     the allowlisted tools
  todos.py, notes.py           to-do database and notes folder
  memory.py, memory_service.py, semantic.py, memory_answers.py   memory
  web.py, search.py, research.py   read-only web client, search, evidence selection, citation checks
  doctor.py                    the setup report
  ui/                          optional web UI: app.py (Streamlit page), worker.py (chat thread), launch.py
tests/                         offline tests (and opt-in live tests)
```

## License

Personal Agent is licensed under the MIT License. See [LICENSE](LICENSE).
