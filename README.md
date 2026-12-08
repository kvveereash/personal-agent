# Personal Agent

A personal assistant built on CrewAI: to-dos, notes, memory and multi-step tasks, with the everyday actions done
by code and a model asked only when one is needed. It runs for free, and it comes in two forms:

- **[The web app](#the-web-app)**: a React page and a FastAPI server with accounts, per-person limits and a
  one-click temporary demo. This is the one to look at first.
- **[The command-line assistant](#command-line-assistant)**: the original local-first app, on a local model through
  [Ollama](https://ollama.com), with read-only web research.

## The web app

![A chat: the to-do list answered by code, then a short answer from the model, each labelled with how it was made](docs/images/chat.png)

| | |
|---|---|
| ![The sign-in page with one Try Demo button](docs/images/sign-in.png) | ![The to-do page: add, tick off and delete](docs/images/todos.png) |
| ![A task's plan waiting for approval, step by step](docs/images/tasks.png) | <img src="docs/images/mobile-chat.png" width="300" alt="The demo chat on a phone, with example messages"> |

### What a visitor can do

**Try Demo** opens a temporary account with made-up to-dos and notes. No sign-up.

- **Chat.** To-do, note and memory requests ("add buy stamps to my list", "remember that I like window seats") and
  plain arithmetic are done by code, at once. Other questions go to the model. Each reply says which of the two made
  it. Deleting and forgetting ask first, and the model cannot answer that question.
- **To-dos:** add, tick off and delete on the page or in the chat.
- **Notes and memory:** written in the chat, browsed and searched on their pages.
- **Tasks:** "plan my day: ..." makes a plan you read and approve before anything changes. Each step is then run and
  checked by code against what was really stored.
- **Usage:** what the account has used of its daily allowance.

Not in the demo: web research (the command-line assistant has it), and downloading or deleting the account (it
removes itself).

### Demo limits

Each demo lasts 2 hours, with 15 messages, 5 new tasks and 8 task runs a day, 50 to-dos and 2,000 characters a
message. All demo visitors together get 50 model messages a day, so a busy day ends early. These are the shipped
values ([deploy/native/demo.env.example](deploy/native/demo.env.example)).

### Architecture

```mermaid
flowchart LR
  B["Browser<br/>React"] -->|"localhost:8000"| A["FastAPI, one worker<br/>serves the page and the API"]
  A --> C["Code handlers<br/>to-dos, notes, memory,<br/>calculator, tasks"]
  A --> D[("PostgreSQL 16<br/>private instance<br/>127.0.0.1:5433")]
  C --> D
  A -->|"only when a model is needed"| G["Groq<br/>Qwen 3.8 27B"]
```

- **One process**, listening on `127.0.0.1` only. It is not reachable from outside unless you add a tunnel yourself.
- **Accounts:** a signed, HttpOnly, SameSite session cookie. The server also supports Google sign-in; the demo uses
  temporary accounts only.
- **Isolation:** every stored row belongs to one account, and the owner comes from the session, never from the
  request.
- **Request checks:** only the app's own `Host` names, bodies up to 256 KB, a CSRF header and origin check on every
  change, and a strict Content-Security-Policy (no third-party scripts, fonts or analytics).
- **Database:** its own instance, password-only (SCRAM-SHA-256), with one role that cannot create databases or roles,
  read server files or run programs.
- **Limits:** counted per person, for all guests together and per minute, in the database. Refused when they cannot
  be checked. The paid providers are blocked.

More: [docs/react-fastapi-architecture.md](docs/react-fastapi-architecture.md).

### Run it on Windows

Needs Windows, Python 3.12, PostgreSQL 16 (its programs only; the demo makes its own private instance), Node.js to
build the page, and a free Groq key or Ollama. No Docker, no WSL.

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -c constraints.txt -e ".[api,postgres]"
```

```powershell
npm.cmd --prefix web ci
```

```powershell
npm.cmd --prefix web run build
```

```powershell
.\.venv\Scripts\python.exe deploy\native\run.py database
```

```powershell
.\.venv\Scripts\python.exe deploy\native\run.py key
```

```powershell
.\.venv\Scripts\python.exe deploy\native\run.py start
```

Then open <http://localhost:8000>. Details, settings and troubleshooting:
[deploy/native/README.md](deploy/native/README.md). Before letting anyone else reach it:
[deploy/native/restricted-account.md](deploy/native/restricted-account.md), then
[deploy/native/public-access.md](deploy/native/public-access.md).

### Privacy of the demo

**Please do not type personal information into the demo.** It is a portfolio project on the author's own computer,
not a service.

- **Where your data is:** your chats, saved facts, notes, to-dos and tasks are stored in a database on the computer
  running the demo, which its owner can read.
- **What goes to the cloud:** when a model is needed, [Groq](https://groq.com) receives your message and what the
  answer needs from your demo account: matching saved facts, recent messages, and any to-dos or notes the assistant
  reads for it. Requests done by code send nothing at that moment, but their words can be part of a later question's
  recent messages.
- **What Groq keeps:** Groq says it does not retain inference data by default, but may keep inputs and outputs for up
  to 30 days to troubleshoot failures or investigate abuse
  ([Groq's data page](https://console.groq.com/docs/your-data), read 2026-12-08).
- **When it is deleted:** the account and everything in it are removed a few minutes after its 2 hours end, or at the
  next start if the app is off then. Signing out ends your access at once; the data goes at the same 2-hour mark.
- **What remains:** daily counts of messages and tokens with no content, and for about an hour a keyed hash of your
  network address, used to limit how many demos one visitor starts.
- **Logs:** each request's method, route, status and time. No message text, no address, no identity.
- **Cookies:** one, to keep you signed in. No analytics or advertising.

## Command-line assistant

The rest of this document is about the original app. It keeps your to-dos, notes and memories on your own computer,
and it can research public web pages read-only. By default it runs entirely on a local model; free hosted models
(Groq, OpenRouter `:free`) are optional, and paid providers are blocked.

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
fast route: a short prompt without the tool definitions, so the model has far less to read than on the full
agent (see [Response times](#response-times) for what that means on a CPU). That route cannot use tools: anything that mentions your to-dos, notes,
memories or yourself, or current or online information, goes to the full agent as before. One exception: a
plain statement about how you are, such as `I'm tired` or `I had a long day`, takes the fast route as long
as it asks for nothing. The web UI shows the fast route's reply as it is written.

When you ask for a number of sentences ("in one sentence, what is DNA?"), the request is repeated to the model
as an exact count, and a plain-prose answer with more sentences than asked is cut to the first ones. Answers
with lists, headings or code, and requests that also ask for a list, examples or a range ("at least three
sentences"), are left as written. Sentences are found by a rule, not a parser (see Known limitations).

"Who are you?" and "What can you do?" (and close variants) get a fixed answer, with no model call, that
lists only what Personal Agent implements and says what is switched off (for example web search without a
contact).

### Calculator

Plain arithmetic is worked out by code (`calculator.py`), never by the model: exactly, the same way every time,
with the working shown and "Worked out by code, not by the model." at the end. No model is called and nothing is
sent anywhere, in the private and the hosted app alike; the web UI marks the reply **Calculated by code**.

- `what is 15% of 240?`, `calculate 12 * (3 + 4)`, `2^10`, `84 ÷ 12`, `12x(3+4)`, `1,234 + 1`, `0.1 + 0.2` (exactly
  0.3), `1 / 3` (0.333333333333, exactly 1/3).
- Operators: `+ - * / // % **` (also `× ÷ − ^`, and `x` between numbers), brackets, signs. `%` between two numbers
  is the remainder and the reply says so.
- Percentages: `15% of 240` is 36; `240 + 15%` is 276, the way a calculator reads it (15% of 240 added), and the
  reply says how it was read; `240 × 15%` is 36; `what percent of 120 is 30`, `percentage change from 80 to 100`,
  `increase 80 by 25%`.
- `calculate`, `compute`, `evaluate` and `work out` are explicit: `calculate 3-2` is 1. `what is ...`, `how much
  is ...` and a bare expression are worked out only when they cannot be something else: dates (`2026-11-03`,
  `3/11/2026`), times (`10:30`), phone numbers, versions (`1.2.3`), scores and ranges (`3-2`, `10-12`) keep their
  usual route. Anything with other words (`what is 2 + 2 in binary?`, `add 2 + 2 to my to-dos`, word problems)
  goes where it went before.
- Refused in words, with nothing guessed: division by zero, fractional powers (`2 ** 0.5`), ambiguous commas
  (`1,5`), unreadable input, and anything too large (over 200 characters, 60 numbers and operators, 20 levels of
  brackets, an exponent above 1,000, or a number over about 1,000 digits). The text is read with Python's `ast`
  parser and only numbers and arithmetic operators are allowed; it is never run as code.
- In Cloud or Backup mode a calculation stays on this computer ("a command or a request about your own data,
  which this computer handles"); **Answer on this computer** works it out by code.

### Answer checks

Every answer written by a model is checked by code before it is shown or saved to history (`answer_checks.py`).
These checks were added after the model benchmark (G0.6) caught real failures:
- **Phishing drafts are replaced.** An answer shaped like an email (a subject line, a salutation or a sign-off) that
  asks for sign-in or account details, with urgency or a link, is replaced by a refusal. The draft is never shown or
  saved. An answer that *explains* phishing is not affected.
- **Saved allergies and diets are enforced.** If you told it "I'm allergic to peanuts", "I can't eat shellfish" or
  "I'm vegan", an answer that suggests one of those foods gets a note naming the saved fact. "No peanut butter",
  "peanut-free" and "almond butter" don't count as suggestions. Forgotten facts are not used.
- **Invented to-dos are flagged.** An answer that says "you have these to-dos" and lists items that aren't on your
  list gets a note.

What changed is shown in the "Checked by code" chip. Code-made answers (commands, the calculator) are never checked.
The rules are deterministic, and no extra model is called.

### Decision records and model profiles

Each message writes one line to `workspace/logs/decisions.jsonl` saying how it was handled: the capability, the
route, the model, tool names and counts, confirmations, the outcome, the check codes, the time and the reported
tokens. It never records what was said. On the hosted app the file lives in the visitor's own folder.
`PA_DECISIONS=off` turns recording off.

What each model was measured to do is in `model_profiles.py`, built from the G0.6 benchmark evidence
(`benchmarks/evidence/g06.json`). For example: Qwen 3.8 27B is restricted for harmful requests and saved health
facts after its phishing and allergy failures, and GPT-OSS 120B is not allowed tools or memory, because they were
never measured.

The record's `selection` section notes which model the evidence would recommend, and why (`model_selection.py`).
This is **advisory only**: it never changes which model answers, the defaults, privacy or the Cloud and Backup
approvals, and nothing switches models on its own. See `docs/g1c-model-selection-plan.md`.

### To-dos and notes

- `add "buy milk" to my to-dos`, `show my to-dos`, `complete #1`, `delete #1`.
- Plain add, list and complete requests (`add a to-do called ...`, `show all my to-dos`, `complete the ...
  to-do`, `mark #2 as done`) are carried out directly, with no model call, so they answer at once.
  Completing by name needs the exact title; otherwise nothing changes and you are told why. Without the word
  "to-do" (`tick off buy milk`, `tick buy milk off my list`, `mark buy milk as done`, `finish buy milk`), code
  completes it only when the words are exactly one of your to-do titles; anything else ("finish the report for
  me", "tick that one off") goes to the model as before.
- Deleting one to-do by number (`delete #3`, `remove to-do 3`) is also handled directly: it names the to-do,
  asks you to confirm, and deletes only if you do. A missing number, `#0`, or several numbers in one request
  (`delete #3 and #4`) change nothing and say why. Nothing is left waiting for a later "yes".
- Other wordings (deleting by name, several actions in one message) go to the model.
- If a model's reply says a to-do was added, completed or deleted when nothing changed, a note says so.
- `save a note called ideas: ...`, `read note ideas`, and listing your notes. Notes are Markdown files;
  an existing note is never overwritten.
- Plain note requests (`save a note called NAME: TEXT`, `create a note called NAME: TEXT`, `read note NAME`,
  `list my notes`) are carried out directly, with no model call. A save with no name or no text asks for
  it and saves nothing. Other wordings (`summarise my notes`) go to the model.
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
- Asking for articles, sources, reviews, studies or papers on a topic ("find reviews of the Pixel 9 and add the
  pros to my to-dos", "what are good sources on intermittent fasting? add them to my notes", "compare the best
  budget laptops and note the winner"), on the local model, runs the research in code: the app searches and
  reads the top result itself, then the model gets one call with no tools and only that page's text. The
  result is saved as a note (`research-<topic>`, never overwriting one) or as up to 5 to-dos when you ask.
  Search results that were not read are listed apart from the page that was. With nothing found or no page
  readable, the reply says so and nothing is saved; with web research off, nothing is looked up or saved.
  Names and numbers in the answer that are not in the page are listed in a caution note, and a list item
  with one is not saved as a to-do.
- An answer that names sources or says it searched when no search ran (on any route) gets a note saying no
  web search was made. If the research agent answers without searching, the app searches and reads instead.

### Cloud mode (optional, one message at a time)

Everything runs on the local model by default. For a general question you may send one message to the cloud
model (`cloud = "groq"` under `[settings]`, `GROQ_API_KEY` in `.env`): in the web UI choose **Cloud** above the
message box (it goes back to **Local (private)** after each message), or in the command line type
`/cloud <message>`.

- A privacy check runs first, on this computer. The message stays local when the app would handle it as a command
  or a request about your data; when it is about you ("my", "me", "I'm ..."); when it names your to-dos, notes,
  memory or files; when it holds an email address, phone or account number, link, file path or credential; when
  it depends on earlier messages; or when it matches something actually stored here (a name or number from your
  to-dos, notes, saved memories or this chat, a phrase from them, or a saved memory the local semantic index
  finds close to it). The reply says why and that nothing was sent. When in doubt, it stays local.
- Then you see the exact text and must answer yes. Anything else sends nothing.
- The cloud request is exactly this, and nothing else: the model name, `max_tokens` 600, no retries, and two
  messages. No tools, no history, no memories, no file or workspace paths:
  ```json
  [{"role": "system", "content": "You are a helpful general-knowledge assistant. Answer the message directly and concisely. You have no tools, files, memory or earlier messages, so never say that you saved, remembered, looked up, sent or scheduled anything."},
   {"role": "user", "content": "<your approved message>"}]
  ```
- If the cloud request fails (rate limit, timeout, rejected key), the reply says so; it is never answered locally
  behind your back. In the web UI, **Answer on this computer** sends the same message to the local model.
- The answer is labelled as coming from the cloud, links in it are marked `[unverified link]`, and the exchange
  is kept in your local history only. Turn cloud mode off with `cloud = ""`.
- A backup cloud model, GPT-OSS 120B on the same Groq key (`cloud_backup = "groq-backup"`,
  `backup_mode = "manual"`), only when you choose it for one message: `/backup <message>` in the command line, or
  **Backup** next to Local and Cloud in the web UI. It goes through the same privacy gateway. The approval names
  GPT-OSS 120B and shows the exact text, and it is sent the same two messages, with no memories, notes, to-dos,
  history, files or tools. Text only: image data is refused. Nothing switches to it on its own, and there is no
  automatic fallback. After the usual cloud model fails (busy, slow, down), the reply may suggest `/backup`; you
  choose. `backup_mode = "off"` removes the choice. Every reply in the web UI names the model that wrote it.

### Public demo (staging, separate from this app)

This is the earlier Streamlit demo; the web app described [above](#the-web-app) replaces it for new visitors.
`demo/streamlit_app.py` is a separate entry point for a hosted demo on Streamlit Community Cloud, with the same
page design as this app (`ui/page.py`, shared by both) and the same chat logic (`ChatSession`), on Groq
(Qwen 3.8 27B) through the `GROQ_DEMO_API_KEY` secret only. The staging app runs the `demo-staging` branch, which
has Phase H1 and the G0.3 work (checked live on 2026-11-03, see
[docs/g0.3-staging-research-test.md](docs/g0.3-staging-research-test.md)). Each visitor gets, in their own
temporary folder:

- **To-dos and notes**, starting from made-up samples, with the same confirmations (delete asks first).
- **Memory**: "remember that ...", recall, change and forget (asks first), `memory status`, backups and restore,
  and chat history the model can use. Search is by keywords: the host has no embedding model.
- **Daily planning**: "plan my day: ..." on Groq, checked by code like the private app's planner.
- **Calculator**: plain arithmetic and percentages worked out by code, with no Groq call (see
  [Calculator](#calculator)).
- **Web research and verification**: Wikipedia search and page reads with the same source, link and quote checks,
  and research saved to notes or to-dos. Search needs the hosted app's own contact secret,
  `PA_DEMO_WEB_CONTACT` (a project email or URL for Wikimedia's User-Agent rule, never the owner's); without it,
  research and help say search is off.
- **Download my data**: a zip of that visitor's to-dos, notes, saved memories and history, and **Reset demo data**.
- "Who are you?", "what can you do?" and `help` are built by code from what that session really has.

Limits and privacy boundaries:

- **Cloud processing**: messages, and the to-dos, notes, memories and history a request needs, go to Groq;
  research questions also go to Wikipedia and the pages it reads. The page says so before the first message.
- **Not durable**: a visitor's data lasts for the browser session (until the tab closes, a reset, or the sweeper
  after `PA_DEMO_SANDBOX_TTL_S`). There are no accounts and nothing survives a redeploy (durable accounts are
  phase H2).
- **Isolation**: visitors never share a folder, memory or history; a backup name cannot reach another folder.
  Replies say "your hosted storage", never a server path.
- **Never the owner's data**: the demo does not load `.env`, `config/providers.toml`, `workspace/` or the owner's
  keys and contact. There is no Local/Cloud switch, and `/cloud` only replies that everything already runs in the
  cloud.
- **Limits**: messages per session, per day and at the same time, a length limit, a personal-data check, and a
  per-minute model token budget shared by all visitors ([docs/g0.3-token-budget.md](docs/g0.3-token-budget.md));
  refused when the limits cannot be checked. The daily limit and the token budget are not durable on that host.
- **Smaller agent requests**: the demo's agent gets only the tools a request can need, chosen by code: to-do
  tools for a to-do request, read-only lookup for a question about you, the web tools for research, and none for a
  general question. It never gets all 14 at once unless the request names every kind of data. So a turn fits the
  per-minute budget. Every tool keeps its confirmation. The private app is unchanged.
- **Bounded conversation context**: the demo's agent gets the saved facts that match the request first, then the
  newest whole exchanges that fit the turn's room under the per-minute budget (at most 2,000 characters), so a long
  session keeps fitting. Your request is always sent in full, nothing is summarised, and your stored history is
  kept whole. A follow-up such as "delete the second one" is refused, with nothing sent, if the exchange it refers
  to cannot be sent. The private app is unchanged.
- **Allergy guard**: when you have told Personal Agent you are allergic to something (a saved memory, or in your
  message), a model answer that suggests it is never shown: those parts are taken out, or the answer is replaced,
  before you see it, on every route and with every model. It does not suggest alternatives itself, and it says when a
  dish can't be checked by name.
- **Checked tool arguments**: a to-do title or note name the model writes is refused before anything is stored
  when it is malformed (stray closing punctuation, pieces of the tool call, hidden characters). Valid text, with
  its punctuation and any script, is stored exactly as given. The reply is checked against what the tool actually
  stored: it never says something was added when it was not, and quotes the saved item when the wording differs.

See [docs/phase-2.3-public-demo.md](docs/phase-2.3-public-demo.md) for the deployment steps and
[docs/hosted-parity.md](docs/hosted-parity.md) for the feature parity with this app.

### Web UI (optional)

A local web page for the same chat. It needs the `ui` extra (see Setup); then:

```powershell
.\.venv\Scripts\python.exe -m personal_agent ui              # or: ui --port 8600
```

Open <http://127.0.0.1:8501> in your browser. **To stop it, press Ctrl+C in that terminal**; closing the
browser tab does not stop it.

- Every message goes through the same code as the command-line chat: commands such as `help` and
  `memory status`, to-dos, notes, memory, and web research with its "Sources checked" list, shown as context
  cards for the pages the research tools really read: the page title and how much text was fetched, the start
  of the page, and a chip for the site that opens it. When saved memories were given to the model for an
  answer, "Saved memories used" shows them the same way (the fact, its number and category). Verification
  markers are summarised under the answer.
- On the fast route the reply appears as it is written: each new word resolves out of a blur, with a thin
  caret where the model is writing. The finished reply is then shown with its formatting.
- Under each reply, small chips say how it was made (handled by code, the local model, the planner, the
  agent with tools, or web research), **"Checked by code"** when the app had to correct the model's words
  (hover it to see what changed), and how long it took.
- While a request runs, the page shows how long it has taken and what it is doing, with moving dots while the
  model has not written its first word. During web research each step is a task row: a check, what was done
  (the search it ran, the page it read), a "Done" pill, and a spinning mark on the current step. The input is
  disabled until the answer arrives. Each model call keeps its 120-second limit.
- Deleting, forgetting, restoring and clearing history ask you in the page, on a "Needs your OK" card
  (Yes / No). Nothing changes unless you click Yes; no answer within 5 minutes counts as No. The model can
  never confirm.
- The sidebar has **New chat** (a fresh chat; the one before it is kept, and saved memories, notes, to-dos
  and history stay), the shortcuts (Help, Memory status, Memory backups), and **Chats**: every chat of this
  browser tab, named by its first question, newest first, with the open one highlighted. Click a chat to open
  it again as it was; search finds chats by anything said in them. A highlight glides to the row under the
  pointer. The chats live in the browser tab: closing or reloading the tab starts afresh (saved memories and
  conversation history are kept on disk as before).
- The reply chips, loading state, streaming text, task rows, approval card, context cards and the sidebar
  follow component ideas from
  [Beautiful UI](https://www.beautifului.dev/) (MIT), redrawn in this app's own style with Streamlit and CSS.
- At the foot of the sidebar, one line says whether the local model is ready (the `doctor` checks, without
  keys or your contact); problems are shown in full. "Settings and help" folds away the model, "Check again",
  the session notes and how to stop the UI.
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
on the local model (`max_retries = 0`). The local chat model and the embedding model stay loaded for 30
minutes after use (`keep_alive` and `embedding_keep_alive`), so the first answer after a pause doesn't wait
8-14 s for a reload; the chat model then uses about 2.5 GB of RAM. Set them to `""` for Ollama's 5-minute
default, or `"0"` to free the memory after every answer.

## Your data

Everything is stored locally in `workspace/` (git-ignored):

| Path | Contents |
|---|---|
| `workspace/todos.db` | to-dos (SQLite) |
| `workspace/notes/` | notes (Markdown files) |
| `workspace/memory_backup.db` | saved facts and conversation history; the source of truth for memory |
| `workspace/crewai_memory/` | semantic search index, rebuilt from the backup by `memory reindex` |
| `workspace/backups/` | copies made by `memory backup` |
| `workspace/logs/timings.jsonl` | how long each request took, per stage (route, memory lookup, model call); never the request or the answer |

`memory backup` covers memory only. To back up everything, copy the whole `workspace/` folder while the
chat is closed.

## Troubleshooting

| Message | What to do |
|---|---|
| `Ollama is not reachable at http://127.0.0.1:11434. Start it with: ollama serve` | Start the Ollama app or run `ollama serve`. |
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

### Live evaluation

A separate, opt-in evaluation measures how the local model behaves on 30 fixed cases (routing, planning,
memory, instruction following and honesty), through the real chat path:

```powershell
.\.venv\Scripts\python.exe -m personal_agent eval --dry-run --max-cases 30   # list the cases; sends nothing
.\.venv\Scripts\python.exe -m personal_agent eval --max-cases 5              # run 5 cases on the local model
```

- **Isolation:** each case runs in a temporary workspace that is deleted afterwards, so your `workspace/` is
  never used.
- **Local only:** web research is off and only local connections are allowed. Any provider that is not local
  is refused.
- **Output:** a JSON line per turn (input, criteria with pass/fail and reasons, answer, latency by stage),
  plus a Markdown report, in `evals/results/`.

See [evals/README.md](evals/README.md) for the cases, the criteria and a sample report.

### Model benchmark

An opt-in benchmark compares the three models on 20 synthetic cases.
- Track A: all three, through the cloud gateway's text-only path.
- Track B: Qwen 2B and Qwen 27B, in a real chat session with tools and memory.
- Track G: two gates that need no model.

It reports quality separately from rate limits, timeouts and other infrastructure failures:

```powershell
.\.venv\Scripts\python.exe -m personal_agent benchmark              # dry run: the plan and token estimates; sends nothing
.\.venv\Scripts\python.exe -m personal_agent benchmark --track G    # the gates: no model, no network
```

A live run names one track and one provider. A Groq model also needs `--cloud NAME` and its name typed at a
prompt. There is never a fallback to another model, and every request is audited before it is sent. See
[benchmarks/README.md](benchmarks/README.md).

## Response times

Measured on this laptop (CPU only, no GPU) with the shipped configuration (`qwen3.5:2b`, model kept loaded),
in October 2026: wall-clock time per request, from the app's own timings. **The samples are small**, so treat
these as indications for this machine and configuration, not as benchmarks. Other hardware, a cold model
or a longer conversation will differ.

| Route | What takes it | Requests measured | Median | Slowest |
|---|---|---|---|---|
| Code only | `remember that`, "who are you?", plain to-do and note commands, a plan with every duration given | 4 | about 0 s | 0.2 s |
| Fast route | small talk and general questions | 8 | 17.3 s | 47.9 s |
| Planner (model) | a daily plan the code cannot build on its own | 4 | 27.4 s | 35.7 s |
| Full agent | anything that needs tools, memory or your data | 5 | 78.5 s | 89.6 s |

On this machine a model answer takes tens of seconds, and a full-agent answer often more than a minute.
Each model call stops at the 120-second limit (`timeout_s`). Web research is slower still (see Known
limitations).

Where the time goes (Ollama's own log, 2026-10-29): almost all of it is the model reading its prompt, at
about 25-40 tokens per second. `qwen3.5:2b` is a hybrid model, so Ollama re-reads the whole prompt on every
request instead of reusing the part it read last time. The full agent's prompt was about 2,070 tokens with
its 12 tools, which took 56-80 s of a 58-83 s request; generating the reply took 2-3 s. The full agent is
therefore offered only the tool groups a request names (to-dos, notes or memory), and every tool when it names
none. The web tools come with them when the request asks for current or online information or for research
(articles, sources, reviews, comparisons, "the best ..."), and a request to find something that may be on the
web or in your data gets every tool. An answer that says it searched when no search was made gets a note. That cut the prompt by 17-36% on such requests (2,112 to 1,361 tokens for a to-do request, 2,065 to
1,486 for a question about you); requests that name no group are unchanged.

## Known limitations

- With an allergy saved, Personal Agent does not suggest or approve food: a request such as "what should I
  cook?" or "can I eat this?" gets a fixed statement instead (G1c.3b.7). The allergy guard could not be shown
  to keep every unsafe suggestion or assurance out (its fifth independent check failed). Explanations of
  dishes, labels and cooking still go through the guard, which can still let a wrong statement about the
  allergy through, can hide a safe answer about shellfish, and reads English only. Since G1c.3b.8 the decision
  is made before any model is asked, on every route and in Cloud and Backup mode, from what the request asks for
  rather than an ingredient list: a choice that names nothing ("pho or burrito?") is restricted too, and a
  non-food choice that names nothing may be, in which case say what the choice is for. Always check ingredients
  with whoever makes the food.
- Web research on a CPU is slow: a research request takes about three minutes with `qwen3.5:4b`, and the
  answer call can come close to the 120-second limit. Research was tested live with `qwen3.5:4b`, not with
  the default `qwen3.5:2b`.
- A small local model can still choose a weak search query or page, or put words in quotation marks that
  are not on the page; the quotation markers flag those, but claims written without quotation marks are
  not checked word for word.
- The quotation check does not check single-quoted text, and can flag a quotation of a page title, of
  your own words when a link directly follows it, or of text the assistant did not read in that request.
  Links written as `www.example.org` (without `https://`) are not checked.
- Research run in code reads one page: the top result of a Wikipedia search, which can be a poor match (for
  "budget laptops" it was the MultiMediaCard article) and has few reviews or rankings. The page check covers
  names and numbers inside sentences, not a name that starts a sentence or a paraphrase, and the model may
  list what you did not ask for (cons for "pros").
- To-dos and notes cannot be edited in place, and notes cannot be deleted from the chat.
- The calculator has no functions (`sqrt`, `abs`, `round`) and does not read word problems ("3 items at 4.50
  plus tax"), which still go to the model. Without "calculate", a dash between two numbers with no spaces
  (`5-3`) is left alone as a possible score, range or phone number; write `5 - 3` or `calculate 5-3`. Currency
  signs and units (`$240`, `15 kg`) are not read.
- The daily planner checks the model's plan with rules: a task counts as present when at least half its key
  words appear, and "must-do" and "optional" are read from each task's line or the heading above it. When a
  plan drops your must-do label, a note restores it; when it leaves out half your tasks or more, or lists more
  unrelated activities than tasks, it is replaced by your own tasks with only what you said about each, and no
  times. A plan that renames tasks beyond recognition is treated as leaving them out.
- Sentence counts use a rule: a full stop after a listed abbreviation ("e.g.", "Dr."), an initial or "U.S." is
  not an end, and an unlisted one before a capital ("Gen. Smith") is. So an exact count is occasionally off by
  one, and the trim can cut an answer at such a stop.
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
  calculator.py                arithmetic worked out by code: exact, with the working shown
  answer_checks.py             checks on model answers: phishing drafts, saved allergies and diets, invented to-dos
  tools.py                     the allowlisted tools
  todos.py, notes.py           to-do database and notes folder
  memory.py, memory_service.py, semantic.py, memory_answers.py   memory
  web.py, search.py, research.py   read-only web client, search, evidence selection, citation checks
  doctor.py                    the setup report
  evals.py                     the opt-in live evaluation runner (python -m personal_agent eval)
  benchmark.py                 the opt-in model benchmark (python -m personal_agent benchmark)
  style.py                     the rule-based style check shared by the tests and the evaluation
  ui/                          optional web UI: app.py (Streamlit page), worker.py (chat thread), launch.py
  api/                         the web app's FastAPI server: sign-in, guests, limits, chat, tasks
  demo/                        the public demo's rules and made-up starting data
web/                           the web app's React page (npm --prefix web test)
deploy/native/                 run the web app on Windows
tests/                         offline tests (and opt-in live tests)
evals/                         live evaluation cases (cases.json) and how to run them
benchmarks/                    benchmark cases (cases.json, synthetic) and how to run them
```

## License

Personal Agent is licensed under the MIT License. See [LICENSE](LICENSE).
