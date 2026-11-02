# Hosted Personal Agent: feature parity with the local app

Status: Phase H1 in progress on the local branch `hosted-parity`. The deployed staging app (`demo-staging`) is
unchanged. Written 2026-10-30.

The local app is the reference. The hosted app should do the same things, on Groq (`qwen/qwen3.8-27b`), with each
visitor's data kept apart and never touching the owner's laptop data. Both apps share the business logic
(`ChatSession`, the routes, tools, checks and page). Only the adapters differ.

## Parity matrix (audited from the code)

| # | Capability (local) | Hosted demo today (`3184cb2`) | After H1 | Needs for full parity |
|---|---|---|---|---|
| 1 | Chat and conversation history | Chat yes; history off (no memory service) | **Yes**, per visitor, for the browser session | Durable history across visits: H2 |
| 2 | Memory: remember, recall, forget, update, list, memory answers | **Missing** (memory off) | **Yes**, per visitor, keyword search | Semantic recall: H3 (needs a cloud embedding model); durable: H2 |
| 2b | Memory status, reindex | Missing | **Yes** (paths shown as "your hosted storage"; reindex says semantic search is off) | H3 for reindex to mean something |
| 3 | Memory backup, backups, restore | Missing | **Yes**, inside the visitor's storage, plus **Download my data** (a zip) | Upload or import of a backup: H2 |
| 4 | To-dos with delete confirmation | Yes | Yes | - |
| 5 | Notes create, read, list | Yes | Yes | - |
| 6 | Daily planner (priorities, durations, deadlines) | Partial (agent only; the planner route was local-only) | **Yes** (planner route on Groq, streamed) | - |
| 7 | Web research (real search results) | **Missing** (web off) | **Yes**, Wikipedia search and page reads, with a hosted contact secret | Another search provider (optional) |
| 8 | Verification and citations, link and quote checks | Missing | **Yes** (same research checks) | - |
| 9 | Source cards with real excerpts | Page supports them; no research to fill them | **Yes** | - |
| 10 | CrewAI tool orchestration, deterministic commands | Yes (to-dos and notes only) | **Yes**, all tool groups: to-dos, notes, memory, web | - |
| 11 | Action-claim safeguards, honest errors | Yes | Yes | - |
| 12 | Streaming, navigation, help, full UI | Yes (demo help and cards) | **Yes**, full help and cards (except the CLI's `/cloud`) | - |
| - | Research saved to notes or to-dos (`research_save`) | Missing (local-only route) | **Yes** | - |
| - | Local/Cloud privacy switch | Not applicable (everything is cloud) | Not applicable; a disclosure says so | - |
| - | Evals (`python -m personal_agent eval`) | Not applicable (a developer tool) | Not applicable | - |

## Infrastructure: what Streamlit Community Cloud can and cannot do

| Need | On Community Cloud | Plan |
|---|---|---|
| Visitor isolation | One temporary folder per browser session, held in the session's memory | H1: kept; tests for memory, history, notes and to-dos across visitors |
| Durable visitor data (survives a reload, a reboot or another day) | Not available: the filesystem is not documented as durable, and there are no user accounts | H2: sign-in plus an external database and file store |
| Visitor identity | None for public apps; private apps have viewer sign-in | H2: OIDC sign-in (Streamlit `st.login`) or the private app's viewer list |
| Durable global limits | Not available (a file ledger resets on reboot) | H2: the same external store; Groq key limits as the backstop |
| Semantic memory | No Ollama, so no local embeddings | H3: a cloud embedding model, or keyword search kept |
| Research provider | Wikipedia's API needs a contact in the User-Agent | H1: `PA_DEMO_WEB_CONTACT` secret (a project email or URL, not your personal one) |
| Export | No laptop paths | H1: a download button (zip of the visitor's own data) |

## Phases

- **H1, parity on the current host (now).** Visitor memory (keyword), history, memory commands with hosted path
  wording, backup and restore in the visitor's storage, Download my data, the planner, research, verification and
  research-to-notes on Groq, the full help and cards, and the disclosure. Data lasts for the browser session (until
  the tab closes, a reset, or the sweeper).
- **H2, durable accounts (needs your decisions).** Sign-in, an external database and file store per user, durable
  history and memory, backup import, and durable global limits. Needs a provider choice (for example Supabase),
  its keys as secrets, and a privacy notice.
- **H3, semantic memory in the cloud (needs a decision).** A cloud embedding model behind the existing
  `SemanticIndex` interface, or keyword search kept.
- **H4, live staging evaluation.** Bounded live runs of memory, planner, research and verification on staging, with
  the same criteria as the local evals.

## Safeguards kept

- Every check: action claims, research honesty, link and quote marks, delete and forget confirmations, input
  limits, personal-data refusal, fail-closed budget.
- The demo never loads `.env` or the owner's keys, settings or workspace.
- Each visitor sees only their own folder.
