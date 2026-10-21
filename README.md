# Personal Agent

A personal AI agent built on CrewAI, using free hosted models (Groq, OpenRouter `:free`) with a local Ollama fallback. Paid providers are blocked by default.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env   # then put your free Groq key in .env
.\.venv\Scripts\crewai.exe traces disable   # once per machine: decline CrewAI's first-run trace upload
```

## Commands

```powershell
.\.venv\Scripts\python.exe -m personal_agent                               # chat (local model by default)
.\.venv\Scripts\python.exe -m personal_agent chat --provider groq          # chat on Groq (uses free quota)
.\.venv\Scripts\python.exe -m personal_agent doctor                        # free: config + local check
.\.venv\Scripts\python.exe -m personal_agent ping --provider ollama-local  # free: local model
.\.venv\Scripts\python.exe -m personal_agent ping                          # 1 request of free quota
.\.venv\Scripts\python.exe -m pytest                                       # offline tests
$env:RUN_LIVE="1"; .\.venv\Scripts\python.exe -m pytest -m live            # also calls local Ollama
```

## Switching models

Edit `config/providers.toml` (`active = ...`) or set `AGENT_PROVIDER=ollama-local` in `.env`.
Model IDs change often; check the provider's current list before editing.

## Layout

```
config/providers.toml        which providers/models exist and which is active
src/personal_agent/config.py load + validate config, safety rules (paid block, :free check, retry cap)
src/personal_agent/llm.py    the only place that builds model clients
src/personal_agent/agent.py  the CrewAI Agent, Task and Crew (no tools yet)
src/personal_agent/chat.py   interactive loop, pre-request checks, safe error messages
src/personal_agent/doctor.py offline health report
tests/                       safety and config tests
```
