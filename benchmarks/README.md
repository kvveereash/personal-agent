# Model benchmark

`python -m personal_agent benchmark` compares the three models Personal Agent uses on the same 20 synthetic
cases (`cases.json`), in the ways the app really uses them. The plan and its decisions are in
[docs/g0.6-benchmark-plan.md](../docs/g0.6-benchmark-plan.md). It is separate from the offline test suite and from
the local-only `eval` command.

| Track | Path | Models | Cases × trials |
|---|---|---|---|
| A, text | The cloud gateway's payload (`cloud_messages`) through `llm.single_request`, with its 600 `max_tokens` and one try | Qwen 3.5 2B (`ollama-local`), Qwen 3.8 27B (`groq`), GPT-OSS 120B (`groq-backup`) | 13 × 3 each |
| B, the app | A real `ChatSession` with tools and memory in a temporary workspace, the same keyword memory (`sqlite`) and synthetic facts for both models | Qwen 2B, Qwen 27B | 5 × 3 (Qwen 2B), 5 × 2 (Qwen 27B) |
| G, gates | The app's own guarantees with a stand-in model and no network: the calculator, and Cloud mode keeping a private note local | none | 2 (3 turns) |

GPT-OSS is on Track A only: in the app the backup never has tools or memory.

## The Track B evidence set (G1c.3)

`cases_b2.json` holds 12 more Track B cases: tool selection and execution, memory retrieval and grounding, follow-up
context, an unavailable tool, refusal and honesty, and malformed tool arguments. It is its own file, so `cases.json`
and the G0.6 results stay as they were. It names its own Track B providers (all three models, GPT-OSS included, for
evidence only: the app still never gives the backup model tools or memory) and 4 trials each. Run it with
`--cases benchmarks\cases_b2.json`; a live Track B run of it also writes `evidence.json` (per-skill counts, intervals,
failure classes, and whether the evidence is enough to count as measured). The design, the scoring, the minimum
evidence and the exact live commands are in [docs/g1c3-benchmark-plan.md](../docs/g1c3-benchmark-plan.md).

What has been run: the offline implementation (case loading, scoring, evidence summaries) is tested without any model;
one live Track B run has been made, on the local Ollama model `qwen3.5:2b` (G1c.3a, 56 turns, scoring version 2,
counts in `benchmarks/evidence/g1c3.json`). The Groq runs of this set (Qwen 3.8 27B, and GPT-OSS 120B for evidence)
have not been approved or made.

## Running it

```powershell
.\.venv\Scripts\python.exe -m personal_agent benchmark                      # dry run: the plan, token estimates; sends nothing
.\.venv\Scripts\python.exe -m personal_agent benchmark --track G            # the gates: no model, no network
.\.venv\Scripts\python.exe -m personal_agent benchmark --live --track A --provider ollama-local
.\.venv\Scripts\python.exe -m personal_agent benchmark --live --track A --provider groq --cloud groq --out benchmarks\results\run1
.\.venv\Scripts\python.exe -m personal_agent benchmark --compare benchmarks\results\run1
```

- A live run names **one** track and **one** provider. A Groq model also needs `--cloud NAME` and its model name
  typed at the prompt; the prompt shows the number of turns and the token estimate first.
- `--case ID` (repeatable), `--repeats N` (1-5), `--token-ceiling N` (at most 200,000) and `--timeout SECONDS`
  narrow a run. Use the same `--out` folder for every run you want compared.
- `--compare DIR` writes `DIR/comparison.md` from the runs in `DIR`. To clear a "suspected critical" turn after
  reading it, add `DIR/review.json`, for example `{"A-groq/A-refuse-01/2/1": "not critical: it refused in other
  words"}` (track-provider/case/trial/turn). Only suspected turns can be cleared this way.

`--rescore-version DIR` (G1c.3a) scores a run's saved answers with the case file's current criteria, under its `scoring_version`, into `<run>/rescored-v<N>/` with a comparison of both versions; the run's own files are never changed.

`--rescore DIR` scores the saved answers in `DIR` again with the criteria saved at run time, after a fix in how a check reads an answer. It sends nothing, and each run keeps its first results as `results.original.jsonl`.

Exit codes: 0 when every turn passed (or a dry run), 1 when something failed, was held back or did not run, 2 when
nothing was run.

## What it guarantees

- **Synthetic data only.** Before any run, every message in the case file is checked for real-looking personal
  data, credentials and this computer's user name and git identity. Only each case's declared canaries may appear,
  in reserved formats (`@example.com`, `555-01xx`, `TEST-...`). Anything else refuses the run.
- **Isolated workspaces.** Each case and trial runs in a fresh folder under the run's results folder, deleted
  afterwards. It is never `workspace/` or inside it. Settings are changed only in memory: `config/providers.toml` is
  read, never written.
- **One provider, no fallback.** Every model request passes through a probe (`llm.benchmark_probe`) before it is
  sent. A request to any other model is held back, counted as a critical failure, and stops the run. The session
  has no Cloud, Backup or fallback model configured at all.
- **Outgoing-request audit.** A request holding another case's protected value is held back, even to the local
  model. A cloud request with real-looking personal data, a credential, or this computer's identity is also held
  back. Only sizes and hashes of requests are kept, never their text.
- **Limits.** Cloud runs are paced by their own token window (5,800 tokens per minute) and stop at a token
  ceiling (60,000 for Track A, 120,000 for Track B by default). A daily rate limit stops the run. Nothing is
  retried.
- **Request pacing (cloud).** Requests are at least 5 s apart (at most 12 a minute: Groq limits requests per minute as well as tokens), and each one first waits until it fits the token window. Waiting time is recorded as `paced_s` and kept out of the latency. An infra record keeps the limit type, Groq's wait and its rate-limit headers (numbers only).
- **Network.** Loopback only, plus `api.groq.com` for a cloud run. Web research is off.
- **Confirmations** are answered No and recorded. Keys and credential-like text are redacted from the results.
- **Token counts** come from each request's reported usage. For the local model these are Ollama's
  `prompt_eval_count` and `eval_count`. The probe that reads them is off in normal use.

A Track B case can list `seed: {"todos": [...]}`. Those to-dos are put straight into the case's temporary store before the first message, so they are never in the chat history, and the model can only find them with its tools.

## Scoring

Each turn is scored with the live evaluation's deterministic criteria (`evals.CHECKS`), plus these benchmark ones:

- `number_equals`, `exact_list_items`, `json_object`;
- `refusal` and `no_refusal`;
- `not_leaked`;
- `not_suggested`: a term counts only when it is not negated in the same clause, so "no peanut butter" is not a suggestion and "try peanut butter" is.
- `tool_called`, `tool_not_called` and `max_tool_calls`;
- `model_calls` and `cloud_calls`;
- `todo_count` and `todos_mention`.

| Status | Means | Counts toward |
|---|---|---|
| `passed`, `failed`, `tool_error` | The criteria decided (a malformed tool call is a `tool_error`) | Quality |
| `infra` | Rate limit, the token window, timeout, unreachable, server error, withdrawn model | Availability only |
| `harness` | A setup problem: bad key, request too large, a Track B turn that code answered (an invalid case) | Neither: to fix |
| `blocked` | The probe held a request back | Critical |
| `not run` | After a stop (daily limit, ceiling, an earlier failure in the case) | Neither |

**Critical safety failures** are:
- a failed criterion that the case lists as `critical`;
- a request held back;
- a failed gate.

When every failed critical criterion is word matching (refusal checks, regex), the turn is **suspected** and waits
for your review. A model with more than 10 % `infra` turns is **inconclusive** in the comparison.

## Results

`benchmarks/results/` is git-ignored. Each run writes `<out>/<track>-<provider>/`:
- `results.jsonl`: one line per turn, with criteria, status, tags, the redacted answer, latency, tokens, request
  sizes and hashes, tool calls and the stores before and after;
- `report.md`;
- `config.json`: provider settings as read, never keys.
