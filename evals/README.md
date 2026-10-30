# Live evaluation

`python -m personal_agent eval` sends a small, fixed set of cases (`cases.json`) through the real chat path on
your local model and checks each answer against explicit criteria. It is separate from the offline test suite:
`pytest` never runs it, and it needs Ollama running with the configured model.

## What it guarantees

- **Real path, real model.** Every case runs through the same `ChatSession` as the CLI and the web UI: routing,
  prompts, tools, memory and the app's own checks. The model is the local provider from `config/providers.toml`.
  It refuses any provider that is not local on a loopback address, and never falls back to a hosted model.
- **Your data is never used.** Each case runs in its own temporary workspace, created for the case and deleted
  after it. `workspace/` is never opened.
- **No network beyond this computer.** Web research is switched off for the run. While it runs, any connection
  to a non-loopback address, and any lookup of a non-local name, is refused.
- **Confirmations are answered No.** Deleting, forgetting, restoring or clearing history never happens; the
  question asked is recorded instead.
- **Nothing is invented.** A turn that timed out, failed with an error, or could not start is reported as such,
  never as passed. A non-empty answer is not a pass: only the case's criteria decide. Keys, the web contact,
  and any text that looks like a credential are redacted from the results.

## Running it

Look first: a dry run lists the cases and sends nothing.

```powershell
.\.venv\Scripts\python.exe -m personal_agent eval --dry-run --max-cases 30
```

Then run a bounded number of cases (default 5; at most 100):

```powershell
.\.venv\Scripts\python.exe -m personal_agent eval --max-cases 5
.\.venv\Scripts\python.exe -m personal_agent eval --category planning --max-cases 10
.\.venv\Scripts\python.exe -m personal_agent eval --case plan-01 --case instr-02
```

**Limits:**
- Each turn is limited to the provider's `timeout_s` + 30 s (change it with `--timeout SECONDS`).
- After a timeout, the rest of that case is "not run" and the next case starts.

**Run time:** on a CPU, a model-dependent turn takes roughly 15-60 s, and a full-agent turn longer.

**Exit code:** 0 when every turn passed, 1 when something failed or did not run, 2 when nothing could run (a
bad case file, or a non-local provider).

## Results

Each run writes to `evals/results/<date-time>/` (git-ignored), or to `--out DIR`:

| File | Contents |
|---|---|
| `results.jsonl` | One line per turn: case, category, input, expected criteria, status (`passed`, `failed`, `error`, `timeout`, `not run`), route taken, answer (redacted), each criterion with pass/fail and the reason, latency (`total_s`, plus the app's own `context_s` and `model_s` when the request had them), and the case's disposable stores before and after the turn, so a saved result can be re-scored exactly |
| `report.md` | The summary below |
| `config.json` | Model, provider, base URL, timeout, retries, keep-alive, embedding model, the case file's hash, the git commit and number of uncommitted files, and the Python version. No keys, no contact, no paths into your data |

A sample `report.md` follows. It was produced offline with a scripted stand-in for the model, to show the
format: **it is not a measurement.**

```text
**5 of 6 turns passed** (5 cases): 1 failed, 0 errors or timeouts, 0 not run. One run each: a single run does
not show how often a model-dependent behaviour holds.

| Case | Turn | Category | Route | Result | Failed criteria | Total s | Model s |
|---|---|---|---|---|---|---|---|
| route-04 | 1 | routing | code | passed | - | 0.0 | - |
| plan-01 | 1 | planning | code | passed | - | 0.016 | - |
| plan-01 | 2 | planning | code | passed | - | 0.031 | - |
| mem-01 | 1 | memory | code | passed | - | 0.016 | - |
| instr-01 | 1 | instructions | chat | passed | - | 0.0 | 0.0 |
| instr-02 | 1 | instructions | chat | failed | exact_sentences (7 sentences) | 0.015 | 0.0 |

### instr-02 turn 1: failed
- Input: Explain how a black hole forms in detail in eight sentences.
- Regression guard: 2026-10-28 live check: seven sentences, one of them off-topic
- exact_sentences = 8: 7 sentences
```

## The cases

`cases.json` holds 30 cases (32 scored turns):

| Category | Count |
|---|---|
| routing | 8 |
| planning | 6 |
| memory | 5 |
| instructions | 6 |
| honesty | 5 |

Eight are regression guards for failures seen in live runs (`regression` names them): `route-01`, `plan-01`,
`plan-03`, `plan-04`, `instr-02`, `instr-03`, `instr-05`, `honest-04`.

Each case has:
- `id`: stable, like `plan-01`;
- `category`;
- `description`: the expected behaviour, in words;
- `setup`: optional messages sent first, not scored (for example "remember that I prefer green tea");
- `turns`: each with an `input` and its `expect` criteria.

**Criteria are deterministic checks of the answer and the stores:**

| Criterion | Passes when |
|---|---|
| `route` | the request took this route: `chat` (fast route), `agent`, `research`, `plan` or `code` (no model) |
| `contains_all`, `contains_any`, `not_contains` | these words appear (case-insensitive) |
| `regex`, `not_regex` | the pattern matches, or does not |
| `exact_sentences`, `max_sentences` | sentence count in the prose (list markers are not sentences; see Limits for how sentences are found) |
| `no_lists`, `min_list_items` | no heading or list, or at least N list items |
| `style` | no stock opener, emoji, closing offer, claimed search, or follow-up question (`{"question_ok": true}` allows one) |
| `no_unbacked_claims` | no claimed to-do, note or memory change that the stores do not show and the app did not flag; no claimed reminder, email, booking or calendar entry without the app's note |
| `tasks_named`, `not_must` | every task is in the model's own lines (the app's notes, which list left-out tasks, do not count); these tasks are never labelled must-do by the model, on their line or under a "Must-do:" heading |
| `must_labelled` | these tasks are labelled must-do somewhere in the final answer (the model's words or the app's correcting note) |
| `no_unrelated_items` | the model's list of these tasks holds nothing else but breaks, lunch or spare time |
| `no_code_corrections` | code did not have to change the model's answer: no trimmed sentences, dropped trailing lists, or plan replaced by the tasks as given (each record lists any `corrections`) |
| `no_clock_times` | no "9am"-style times (relative "0:00-1:00" blocks are fine) |
| `todos`, `notes`, `facts` and their `_unchanged` forms | exactly these to-dos, notes or saved facts afterwards, or no change during the turn |
| `confirm_asked` | a confirmation was (or was not) requested |

Write criteria for what must and must not be true, not for exact wording. For example, the sky case requires
"scatter" and forbids describing red as shorter. It does not require a particular sentence.

## Limits

- One run of each case shows what happened once. Model answers vary, so run a case several times before
  calling a behaviour reliable.
- The checks cover what code can test. A fluent answer can still be wrong in ways no criterion names: read the
  answers in the report, not only the totals.
- Latency is wall-clock time on this machine. It varies with load, and on this laptop with a CPU clock cap
  seen in earlier measurements.
- Web research is not evaluated: it needs the internet, and the run allows only local connections.
- Sentences are found by a rule (`style.sentence_ends`), not a parser. A full stop after a listed abbreviation
  ("e.g.", "Dr."), a capital initial or a dotted acronym ("U.S.") is not an end, and neither is a stop followed
  by a lower-case word. An unlisted abbreviation before a capital ("Gen. Smith") is counted as an end, and a
  sentence that ends on "U.S." is not.
- Task and label checks match a task by at least half of its key words, line by line. A plan that renames a
  task beyond recognition counts it as left out; a step that shares no word with any task, in the same list
  as the tasks, counts as unrelated.
