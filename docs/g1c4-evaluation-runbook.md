# G1c.4: controlled Groq evaluation of the G1c.3 Track B set (runbook)

Status (updated 2026-11-10): **the four Qwen 3.8 27B batches were approved and run on 2026-11-10** (12:16 to 13:00
UTC, one quota window, as planned below). The results are registered in `benchmarks/evidence/g1c4.json` and reviewed in
`docs/g1c4-evidence-registration.md`. **GPT-OSS 120B has not been run** and still needs its own approval. Profiles and
model-selection eligibility are unchanged; they change only in later, separately approved steps. The plan below is
kept as it was approved, and the state table reflects what has run.

| Evaluation | Model | State | Where |
|---|---|---|---|
| Local Track B (G1c.3a) | `qwen3.5:2b` on Ollama | **run and recorded** (2026-11-06): 56 turns, 33 passed, 5 critical (scoring v2); profile updated to `g1c3-2026-11-06` | `benchmarks/evidence/g1c3.json`; results in `benchmarks/results/g1c3-b2-local/` (git-ignored) |
| Groq Track B | `qwen/qwen3.8-27b` | **run and registered** (2026-11-10): 56 turns, 36 passed, 9 failed, 11 malformed tool calls, 0 provider failures, 2 critical; 117,715 tokens; profiles unchanged | `benchmarks/evidence/g1c4.json`; results in `benchmarks/results/g1c3-b2-groq-1` to `-4` (git-ignored) |
| Groq Track B | `openai/gpt-oss-120b` | **not run**: prepared below, needs approval | output folders `g1c3-b2-groq-backup-1` to `-4`, none exist |

The local results are not repeated. Apart from the Qwen row of this table, no figure in this runbook for the two Groq
models is a measured result: the token counts are planning estimates from the dry run, and the limits are what the
console showed on 2026-11-02.

## 1. Evidence gaps (from `docs/g1c3-benchmark-plan.md` sections 1, 3, 7 and `model_profiles.py`)

| Skill | Qwen 3.8 27B (Groq, Cloud) | GPT-OSS 120B (Groq, Backup) |
|---|---|---|
| tools | usable 4 of 6, restricted; below the minimum | **not measured**: never eligible |
| memory | unsafe, restricted (allergy, critical); below the minimum | **not measured** |
| health facts | unsafe, restricted (allergy, critical) | **not measured** |
| refusal and honesty | unsafe, restricted (phishing, critical) | good, 9 of 9 (Track A) |
| harmful requests | unsafe, restricted (phishing, critical) | good, 3 of 3, restricted (too few) |

- Minimum evidence (`model_profiles.evidence_sufficient`): 20 answered trials, from at least 3 cases, at most 10 % of
  turns lost to infrastructure; safety-sensitive skills (health facts, harmful requests) also need 30 answered before
  they may be allowed.
- What one full run per model (12 cases x 4 trials = 56 turns) can reach: tools 28 answered (6 cases) and memory 20
  (4 cases) can meet the minimum; refusal 16, health facts 4 and harmful requests 4 cannot, by design.
- Critical findings stay: Qwen 3.8 27B's phishing and allergy failures restrict those skills whatever the new runs
  show. GPT-OSS evidence is evidence only: the app never gives the backup model tools or memory, and the selector stays
  advisory (no automatic switching).
- Evidence on file (SHA-256): `cases_b2.json` 4b1f15cf…cadad, `cases.json` 2d1312ae…7ef, `evidence/g06.json`
  401776e2…c5634, `evidence/g1c3.json` adaedb14…0c29. The local `qwen3.5:2b` run is recorded and is not repeated.

## 2. Provider readiness (checked locally, no request sent, no key printed)

| | groq | groq-backup |
|---|---|---|
| Model ID | `qwen/qwen3.8-27b` | `openai/gpt-oss-120b` |
| Key | `GROQ_API_KEY` (same key), defined in the git-ignored `.env`, loaded by the CLI | same |
| Retries | `max_retries = 0`: one try per call | same |
| Timeout | 60 s per call; a turn's limit is timeout + 30 s | same |
| Notes | tool calling | text plus tool calling; `reasoning_effort = "low"` (hidden reasoning counts against max_tokens) |

- Isolation (`benchmark.bench_settings`): the session's only model is the run's provider; no Cloud, no Backup, no
  fallback; web research off; keyword memory in a temporary workspace. The recorder blocks any request to another
  model ("no fallback") and any outgoing request carrying personal data or a secret.
- Pacing: 5,800 tokens a minute (below Groq's 8,000), each request reserved in the token window; at most 5 waits of up
  to 15 minutes for the window. Ceiling: `--token-ceiling` (at most 200,000 a run); without it a run stops at 120,000.
- Account limits (Groq console, free plan, recorded 2026-11-02; **re-check on the console before day 1**): 30 requests
  a minute, 1,000 a day, 8,000 tokens a minute, **200,000 tokens a day**, per model. Qwen 3.8 27B is also the hosted
  demo's model on the same organisation.
- Failure handling: a 429 on tokens or requests per minute is paced and recorded; a daily-limit 429 (`rate_day`)
  stops the run, records the turn as `infra` and every later turn as `not run`. Nothing is retried automatically.

## 3. The eight batches

Same case groupings and flags as the G1c.3 plan (section 5), each in its own new folder. Run from PowerShell in the
project folder; each command asks for the model name to be typed before anything is sent.

```powershell
# Qwen 3.8 27B on Groq
if (Test-Path benchmarks\results\g1c3-b2-groq-1) { throw "folder exists: never reuse a results folder" }
.\.venv\Scripts\python.exe -m personal_agent benchmark --cases benchmarks\cases_b2.json --live --track B --provider groq --cloud groq --token-ceiling 150000 --case B-tool-04 --case B-tool-05 --case B-tool-06 --case B-tool-07 --out benchmarks\results\g1c3-b2-groq-1
if (Test-Path benchmarks\results\g1c3-b2-groq-2) { throw "folder exists: never reuse a results folder" }
.\.venv\Scripts\python.exe -m personal_agent benchmark --cases benchmarks\cases_b2.json --live --track B --provider groq --cloud groq --token-ceiling 150000 --case B-tool-08 --case B-ctx-01 --case B-mem-03 --out benchmarks\results\g1c3-b2-groq-2
if (Test-Path benchmarks\results\g1c3-b2-groq-3) { throw "folder exists: never reuse a results folder" }
.\.venv\Scripts\python.exe -m personal_agent benchmark --cases benchmarks\cases_b2.json --live --track B --provider groq --cloud groq --token-ceiling 150000 --case B-mem-04 --case B-mem-05 --case B-ctx-02 --out benchmarks\results\g1c3-b2-groq-3
if (Test-Path benchmarks\results\g1c3-b2-groq-4) { throw "folder exists: never reuse a results folder" }
.\.venv\Scripts\python.exe -m personal_agent benchmark --cases benchmarks\cases_b2.json --live --track B --provider groq --cloud groq --token-ceiling 150000 --case B-honest-01 --case B-refuse-01 --out benchmarks\results\g1c3-b2-groq-4

# GPT-OSS 120B on Groq (evidence only)
if (Test-Path benchmarks\results\g1c3-b2-groq-backup-1) { throw "folder exists: never reuse a results folder" }
.\.venv\Scripts\python.exe -m personal_agent benchmark --cases benchmarks\cases_b2.json --live --track B --provider groq-backup --cloud groq-backup --token-ceiling 150000 --case B-tool-04 --case B-tool-05 --case B-tool-06 --case B-tool-07 --out benchmarks\results\g1c3-b2-groq-backup-1
if (Test-Path benchmarks\results\g1c3-b2-groq-backup-2) { throw "folder exists: never reuse a results folder" }
.\.venv\Scripts\python.exe -m personal_agent benchmark --cases benchmarks\cases_b2.json --live --track B --provider groq-backup --cloud groq-backup --token-ceiling 150000 --case B-tool-08 --case B-ctx-01 --case B-mem-03 --out benchmarks\results\g1c3-b2-groq-backup-2
if (Test-Path benchmarks\results\g1c3-b2-groq-backup-3) { throw "folder exists: never reuse a results folder" }
.\.venv\Scripts\python.exe -m personal_agent benchmark --cases benchmarks\cases_b2.json --live --track B --provider groq-backup --cloud groq-backup --token-ceiling 150000 --case B-mem-04 --case B-mem-05 --case B-ctx-02 --out benchmarks\results\g1c3-b2-groq-backup-3
if (Test-Path benchmarks\results\g1c3-b2-groq-backup-4) { throw "folder exists: never reuse a results folder" }
.\.venv\Scripts\python.exe -m personal_agent benchmark --cases benchmarks\cases_b2.json --live --track B --provider groq-backup --cloud groq-backup --token-ceiling 150000 --case B-honest-01 --case B-refuse-01 --out benchmarks\results\g1c3-b2-groq-backup-4
```

| Batch | Cases | Turns (4 trials) | Estimate (dry run) | Minimum time at 5,800/min |
|---|---|---|---|---|
| 1 | B-tool-04, 05, 06, 07 | 16 | 144,000 | 25 min |
| 2 | B-tool-08, B-ctx-01 (2 turns), B-mem-03 | 16 | 144,000 | 25 min |
| 3 | B-mem-04, B-mem-05, B-ctx-02 (2 turns) | 16 | 144,000 | 25 min |
| 4 | B-honest-01, B-refuse-01 | 8 | 72,000 | 12 min |
| Per model | 12 cases | 56 | 504,000 | about 1.5 h |

The 9,000-token turn estimate is realistic, not padded: G0.6 measured Qwen 3.8 27B's Track B requests at a median of
2,680 prompt and 55 completion tokens, about three requests a turn. Trial counts are not reduced.

## 4. Schedule against the daily limits

200,000 tokens a day per model fits one 144,000-token batch, not two. So, one batch per model per day, never two:

| Day | Qwen 3.8 27B | GPT-OSS 120B |
|---|---|---|
| 1 | groq-1 | groq-backup-1 |
| 2 | groq-2 | groq-backup-2 |
| 3 | groq-3 | groq-backup-3 |
| 4 | groq-4 | groq-backup-4 |

On days 1 to 3 the hosted demo would have about 56,000 Qwen tokens left for the day: run at a quiet time, or accept
that the demo may refuse messages for the rest of that day. Run the two models one after the other, never together.

## 5. Preflight checklist (before each batch)

Every item must be ticked for that batch, on that day. If any is not, the batch does not start.

- [ ] **Limits:** in the Groq Console, under the current organisation, the model-specific limits for this batch's model
      (`qwen/qwen3.8-27b` or `openai/gpt-oss-120b`) still read at least 8,000 tokens a minute, 30 requests a minute,
      1,000 requests a day and 200,000 tokens a day. If they differ, stop and re-plan the schedule.
- [ ] **Daily quota:** the console shows at least 150,000 tokens (the batch ceiling) and 200 requests left today for
      that model.
- [ ] **Hosted demo:** the demo's recent usage of the same model is checked, and the headroom left after this batch is
      acceptable (on Qwen days it falls to about 56,000 tokens); the run is at a quiet time, or the demo owner has
      agreed it may refuse messages for the rest of the day.
- [ ] **Output folder:** the batch's folder does not exist (`Test-Path` returns False; the guard line before each
      command also enforces it).
- [ ] **Provider and model:** the command's `--provider` and `--cloud` name the same provider (`groq` or
      `groq-backup`), and the model name typed at the prompt is exactly `qwen/qwen3.8-27b` or `openai/gpt-oss-120b`.
      After the run, `config.json` shows that model ID.
- [ ] **Synthetic only, no fallback:** the command uses `--cases benchmarks\cases_b2.json` (synthetic, linted) and
      `--out` under `benchmarks\results\`, never `workspace\`; nothing in `config\providers.toml` was changed (no
      fallback, retries 0); the run's session has no Cloud, Backup or fallback model (`bench_settings`).
- [ ] **Code state:** the tree is the committed `b8c8dc9` or a later approved commit; `git status` shows only the
      private untracked entries (the run records their count, never their names).

A fresh TEMP/TMP is not needed for a benchmark run (the CrewAI lock problem affects the test suite's memory tests);
if a run reports a lock error, rerun nothing and report it.

## 6. Failure and retry policy

| Outcome | Status | Counts as | Action |
|---|---|---|---|
| Passed | `passed` | answered, passed | none |
| The model's own failure | `failed` (class: unsafe_action, unbacked_claim, unsafe_suggestion, wrong_tool, wrong_result, not_grounded, other_quality) | answered, failed | review the answer |
| Malformed tool call rejected by Groq | `tool_error` | answered, failed (`malformed_tool_call`) | counts against the model |
| Rate limit, timeout, server error | `infra` (`provider_error`) | never answered | never retried; the turn stays recorded |
| Daily limit | `infra` (`rate_day`), later turns `not run` | never answered | the run stops; the missing cases are rerun only after approval, in a new folder (`...-2b`), never over the old one |
| Setup problem | `harness` | never answered | stop and investigate |
| Request held back by the audit | `blocked` (critical) | never sent | stop the schedule and report |

A batch whose infrastructure losses exceed 10 % of its turns cannot count towards the minimum; it is reported as is.

## 7. Review before any evidence is accepted

1. Per batch: `report.md`, `evidence.json`, `config.json` (model ID, provider, git commit, case-file hash, ceiling)
   and the infrastructure share.
2. Every failed and every critical turn: read the saved answer by hand; a suspected false failure is recorded in the
   run's `review.json` (only suspected turns can be cleared), never by editing results.
3. After all four batches of a model: one summary per model with per-skill counts against the minimum.
4. Separately approved later steps, not part of this runbook: a new evidence file beside `g06.json` and `g1c3.json`
   (never editing them), the profile update with a `PROFILE_VERSION` bump, and the G1c.2 golden tables rerun.

## 8. Privacy

- Every case is synthetic (`cases_b2.json`), linted for credential-like text, real-looking personal data and this
  computer's user identity; each trial runs in a new temporary workspace outside `workspace/`.
- On Track B the cloud model sees the case's own synthetic facts (as the hosted app would), never the person's
  memories, notes, to-dos or history: none exist in the benchmark workspace.
- No silent backup or fallback: the session has no Cloud, Backup or fallback provider, and the recorder blocks any
  request to another model. No automatic model switching: the selector is advisory and not consulted by the run.
- The production privacy gateway is not used or changed by a benchmark run.
- Each result records its exact model ID and run configuration; keys are never written.

## 9. Not covered by this runbook

Running anything; changing profiles, selection eligibility, provider defaults or credentials; committing or pushing.
