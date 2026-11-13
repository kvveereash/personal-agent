# Groq live check (preparation)

Date 2026-11-13. **Run once against Groq, with approval: 12 of 12 checks passed** (§6). Not committed.

| Status | |
|---|---|
| Implemented | `scripts/groq_live_check.py`: a capped, isolated live check of the hosted model. It prints its plan by default and sends nothing. |
| Tested offline | yes. `tests/test_groq_live_check.py`, 11 tests, with a fake Groq. The whole plan passes 12 of 12 checks against it. |
| Tested against Groq | **yes, once (2026-11-13).** 8 requests, all to `qwen/qwen3.8-27b`. 12 of 12 checks passed. |

## 1. What it checks

| Objective | Checks |
|---|---|
| Real Qwen 3.8 27B answers | L1 (streamed, with the hosted chat's real system prompt), L2 (single request) |
| Token usage tracking | every L check: each record must equal the usage Groq reported, not the app's estimate |
| Estimated cost | every record's cost = input × $0.80/M + output × $4.00/M |
| Per-person request and cost limits | L4 (1 request a day), L5 (an allowance that fits one request's estimate) |
| Shared daily provider limits | X1 (requests), X2 (tokens), X3 (the app's spending budget) |
| Provider errors | L7: an invalid key gets 401, a clear message without the key, and nothing counted |
| No automatic model fallback | X5 (the configured backup model is refused, not contacted); every request must be for Qwen |
| Isolation | L3 (B's request leaves A unchanged), L6 (A and B at the same moment) |

L1–L7 send **8 requests** in total. X1–X5 are refused by the app before anything is sent.

## 2. Safety (enforced in the script)

- **A fuse around `litellm.completion`:**
  - at most 8 requests;
  - only `groq/qwen/qwen3.8-27b`;
  - at most 64 output tokens each;
  - no retries.

  Anything else is refused before it is sent.
- **Its own price check:** the app's configured price must equal Groq's published price, or nothing is sent. The worst-case cost must stay under $0.01.
- **Isolated:**
  - The check uses its own limits, not the app's real ones.
  - A new temporary folder holds its ledger (SQLite) and its per-minute budget file.
  - The staging database and `PA_DATABASE_URL` are never used.
  - The people are synthetic.
- **The key:**
  - It comes from `GROQ_DEMO_API_KEY` in the environment.
  - With `--key-from-secrets`, only that one value is read from `.streamlit/secrets.toml`, in memory.
  - It is never printed or written, and any error text holding it is redacted.
- **Stops early** when Groq's headers report fewer than 50 requests or 2,000 tokens left.
- **Output:** numbers, outcomes and at most 60 characters of each answer.

## 3. Cost and quota

- **Price:** $0.80 input and $4.00 output per million tokens. This is Groq's models page for `qwen/qwen3.8-27b`, listed as a **Preview** model, checked 2026-11-13.
- **Worst case:** about 897 input and 208 output tokens, so **$0.00155**.
- **Groq limits for this model** (rate-limits page): 30 requests a minute, 1,000 a day, 8,000 tokens a minute and 200,000 a day, for the whole organisation.
  - The run uses at most 8 requests and about 1,100 tokens, all within about a minute.
  - Groq's pages disagree on which plan these limits belong to, so check the account's Limits page.

## 4. How to run it

```bash
python scripts/groq_live_check.py
```

That prints the plan; nothing is sent. After approval, run:

```bash
python scripts/groq_live_check.py --live --approve "send 8 groq requests" --key-from-secrets
```

## 5. Not covered

- **The tool-using agent path** (CrewAI), about 4,000 tokens a turn. It would be a separate, approved step.
- **A deliberate 429.** It would mean overrunning Groq's limit on purpose.
- **A live timeout.**

These are covered offline (`test_usage_controls.py`, `test_budget*.py`).

## 6. Result of the live run (2026-11-13)

- **12 of 12 checks passed:**
  - 8 requests were sent, all to `groq/qwen/qwen3.8-27b`, in 3.0 s.
  - The 5 refusal checks sent nothing.
- **Answers:**
  - "The capital of France is Paris." (streamed, with the hosted chat prompt);
  - "pong" (single requests).
- **Usage and cost:**
  - Every record equals the tokens Groq reported, and every cost equals the published price applied to them.
  - Totals: 471 input and 32 output tokens, an estimated **$0.000505**. That is about a third of the planned worst case.
  - The streamed request's real prompt was 355 tokens against an estimate of about 540. The app's estimate errs high, as intended.
- **Isolation:**
  - B's request left A's totals unchanged.
  - A and B at the same moment were each counted to their own person.
  - A + B equals the shared total.
- **Limits:** these were refused before sending, with the expected messages:
  - the per-person request limit and cost limit;
  - the shared requests and tokens;
  - the app's spending budget;
  - the output limit;
  - the backup model.
- **Provider error:**
  - The invalid key got a 401 and the message "the API key was rejected", without the key.
  - Nothing was counted, there was no retry, and no other model was used.
- **Groq's own headers:**
  - a limit of 1,000 requests a day (993 left after the run);
  - 8,000 tokens a minute.

  These match the free-plan figures above.
- **Secrets:** no secret value was found in the run's files (report, ledgers, budget file).
- **Note:** LiteLLM prints its own "Give Feedback / Get Help" banner on the 401. It contains no key.
