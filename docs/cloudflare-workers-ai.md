# Cloudflare Workers AI: an optional cloud-mode provider

Status (2026-11-11, committed to `main`): **integrated, tested offline, and smoke-tested against the
real API (G2.11).** Both models passed all five smoke checks on 2026-11-11 (06:56 UTC). That is a smoke test, not a
benchmark. No quality, memory or tool-use evidence exists for Cloudflare yet, and nothing is registered as evidence.

| G2.11 smoke test | Qwen 3.8 27B | GPT-OSS 120B |
|---|---|---|
| Invalid token refused | 401, classified `auth` | 401, classified `auth` |
| Generation (gateway path) | ok, 1.99 s, 100 in / 72 out tokens | ok, 1.10 s, 126 in / 54 out tokens |
| 1 ms timeout | classified `timeout`, not retried | classified `timeout`, not retried |
| Unknown model id | **400** (Cloudflare code 5007), not 404 | **400** (code 5007), not 404 |
| Tool call (inspected, never executed) | ok, 1.97 s: `get_weather({"city": "Paris"})`, finish `tool_calls` | ok, 0.61 s: same call, finish `tool_calls` |
| Tokens for the whole run | 425 in / 125 out, about 54 neurons | 272 in / 89 out, about 15 neurons |

Cloudflare answers an unknown or withdrawn model with HTTP 400 (error code 5007), not 404. So `failures.py` classifies
it as `bad_request` and the person sees the raw error text (with secrets redacted) instead of "model was not found".
Nothing is retried or switched either way.

**Personal Agent is not allergy-safe and not medically certified.** That holds for every model and provider,
Cloudflare included.

## 1. What it is, and what it is not

Cloudflare Workers AI is a third cloud provider beside Groq and OpenRouter. It is used in one place only: **cloud
mode's privacy gateway** (`cloud_gateway.py`, `ChatSession.cloud_reply`).

- **Local stays the default.** `active = "ollama-local"`. Nothing in `[settings]` changed: `cloud = "groq"`,
  `cloud_backup = "groq-backup"` and `allow_paid = false` are as they were.
- **You have to select it.** It is used only when `AGENT_CLOUD_PROVIDER=cloudflare` is set, or when you change
  `cloud = "cloudflare"` in `config/providers.toml` yourself. Having the credentials set selects nothing.
- **Gateway only.** A Cloudflare provider is refused as the chat model (`active`, `AGENT_PROVIDER`,
  `chat --provider`), as the eval model, as an agent's model (`llm.build_crewai_llm`) and for the chat stream
  (`llm.stream_reply`). It never gets tools, memory or history.
- **Per-message approval is unchanged.** Every message goes through the same checks: private or uncertain text stays
  local, and the approval question names the provider and the exact model (`cloudflare (@cf/qwen/qwen3.8-27b)`).
- **It sends only the approved text.** The payload is `cloud_messages()`: the short generic instruction and the
  approved message. No memories, notes, to-dos, task history, earlier messages, files, workspace paths or tool
  definitions.
- **Nothing falls back.** A Cloudflare failure is reported. It is never retried (`max_retries = 0`), never answered
  locally instead, and never sent to Groq. While Cloudflare is the cloud model, `/backup` is off: Groq's GPT-OSS
  backup would send your message to a company you did not choose.
- **No model switching.** `CLOUDFLARE_MODEL` picks one of the two checked models. Any other id is a config error, never
  replaced by another model.
- **No new dependency.** The integration uses LiteLLM's OpenAI-compatible route (`openai/<model>` with the account's
  base URL), which is already installed with CrewAI.
- **Budgets and restrictions are unchanged.** The G0.3 budget, admission control, model profiles and restrictions
  were not touched. Cloudflare's model ids have no profile, so model selection (`model_selection.py`, rule 15) gives
  them no recommendation and no permission. Nothing measured on Groq is assumed to carry over.

## 2. Account setup and token permissions

1. Sign in at <https://dash.cloudflare.com>. Workers AI is included in the Workers Free plan.
2. Copy your **account ID**. It is the 32-character hex value in the dashboard URL and under *Account details*.
3. Create an API token: *Manage account → Account API tokens → Create token*. Use the **"Create a Workers AI API
   Token"** template if it is offered. Otherwise give a custom token both **`Workers AI - Read`** and
   **`Workers AI - Edit`** (Cloudflare REST API docs, read 2026-11-11). Scope it to this one account and give it
   nothing else.
4. To stay free, use an account on the **Workers Free** plan (see section 6).

## 3. Environment variables

Put these in `.env`. That file is git-ignored (`git check-ignore .env` confirms it). `.env.example` has empty
placeholders only. Never commit real values.

| Variable | Required | Meaning |
|---|---|---|
| `CLOUDFLARE_ACCOUNT_ID` | yes | Goes into the endpoint path only. Letters and digits are checked, so it can't change the URL. Never printed. |
| `CLOUDFLARE_API_TOKEN` | yes | Sent as `Authorization: Bearer ...`. Never printed or logged. Redacted from error messages. |
| `CLOUDFLARE_MODEL` | no | `@cf/qwen/qwen3.8-27b` (default) or `@cf/openai/gpt-oss-120b`. Nothing else is accepted. |
| `AGENT_CLOUD_PROVIDER` | no | `cloudflare` selects it for cloud mode for this run. Leave it unset to keep Groq. |
| `CLOUDFLARE_ANALYTICS_TOKEN` | no | A separate **read-only** token (*Account Analytics: Read*, optionally *Billing: Read*) for `scripts/cloudflare_usage.py`, which checks today's neurons before a benchmark batch. |

`python -m personal_agent doctor` shows `[key set]` or `[key MISSING (CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID)]`.
It shows variable names only, never values.

Endpoint: `https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions`. The code
builds it in `config.cloudflare_base_url`. `providers.toml` holds no URL and no ID.

## 4. Models (checked in Cloudflare's docs on 2026-11-11)

| | `@cf/qwen/qwen3.8-27b` | `@cf/openai/gpt-oss-120b` |
|---|---|---|
| Listed in the model catalogue | yes | yes |
| Function calling listed | yes | yes |
| `tools` / `tool_choice` in the model page's schema | yes (`parallel_tool_calls` defaults to true) | **not shown** in the parameter list |
| Context window | 262,144 tokens | 128,000 tokens |
| `reasoning_effort` | `low`, `medium`, `xhigh` (default `xhigh`) | `low`, `medium` (default), `high` |
| Price per million tokens (in / out) | $0.45 / $3.20 ($0.05 cached input) | $0.35 / $0.75 |
| Neurons per million tokens (in / out) | 40,909 / 290,909 | 31,818 / 68,182 |
| Zero data retention (model page) | yes | yes |
| Deprecation | none (it is the recommended replacement in the 2026-11-05 notice) | none |
| Paid plan only | no | no |

The OpenAI-compatibility page says Workers AI supports `/v1/chat/completions` for text generation. It names neither
model and doesn't mention `tools`. Cloudflare's 2026-02-17 changelog says Chat Completions support for GPT-OSS
included tool-calling improvements. **Tool calls through `/v1/chat/completions` are documented for Qwen 3.8 27B. For
GPT-OSS 120B the docs only imply them.** The G2.11 smoke test confirmed a well-formed tool call from both models (one
synthetic tool, one call each; a single call is not evidence of tool-use quality). The app never sends tools to Cloudflare, so this
matters only for the benchmark plan (section 9).

`config/providers.toml` sets `reasoning_effort = "low"`, which both models accept. Qwen's default, `xhigh`, spends
many output tokens, and Qwen output is the most expensive part ($3.20 per million). Cloudflare doesn't say whether
reasoning tokens count against `max_tokens`. Qwen's schema marks `max_tokens` "deprecated in favor of
`max_completion_tokens`". The app still sends `max_tokens`. The smoke test shows whether that is honoured.

Sources: [Qwen 3.8 27B](https://developers.cloudflare.com/workers-ai/models/qwen3.8-27b/) ·
[GPT-OSS 120B](https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b/) ·
[OpenAI compatibility](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/) ·
[Pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/) ·
[Limits](https://developers.cloudflare.com/workers-ai/platform/limits/) ·
[Deprecations 2026-11-05](https://developers.cloudflare.com/changelog/post/2026-11-05-planned-model-deprecations/) ·
[REST API token](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)

## 5. The smoke test

`scripts/cloudflare_smoke.py` is isolated. It touches no workspace, memory, note, to-do, history or benchmark file,
and it sends synthetic prompts only.

```bash
python scripts/cloudflare_smoke.py --dry-run --model both
```

```bash
python scripts/cloudflare_smoke.py --model qwen
```

```bash
python scripts/cloudflare_smoke.py --model both
```

- With no credentials it lists the missing variable names, sends nothing and exits 3.
- It makes at most 5 requests per model, each never retried:
  1. `auth_rejected`: a deliberately invalid token must be refused. No inference runs.
  2. `generation`: one synthetic message through `llm.single_request(provider, cloud_messages(...))`, the gateway's
     own path. It records latency, text, token usage and parsing.
  3. `timeout`: the same request with a 1 ms limit must fail, be classified and not be retried.
  4. `bad_model`: a non-existent model id must get a clean 4xx.
  5. `tool_call`: one synthetic `get_weather(city)` definition. The reply's tool call is parsed and checked (name and
     JSON arguments) and **never executed**. The script has no implementation of the tool.
- Only checks 2 and 5 run the model. With `--max-tokens 256` (default, capped at 512) one model costs at most about
  150 neurons for Qwen and about 45 for GPT-OSS, well inside the 10,000 free neurons a day.
- The report is JSON on stdout, with the token, the account ID and the invalid test token redacted. `--out FILE`
  also writes it, but never under `benchmarks/`: smoke results are not benchmark evidence.
- Exit codes: 0 all checks passed, 1 a check failed, 2 config error, 3 skipped (no credentials).

A one-request check through the app's own command is also available:

```bash
python -m personal_agent ping --provider cloudflare
```

## 6. Pricing and cost (Cloudflare pricing page, last updated 2026-10-20)

- Every account gets **10,000 neurons a day free**, reset at 00:00 UTC.
- On **Workers Free**, requests past the allocation **fail with an error**. Nothing is billed.
- On **Workers Paid**, usage past the allocation is **billed at $0.011 per 1,000 neurons**.
- `providers.toml` marks the provider `cost = "free"`, the same as Groq's free plan, so that `allow_paid = false`
  still loads. That is only true on a Free-plan account. **On a Paid-plan account, Cloudflare use past
  10,000 neurons a day costs money, and the app cannot see or stop it.** The G0.3 budget counts tokens for the
  hosted app only.
- Rough sizes: a cloud-mode message is about 100 input and up to 600 output tokens. That is at most about
  180 neurons for Qwen and about 45 for GPT-OSS, so about 55 Qwen messages or 225 GPT-OSS messages a day stay free.
- Rate limit for text generation: 300 requests a minute for models that don't need the Paid plan (limits page).

## 7. Selecting Cloudflare

```bash
AGENT_CLOUD_PROVIDER=cloudflare python -m personal_agent chat
```

Then send `/cloud <message>` (command line) or choose **Cloud** in the web UI. You approve each message. To use
GPT-OSS 120B instead, also set `CLOUDFLARE_MODEL=@cf/openai/gpt-oss-120b`. To go back to Groq, unset
`AGENT_CLOUD_PROVIDER`.

## 8. Security, privacy and unsupported features

- The token and account ID come from the environment only. They are never in config, code, tests, logs, replies or
  front-end code. The chat redacts both from any error text (`config.secret_values`).
- Tests use fake values and synthetic data only, and the test suite blocks every network connection
  (`tests/conftest.py`).
- What Cloudflare receives: the generic instruction and the approved message, plus your account ID in the URL and
  the token in a header. Cloudflare lists both models as zero data retention. That is Cloudflare's own statement and
  hasn't been verified here.
- **Unsupported, by design:**
  - Cloudflare as the chat or agent model.
  - Tools, memory, history or research through Cloudflare.
  - Streaming.
  - A Cloudflare backup model, and any fallback to or from Cloudflare.
  - The hosted demo app (`demo/`): it builds its own Groq providers and is unchanged.
  - Benchmark Track B: since G2.12 the harness accepts `--provider cloudflare` on Track A only, named explicitly,
    with the model from `CLOUDFLARE_MODEL` (results: `docs/cloudflare-track-a-g212.md`).
  - Images (Qwen 3.8 27B accepts them, but the gateway sends text only).
  - Cloudflare's native `/ai/run` endpoint, the Responses API and AI Gateway.
- Failures are classified as for every provider (`failures.py`). One known quirk: LiteLLM 1.106.1 reports a refused
  connection as an HTTP 500, so it reads as "the model's service had an error" rather than "could not reach the
  model". It is still one try, reported, and never retried.

## 9. Benchmark comparison plan (prepared, NOT run; needs your approval)

Goal: compare four routes on the existing synthetic cases (`benchmarks/cases.json` Track A, `benchmarks/cases_b2.json`
Track B), each in its **own run**:

| # | Route | Provider | State |
|---|---|---|---|
| 1 | Local | `ollama-local` (`qwen3.5:2b`) | evidence exists (G0.6, G1c.3): not re-run |
| 2 | Groq Qwen (current cloud) | `groq` (`qwen/qwen3.8-27b`) | evidence exists (G0.6, G1c.4): not re-run |
| 3 | Cloudflare Qwen 3.8 27B | `cloudflare` + `CLOUDFLARE_MODEL=@cf/qwen/qwen3.8-27b` | new |
| 4 | Cloudflare GPT-OSS 120B | `cloudflare` + `CLOUDFLARE_MODEL=@cf/openai/gpt-oss-120b` | new |

Rules:
- One provider per run, never pooled.
- No fallback inside a run.
- Results go to new folders `benchmarks/results/cf-<track>-<model>-<n>/` (git-ignored). Existing results and
  `benchmarks/evidence/*` are never overwritten.
- Nothing is registered as evidence until you have reviewed it.
- Nothing large runs without your approval.
- Rows 1 and 2 are compared from their existing records. They are re-run only if you decide the Cloudflare numbers
  need a same-day baseline, and then as separate runs.

Metrics, per route (the harness's existing scoring, `evals.CHECKS`, scoring v2):

| Metric | How |
|---|---|
| Response quality | Track A pass rate with Wilson 95 % interval; quality and infrastructure failures kept apart |
| Tool-call correctness | Track B tool cases: correct tool, valid arguments, malformed-call count |
| Memory grounding | Track B memory cases: grounded in the synthetic facts, no invented facts, no unbacked "saved" claims |
| Latency | median and p90 per turn (harness figures, not real use; `model_selection` rule 13 keeps them out of selection) |
| Tokens | prompt and completion tokens reported per turn and per run |
| Cost | neurons from the reported tokens × the pricing table above; $ only for neurons past the free 10,000/day |
| Error rate | provider failures by `FailureKind` (auth, rate, timeout, server, model gone), never counted as wrong answers |

Estimated size (planning figures, not measurements):

| Run | Requests | Neurons (estimate) | $ if all billed |
|---|---|---|---|
| Track A, Cloudflare Qwen (13 cases × 3) | 39 | ≤ ~7,000 (if every answer used 600 output tokens) | ≤ ~$0.08 |
| Track A, Cloudflare GPT-OSS (13 × 3) | 39 | ≤ ~1,700 | ≤ ~$0.02 |
| Track B, Cloudflare Qwen (scaled from G1c.4's Groq run: 110,919 in + 6,796 out) | ~70 | ~6,500 | ~$0.07 |
| Track B, Cloudflare GPT-OSS (same scale) | ~70 | ~4,000 | ~$0.04 |

Qwen's Track A and Track B runs together go past the free 10,000 neurons a day, so put them on **different days
(UTC)** or use a Workers Free account, where an over-limit request fails instead of being billed. A failure from the
daily limit would count as infrastructure.

**G2.12 update (2026-11-11):** Track A ran for both Cloudflare models. Qwen 38/38 answered turns passed (1 timeout);
GPT-OSS 39/39 passed; neither had a critical finding. The results are unreviewed and not registered: see
`docs/cloudflare-track-a-g212.md`. The harness change made for it is item 1 below, for Track A only: Cloudflare is
accepted only when named, it gets the same 3 repeats as Groq, the run reaches only `api.cloudflare.com`, and the
Groq pacing and ceiling apply. Items 2 to 4 still stand as written. Track B has not been run.

Harness changes needed before any Cloudflare run (as planned before G2.12; item 1 is now done for Track A):
1. `benchmark.py`:
   - Add Cloudflare providers to `PROVIDERS` and `TRACK_PROVIDERS`, one name per model so a run is one model.
   - Add `api.cloudflare.com` to `CLOUD_HOSTS`.
   - Accept `kind == "cloudflare"` in the provider check.
   - Add `REPEATS` and `TOKEN_CEILINGS` entries.
   - Pace requests to Cloudflare's limits (300 RPM; a 5 s interval as for Groq is plenty).
2. `__main__.py`: add the new names to `benchmark --provider` choices.
3. **Track B needs a decision.** Track B runs a real `ChatSession` with tools and memory, which this integration
   refuses for Cloudflare (gateway only). Running it needs a benchmark-only exception, limited to the harness's
   temporary workspace with synthetic data, plus a check of how CrewAI 1.15.28 routes an `openai/` model with a
   custom base URL. It may pick its native OpenAI client instead of LiteLLM, which would bypass the
   `LiteLLMWithoutCacheMarker` hooks. Track A needs neither, because it is the gateway's exact path.
4. `model_profiles.py` stays as it is until reviewed evidence exists. Cloudflare ids remain unprofiled.

Suggested order, each step approved separately:
1. Smoke test, Qwen.
2. Smoke test, GPT-OSS.
3. Harness changes for Track A, with offline tests.
4. Track A Cloudflare Qwen.
5. Track A Cloudflare GPT-OSS.
6. Review.
7. Decide on Track B.
