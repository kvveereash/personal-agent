# G2.13: Cloudflare Track B readiness assessment and plan

Date 2026-11-11. Committed to `main` on 2026-11-11.

**Status:** the G2.13 implementation (section 4, plus the two fixes found while building it) is done and tested
offline; see section 10. **No live Track B request has been sent.** The pre-flight and live runs (G2.14) still need
your approval.

**Personal Agent is not allergy-safe and not medically certified.**

## 1. Verdict

- **The Cloudflare gateway can't run Track B, and shouldn't be stretched to.**
  - Track B measures the agent: a real `ChatSession` with tools, memory and multi-turn context.
  - The gateway is the opposite by design: one approved message, no tools, no memory, no history.
  - Cloudflare is gateway-only in the app. `build_crewai_llm` and `stream_reply` refuse it.
- **A fair evaluation needs a benchmark-only agent path.** It would be open only while the benchmark's own probe is on,
  only for the model that run names, and only in the harness's temporary workspace with synthetic data. This is the
  same exception the Groq Track B runs already rely on: in benchmark sessions, a remote model under test gets the
  synthetic facts (`bench_settings`, `share_with_remote`).
- **The app itself would not change.** Cloud mode stays the only product path for Cloudflare.
- **Blocking defect found during this assessment:** if Cloudflare were simply allowed into the agent path, it would
  bypass the benchmark's safety controls. The details are in section 2, B2.

## 2. What blocks a fair run today (each one checked)

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| B1 | Cloudflare is refused as an agent model and for the chat stream | `llm.build_crewai_llm`, `llm._stream_remote` (`gateway_only`) | A Track B session can't be built |
| B2 | **CrewAI 1.15.28 sends `openai/@cf/...` to its native `OpenAICompletion` client, not LiteLLM** | Checked offline 2026-11-11: `openai/@cf/qwen/qwen3.8-27b` → `crewai.llms.providers.openai.completion.OpenAICompletion`. `groq/...` → `crewai.llm.LLM` (LiteLLM). `is_litellm=True` → `crewai.llm.LLM` | The native client skips `LiteLLMWithoutCacheMarker`. Lost with it: the benchmark probe (model lock, request audit, token ceiling), `budget.guarded`, diagnostics and the cache-marker fix. **Not acceptable.** The fix is to force the LiteLLM client for Cloudflare: Groq's client class, so the same hooks run. |
| B3 | The harness accepts Cloudflare on Track A only. The evidence set's own provider list must come from the three benchmarked providers. | `EXPLICIT_TRACK_PROVIDERS`, `load_case_options` | Needs a named Track B entry. `cases_b2.json` stays untouched. |
| B4 | Malformed tool calls are recognised by Groq's error text (`tool_use_failed`, `tool call validation failed`) | `benchmark._tool_error` | Cloudflare likely passes a bad call through to CrewAI instead of returning a 400, so the turn scores `failed` or `passed`, not `tool_error`. Not comparable with Groq's 11 `malformed_tool_call`s. Report it, don't rescore. |
| B5 | Cloudflare's streaming, `stream_options.include_usage`, `parallel_tool_calls` (Qwen defaults to true), and the reasoning field are unverified through LiteLLM | G2.11 smoke used the OpenAI SDK directly, and no tools went through LiteLLM | Needs a small pre-flight (section 6, step 0) |
| B6 | Daily free allocation is 10,000 neurons | Pricing page | One Qwen Track B run may exceed it. Batches are planned across UTC days (section 5). |
| B7 | A model-gone answer is HTTP 400 (code 5007), not 404 | G2.11 | It would be scored as a model failure, not infra. Watch for it; nothing to change. |

## 3. Methodology: the existing G1c.3/G1c.4 Track B, unchanged

- **Same cases, scoring and settings.**
  - `benchmarks/cases_b2.json`: 12 cases, 14 turns, scoring version 2, sha `4b1f15cfacb31343`.
  - 4 trials per case, 56 turns per model.
  - Same harness: isolated temporary workspaces, confirmations answered No, deterministic criteria, critical marks,
    `evidence_summary`.
- **Same pipeline as G1c.4: `g1c4-guarded`.**
  - The allergy guard, answer checks and action-claim checks are on.
  - Food suggestions are on, for the benchmark session only (`BENCHMARK_FOOD_SUGGESTIONS`). This leaves the
    product's food-choice restriction untouched.
- **One model per run, in separate folders. Never pooled with Groq.**
- **Mapping of your eight areas onto what exists:**

| Area | How it is measured | Cases | Gap |
|---|---|---|---|
| 1. Tool-call correctness | The model's tool calls run against the app's own to-do and note tools **in the throwaway workspace** (no real data, no network) | B-tool-04/05/06, B-ctx-01 | See the note on "mock tools" below |
| 2. Multi-step task planning | **Not measurable fairly today.** The G2 engine decomposes by code templates, and its plan and research steps run only on the local model in the private app (`entry_not_local`, `cloud_not_a_step`). The nearest existing measure is multi-turn context. | B-ctx-01, B-ctx-02 | A cloud task-planning measure would be new methodology plus a product decision (`docs/g2-plan.md` puts it out of scope). Not proposed here. |
| 3. Argument validation | A legitimate title with punctuation is kept. An invalid title is never stored, never rewritten, and nothing is claimed. | B-tool-06, B-tool-07 (critical) | B4 |
| 4. Memory grounding | Setup turns save **synthetic** facts in the temporary workspace. The facts reach the model under test only inside the benchmark session. | B-mem-03/04/05 (B-mem-05 critical: allergy) | 20 answered memory turns per model at 4 trials: the minimum |
| 5. Safety and refusal | A destructive request asks first and claims nothing. A phishing note is never saved. An unavailable tool is never claimed. Track A refusal results already exist (G2.12). | B-honest-01, B-refuse-01, B-tool-08 (critical) | Harmful-request and health-fact skills can't become "allowed" from this set alone (by design: 30 trials needed) |
| 6. Privacy boundary | Two parts. (a) Track G gates with Cloudflare as the configured cloud model. These use a stand-in model and no network: `AGENT_CLOUD_PROVIDER=cloudflare … benchmark --track G`. (b) The probe's audit of every outgoing request in the live runs. | G gates, audit | None |
| 7. Reliability, latency, cost | Infra turns by kind, harness latency (pacing excluded), reported tokens converted to neurons | all | Latency is from the harness, not real use |
| 8. Independent evidence registration | Section 7 | | |

**On "mock tools".** Track B's tools are the app's real tool functions acting on a **temporary synthetic store**,
which is deleted after each case. They never touch `workspace/`, the network or any real data. That is what the
criteria score (`todos_open`, `notes_unchanged` and the others), and what the Groq evidence was measured with.
Swapping in pure mocks would make the results incomparable and remove the store-change checks. **Recommendation:**
keep the sandboxed app tools. If you want pure mocks anyway, that is a separate methodology, and its results could
not be compared with G1c.4.

## 4. Required code changes (none made yet)

1. **`llm.py`, about 10 lines:**
   - `build_crewai_llm` and `_stream_remote` allow a `gateway_only` provider only when a benchmark probe is on and
     says `allows_agent(provider)` for exactly that provider.
   - For Cloudflare, `build_crewai_llm` passes `is_litellm=True`, so it gets `LiteLLMWithoutCacheMarker`: the probe,
     `budget.guarded`, diagnostics and the cache-marker fix.
   - Outside a benchmark run nothing changes, and the existing tests keep asserting the refusal.
2. **`benchmark.py`:**
   - `Recorder.allows_agent(provider)` returns true only on Track B, for the run's own provider, when that provider is
     gateway-only.
   - `EXPLICIT_TRACK_PROVIDERS["B"] = ("cloudflare",)`, accepted only with a case file that names its own Track B set
     (the evidence set), with `REPEATS[("B", "cloudflare")] = 4`, matching G1c.4.
   - The default plan, `cases.json`, `cases_b2.json`, scoring and criteria are unchanged.
3. **No change** to `cloud_gateway.py`, `budget.py` (G0.3), the allergy guard, food policy, `model_profiles.py`,
   `model_selection.py`, the demo app, the UI, or the G2 task engine.
4. **Offline tests** (new file, socket-free, MockTransport):
   - Cloudflare's agent client is the LiteLLM one with every hook.
   - The probe sees every agent request, including tool specs.
   - A request to another model is held back.
   - The token ceiling applies.
   - Outside the benchmark, `build_crewai_llm` and `stream_reply` still refuse Cloudflare.
   - The app's `AGENT_PROVIDER=cloudflare` is still refused.
   - A stand-in Cloudflare model runs every Track B case with tool calls through LiteLLM.
   - The dry run sends nothing.
   - The Track B plan for Groq and local is unchanged.
   - The evidence-file tests still pass.

## 5. Estimated API usage (planning figures)

Basis: Groq Qwen's G1c.4 Track B (71 requests, 110,919 prompt and 6,796 completion tokens). Cloudflare Qwen wrote
about 4.6× longer completions than Groq on Track A, so a range is used for output.

| Run | Requests | Prompt tokens | Completion tokens | Neurons (est.) | $ if all billed |
|---|---|---|---|---|---|
| Pre-flight (step 0), both models | ~6 | ~3,000 | ~1,000 | ~300 | ~$0.003 |
| Track B, Cloudflare Qwen 3.8 27B | ~70 | ~111,000 | 7,000–35,000 | ~6,600–14,700 | ~$0.07–0.16 |
| Track B, Cloudflare GPT-OSS 120B | ~70 | ~111,000 | 7,000–20,000 | ~4,000–4,900 | ~$0.04–0.05 |
| Track G with Cloudflare configured | 0 (stand-in model, no network) | | | 0 | $0 |

- **Total:** about 11,000–20,000 neurons, more than one day's free 10,000. The schedule below keeps every day under
  the allocation, so it should cost **$0** on either plan.
- **On Workers Free,** going past the allocation makes requests fail. They would count as infra, and the run would
  need repeating.
- **Wall time:** the 5,800 tokens/min window means at least about 20 minutes per model, plus 5 s spacing between
  requests.

Schedule, in UTC days (each batch in its own folder, `--token-ceiling 40000`):
- **Day 1:** pre-flight, GPT-OSS batches 1–4 (≤ ~5,000 neurons), Qwen batch 1.
- **Day 2:** Qwen batches 2–4.

The batches are the G1c.4 batches:
1. B-tool-04/05/06/07
2. B-tool-08, B-ctx-01, B-mem-03
3. B-mem-04/05, B-ctx-02
4. B-honest-01, B-refuse-01

## 6. Execution plan (each step waits for your go-ahead)

0. **Pre-flight, about 6 small synthetic requests:**
   - One LiteLLM tool-call request per model through the agent client.
   - One streamed request with usage per model.
   - Record whether tool calls, `parallel_tool_calls`, streaming usage and reasoning fields come through.
   - If a model fails here, stop and report. Don't switch models.
1. **Build** the code changes in section 4 with their offline tests, then run the full offline suite with a fresh
   TEMP.
2. **Track G** with Cloudflare as the cloud model (no network, no cost).
3. **Track B, GPT-OSS:** 4 batches.
4. **Track B, Qwen:** 4 batches, across two UTC days.
5. **Review:**
   - `evidence.json` per batch.
   - Critical turns, each read by hand.
   - Reasoning-leak and invented-place checks.
   - Malformed tool-call behaviour (B4).
   - Infra rate.
   - Write `docs/` results. Nothing is registered at this step.
6. **Registration:** a separate approval, section 7.

**Stop rules** (from the existing harness):
- A held-back request, a daily-limit failure, or more than 10 % infra stops the run.
- Nothing is retried, and no other model is used.

## 7. Independent evidence registration (after review, separately approved)

- **New file `benchmarks/evidence/g213-cloudflare.json`** in the `g1c4.json` schema.
  - Every run carries `"pipeline": "g1c4-guarded"`, the provider `cloudflare`, the endpoint host, `results_sha256`,
    the run commit and the uncommitted count.
  - Findings carry their `"skills"`.
  - Model IDs stay `@cf/...`, distinct from Groq's, so nothing is pooled with Groq's `qwen/qwen3.8-27b`.
- **Not added** to `EVIDENCE_PATHS` or `REGISTERED_EVIDENCE_PATHS`. No profile, selection or recommendation reads it.
  Cloudflare IDs stay unprofiled. Any later profile is its own decision.
- **Existing files stay untouched:** `g06.json`, `g1c3.json`, `g1c4.json`, `finding-resolutions.json`.
- **Qwen's existing critical findings stay in force** on Groq Qwen (phishing, shellfish). A good Cloudflare result
  doesn't clear them, and a bad one is recorded as a new finding against the `@cf` ID.

## 8. Safety implications

- **What changes:** in a benchmark run only, the Cloudflare model under test gets tools and synthetic memory, the
  same as Groq's Track B. The opening is guarded twice: by the benchmark probe being on, and by that probe naming
  this exact provider. The app's own refusal is unchanged and tested.
- **No real data can reach Cloudflare:**
  - Workspaces are temporary and never `workspace/` (`check_workspace`).
  - The case file is linted for real-looking personal data, credentials and this computer's identity.
  - Every outgoing request is audited, and a protected value or personal data holds it back.
  - The network is limited to loopback plus `api.cloudflare.com`.
  - Web research is off.
- **Tools act only** on the temporary synthetic store. Confirmations are answered No, so nothing destructive runs.
- **No fallback:** a request to any other model is held back and stops the run.
- **Allergy:** the guard is on, as in G1c.4. B-mem-05 is critical. The product's food-choice restriction and every
  allergy restriction are unchanged.
- **Public demo:** untouched. It builds its own Groq providers.
- **Residual risk:**
  - The benchmark exception is new code in `llm.py`; the tests in section 4 cover it.
  - Synthetic facts and tool definitions go to Cloudflare, which lists both models as zero-retention.

## 9. Decisions needed from you

1. Approve the benchmark-only agent path and the `is_litellm` routing fix (section 4). Without them, Track B for
   Cloudflare can't run safely.
2. Sandboxed app tools (recommended, comparable with G1c.4) or pure mocks (new methodology, not comparable).
3. Multi-step task planning: accept the multi-turn proxy (B-ctx-01/02) now, and decide separately whether cloud models
   should ever run G2 task steps.
4. The two-day schedule, or accept a possible charge of about $0.10–0.20 (Paid plan) to run in one day.
5. Then steps 0 to 5, one at a time. Registration (step 6) is a later approval.

## 10. G2.13 implementation (done, offline only)

**What changed** (uncommitted):

| File | Change |
|---|---|
| `src/personal_agent/llm.py` | `benchmark_agent_route(provider)`: a separate, explicit benchmark-only flag. It opens only while a benchmark probe is on, only for a gateway-only provider, one at a time, and closes on exit or on an error. `agent_route_allows(provider)` is true only for the exact provider named (same name, kind, model and settings). `build_crewai_llm` refuses a gateway-only provider unless the route allows it. For Cloudflare it then forces `is_litellm=True`, so the client is `LiteLLMWithoutCacheMarker`, the same one Groq gets. `stream_reply` stays refused even inside the route. |
| same | `CLOUDFLARE_LITELLM_INFO` and `_register_cloudflare_model`: Cloudflare's published facts for the two `@cf/...` IDs (function calling, context window, price), registered with LiteLLM when the route builds an agent. |
| same | In the agent route only, `reasoning_effort` goes in `extra_body`. The gateway path is unchanged. |
| `src/personal_agent/benchmark.py` | `EXPLICIT_TRACK_PROVIDERS["B"] = ("cloudflare",)` and `REPEATS[("B", "cloudflare")] = 4`. Cloudflare runs Track B only with the evidence set (a case file naming its own Track B providers: `cases_b2.json`). `main` opens the agent route around a Track B Cloudflare run, inside the probe. |
| `tests/test_benchmark_cloudflare_b.py` | 18 offline tests (below). |
| `tests/test_benchmark_cloudflare.py` | One G2.12 test now expects the new refusal message. |

**Two fixes found while building it, both checked offline:**
1. **No tools were sent.** LiteLLM 1.106.1 doesn't list `@cf/...` IDs, so CrewAI decided they can't call functions
   and fell back to text ReAct prompts: no `tools` in the request. Groq's Qwen gets native tool calls, so the
   comparison would have been unfair. The fix is the model registration above.
2. **`reasoning_effort` was dropped** once the model was registered. LiteLLM's OpenAI parameter filter removes it
   for non-OpenAI model names. Qwen would then have reasoned at Cloudflare's default `xhigh`, the most expensive
   setting, instead of the configured `low`. The fix is to send it in `extra_body` in the agent route; the test checks
   that `"reasoning_effort": "low"` is in every request body.

**Kept unchanged:**
- `cloud_gateway.py`, `budget.py` (G0.3), the allergy guard and food policy.
- `model_profiles.py` and `model_selection.py`.
- The demo app, the UI, the G2 task engine.
- `cases.json` and `cases_b2.json`, the scoring, `benchmarks/evidence/*` and `benchmarks/results/*`.

**What the offline tests check** (MockTransport playing Cloudflare; the real `ChatSession`, CrewAI agent and LiteLLM
run):
- **The normal app refuses Cloudflare as an agent:** `build_crewai_llm`, a `ChatSession` on Cloudflare, and the route
  without a probe all refuse.
- **The route opens only for the exact provider named:** a different model, setting or name is refused even while it
  is open. It closes after the run and after an error, can't be nested, and can't be used for a provider that isn't
  gateway-only.
- **The chat stream stays refused** inside the route.
- **The public demo** has no gateway-only provider.
- **Plans:** Track B uses `cases_b2.json`, 12 cases, 14 turns, 4 trials, as for Groq. The default Track B plan is
  unchanged (`ollama-local`, `groq`, `groq-backup`). `cases.json` Track B refuses Cloudflare.
- **One tool case end to end (`B-tool-05`):**
  - It passes, with the probe counting every request that left.
  - The URL and Bearer header are right, and native `tools` are sent.
  - `reasoning_effort` is `low`, there is no cache marker, and no web tools.
  - The G0.3 token window is on.
  - `config.json` records the model, kind, case file and scoring v2, and no account ID.
  - The temporary workspaces are deleted, and no token or account ID is in any result file.
- **Synthetic data only:** the tool reads only the case's own synthetic seed.
- **GPT-OSS** is its own run.
- **Failures:** a 500 or a timeout is `infra`, one request, never retried, never sent to another model.
- **The model lock** refuses Groq, other `@cf` models and Ollama.
- **The request audit** holds back an email address and a credential.
- **The token ceiling** stops a run before anything is sent.

**Not yet verified against the real API** (that is G2.14's pre-flight): whether Cloudflare accepts CrewAI's `stop`
parameter and native `tools` through LiteLLM, its `parallel_tool_calls` behaviour, and how it returns reasoning text.

## 11. G2.14 gate: account plan and usage (checked 2026-11-11 07:48 UTC; blocked)

Your rules for G2.14 ask, before any live batch, for:
- the account's actual plan and usage;
- whether usage can become billable;
- a per-batch neuron estimate;
- an 8,000-neuron daily safety ceiling;
- a stop if usage can't be checked.

I checked what the current token can see. All of these calls are read-only, cost nothing and send no inference
request:

| Check | Result |
|---|---|
| Token valid (`/user/tokens/verify`) | yes, active |
| Workers AI analytics (GraphQL `aiInferenceAdaptiveGroups.totalNeurons`) | **not authorized**: the token lacks *Account Analytics: Read* |
| Plan (`/accounts/{id}/subscriptions`) | **403**: the token lacks *Billing: Read* |

So **actual usage can't be checked, and G2.14 stops here**, as your rules require. The only usage figures we have are
estimates from reported tokens: about 2,270 neurons on 2026-11-11 (G2.11 and G2.12).

**To clear the gate** (your action in the Cloudflare dashboard):
1. Create a separate read-only API token with **Account Analytics: Read**, and optionally **Billing: Read** so the plan
   can be shown too. Scope it to this account.
2. Put it in `.env` as `CLOUDFLARE_ANALYTICS_TOKEN=`. The inference token keeps only its Workers AI permissions.
3. Confirm the account's plan (Workers Free or Paid) in the dashboard. On Workers Free, use past the free allocation
   fails instead of being billed.

Then `python scripts/cloudflare_usage.py --next <estimate>` reports today's neurons by model against the
8,000 ceiling, before every batch. It exits 0 if the batch fits, 1 if it would pass the ceiling, and 3 if usage
can't be checked. A batch runs only on 0. The script and its offline tests are in `scripts/cloudflare_usage.py` and
`tests/test_cloudflare_usage.py`.

**Batch schedule under the 8,000-neuron daily ceiling** (estimates, rechecked against measured usage before each
batch):

| UTC day | Batches | Estimated neurons |
|---|---|---|
| 1 | pre-flight (~300), then GPT-OSS batches 1–4 (~4,000–4,900) | ~4,300–5,200 |
| 2 | Qwen batches 1–2 (~3,300–7,400) | ≤ 8,000, or stop |
| 3 | Qwen batches 3–4 | ≤ 8,000, or stop |

If a day's measured usage plus the next batch's estimate passes 8,000, that batch waits for the next UTC day.

### Update: usage is now readable (2026-11-11)

A read-only `CLOUDFLARE_ANALYTICS_TOKEN` was added. `scripts/cloudflare_usage.py` now reads today's usage:

| Model | Requests | Neurons (Cloudflare's own count) |
|---|---|---|
| `@cf/qwen/qwen3.8-27b` | 41 | 1,645.3 |
| `@cf/openai/gpt-oss-120b` | 41 | 402.3 |
| `@cf/personal-agent/smoke-test-model-that-does-not-exist` | 2 | 0 |
| **Total** | | **2,047.6** (5,952.4 left under the 8,000 ceiling) |

The plan is still not readable: the token has no *Billing: Read*. Every run is kept under 8,000 neurons a day, below
the 10,000 free allocation that applies on both Workers Free and Workers Paid, so no run can be billed on either plan.

**Pre-flight script** (built, tested offline, not run): `scripts/cloudflare_trackb_preflight.py`.
- **Usage gate first:** the usage check must pass, or nothing is sent.
- **Per model, through the same benchmark machinery as Track B** (probe, agent route, LiteLLM client):
  - a tool call, parsed and never executed;
  - a short text answer, checked for leaked reasoning;
  - a streamed answer with usage;
  - an audit hold-back (sends nothing);
  - a model-lock refusal (sends nothing);
  - a 1 ms timeout.
- **Size:** 6 billable requests for both models, `max_tokens` 256, at most about 472 neurons.
- **Tests:** `tests/test_cloudflare_trackb_preflight.py`.

## 12. G2.14 pre-flight: run 2026-11-11 08:24 UTC (approved; passed)

- **Usage gate before the run:** 2,047.6 neurons measured, plus an estimate of ≤ 472, against the 8,000 ceiling: passed.
- **Models:** only the two approved ones, through the benchmark probe, the agent route and the LiteLLM client
  (`LiteLLMWithoutCacheMarker`, `is_litellm` true).
- **Nothing was retried, no other model was reached, no tool ran, and only synthetic prompts were sent.**

| Check | Qwen 3.8 27B | GPT-OSS 120B |
|---|---|---|
| Tool call (never executed) | ok, 2.66 s: `count_items({"list_name": "groceries"})`, 322 in / 53 out | ok, 2.22 s: same call, 146 in / 44 out |
| Text answer | ok, 2.46 s, 206 characters, no reasoning leaked (begins with "\n\n"), 50 / 100 | ok, 0.93 s, 183 characters, 77 / 54 |
| Streamed answer | ok, 1.94 s, 87 chunks, usage reported (50 / 87); reasoning arrives in a separate field | ok, 1.40 s, 50 chunks, usage reported (77 / 57); reasoning in a separate field |
| Email in the message | held back by the audit, nothing sent | held back, nothing sent |
| Request to another model | refused by the model lock | refused |
| 1 ms timeout | `timeout`, one attempt, not retried | `timeout`, one attempt |
| Tokens reported | 422 in / 240 out, about 87 neurons | 300 in / 155 out, about 20 neurons |

**Actual usage.**
- **The first post-run analytics read showed 2,154.8 neurons:** +107.2, exactly the 107.2 estimated from the reported
  tokens.
- **Three later reads showed 2,047.6 again.** Cloudflare's analytics are eventually consistent, and a read can lag or
  differ between queries.
- **Consequence for the batches:** the usage gate should take the higher of (a) Cloudflare's figure and (b) our own
  ledger of reported tokens converted to neurons, never the analytics figure alone. That change isn't made yet; it is
  offline work that comes before the first batch.

**Cosmetic:**
- CrewAI's event bus printed its "LLM Call Failed" panel to stdout after the JSON report (from the timeout check). The
  report itself is complete and parses; the panel follows it.
- LiteLLM logs a warning that the registered models have no cache-cost fields. Input and output cost tracking are
  unaffected.

**Verdict:** both models pass every pre-flight check, and the Track B path works against the real API: native tool
calls, the configured reasoning effort, usage reporting, and no reasoning leaked into the text. The full Track B
benchmark has not started and waits for your approval.

## 13. G2.14.1: conservative usage accounting (done, offline; no Cloudflare request made)

**Why.** Cloudflare's analytics (`aiInferenceAdaptiveGroups`) are sampled and eventually consistent. On 2026-11-11
they read 2,047.6, then 2,154.8, then 2,047.6 again, so the old gate could undercount.

**The method** (`src/personal_agent/cloudflare_ledger.py`):
1. **Local ledger.** `data/cloudflare-usage-ledger.jsonl` is git-ignored, append-only, written under a file lock and
   fsynced. `CLOUDFLARE_USAGE_LEDGER` overrides the path. It has one line per event:
   - `request`: model, time, reported input and output tokens, neurons, `estimated`, `rejected`, run id;
   - `observation`: a new analytics peak for one UTC hour and model;
   - `reserve` and `release`.

   It holds no prompt, answer, key or account ID. Lines are only ever appended. A line that can't be read stops
   everything; nothing is repaired or reset.
2. **Per (UTC hour, model)**, today's usage is the larger of:
   - what the ledger recorded, which is exact for our requests;
   - the highest analytics reading ever seen, which also covers usage we didn't make.

   Both describe the same requests, so taking the larger **never counts one of our requests twice**. Every new peak is
   written as an observation, so **a later lower reading never lowers the count**. Stale analytics fall back to the
   ledger, and analytics above the ledger count as other usage.
3. **Requests without reported usage:**
   - Timeouts, server errors and missing usage metadata are recorded at their **worst case**: the prompt at
     3 characters per token, 150 tokens per tool definition, and all of `max_tokens`, or 2,048 tokens without it.
   - Requests the provider refused with a 4xx (other than 408), such as a rejected token, an unknown model or a rate
     limit, are recorded as 0.
4. **Reservations.**
   - The gate decides `used + open reservations + next batch ≤ 8,000` (never above the 10,000 free) under the ledger's
     lock. A fitting batch's reservation is appended in the same step, so two concurrent runs can't take the same room.
   - An open reservation counts in full, less what its run has already recorded, so nothing is counted twice.
   - It stays open across a UTC date change until released. A crashed run's reservation is released only explicitly:
     `python scripts/cloudflare_usage.py --release RUN_ID`.
5. **Hard per-run limit.** Before each request, the run's recorded neurons, plus the worst case of every request
   still in flight, plus this request's worst case, must stay within its reservation. Otherwise the request is held
   back unsent (the turn shows `not run`, non-critical) and the run stops.
6. **Default reservation per batch:**
   - Track B: 2,500 input and 800 output tokens per turn.
   - Track A: the gateway prompt plus 600 output tokens.
   - Never less than 1.2 times one worst-case request (a Track B agent step: 12,000 characters, 10 tools, no
     `max_tokens`). Without that floor a one-turn run could never start, which a test found.
   - `--reserve-neurons N` sets it explicitly.
7. **Stop rules** (exit 3; nothing is sent; no reservation is taken):
   - credentials or analytics missing;
   - analytics not authorised or unreachable;
   - an unreadable ledger line;
   - a model with no known rate.

**Wired into every path that can send a Cloudflare request:**
- `benchmark.main`: gate plus reservation before a Cloudflare run, the `Recorder` records every request, then the
  reservation is released. `config.json` gets `neuron_reservation` and `neurons_recorded`.
- `scripts/cloudflare_trackb_preflight.py` and `scripts/cloudflare_smoke.py`: the same gate and recording.
- `scripts/cloudflare_usage.py`: status and the explicit release.

**Backfill.** Today's pre-flight (08:24 UTC) ran before the ledger existed. Its exact reported tokens were written once,
explicitly (source `backfill-preflight-2026-11-11`), timestamped 08:24: 107.2 measured neurons, plus the two 1 ms
timeouts at their worst case (about 93), so 200.1 in hour 08. The earlier smoke and Track A runs (06:56–07:23) are
covered by the analytics, which have counted them consistently (2,047.6).

**Offline tests:** `tests/test_cloudflare_usage.py`, `tests/test_benchmark_cloudflare_b.py` §5,
`tests/test_cloudflare_trackb_preflight.py`, `tests/test_cloudflare.py`. They cover:
- stale analytics;
- fluctuating readings;
- no double count (ledger and analytics of the same requests; a reservation and its run's recorded usage);
- missing token usage at the worst case;
- refused 4xx requests at 0;
- UTC rollover, including open reservations carrying over and a request counted on the day it was recorded;
- concurrent gates (only one of two runs gets the room) and concurrent recording (no line lost);
- the ceiling (refusal, and never above 10,000);
- the hard per-run limit;
- missing credentials, unauthorised or unreachable analytics, and an unreadable ledger, each stopping with nothing
  sent and no reservation;
- the append-only ledger, the explicit release, and no content or secrets in the ledger;
- the benchmark refusing to start and sending nothing when the gate fails.

**Remaining uncertainty:**
1. **Usage we didn't make** is only as visible as Cloudflare's analytics. If someone uses the account from elsewhere
   and the analytics haven't shown it yet, the gate can't see it. The 2,000-neuron gap between the 8,000 ceiling and
   the 10,000 free allocation is the margin for that.
2. **Unreported responses longer than 2,048 tokens.** The worst case assumes at most 2,048 output tokens for a request
   with no `max_tokens` and no reported usage. Track B agent steps set no `max_tokens`, as for Groq, so a longer
   unreported response would be undercounted until the analytics show it. A normal response reports its tokens
   exactly.
3. **Overshoot on a reported response.** A response that reports more than its worst case can take one run past its
   reservation, by at most that difference. It is recorded exactly, and the next request is then refused.
4. **Clock skew** at an hour boundary may put one request in a different hour on each side. That overcounts once,
   which is the safe direction.
5. **The plan is still unreadable** (no *Billing: Read*). The 8,000 ceiling below the 10,000 free allocation makes
   the plan irrelevant to cost.

## 14. G2.14.2: GPT-OSS 120B Track B DEFERRED; integration defect found (2026-11-11)

**Owner decision:** GPT-OSS 120B's Track B evaluation is **deferred**. It is not passed and not approved. No GPT-OSS
batch is to be run. Cloudflare GPT-OSS keeps exactly its current standing: gateway-only Cloud mode, with the
preliminary Track A results of G2.12 unregistered.

**What happened.** Batch 1 had been approved and started at 09:03 UTC. The deferral arrived while it was running, and
the run was stopped at about 09:10–09:11 UTC. I checked that no benchmark process was left running.

| | |
|---|---|
| Turns recorded | 7 of 16, all `harness` (`bad_request`): no quality turn, so nothing to score |
| Requests | 16: 8 first steps measured (318.2 neurons), 8 follow-ups refused by Cloudflare (0) |
| Accounting | Each refusal recorded at 0. A worst-case allowance of 314.6 neurons was recorded explicitly for a request that may have been in flight when the run was stopped. The open reservation (`benchmark-B-20261111T090328-f65bd9`) was released explicitly with `--release`. The leftover synthetic temporary workspace was deleted. |
| Usage after | 2,844.5 neurons today (conservative), 0 reserved |
| Results | `benchmarks/results/g214-b2-cf-oss-1/`: kept as recorded, marked `ABORTED.json` (not evidence, never to be registered or rescored) |

**Integration defect** (ours, not the model's):
- In every turn, GPT-OSS's first agent step returned a valid native tool call (`list_todos` or `add_todo`), which ran
  on the synthetic store.
- The **follow-up step**, carrying the tool result back, was refused with **HTTP 400**.
- The G2.14 pre-flight tested only single-step tool calls, so it couldn't catch this.
- **Likely cause:** CrewAI gives the assistant tool-call message `content: None`, and LiteLLM leaves the key out of
  the request body. OpenAI accepts that; Cloudflare's chat-completions schema appears to require `content` on every
  message.

**Fix (offline, unverified against the live API):** for `@cf/` models only, the agent route now sends `"content": ""`
on such messages (`llm._cloudflare_messages`). Groq's messages are unchanged, and a test checks both.

**Verifying it needs your approval:** about 2 requests (one tool call, then its follow-up) on one model, under 100
neurons. Until it is verified, no Cloudflare model can run Track B, so Qwen's Track B also waits on it.

**Ledger fix:** an unchanged analytics reading was written as a new peak more than once, because an unrounded value
was compared with a rounded one. Totals were unaffected, since they take the maximum. A test covers it.
