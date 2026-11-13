# G3.4: per-person usage and cost limits

Date 2026-11-12. **Not committed.**

| Status | |
|---|---|
| Implemented | `src/personal_agent/usage_controls.py` (limits, prices, the shared ledger, the guard on every model call); wired into the three model-call paths in `llm.py`, the hosted chat session (`demo/session.py`), hosted task steps (`task_service.hosted_admission`) and the hosted page (`demo/app.py`); settings in `demo/config.py` (`load_usage`) |
| Tested offline | yes. 52 tests in `tests/test_usage_controls.py`, with synthetic people and a fake provider. No request leaves the computer and nothing is paid. |
| Tested against a real service | **no.** The ledger's PostgreSQL path has 2 tests that run only with `PA_TEST_DATABASE_URL` (a local test database). They were skipped here because no local PostgreSQL was running. |
| Integrated | the hosted app, **off by default** (`PA_USAGE_CONTROLS` unset = off). The private app never opens a usage scope, so nothing changes there. |
| Requires approval | turning it on in a deployed app; the hosted model's real price; a managed database |

## 1. What is checked, and when

Each remote model call made for a signed-in person is checked **before it is sent**, in this order:

1. **Their own daily limits** (`UserLimits`, per UTC day):
   - model requests;
   - input tokens;
   - output tokens;
   - estimated cost;
   - requests running at once;
   - the longest answer one call may ask for (`max_tokens`).
2. **The shared limits** (everyone together):
   - each provider's requests, tokens and requests at once (`ProviderLimits`);
   - Cloudflare's neurons (the shared neuron ceiling);
   - the app's estimated spending per day (`UsagePolicy.daily_cost_usd`).
3. **The G0.3 per-minute token window** (`budget.guarded`), **unchanged**. It sits inside the usage check: when G0.3
   refuses a call, the usage reservation is released.

A whole message is also checked before it starts (`usage_controls.enter`):
- It takes a running-request slot, for the person and for the provider.
- If a daily limit is already used up, it is refused straight away. No tool runs, and the app's daily message budget
  isn't touched.

**No silent fallback.**
- A refused call is never retried, never waits, and is never sent to another model or provider.
- A model with no shared limits or no price is **refused** (`model_unavailable`), not replaced.
- The messages say so: "No other model was used instead."

### Order in the hosted chat session

1. input length
2. personal data
3. the session's quota
4. the process's concurrency limit
5. **the person's usage limits (new)**
6. the app's daily message budget
7. the answer, with each call checked again (person and shared limits, then G0.3)

## 2. Fairness: one person can't use up everyone's allowance

`UsagePolicy` refuses, when the settings load, any configuration where:
- one person's daily allowance (requests, tokens or cost) is more than `user_share` of a shared one (default 0.25); or
- one person's requests at once are not fewer than the provider's.

So at least `1 / user_share` people (4 by default) always fit inside the shared limits. A test fills a provider's
allowance with four people. Each one stops at their own limit first, and only the fifth is refused for capacity.

## 3. How a call is counted

The ledger (`UsageLedger`) lives in the same database as the people's data:
- PostgreSQL in production;
- a SQLite file on one machine.

Every write is one short transaction under one lock (`BEGIN IMMEDIATE` on SQLite, an advisory lock on PostgreSQL), so
several processes and threads can't both take the last unit of a limit. A test runs 8 people at once against 60 shared
requests: exactly 60 are sent.

| Moment | What happens |
|---|---|
| Before sending | The **estimate** is reserved: the prompt's size (characters ÷ 3, as G0.3 counts) plus all of `max_tokens` (the person's output limit when a call sets none), priced. |
| Success | Settled to the tokens the provider **reported**. If it reported none, the whole estimate stays counted. |
| Refused before sending (G0.3) or by the provider (a 4xx, 429 included) | **Released.** It was never processed. |
| Failed or timed out after sending | The estimate **stays counted**: it may have been processed. |
| Groq's 400 `tool_use_failed` | The estimate **stays counted** (`failed`). The model did generate a reply, a tool call Groq couldn't parse, and Groq's error carries it. Added 2026-11-13: the agent live check saw it on 2 of 7 turns (`docs/agent-live-check.md` §6). |
| The process dies mid-call | The estimate stays counted. Its running-request slot expires after 15 minutes. |

Days are UTC. Totals start again at midnight UTC.

## 4. What is recorded

**One record per model call** goes into the person's own rows, through `TenantStore.record_usage`. Those rows are
deleted with their account. Each record holds:
- time;
- provider;
- model;
- input and output tokens;
- estimated cost;
- outcome: `ok`, `refused` (by the provider), `failed`, `timeout`, or `budget` (refused by our limits).

**Numbers only:** never a prompt, an answer or a key. A test checks the whole database for the prompt's words.

A message refused **before** any call isn't a call, so it gets no call record. It goes in the content-free decision
record (`refused_usage_quota` and the others in `decisions.REASONS`).

The ledger's own totals are per person (by tenant id, a hash), per provider and for the app. `forget_user` deletes a
person's totals; account deletion in G3.5 must call it.

## 5. Messages

| Code | When | The person reads (shortened) |
|---|---|---|
| `quota` | their own daily limit | "You've reached your daily limit for {model requests / input tokens / output tokens / estimated cost}. It resets at midnight UTC. Nothing was sent." |
| `busy` | their own requests at once | "You already have a request running…" |
| `provider_capacity` | the provider's shared daily requests, tokens or neurons | "Today's shared capacity for this model (…) is used up… No other model was used instead." |
| `provider_busy` | the provider's shared requests at once | "The model is busy with other people's requests right now…" |
| `budget` | the app's daily spending | "The app has reached its spending budget for today…" |
| `model_unavailable` | no shared limits or no price for the model | "This model isn't available here: … No other model was used instead." |
| `output_too_large` | a call asks for more than the person's output limit | "That request asks for a longer answer (…) than your limit allows." |
| `unavailable` | the ledger can't be read or written | "Your usage can't be checked right now…" (**fail closed**) |
| provider error | the provider failed | unchanged: `failures.py`'s existing messages |

When a refusal comes after an earlier call of the same message was sent, the message says "The rest of this answer
was not sent" instead of "Nothing was sent", as G0.3 does.

## 6. Settings (hosted app; Streamlit secrets or environment)

| Setting | Default | Range |
|---|---|---|
| `PA_USAGE_CONTROLS` | `off` | `off` / `on`. **On needs database storage and sign-in**; otherwise the app stops. |
| `PA_USAGE_PRICE_INPUT_PER_M`, `PA_USAGE_PRICE_OUTPUT_PER_M` | **required when on** | the hosted model's US dollars per million tokens. **There is no built-in Groq price**: the operator sets it from Groq's current pricing page. |
| `PA_USAGE_USER_DAILY_REQUESTS` | 150 | 1–2,000 |
| `PA_USAGE_USER_DAILY_INPUT_TOKENS` | 34,000 | 1–2,000,000 |
| `PA_USAGE_USER_DAILY_OUTPUT_TOKENS` | 6,000 | 1–500,000, and at least `PA_USAGE_USER_MAX_OUTPUT_TOKENS` |
| `PA_USAGE_USER_DAILY_COST_USD` | 0.06 | 0.0001–50, and at least one longest answer's cost |
| `PA_USAGE_USER_MAX_CONCURRENT` | 1 | 1–4 |
| `PA_USAGE_USER_MAX_OUTPUT_TOKENS` | 600 | 350–2,000. The planner asks for 350, and a call asking for more than this is refused. |
| `PA_USAGE_PROVIDER_DAILY_REQUESTS` | 800 | 1–1,000 (Groq's own daily requests) |
| `PA_USAGE_PROVIDER_DAILY_TOKENS` | 160,000 | 1–200,000 (Groq's own daily tokens) |
| `PA_USAGE_PROVIDER_MAX_CONCURRENT` | `PA_DEMO_MAX_CONCURRENT` (2) | 2–16 |
| `PA_USAGE_DAILY_COST_USD` | 0.25 | 0.0001–500 |
| `PA_USAGE_USER_SHARE` | 0.25 | 0.01–0.5 |

Rules for these settings:
- A value out of range, not a number, or unfair (§2) **stops the app**. It never falls back to a default.
- So do two inconsistent ones, each of which would refuse every full-length answer:
  - a person's daily output below one answer's `PA_USAGE_USER_MAX_OUTPUT_TOKENS`;
  - a person's daily cost below that answer's cost.
- Every one of them is a secret name the page copies server-side only. None is shown on the page.

### Why these defaults (changed 2026-11-13)

Groq's own daily limits for `qwen/qwen3.8-27b`:
- **1,000 requests and 200,000 tokens**, for the whole organisation;
- from its rate-limits page, and confirmed by its `x-ratelimit-limit-requests` header on the 2026-11-13 live check.

**The problem:** the shared token default was **400,000, twice Groq's limit**. Past 200,000 Groq would refuse with a 429. A person would get a provider error instead of the app's own clear "shared capacity is used up" message.

**The defaults now follow from Groq's limits:**

1. **Shared limits are 80% of Groq's:** 800 requests and 160,000 tokens.
   - The rest leaves room for the account's other keys (local development, live checks) and for estimation.
   - It's the same idea as the per-minute window, which uses 5,800 of Groq's 8,000.
   - Settings above Groq's own limits now stop the app (`demo/config.GROQ_DAILY_REQUESTS` and `GROQ_DAILY_TOKENS`). **Raise those two constants with the Groq plan.**
2. **One person gets at most a quarter:** 40,000 tokens.
   - Split about 85/15, like real chat traffic: 34,000 input and 6,000 output.
   - 6,000 output tokens is 10 full-length answers.
   - 150 requests is under a quarter of 800.
3. **A person's cost limit is a backstop:**
   - At $0.80 / $4.00 per million, a full token allowance costs $0.0512, so the token limits run out first.
   - $0.06 sits just above it, and within a quarter of the app's budget.
4. **The app's spending budget is $0.25 a day:**
   - It must be at least $0.06 ÷ 0.25 = $0.24.
   - Four full allowances, which is all the shared tokens, cost about $0.20.

The fairness rule holds exactly: 4 × 40,000 = 160,000. Tested in `test_usage_controls.py`:
- the defaults against Groq's limits;
- settings above them stopping the app;
- four people filling the shared tokens and a fifth refused;
- 800 shared requests, then a refusal.

**Cloudflare** prices come from its neuron rates (`cloudflare_ledger.NEURONS_PER_M`) × $0.011 per 1,000 neurons
(`usage_controls.cloudflare_prices`). A Cloudflare provider must have a neuron ceiling. Cloudflare isn't used by the
hosted app today: it stays gateway-only in the private app, and nothing in G2.15 changed.

## 7. Tests (`tests/test_usage_controls.py`: 65, plus 2 on PostgreSQL)

**Fixed in G3.5:** with usage limits on, the hosted chat couldn't start (`DemoChatSession` used its model before
defining it; these tests had attached the scope after building the session). A regression test now builds the
session with its scope and checks answers are capped at the person's output limit.

- **Settings:**
  - fairness (requests, tokens, cost, requests at once);
  - share bounds;
  - Cloudflare needs a neuron ceiling;
  - user limits must be real positive numbers;
  - hosted settings are off by default, need a price when on, and unsafe values stop the app.
- **Cost and tokens:**
  - price per million;
  - Cloudflare's neuron pricing;
  - a call's estimate;
  - provider and model taken from the model string.
- **Token accounting:**
  - settled to reported usage;
  - no usage reported keeps the estimate;
  - records hold numbers only.
- **Per-person limits:**
  - each of requests, input tokens, output tokens and cost refuses before sending;
  - a used-up person is refused before the message starts, with no slot left behind;
  - an oversized `max_tokens` is refused;
  - a new UTC day starts again.
- **Shared limits:**
  - provider requests (four people fill it, the fifth is refused);
  - provider tokens;
  - the app's spending;
  - Cloudflare neurons.
- **Requests at once:**
  - per person and per provider;
  - a message holds its slot until it closes;
  - a dead process's slot expires;
  - 8 people on 8 threads never pass 60 shared requests.
- **Failed requests:**
  - 429 and 400 are released (`refused`), as is Groq's `invalid_api_key`;
  - Groq's 400 `tool_use_failed` is kept (`failed`), whether its code is in the message or only in the body;
  - a G0.3 refusal is released (`budget`);
  - a timeout is kept (`timeout`);
  - a 500 is kept (`failed`);
  - a refusal partway through a message says so;
  - an unusable ledger refuses everything.
- **No automatic fallback:**
  - an unpriced model and an unknown model are refused, never replaced;
  - a refusal is classified as the app's own budget failure, with its decision code.
- **Real call sites:**
  - `llm.single_request` is checked, settled and recorded;
  - the **G0.3 window still refuses inside**, and the reservation is released;
  - without a person, nothing is checked.
- **Hosted session and tasks:**
  - each person's usage is recorded separately (isolation);
  - a used-up person gets a clear refusal, nothing is sent, and the app's message budget isn't taken, while another
    person is unaffected;
  - a hosted task step is refused by the person's limits.
- **Page:**
  - usage limits need database storage;
  - a signed-in person gets their usage scope, and signing out drops it.
- **Each database:**
  - limits, accounting, slots and account forgetting;
  - many people at once;
  - on SQLite, and on PostgreSQL when `PA_TEST_DATABASE_URL` is set.

## 8. Not done here

- **Not run against PostgreSQL** in this session (no local server was running). Run the 2 gated tests with
  `PA_TEST_DATABASE_URL` before staging.
- **No real price for the hosted Groq model** is built in: the operator must set it. Turning the controls on is an
  approval step.
- **The usage view and account deletion** came in G3.5 (`docs/g3.5-streamlit-application.md`); deletion calls
  `UsageLedger.forget_user`.
- **Estimates are estimates.** Cost uses a configured price, not the provider's bill. Prompt tokens are counted at
  3 characters per token, as G0.3 does.
- **Old totals** are kept until `UsageLedger.prune` (35 days by default) is run. Nothing schedules it yet.
