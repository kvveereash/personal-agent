"""A controlled live check of the hosted model through Groq (docs/groq-live-check.md).

    python scripts/groq_live_check.py               # the plan only: requests, caps, worst-case cost. No network.
    python scripts/groq_live_check.py --live --approve "send 8 groq requests"

What it checks, with synthetic people only: real Qwen 3.8 27B answers (single and streamed), token usage settled to
what Groq reported, the estimated cost, per-person request and cost limits, the shared daily provider limits and the
app's spending budget, a provider error (an invalid key: 401), no automatic switch to another model, and each person's
usage kept apart, also when two people's requests run at the same time.

Safety, enforced in code:
- At most MAX_NETWORK_CALLS requests reach Groq. A fuse around litellm.completion refuses any further one BEFORE it is
  sent, and refuses any model other than the hosted one (no other Groq model, no Cloudflare).
- Every request asks for at most MAX_OUTPUT_TOKENS tokens; the plan's worst-case cost must stay under COST_CAP_USD.
- Nothing is retried. Refusals by the app's own limits happen before anything is sent.
- Isolated: a new temporary folder holds the usage ledger (SQLite) and the per-minute budget file. PA_DATABASE_URL and
  every staging or production database are never used.
- The key comes from GROQ_DEMO_API_KEY in the environment, or with --key-from-secrets that ONE value is read from
  .streamlit/secrets.toml into this process's memory. It is never printed, logged or written; any error text that
  contained it would be redacted. The app's configured price (PA_USAGE_PRICE_INPUT_PER_M and _OUTPUT_PER_M, plain
  numbers) is read from the environment or that file and must equal Groq's published price, or nothing is sent.
- Output is numbers, outcomes and at most ANSWER_PREVIEW characters of each answer.
- It stops early when Groq's own headers say little quota is left.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
import tomllib
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MAX_NETWORK_CALLS = 8
MAX_OUTPUT_TOKENS = 64
COST_CAP_USD = 0.01
ANSWER_PREVIEW = 60
APPROVAL = "send 8 groq requests"
# Groq's published price for qwen/qwen3.8-27b (console.groq.com/docs/models, a Preview model), checked 2026-11-13.
# The app's configured price (PA_USAGE_PRICE_INPUT_PER_M and _OUTPUT_PER_M) must match it, or the check refuses.
OFFICIAL_INPUT_PER_M, OFFICIAL_OUTPUT_PER_M = 0.80, 4.00
# Stop before more requests when Groq's headers say fewer than these are left (its daily requests, per-minute tokens).
MIN_REQUESTS_LEFT, MIN_TOKENS_LEFT = 50, 2_000
INVALID_KEY = "invalid-key-for-the-401-check"  # not a key format: Groq answers 401 and processes nothing
ISSUER = "https://live-check.invalid"
PONG = [{"role": "user", "content": "Reply with exactly: pong"}]
SHORT = [{"role": "user", "content": "In one short sentence: what is the capital of France?"}]
SECRETS = ROOT / ".streamlit" / "secrets.toml"


@dataclass(frozen=True)
class Step:
    id: str
    purpose: str
    person: str
    kind: str  # "stream", "single", "concurrent", "invalid_key", "local"
    max_tokens: int
    network_calls: int  # requests this step may send to Groq
    expect: str


def plan_steps() -> list[Step]:
    return [
        Step("L1", "A real streamed answer through the hosted chat route, with its real system prompt", "A",
             "stream", MAX_OUTPUT_TOKENS, 1,
             "an answer; usage reported in the last chunk; A's ledger and record settled to Groq's numbers; "
             "Groq's remaining requests and tokens read from its headers"),
        Step("L2", "A real single request (the cloud gateway and ping path)", "A", "single", 16, 1,
             "an answer; A now has 2 'ok' records; cost = input x $0.80/M + output x $4.00/M"),
        Step("L3", "Another person's request: isolation", "B", "single", 16, 1,
             "B has 1 record; A's totals unchanged; the two people's totals add up to the provider's"),
        Step("L4", "Per-person request limit (C may make 1 request a day)", "C", "single", 16, 1,
             "1st request answered; the 2nd refused by the app ('model requests'), nothing sent"),
        Step("L5", "Per-person cost limit (D's allowance fits exactly one request's estimate)", "D", "single", 16, 1,
             "1st request answered; the 2nd refused by the app ('estimated cost'), nothing sent"),
        Step("L6", "Two people's streamed requests at the same moment", "A+B", "concurrent", 32, 2,
             "both answered; each settled to its own person; nothing crosses over"),
        Step("L7", "Provider error: an invalid key", "E", "invalid_key", 16, 1,
             "Groq answers 401; a clear error without the key; the reservation released (nothing counted); "
             "outcome 'refused'; no retry and no other model"),
        Step("X1", "Shared daily provider requests used up", "F", "local", 16, 0,
             "refused ('provider_capacity', requests) before sending"),
        Step("X2", "Shared daily provider tokens used up", "F", "local", 16, 0,
             "refused ('provider_capacity', tokens) before sending"),
        Step("X3", "The app's daily spending budget used up", "F", "local", 16, 0,
             "refused ('budget') before sending"),
        Step("X4", "A longer answer than the person's limit", "A", "local", MAX_OUTPUT_TOKENS + 1, 0,
             "refused ('output_too_large') before sending"),
        Step("X5", "No automatic model fallback: the configured backup model", "A", "local", 16, 0,
             "refused ('model_unavailable': no price) before sending; GPT-OSS never contacted"),
    ]


def worst_case(steps: list[Step]) -> dict:
    """Each request's most expensive outcome: its prompt (estimated as the app does, 3 characters a token, plus the
    chat template's few tokens) and all of its max_tokens. The 401 costs nothing; counted anyway, to be safe."""
    from personal_agent.demo.session import HOSTED_CHAT_PROMPT

    prompt_tokens = {"stream": (len(HOSTED_CHAT_PROMPT) + len(SHORT[0]["content"])) // 3 + 40,
                     "concurrent": len(SHORT[0]["content"]) // 3 + 40}
    total_in = total_out = 0
    for s in steps:
        if s.network_calls:
            total_in += s.network_calls * prompt_tokens.get(s.kind, len(PONG[0]["content"]) // 3 + 40)
            total_out += s.network_calls * s.max_tokens
    cost = (total_in * OFFICIAL_INPUT_PER_M + total_out * OFFICIAL_OUTPUT_PER_M) / 1_000_000
    return {"requests": sum(s.network_calls for s in steps), "input_tokens": total_in, "output_tokens": total_out,
            "cost_usd": round(cost, 6)}


# --- the key and the configured price ---

def configured_price(env, secrets: dict | None) -> tuple[float, float] | None:
    """The app's configured price (US dollars per million tokens), from the environment or the secrets file; None
    when neither sets both."""
    def get(name):
        value = env.get(name)
        if (value is None or str(value).strip() == "") and secrets is not None:
            value = secrets.get(name)
        return value
    raw = get("PA_USAGE_PRICE_INPUT_PER_M"), get("PA_USAGE_PRICE_OUTPUT_PER_M")
    if any(v is None or str(v).strip() == "" for v in raw):
        return None
    return float(str(raw[0]).strip()), float(str(raw[1]).strip())


def check_price(price: tuple[float, float] | None) -> str | None:
    """None when the configured price matches Groq's published one, else why not."""
    if price is None:
        return "the app has no configured price (PA_USAGE_PRICE_INPUT_PER_M and _OUTPUT_PER_M)"
    if abs(price[0] - OFFICIAL_INPUT_PER_M) > 1e-9 or abs(price[1] - OFFICIAL_OUTPUT_PER_M) > 1e-9:
        return (f"the configured price ({price[0]:g} / {price[1]:g} per million) differs from Groq's published "
                f"{OFFICIAL_INPUT_PER_M:g} / {OFFICIAL_OUTPUT_PER_M:g}: fix it before relying on cost limits")
    return None


def read_secrets() -> dict:
    return tomllib.loads(SECRETS.read_text(encoding="utf-8")) if SECRETS.is_file() else {}


class Redactor:
    def __init__(self, *secrets: str):
        self.secrets = [s for s in secrets if s]

    def __call__(self, text: object) -> str:
        text = str(text)
        for s in self.secrets:
            text = text.replace(s, "<redacted>")
        return text


# --- the fuse: the only way a request reaches Groq ---

class FuseBlown(RuntimeError):
    """A request this check did not plan: refused before it was sent."""


class Fuse:
    """Wraps litellm.completion: counts requests, refuses any beyond `limit` or for another model BEFORE sending,
    and keeps Groq's rate-limit headers (numbers only) from each answer."""

    def __init__(self, completion, model: str, limit: int = MAX_NETWORK_CALLS, max_output: int = MAX_OUTPUT_TOKENS):
        self.completion, self.model, self.limit, self.max_output = completion, model, limit, max_output
        self.sent: list[str] = []
        self.calls: list[dict] = []  # per request: the messages sent and any tool calls asked for (agent_live_check)
        self.headers: dict[str, str] = {}
        self.reported: list[tuple[int, int]] = []  # (prompt, completion) tokens exactly as Groq reported them
        self.lock = threading.Lock()

    def _note(self, usage) -> None:
        prompt, completion = getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)
        if isinstance(prompt, int) and isinstance(completion, int):
            with self.lock:
                self.reported.append((prompt, completion))

    def __call__(self, **kwargs):
        from personal_agent.diagnostics import rate_headers

        with self.lock:
            if kwargs.get("model") != self.model:
                raise FuseBlown(f"refused a request for another model ({kwargs.get('model')}): no fallback")
            if len(self.sent) >= self.limit:
                raise FuseBlown(f"refused request {len(self.sent) + 1}: the check may send at most {self.limit}")
            if not isinstance(kwargs.get("max_tokens"), int) or kwargs["max_tokens"] > self.max_output:
                raise FuseBlown(f"refused a request asking for more than {self.max_output} tokens")
            if kwargs.get("num_retries", 0) or kwargs.get("max_retries", 0):
                raise FuseBlown("refused a request that could be retried")
            self.sent.append(kwargs["model"])
            call = {"messages": list(kwargs.get("messages") or []), "tool_calls": []}
            self.calls.append(call)
        response = self.completion(**kwargs)
        if not kwargs.get("stream"):
            call["tool_calls"] = _asked_tools(response)
        hidden = getattr(response, "_hidden_params", None) or {}
        found = rate_headers(hidden.get("additional_headers") or hidden.get("headers"))
        if found:
            with self.lock:
                self.headers.update(found)
        if kwargs.get("stream"):
            return _Watched(response, self._note)
        self._note(getattr(response, "usage", None))
        return response


def _asked_tools(response) -> list[tuple[str, str]]:
    """(tool name, raw JSON arguments) for each tool call the model asked for in a response."""
    try:
        message = response.choices[0].message
        return [(c.function.name, c.function.arguments) for c in (getattr(message, "tool_calls", None) or [])]
    except Exception:
        return []


class _Watched:
    """A stream passed on unchanged, noting the usage Groq reports in its chunks."""

    def __init__(self, inner, note):
        self._inner, self._note_usage = inner, note
        self._hidden_params = getattr(inner, "_hidden_params", None) or {}

    def __iter__(self):
        for chunk in self._inner:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                self._note_usage(usage)
            yield chunk

    def __getattr__(self, name):
        return getattr(self._inner, name)


# --- the run ---

@dataclass
class Result:
    id: str
    purpose: str
    passed: bool
    detail: str
    network_calls: int
    answer: str = ""
    records: list = field(default_factory=list)


class Check:
    def __init__(self, workdir: Path, fuse: Fuse, redact: Redactor, env: dict | None = None):
        from personal_agent import db
        from personal_agent.demo.config import demo_provider
        from personal_agent.tenancy import Tenant
        from personal_agent.usage_controls import (Price, ProviderLimits, UsageLedger, UsagePolicy, UserLimits,
                                                   provider_of)

        self.workdir, self.fuse, self.redact, self.env = workdir, fuse, redact, env
        self.provider = demo_provider()
        self.provider_name, self.model = provider_of(self.provider.litellm_model)
        self.price = Price(OFFICIAL_INPUT_PER_M, OFFICIAL_OUTPUT_PER_M)
        self.shared = workdir / "live-check.db"
        self.ledger = UsageLedger(db.Database.sqlite(self.shared))
        self.people = {p: Tenant.from_claims(ISSUER, f"person-{p.lower()}") for p in "ABCDEF"}
        self.Price, self.ProviderLimits, self.UsagePolicy, self.UserLimits = Price, ProviderLimits, UsagePolicy, \
            UserLimits

    def policy(self, **user):
        """The check's own small policy (not the staging one), with the published price. Fair by construction:
        one person's allowance is at most a quarter of the shared one."""
        base = dict(daily_requests=10, daily_input_tokens=5_000, daily_output_tokens=1_000, daily_cost_usd=0.01,
                    max_concurrent=1, max_output_tokens=MAX_OUTPUT_TOKENS)
        base.update(user)
        return self.UsagePolicy(user=self.UserLimits(**base),
                                providers={self.provider_name: self.ProviderLimits(40, 40_000, 4)},
                                prices={(self.provider_name, self.model): self.price}, daily_cost_usd=0.04)

    def scope(self, person: str, policy=None):
        from personal_agent.sql_store import SqlStore, sqlite_connector
        from personal_agent.usage_controls import UsageScope

        store = SqlStore(sqlite_connector(self.shared), self.people[person])
        return UsageScope(self.people[person].id, self.provider_name, self.ledger, policy or self.policy(),
                          store.record_usage)

    def records(self, person: str) -> list:
        import datetime

        from personal_agent.sql_store import SqlStore, sqlite_connector

        rows = SqlStore(sqlite_connector(self.shared), self.people[person]).usage(
            datetime.datetime.now(datetime.timezone.utc).date())
        return [{"input": r.input_tokens, "output": r.output_tokens, "cost_usd": r.cost_usd, "outcome": r.outcome}
                for r in rows]

    def totals(self, person: str):
        return self.ledger.today(self.people[person].id)

    # one request inside a person's scope

    def single(self, person: str, messages, max_tokens: int, policy=None, env=None, provider=None) -> str:
        from personal_agent import usage_controls
        from personal_agent.llm import single_request

        with usage_controls.active(self.scope(person, policy)):
            return single_request(provider or self.provider, messages, max_tokens,
                                  env if env is not None else self.env).text

    def stream(self, person: str, messages, max_tokens: int) -> str:
        from personal_agent import usage_controls
        from personal_agent.llm import stream_reply

        with usage_controls.active(self.scope(person)):
            return stream_reply(self.provider, messages, max_tokens, env=self.env)

    def settled(self, person: str, count: int) -> tuple[bool, str]:
        """The person's last `count` records are 'ok', within the output cap, priced right, and the ledger's totals
        equal the records' sums."""
        recs = self.records(person)
        t = self.totals(person)
        ok = [r for r in recs if r["outcome"] == "ok"]
        problems = []
        if len(ok) != count:
            problems.append(f"{len(ok)} ok records, expected {count}")
        for r in ok:
            if r["input"] <= 0 or not 0 < r["output"] <= MAX_OUTPUT_TOKENS:
                problems.append(f"unexpected tokens {r['input']}/{r['output']}")
            if abs(r["cost_usd"] - round(self.price.cost(r["input"], r["output"]), 8)) > 1e-8:
                problems.append("cost differs from the price")
            if (r["input"], r["output"]) not in self.fuse.reported:  # the app's estimate, not Groq's numbers
                problems.append("not settled to the usage Groq reported")
        if (t.requests, t.input_tokens, t.output_tokens) != (len(ok), sum(r["input"] for r in ok),
                                                             sum(r["output"] for r in ok)):
            problems.append("ledger totals differ from the records")
        return not problems, "; ".join(problems) or (
            f"{count} settled: {t.input_tokens} in / {t.output_tokens} out tokens, ${t.cost_usd:.8f}")

    def refused(self, fn, code: str) -> tuple[bool, str]:
        """fn must be refused by the app with `code`, and send nothing."""
        before = len(self.fuse.sent)
        try:
            fn()
        except Exception as exc:  # single_request wraps the refusal in ProviderUnavailable
            cur, found = exc, None
            while cur is not None and found is None:
                if type(cur).__name__ == "UsageRefused":
                    found = cur
                cur = cur.__cause__ or cur.__context__
            sent = len(self.fuse.sent) - before
            if found is not None and found.code == code and sent == 0:
                return True, f"refused ({code}), nothing sent: {self.redact(found)}"
            return False, f"wrong refusal: {type(exc).__name__}, code {getattr(found, 'code', None)}, sent {sent}"
        return False, "was not refused"

    def quota_ok(self) -> tuple[bool, str]:
        h = self.fuse.headers
        req, tok = h.get("x-ratelimit-remaining-requests"), h.get("x-ratelimit-remaining-tokens")
        text = f"Groq says: {req or '?'} requests left today, {tok or '?'} tokens left this minute"
        if (req or "").isdigit() and int(req) < MIN_REQUESTS_LEFT:
            return False, text + f" (below {MIN_REQUESTS_LEFT}: stopping)"
        if (tok or "").isdigit() and int(tok) < MIN_TOKENS_LEFT:
            return False, text + f" (below {MIN_TOKENS_LEFT}: stopping)"
        return True, text

    @contextmanager
    def separate_ledger(self, name: str):
        """Use another new ledger file (in this check's folder) inside the block."""
        from personal_agent import db
        from personal_agent.usage_controls import UsageLedger

        saved = self.ledger, self.shared
        self.shared = self.workdir / f"{name}.db"
        self.ledger = UsageLedger(db.Database.sqlite(self.shared))
        try:
            yield
        finally:
            self.ledger, self.shared = saved

    def seed_shared(self, requests: int = 0, tokens: int = 0, cost: float = 0.0) -> None:
        """Count usage by a synthetic 'others' person directly in this check's own ledger (no request), so a shared
        limit is nearly used up."""
        from personal_agent.usage_controls import Estimate

        big = self.UsagePolicy(user=self.UserLimits(daily_requests=1_000, daily_input_tokens=10_000_000,
                                                    daily_output_tokens=1_000_000, daily_cost_usd=100.0,
                                                    max_concurrent=1),
                               providers={self.provider_name: self.ProviderLimits(1_000_000, 100_000_000, 4)},
                               prices={(self.provider_name, self.model): self.price}, daily_cost_usd=1_000.0)
        for n in range(requests):
            self.ledger.admit(f"others-{n}", self.provider_name, big, Estimate(0, 0, 0.0, 0.0))
        if tokens or cost:
            self.ledger.admit("others-x", self.provider_name, big, Estimate(tokens, 0, cost, 0.0))


def run_live(check: Check) -> list[Result]:
    from personal_agent.demo.config import demo_backup_provider
    from personal_agent.demo.session import HOSTED_CHAT_PROMPT
    from personal_agent.usage_controls import BUDGET, CAPACITY, MODEL_UNAVAILABLE, OUTPUT_TOO_LARGE, QUOTA, estimate

    results: list[Result] = []
    steps = {s.id: s for s in plan_steps()}

    def record(step_id, passed, detail, before, answer=""):
        s = steps[step_id]
        results.append(Result(s.id, s.purpose, passed, check.redact(detail), len(check.fuse.sent) - before,
                              check.redact(answer)[:ANSWER_PREVIEW]))
        print(f"  {'PASS' if passed else 'FAIL'} {s.id} {s.purpose}: {results[-1].detail}"
              + (f" | answer: {results[-1].answer!r}" if answer else ""))
        return passed

    def attempt(step_id, body):
        before = len(check.fuse.sent)
        try:
            passed, detail, answer = body()
        except Exception as exc:
            passed, detail, answer = False, f"{type(exc).__name__}: {exc}", ""
        return record(step_id, passed, detail, before, answer)

    # L1: streamed, with the hosted chat's real system prompt; then read Groq's quota from its headers
    def l1():
        text = check.stream("A", [{"role": "system", "content": HOSTED_CHAT_PROMPT}, *SHORT], MAX_OUTPUT_TOKENS)
        ok, detail = check.settled("A", 1)
        quota, qdetail = check.quota_ok()
        return ok and bool(text.strip()) and quota, f"{detail}. {qdetail}", text
    if not attempt("L1", l1):
        return results  # the first real answer failed or quota is low: stop before anything else is sent

    def l2():
        text = check.single("A", PONG, 16)
        ok, detail = check.settled("A", 2)
        return ok and bool(text.strip()), detail, text
    attempt("L2", l2)

    def l3():
        a_before = check.totals("A")
        text = check.single("B", PONG, 16)
        ok, detail = check.settled("B", 1)
        a_after = check.totals("A")
        shared = check.ledger.provider_today(check.provider_name)
        people = [check.totals(p) for p in "AB"]
        adds_up = (shared.requests, shared.input_tokens) == (sum(t.requests for t in people),
                                                              sum(t.input_tokens for t in people))
        return ok and a_before == a_after and adds_up, f"{detail}; A unchanged: {a_before == a_after}; " \
                                                       f"A + B = shared: {adds_up}", text
    attempt("L3", l3)

    def l4():
        pol = check.policy(daily_requests=1)
        text = check.single("C", PONG, 16, policy=pol)
        ok, detail = check.settled("C", 1)
        refused, rdetail = check.refused(lambda: check.single("C", PONG, 16, policy=pol), QUOTA)
        return ok and refused and "model requests" in rdetail, f"{detail}; then {rdetail}", text
    attempt("L4", l4)

    def l5():
        params = {"model": check.provider.litellm_model, "messages": PONG, "max_tokens": 16}
        one = estimate(params, check.provider_name, check.model, check.price, MAX_OUTPUT_TOKENS).cost_usd
        pol = check.policy(daily_cost_usd=round(one * 1.05, 10))
        text = check.single("D", PONG, 16, policy=pol)
        ok, detail = check.settled("D", 1)
        refused, rdetail = check.refused(lambda: check.single("D", PONG, 16, policy=pol), QUOTA)
        return ok and refused and "estimated cost" in rdetail, f"{detail}; then {rdetail}", text
    attempt("L5", l5)

    def l6():
        before = {p: check.totals(p) for p in "AB"}
        answers, errors = {}, []

        def ask(p):
            try:
                answers[p] = check.stream(p, [SHORT[0]], 32)
            except Exception as exc:
                errors.append(f"{p}: {type(exc).__name__}: {exc}")
        threads = [threading.Thread(target=ask, args=(p,)) for p in "AB"]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        oka, da = check.settled("A", 3)
        okb, db_ = check.settled("B", 2)
        grew = all(check.totals(p).requests == before[p].requests + 1 for p in "AB")
        return not errors and oka and okb and grew and all(answers.get(p, "").strip() for p in "AB"), \
            f"A: {da}; B: {db_}; each +1 request: {grew}" + (f"; errors: {errors}" if errors else ""), \
            answers.get("A", "")
    attempt("L6", l6)

    def l7():
        from personal_agent.llm import ProviderUnavailable

        before_sent = len(check.fuse.sent)
        try:
            check.single("E", PONG, 16, env={check.provider.api_key_env: INVALID_KEY})
            return False, "the invalid key was accepted", ""
        except ProviderUnavailable as exc:
            message = check.redact(exc)
            recs, t = check.records("E"), check.totals("E")
            sent = len(check.fuse.sent) - before_sent
            ok = (sent == 1 and [r["outcome"] for r in recs] == ["refused"] and t.requests == 0
                  and t.input_tokens == 0 and INVALID_KEY not in str(exc) and set(check.fuse.sent) == {
                      check.provider.litellm_model})
            return ok, f"sent {sent}, outcome {[r['outcome'] for r in recs]}, counted {t.requests} requests, " \
                       f"message: {message[:120]}", ""
    attempt("L7", l7)

    # X1-X5: refused by the app before anything is sent (no request reaches Groq). Each shared limit gets its own
    # ledger file, so one used-up limit can't be the reason another check is refused.
    def shared_refusal(name, code, what, **seed):
        def body():
            with check.separate_ledger(name):
                check.seed_shared(**seed)  # the check's shared limits: 40 requests, 40,000 tokens, $0.04 a day
                ok, detail = check.refused(lambda: check.single("F", PONG, 16), code)
            return ok and what in detail, detail, ""
        return body
    attempt("X1", shared_refusal("x1", CAPACITY, "requests", requests=40))
    attempt("X2", shared_refusal("x2", CAPACITY, "tokens", tokens=40_000))
    attempt("X3", shared_refusal("x3", BUDGET, "spending budget", cost=0.04))

    def x4():
        ok, detail = check.refused(lambda: check.single("A", PONG, MAX_OUTPUT_TOKENS + 1), OUTPUT_TOO_LARGE)
        return ok, detail, ""
    attempt("X4", x4)

    def x5():
        ok, detail = check.refused(lambda: check.single("A", PONG, 16, provider=demo_backup_provider()),
                                   MODEL_UNAVAILABLE)
        never = set(check.fuse.sent) == {check.provider.litellm_model}
        return ok and never and "No other model" in detail, f"{detail}; models contacted: {sorted(set(check.fuse.sent))}", ""
    attempt("X5", x5)
    return results


def print_plan(steps: list[Step]) -> None:
    w = worst_case(steps)
    print("Groq live check: the plan (nothing is sent in this mode)\n")
    print(f"Model: qwen/qwen3.8-27b on Groq. Price: ${OFFICIAL_INPUT_PER_M:.2f} input / ${OFFICIAL_OUTPUT_PER_M:.2f} "
          f"output per million tokens (Groq's published price, a Preview model).\n")
    for s in steps:
        sends = f"{s.network_calls} request(s) to Groq" if s.network_calls else "nothing sent"
        print(f"{s.id}  [{s.person}] {s.purpose}\n     max output {s.max_tokens} tokens; {sends}\n     expect: {s.expect}")
    print(f"\nWorst case: {w['requests']} requests, about {w['input_tokens']} input + {w['output_tokens']} output "
          f"tokens, ${w['cost_usd']:.6f} (cap ${COST_CAP_USD}).")
    print(f'To run it: python scripts/groq_live_check.py --live --approve "{APPROVAL}"')


def main(argv: list[str] | None = None, completion=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--live", action="store_true", help="send the planned requests (needs --approve)")
    parser.add_argument("--approve", default="", help=f'exactly "{APPROVAL}"')
    parser.add_argument("--key-from-secrets", action="store_true",
                        help="read GROQ_DEMO_API_KEY (only that value) from .streamlit/secrets.toml, in memory")
    parser.add_argument("--report", type=Path, default=None, help="where to write the JSON report (numbers only)")
    args = parser.parse_args(argv)

    steps = plan_steps()
    w = worst_case(steps)
    if w["requests"] > MAX_NETWORK_CALLS or w["cost_usd"] > COST_CAP_USD:
        print("The plan exceeds its own caps; refusing.")
        return 2
    if not args.live:
        print_plan(steps)
        return 0
    if args.approve != APPROVAL:
        print(f'Refused: --live needs --approve "{APPROVAL}". Nothing was sent.')
        return 2

    from personal_agent.demo.config import DEMO_KEY_ENV

    secrets = read_secrets() if args.key_from_secrets else None
    key = (secrets or {}).get(DEMO_KEY_ENV) if args.key_from_secrets else os.environ.get(DEMO_KEY_ENV)
    if not key:
        print(f"Refused: {DEMO_KEY_ENV} is not set{' in the secrets file' if args.key_from_secrets else ''}. "
              "Nothing was sent.")
        return 2
    problem = check_price(configured_price(os.environ, secrets if secrets is not None else read_secrets()))
    if problem:
        print(f"Refused: {problem}. Nothing was sent.")
        return 2

    import litellm

    from personal_agent import budget
    from personal_agent.demo.config import demo_provider

    redact = Redactor(key)
    workdir = Path(tempfile.mkdtemp(prefix="pa-groq-live-"))
    fuse = Fuse(completion or litellm.completion, demo_provider().litellm_model)
    env = {DEMO_KEY_ENV: key}
    original = litellm.completion
    litellm.completion = fuse
    budget.enable(budget.TokenBudget(workdir / "tokens.json", budget.DEFAULT_TOKENS_PER_MINUTE,
                                     primary_model=demo_provider().litellm_model))
    started = time.time()
    try:
        print(f"Groq live check: up to {MAX_NETWORK_CALLS} requests, isolated ledger in {workdir}\n")
        results = run_live(Check(workdir, fuse, redact, env))
    finally:
        litellm.completion = original
        budget.disable()
    passed = sum(r.passed for r in results)
    print(f"\n{passed} of {len(results)} checks passed; {len(fuse.sent)} requests sent to Groq, all to "
          f"{sorted(set(fuse.sent)) or 'none'}; {time.time() - started:.1f} s.")
    report = {"model": demo_provider().litellm_model, "requests_sent": len(fuse.sent),
              "groq_headers": {k: v for k, v in fuse.headers.items() if k.startswith("x-ratelimit-")},
              "results": [asdict(r) for r in results]}
    out = args.report or workdir / "report.json"
    out.write_text(redact(json.dumps(report, indent=2)), encoding="utf-8")
    print(f"Report (numbers only): {out}")
    return 0 if results and passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
