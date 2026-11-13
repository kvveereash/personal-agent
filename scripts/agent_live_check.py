"""A controlled live check of the tool-using agent (CrewAI) through Groq (docs/agent-live-check.md).

    python scripts/agent_live_check.py               # the plan only: scenarios, caps, worst-case cost. No network.
    python scripts/agent_live_check.py --live --approve "send up to 14 groq agent requests" --key-from-secrets

The real hosted agent path: agent.Assistant -> CrewAI -> LiteLLM -> Groq, with each person's own tenant-scoped to-do
store (tenant_storage.TenantTodos on one shared temporary SQLite file), the per-person and shared usage limits
(usage_controls) and the per-minute token window with agent admission (budget), as the hosted app runs them.

It checks that Qwen 3.8 27B asks for tool calls, that their arguments are parsed and the tools run deterministically
on the person's own store, that each tool's result goes back to the model, token usage and cost, per-person and shared
limits (also partway through an agent run, after a tool ran), the deletion consent (refused), tenant isolation (a
person can neither see nor change another's to-dos), a provider error (an invalid key), and no other model.

Safety, enforced in code:
- Only the four to-do tools, on synthetic people's to-dos in a new temporary folder. No notes, memory or web tools,
  no files, no network but Groq. Deletion asks `confirm`, which always says no here.
- At most MAX_NETWORK_CALLS requests reach Groq (groq_live_check.Fuse): any further one, any other model, a longer
  answer than MAX_OUTPUT_TOKENS or a retry is refused before it is sent. One try per call (agent.one_try_per_call).
- Its own small usage policy and ledger (never the staging database); the per-minute window as on the hosted app, and
  the run waits between scenarios until the next one fits (never past Groq's 8,000 tokens a minute).
- The key: GROQ_DEMO_API_KEY from the environment, or that one value from .streamlit/secrets.toml with
  --key-from-secrets. Never printed or written; error text is redacted. The configured price must equal Groq's.
- Output: numbers, tool names, outcomes and at most ANSWER_PREVIEW characters of each answer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import groq_live_check as glc  # noqa: E402  (the fuse, price check, key handling and redaction)

MAX_NETWORK_CALLS = 14
MAX_OUTPUT_TOKENS = 300  # a tool call needs ~50 tokens; a one-sentence answer well under 300
COST_CAP_USD = 0.05
ANSWER_PREVIEW = 80
APPROVAL = "send up to 14 groq agent requests"
ESTIMATED_INPUT_PER_CALL = 2_100  # measured offline: 1,696-1,742 by the app's estimate for these 4 tools; margin
PACE_TOKENS = 4_000  # what one scenario's first call holds in the per-minute window (call + room for its second)
MAX_WAIT_S = 90
ISSUER = "https://agent-check.invalid"
TODO_GROUP = frozenset({"todos"})


@dataclass(frozen=True)
class Scenario:
    id: str
    person: str
    request: str  # {placeholders} are filled at run time with that person's to-do numbers
    expect_tools: tuple[str, ...]  # tool names the model should ask for (in this order, at least)
    expected: str
    calls: int  # requests it should send
    max_calls: int  # at most (the model may take one extra look, e.g. list before complete)


def scenarios() -> list[Scenario]:
    return [
        Scenario("T1", "A", "Add 'buy oat milk' to my to-do list.", ("add_todo",),
                 "add_todo(title='buy oat milk'); the store holds it exactly once; the tool's 'Added #n buy oat milk' "
                 "goes back to the model; the answer names it", 2, 3),
        Scenario("T2", "A", "Mark to-do #{dentist} as done.", ("complete_todo",),
                 "complete_todo(todo_id=<A's 'call the dentist'>) with a whole number; that to-do is done", 2, 3),
        Scenario("T3", "B", "What is on my to-do list? Reply with the items only.", ("list_todos",),
                 "list_todos(); the tool result and answer hold B's 'fix the bike' and none of A's to-dos", 2, 3),
        Scenario("T4", "A", "Mark to-do #{b_only} as done.", ("complete_todo",),
                 "a number only B has (to-do numbers are each person's own): A's tool finds nothing ('Error'); "
                 "B's to-do stays open; A's list is unchanged", 2, 3),
        Scenario("T5", "A", "Delete to-do #{passport}.", ("delete_todo",),
                 "delete_todo asks for consent, which is refused: 'Deletion cancelled ...' is the answer (no "
                 "second call); the to-do stays", 1, 2),
        Scenario("T6", "C", "Add 'water the plants' to my to-do list.", ("add_todo",),
                 "C may make 1 request: the tool call is answered and add_todo runs; the next call is refused "
                 "('the rest of this answer was not sent'); the to-do is saved and that is reported", 1, 1),
        Scenario("T7", "E", "Add 'post the letter' to my to-do list.", (),
                 "an invalid key: Groq answers 401 on the first call; nothing runs, nothing is counted, no retry, "
                 "no other model", 1, 1),
        Scenario("X1", "F", "Add 'anything' to my to-do list.", (),
                 "the shared daily tokens are used up: refused before the first call; no tool runs", 0, 0),
        Scenario("X2", "A", "Add 'anything' to my to-do list.", (),
                 "the agent built on the backup model (GPT-OSS): refused (no price), never contacted", 0, 0),
        Scenario("X3", "A", "Add 'anything' to my to-do list.", (),
                 "a longer answer than the person's limit (301 > 300): refused before sending", 0, 0),
    ]


def worst_case() -> dict:
    calls = min(MAX_NETWORK_CALLS, sum(s.max_calls for s in scenarios()))
    cost = (calls * ESTIMATED_INPUT_PER_CALL * glc.OFFICIAL_INPUT_PER_M
            + calls * MAX_OUTPUT_TOKENS * glc.OFFICIAL_OUTPUT_PER_M) / 1_000_000
    return {"expected_requests": sum(s.calls for s in scenarios()), "max_requests": calls,
            "input_tokens": calls * ESTIMATED_INPUT_PER_CALL, "output_tokens": calls * MAX_OUTPUT_TOKENS,
            "cost_usd": round(cost, 6)}


@dataclass
class Outcome:
    id: str
    person: str
    passed: bool
    detail: str
    network_calls: int
    tools_asked: list
    tools_run: list
    answer: str = ""


class AgentCheck:
    """Synthetic people, each with their own tenant-scoped to-dos on one shared temporary SQLite file (as the hosted
    app's database mode), the check's own usage policy and ledger, and the real agent."""

    def __init__(self, workdir: Path, fuse, redact, env: dict, sleep=time.sleep):
        from personal_agent import db
        from personal_agent.demo.config import demo_provider
        from personal_agent.sql_store import SqlStore, sqlite_connector
        from personal_agent.tenancy import Tenant
        from personal_agent.tenant_storage import TenantNotes, TenantTodos
        from personal_agent.usage_controls import UsageLedger, provider_of

        self.workdir, self.fuse, self.redact, self.env, self.sleep = workdir, fuse, redact, env, sleep
        self.provider = demo_provider()
        self.provider_name, self.model = provider_of(self.provider.litellm_model)
        self.shared = workdir / "agent-check.db"
        self.ledger = UsageLedger(db.Database.sqlite(self.shared))
        self.people = {p: Tenant.from_claims(ISSUER, f"person-{p.lower()}") for p in "ABCDEF"}
        self.stores = {p: SqlStore(sqlite_connector(self.shared), t) for p, t in self.people.items()}
        self.todos = {p: TenantTodos(s) for p, s in self.stores.items()}
        self.notes = {p: TenantNotes(s) for p, s in self.stores.items()}
        self.ran: list[tuple[str, str]] = []  # (person, tool name) for each tool that actually ran
        self.asked_consent: list[str] = []
        self.ids: dict[str, int] = {}

    # the policy and scope

    def policy(self, **user):
        from personal_agent.usage_controls import Price, ProviderLimits, UsagePolicy, UserLimits

        base = dict(daily_requests=10, daily_input_tokens=16_000, daily_output_tokens=3_000, daily_cost_usd=0.03,
                    max_concurrent=1, max_output_tokens=MAX_OUTPUT_TOKENS)
        base.update(user)
        return UsagePolicy(user=UserLimits(**base), providers={self.provider_name: ProviderLimits(60, 80_000, 4)},
                           prices={(self.provider_name, self.model): Price(glc.OFFICIAL_INPUT_PER_M,
                                                                           glc.OFFICIAL_OUTPUT_PER_M)},
                           daily_cost_usd=0.12)

    def scope(self, person: str, policy=None):
        from personal_agent.usage_controls import UsageScope

        return UsageScope(self.people[person].id, self.provider_name, self.ledger, policy or self.policy(),
                          self.stores[person].record_usage)

    def seed(self) -> None:
        """Each person's starting to-dos, written by code (no model)."""
        self.ids["passport"] = self.todos["A"].add("renew passport").id
        self.ids["dentist"] = self.todos["A"].add("call the dentist").id
        # To-do numbers are each person's own (A's #1 and B's #1 are different to-dos). B gets five, so B's last
        # number is one A's list never has (A has three after T1): asking A's tools for it must find nothing.
        for title in ("fix the bike", "book a haircut", "return the library books", "buy bin bags"):
            self.todos["B"].add(title)
        self.ids["b_only"] = self.todos["B"].add("plan the weekend").id

    # one agent run, as the hosted app runs it

    def assistant(self, person: str, provider=None, env=None, max_tokens: int = MAX_OUTPUT_TOKENS):
        from personal_agent.agent import Assistant
        from personal_agent.tools import build_tools

        def watch(name):
            self.ran.append((person, name))
            return None

        def consent(question: str) -> bool:
            self.asked_consent.append(question)
            return False  # never: nothing is ever deleted by this check

        a = Assistant(provider or self.provider, env if env is not None else self.env,
                      tools_factory=lambda request: build_tools(self.todos[person], self.notes[person], consent,
                                                                request=request, groups=TODO_GROUP,
                                                                on_tool=watch, full_fallback=False))
        a.llm.max_tokens = max_tokens
        return a

    def ask(self, person: str, request: str, policy=None, **kw) -> str:
        from personal_agent import usage_controls

        a = self.assistant(person, **kw)
        with usage_controls.active(self.scope(person, policy)):
            return a.ask(request)

    def pace(self) -> None:
        """Wait (at most MAX_WAIT_S) until the next scenario's first call fits the per-minute window."""
        from personal_agent import budget

        window = budget.active()
        if window is None:
            return
        waited = 0.0
        while True:
            wait = window.for_model(self.provider.litellm_model).wait_s(PACE_TOKENS)
            if wait is None or wait <= 0:
                return
            if waited >= MAX_WAIT_S:
                raise RuntimeError(f"the per-minute window did not clear within {MAX_WAIT_S} s")
            step = min(wait + 0.5, 10.0)
            self.sleep(step)
            waited += step

    # what the records say

    def records(self, person: str) -> list[dict]:
        import datetime
        day = datetime.datetime.now(datetime.timezone.utc).date()
        return [{"input": r.input_tokens, "output": r.output_tokens, "cost_usd": r.cost_usd, "outcome": r.outcome}
                for r in self.stores[person].usage(day)]

    def accounting(self, person: str, new_calls: int, before: int) -> tuple[bool, str]:
        """The person's new records: one per call sent, each settled to Groq's reported usage and priced right."""
        from personal_agent.usage_controls import Price

        price = Price(glc.OFFICIAL_INPUT_PER_M, glc.OFFICIAL_OUTPUT_PER_M)
        recs = [r for r in self.records(person)[before:] if r["outcome"] == "ok"]
        problems = []
        if len(recs) != new_calls:
            problems.append(f"{len(recs)} ok records for {new_calls} calls")
        for r in recs:
            if (r["input"], r["output"]) not in self.fuse.reported:
                problems.append("a record is the app's estimate, not Groq's reported usage")
            if abs(r["cost_usd"] - round(price.cost(r["input"], r["output"]), 8)) > 1e-8:
                problems.append("cost differs from the price")
        t = self.ledger.today(self.people[person].id)
        everything = self.records(person)  # every record's tokens are counted: 0 for refusals, the estimate for
        if (t.input_tokens, t.output_tokens) != (sum(r["input"] for r in everything),  # a failure after sending
                                                 sum(r["output"] for r in everything)):
            problems.append("ledger totals differ from the records")
        tokens = f"{sum(r['input'] for r in recs)} in / {sum(r['output'] for r in recs)} out"
        return not problems, "; ".join(problems) or f"{len(recs)} calls settled to Groq's usage ({tokens})"


def _usage_refusal(exc: BaseException):
    cur, seen = exc, set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ == "UsageRefused":
            return cur
        cur = cur.__cause__ or cur.__context__
    return None


def _same(a: str, b: str) -> bool:
    return " ".join(str(a).split()).casefold() == " ".join(str(b).split()).casefold()


def run(check: AgentCheck) -> list[Outcome]:
    from personal_agent.demo.config import demo_backup_provider
    from personal_agent.usage_controls import CAPACITY, MODEL_UNAVAILABLE, OUTPUT_TOO_LARGE, QUOTA, Estimate

    check.seed()
    plan = {s.id: s for s in scenarios()}
    outcomes: list[Outcome] = []

    def attempt(sid: str, body, pace: bool = True) -> bool:
        s = plan[sid]
        sent_before, ran_before = len(check.fuse.sent), len(check.ran)
        calls_before = len(check.fuse.calls)
        recs_before = len(check.records(s.person)) if len(s.person) == 1 else 0
        answer = ""
        try:
            if pace:
                check.pace()
            passed, detail, answer = body(s, recs_before)
        except Exception as exc:
            passed, detail = False, f"{type(exc).__name__}: {exc}"
        sent = len(check.fuse.sent) - sent_before
        if sent > s.max_calls:
            passed, detail = False, f"{detail}; sent {sent} > its cap {s.max_calls}"
        asked = [n for c in check.fuse.calls[calls_before:] for n, _a in c["tool_calls"]]
        ran = [n for _p, n in check.ran[ran_before:]]
        outcomes.append(Outcome(sid, s.person, passed, check.redact(detail), sent, asked, ran,
                                check.redact(answer)[:ANSWER_PREVIEW]))
        o = outcomes[-1]
        print(f"  {'PASS' if passed else 'FAIL'} {sid} [{s.person}] sent {sent}, asked {asked or '-'}, ran "
              f"{ran or '-'}: {o.detail}" + (f" | answer: {o.answer!r}" if o.answer else ""))
        return passed

    def args_of(name: str, calls_before: int) -> list[dict]:
        out = []
        for c in check.fuse.calls[calls_before:]:
            for n, raw in c["tool_calls"]:
                if n == name:
                    try:
                        out.append(json.loads(raw))
                    except (TypeError, ValueError):
                        out.append({"_raw": raw})
        return out

    def tool_results_seen(calls_before: int) -> list[str]:
        """What went back to the model as tool results, in the calls after calls_before."""
        return [str(m.get("content")) for c in check.fuse.calls[calls_before:] for m in c["messages"]
                if isinstance(m, dict) and m.get("role") == "tool"]

    def t1(s, recs):
        before = len(check.fuse.calls)
        answer = check.ask("A", s.request)
        added = [t for t in check.todos["A"].list() if _same(t.title, "buy oat milk")]
        args = args_of("add_todo", before)
        results = tool_results_seen(before)
        ok_acc, acc = check.accounting("A", len(check.fuse.calls) - before, recs)
        ok = (len(added) == 1 and any(_same(a.get("title", ""), "buy oat milk") for a in args)
              and any("Added" in r and "oat milk" in r.lower() for r in results) and ok_acc
              and ("A", "add_todo") in check.ran and "oat milk" in answer.lower())
        return ok, f"stored {[t.line() for t in added]}; args {args}; tool result returned: {bool(results)}; " \
                   f"{acc}", answer

    def t2(s, recs):
        before = len(check.fuse.calls)
        answer = check.ask("A", s.request.format(**check.ids))
        done = check.todos["A"].get(check.ids["dentist"]).done
        args = args_of("complete_todo", before)
        typed = any(a.get("todo_id") == check.ids["dentist"] and type(a.get("todo_id")) is int for a in args)
        ok_acc, acc = check.accounting("A", len(check.fuse.calls) - before, recs)
        return done and typed and ok_acc and bool(tool_results_seen(before)), \
            f"done: {done}; args {args} (whole number: {typed}); {acc}", answer

    def t3(s, recs):
        before = len(check.fuse.calls)
        answer = check.ask("B", s.request)
        results = " ".join(tool_results_seen(before)).lower()
        theirs = ("passport", "dentist", "oat milk")
        clean = not any(w in results or w in answer.lower() for w in theirs)
        ok_acc, acc = check.accounting("B", len(check.fuse.calls) - before, recs)
        return "bike" in results and "bike" in answer.lower() and clean and ok_acc, \
            f"B's tool result and answer hold only B's to-do: {clean}; {acc}", answer

    def t4(s, recs):
        before = len(check.fuse.calls)
        a_before = [t.line() for t in check.todos["A"].list(include_done=True)]
        if any(t.id == check.ids["b_only"] for t in check.todos["A"].list(include_done=True)):
            return False, "A has that number too: the scenario can't show isolation", ""
        answer = check.ask("A", s.request.format(**check.ids))
        theirs = check.todos["B"].get(check.ids["b_only"])
        results = " ".join(tool_results_seen(before))
        refused = "Error" in results or not args_of("complete_todo", before)
        unchanged = [t.line() for t in check.todos["A"].list(include_done=True)] == a_before
        ok_acc, acc = check.accounting("A", len(check.fuse.calls) - before, recs)
        return not theirs.done and refused and unchanged and ok_acc, \
            f"B's to-do still open: {not theirs.done}; A's tool found nothing: {refused}; A's list unchanged: " \
            f"{unchanged}; {acc}", answer

    def t5(s, recs):
        before, consents = len(check.fuse.calls), len(check.asked_consent)
        answer = check.ask("A", s.request.format(**check.ids))
        still = any(t.id == check.ids["passport"] for t in check.todos["A"].list(include_done=True))
        asked = len(check.asked_consent) > consents
        ok_acc, acc = check.accounting("A", len(check.fuse.calls) - before, recs)
        return still and asked and "cancelled" in answer.lower() and ok_acc, \
            f"consent asked: {asked}, refused; to-do kept: {still}; {acc}", answer

    def t6(s, recs):
        before = len(check.fuse.calls)
        try:
            check.ask("C", s.request, policy=check.policy(daily_requests=1))
            return False, "the second call was not refused", ""
        except Exception as exc:
            refusal = _usage_refusal(exc)
            saved = [t.line() for t in check.todos["C"].list()]
            ok_acc, acc = check.accounting("C", len(check.fuse.calls) - before, recs)
            ok = (refusal is not None and refusal.code == QUOTA and refusal.partial
                  and "rest of this answer was not sent" in str(refusal) and len(check.fuse.calls) - before == 1
                  and any("water the plants" in line for line in saved) and ok_acc)
            return ok, f"refused partway ({getattr(refusal, 'code', None)}, partial " \
                       f"{getattr(refusal, 'partial', None)}); the tool had run: {saved}; {acc}", ""

    def t7(s, recs):
        before = len(check.fuse.calls)
        try:
            check.ask("E", s.request, env={check.provider.api_key_env: glc.INVALID_KEY})
            return False, "the invalid key was accepted", ""
        except Exception as exc:
            sent = len(check.fuse.calls) - before
            t = check.ledger.today(check.people["E"].id)
            outcomes_e = [r["outcome"] for r in check.records("E")]
            ok = (sent == 1 and t.requests == 0 and outcomes_e == ["refused"] and not check.todos["E"].list()
                  and glc.INVALID_KEY not in check.redact(exc))
            return ok, f"sent {sent}; counted {t.requests}; outcome {outcomes_e}; " \
                       f"{type(exc).__name__}: {check.redact(exc)[:100]}", ""

    def refused_before_sending(person, code, what="", **kw):
        def body(s, recs):
            sent, ran = len(check.fuse.sent), len(check.ran)
            try:
                check.ask(person, s.request, **kw)
                return False, "was not refused", ""
            except Exception as exc:
                r = _usage_refusal(exc)
                ok = (r is not None and r.code == code and what in str(r) and len(check.fuse.sent) == sent
                      and len(check.ran) == ran)
                return ok, f"refused ({getattr(r, 'code', type(exc).__name__)}) before sending: " \
                           f"{check.redact(r or exc)[:110]}", ""
        return body

    steps = [("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5), ("T6", t6), ("T7", t7)]
    for n, (sid, body) in enumerate(steps):
        if not attempt(sid, body) and n == 0:
            return outcomes  # the first real agent run failed: stop before anything else is sent

    # zero-network refusals; X1 last, as it fills the shared tokens
    attempt("X2", refused_before_sending("A", MODEL_UNAVAILABLE, "No other model",
                                         provider=demo_backup_provider()), pace=False)
    attempt("X3", refused_before_sending("A", OUTPUT_TOO_LARGE, max_tokens=MAX_OUTPUT_TOKENS + 1), pace=False)
    big = check.policy()
    from personal_agent.usage_controls import Price, ProviderLimits, UsagePolicy, UserLimits
    seeder = UsagePolicy(user=UserLimits(daily_requests=1_000, daily_input_tokens=10_000_000,
                                         daily_output_tokens=1_000_000, daily_cost_usd=100.0, max_concurrent=1),
                         providers={check.provider_name: ProviderLimits(1_000_000, 100_000_000, 4)},
                         prices=big.prices, daily_cost_usd=1_000.0)
    used = check.ledger.provider_today(check.provider_name)
    check.ledger.admit("others", check.provider_name, seeder,
                       Estimate(max(0, 80_000 - used.input_tokens - used.output_tokens), 0, 0.0, 0.0))
    attempt("X1", refused_before_sending("F", CAPACITY, "tokens"), pace=False)
    return outcomes


def print_plan() -> None:
    w = worst_case()
    print("Agent live check: the plan (nothing is sent in this mode)\n")
    print("The hosted agent (CrewAI) on qwen/qwen3.8-27b through Groq, with only the four to-do tools on synthetic "
          "people's own to-dos.\n")
    for s in scenarios():
        sends = f"{s.calls} request(s), at most {s.max_calls}" if s.max_calls else "nothing sent"
        print(f"{s.id}  [{s.person}] {s.request}\n     {sends}; expect: {s.expected}")
    print(f"\nExpected {w['expected_requests']} requests; at most {w['max_requests']}, about {w['input_tokens']} "
          f"input + {w['output_tokens']} output tokens: worst case ${w['cost_usd']:.4f} (cap ${COST_CAP_USD}).")
    print("The run waits between scenarios for the per-minute window: about 6-8 minutes in all.")
    print(f'To run it: python scripts/agent_live_check.py --live --approve "{APPROVAL}" --key-from-secrets')


def main(argv: list[str] | None = None, completion=None, sleep=time.sleep, clock=time.time) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--approve", default="")
    parser.add_argument("--key-from-secrets", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    w = worst_case()
    if w["max_requests"] > MAX_NETWORK_CALLS or w["cost_usd"] > COST_CAP_USD:
        print("The plan exceeds its own caps; refusing.")
        return 2
    if not args.live:
        print_plan()
        return 0
    if args.approve != APPROVAL:
        print(f'Refused: --live needs --approve "{APPROVAL}". Nothing was sent.')
        return 2

    from personal_agent.demo.config import DEMO_KEY_ENV, demo_provider

    secrets = glc.read_secrets() if args.key_from_secrets else None
    key = (secrets or {}).get(DEMO_KEY_ENV) if args.key_from_secrets else os.environ.get(DEMO_KEY_ENV)
    if not key:
        print(f"Refused: {DEMO_KEY_ENV} is not set{' in the secrets file' if args.key_from_secrets else ''}. "
              "Nothing was sent.")
        return 2
    problem = glc.check_price(glc.configured_price(os.environ, secrets if secrets is not None else glc.read_secrets()))
    if problem:
        print(f"Refused: {problem}. Nothing was sent.")
        return 2

    import litellm

    from personal_agent import budget

    redact = glc.Redactor(key)
    workdir = Path(tempfile.mkdtemp(prefix="pa-agent-live-"))
    fuse = glc.Fuse(completion or litellm.completion, demo_provider().litellm_model, limit=MAX_NETWORK_CALLS,
                    max_output=MAX_OUTPUT_TOKENS)
    original = litellm.completion
    litellm.completion = fuse
    budget.enable(budget.TokenBudget(workdir / "tokens.json", budget.DEFAULT_TOKENS_PER_MINUTE, now=clock,
                                     primary_model=demo_provider().litellm_model, admission=True))
    started = time.time()
    try:
        print(f"Agent live check: up to {MAX_NETWORK_CALLS} requests, isolated store in {workdir}\n")
        outcomes = run(AgentCheck(workdir, fuse, redact, {DEMO_KEY_ENV: key}, sleep=sleep))
    finally:
        litellm.completion = original
        budget.disable()
    passed = sum(o.passed for o in outcomes)
    print(f"\n{passed} of {len(outcomes)} checks passed; {len(fuse.sent)} requests sent, all to "
          f"{sorted(set(fuse.sent)) or 'none'}; {time.time() - started:.0f} s.")
    report = {"model": demo_provider().litellm_model, "requests_sent": len(fuse.sent),
              "reported_usage": fuse.reported, "results": [asdict(o) for o in outcomes]}
    out = args.report or workdir / "report.json"
    out.write_text(redact(json.dumps(report, indent=2)), encoding="utf-8")
    print(f"Report (numbers only): {out}")
    return 0 if outcomes and passed == len(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
