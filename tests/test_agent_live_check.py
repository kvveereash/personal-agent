"""scripts/agent_live_check.py, offline: the real hosted agent path (Assistant -> CrewAI -> LiteLLM) with
litellm.completion replaced by a scripted Groq, so no request leaves this computer and nothing is paid. Synthetic
people, temporary stores, a synthetic secrets file in tmp (never the project's)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import litellm
import pytest

from personal_agent import budget
from personal_agent.demo.config import DEMO_KEY_ENV, demo_provider

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SYNTHETIC_KEY = "synthetic-test-key-0123456789abcdef"  # not a real key, and not a key format
QWEN = demo_provider().litellm_model


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up while being defined
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def alc(tmp_path, monkeypatch):
    glc = load("groq_live_check")
    module = load("agent_live_check")
    module.glc = glc
    monkeypatch.setattr(glc, "SECRETS", tmp_path / "secrets.toml")  # never the project's real secrets file
    for name in (DEMO_KEY_ENV, "PA_USAGE_PRICE_INPUT_PER_M", "PA_USAGE_PRICE_OUTPUT_PER_M"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "completion", _never)
    yield module
    budget.disable()


def _never(**_kwargs):
    raise AssertionError("a request reached litellm outside the check's fuse")


def priced(monkeypatch, price=("0.80", "4.00")):
    monkeypatch.setenv(DEMO_KEY_ENV, SYNTHETIC_KEY)
    monkeypatch.setenv("PA_USAGE_PRICE_INPUT_PER_M", price[0])
    monkeypatch.setenv("PA_USAGE_PRICE_OUTPUT_PER_M", price[1])


def _usage(n):
    return {"prompt_tokens": 1_200 + n, "completion_tokens": 30 + n, "total_tokens": 1_230 + 2 * n}


def tool_call(n, name, arguments):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": arguments}}]}}],
        usage=_usage(n))


def text(n, content):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": content}}], usage=_usage(n))


class FakeQwen:
    """Answers like Qwen with tools: the request's tool call first, then an answer built from the tool's result.
    Records every request; 401 for any key but the synthetic one."""

    def __init__(self):
        self.sent = []

    def __call__(self, **kwargs):
        self.sent.append(kwargs)
        n = len(self.sent)
        if kwargs.get("api_key") != SYNTHETIC_KEY:
            raise litellm.AuthenticationError(message="Invalid API Key", llm_provider="groq",
                                              model=kwargs.get("model"))
        messages = kwargs.get("messages") or []
        results = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
        if results:
            return text(n, f"Done. {results[-1]['content']}")
        return self.first(n, " ".join(str(m.get("content") or "") for m in messages if isinstance(m, dict)))

    def first(self, n, content):
        if m := re.search(r"Add '([^']+)' to my to-do list", content):
            return tool_call(n, "add_todo", json.dumps({"title": m[1]}))
        if m := re.search(r"Mark to-do #(\d+) as done", content):
            return tool_call(n, "complete_todo", json.dumps({"todo_id": int(m[1])}))
        if "What is on my to-do list" in content:
            return tool_call(n, "list_todos", "{}")
        if m := re.search(r"Delete to-do #(\d+)", content):
            return tool_call(n, "delete_todo", json.dumps({"todo_id": int(m[1])}))
        return text(n, "I can't help with that.")


class Clock:
    """The per-minute window's time: moves only when the check sleeps, so pacing takes no real time."""

    def __init__(self):
        self.t, self.slept = 1_000_000.0, 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s
        self.slept += s


def live(alc, *extra, fake=None, approve=None, clock=None):
    approve = alc.APPROVAL if approve is None else approve
    clock = clock or Clock()
    return alc.main(["--live", "--approve", approve, *extra], completion=fake, sleep=clock.sleep, clock=clock)


# --- the plan ---

def test_the_plan_sends_nothing_and_stays_within_its_caps(alc, capsys):
    assert alc.main([]) == 0
    out = capsys.readouterr().out
    assert "nothing is sent" in out and "T1" in out and "X3" in out
    w = alc.worst_case()
    assert w["expected_requests"] == 11 and w["max_requests"] == alc.MAX_NETWORK_CALLS == 14
    assert 0 < w["cost_usd"] <= alc.COST_CAP_USD
    assert all(s.calls <= s.max_calls for s in alc.scenarios())


def test_live_needs_the_approval_a_key_and_groqs_price(alc, monkeypatch, capsys):
    fake = FakeQwen()
    assert live(alc, fake=fake, approve="yes") == 2
    monkeypatch.setenv("PA_USAGE_PRICE_INPUT_PER_M", "0.80")
    monkeypatch.setenv("PA_USAGE_PRICE_OUTPUT_PER_M", "4.00")
    assert live(alc, fake=fake) == 2  # no key
    priced(monkeypatch, price=("1.00", "4.00"))
    assert live(alc, fake=fake) == 2  # a price unlike Groq's
    assert fake.sent == [] and capsys.readouterr().out.count("Nothing was sent") == 3


# --- the whole run, against the scripted Qwen ---

def test_the_whole_run_passes_every_check_with_exactly_the_planned_requests(alc, monkeypatch, capsys, tmp_path):
    priced(monkeypatch)
    fake = FakeQwen()
    report = tmp_path / "report.json"
    assert live(alc, "--report", str(report), fake=fake) == 0
    out = capsys.readouterr().out
    assert len(fake.sent) == 11 and {k["model"] for k in fake.sent} == {QWEN}  # no other model, ever
    assert all(k["max_tokens"] <= alc.MAX_OUTPUT_TOKENS and not k.get("num_retries") for k in fake.sent)
    data = json.loads(report.read_text(encoding="utf-8"))
    results = {r["id"]: r for r in data["results"]}
    assert [i for i, r in results.items() if not r["passed"]] == []
    assert {i: r["network_calls"] for i, r in results.items()} == {
        "T1": 2, "T2": 2, "T3": 2, "T4": 2, "T5": 1, "T6": 1, "T7": 1, "X1": 0, "X2": 0, "X3": 0}
    assert {i: r["tools_run"] for i, r in results.items() if r["tools_run"]} == {
        "T1": ["add_todo"], "T2": ["complete_todo"], "T3": ["list_todos"], "T4": ["complete_todo"],
        "T5": ["delete_todo"], "T6": ["add_todo"]}  # T7 and every refusal ran no tool
    assert SYNTHETIC_KEY not in out and SYNTHETIC_KEY not in report.read_text(encoding="utf-8")
    assert budget.active() is None and litellm.completion is _never  # everything put back


def test_each_tool_result_goes_back_to_the_model(alc, monkeypatch):
    priced(monkeypatch)
    fake = FakeQwen()
    assert live(alc, fake=fake) == 0
    second_calls = [k for k in fake.sent if any(m.get("role") == "tool" for m in k["messages"])]
    assert len(second_calls) == 4  # T1-T4 answer from their tool's result; T5's result is the answer itself
    assert any("Added" in m["content"] and "buy oat milk" in m["content"]
               for k in second_calls for m in k["messages"] if m.get("role") == "tool")


# --- failures the live run must catch ---

class LoopingQwen(FakeQwen):
    """A model that keeps asking for list_todos and never answers."""

    def __call__(self, **kwargs):
        self.sent.append(kwargs)
        return tool_call(len(self.sent), "list_todos", "{}")


def test_a_model_that_loops_fails_its_scenario_and_never_passes_the_fuse(alc, monkeypatch, capsys):
    priced(monkeypatch)
    fake = LoopingQwen()
    assert live(alc, fake=fake) == 1
    assert len(fake.sent) <= alc.MAX_NETWORK_CALLS
    assert "FAIL T1" in capsys.readouterr().out  # and the run stopped after the first scenario


class NoUsageQwen(FakeQwen):
    def __call__(self, **kwargs):
        response = super().__call__(**kwargs)
        response.usage = None
        return response


def test_usage_that_groq_did_not_report_fails_the_accounting(alc, monkeypatch, capsys):
    priced(monkeypatch)
    assert live(alc, fake=NoUsageQwen()) == 1
    assert "not Groq's reported usage" in capsys.readouterr().out


# --- malformed tool calls under the hosted app's guards ---

def guarded_check(alc, tmp_path, script):
    glc = alc.glc
    sent = []

    def scripted(**kwargs):
        sent.append(kwargs)
        step = script[len(sent) - 1]
        if isinstance(step, BaseException):
            raise step
        return step

    fuse = glc.Fuse(scripted, QWEN, limit=4, max_output=alc.MAX_OUTPUT_TOKENS)
    check = alc.AgentCheck(tmp_path, fuse, glc.Redactor(SYNTHETIC_KEY), {DEMO_KEY_ENV: SYNTHETIC_KEY},
                           sleep=lambda _s: None)
    check.seed()
    return check, fuse, sent


@pytest.mark.parametrize("name,arguments,said", [
    ("complete_todo", '{"todo_id": 1', "Failed to parse tool arguments as JSON"),
    ("complete_todo", '{"todo_id": "abc"}', "arguments validation failed"),
    ("delete_everything", "{}", "not found"),  # a tool that does not exist
])
def test_a_malformed_tool_call_runs_nothing_and_both_calls_are_counted(alc, tmp_path, monkeypatch, name, arguments,
                                                                       said):
    monkeypatch.setattr(litellm, "completion", None)  # replaced by the fuse below
    check, fuse, sent = guarded_check(alc, tmp_path, [tool_call(1, name, arguments), text(2, "Sorry.")])
    before = [t.line() for t in check.todos["A"].list(include_done=True)]
    litellm.completion = fuse
    try:
        answer = check.ask("A", "Mark to-do #1 as done.")
    finally:
        litellm.completion = _never
    assert len(sent) == 2 and check.ran == []  # nothing ran
    assert [t.line() for t in check.todos["A"].list(include_done=True)] == before
    told = " ".join(str(m.get("content")) for m in sent[1]["messages"] if m.get("role") == "tool")
    assert said in told and answer
    ok, detail = check.accounting("A", 2, 0)
    assert ok, detail  # both calls settled to the reported usage, priced right


def test_a_refusal_partway_through_an_agent_run_keeps_what_the_tool_did(alc, tmp_path, monkeypatch):
    check, fuse, sent = guarded_check(alc, tmp_path, [tool_call(1, "add_todo", '{"title": "water the plants"}'),
                                                      text(2, "never sent")])
    litellm.completion = fuse
    try:
        with pytest.raises(Exception) as caught:
            check.ask("C", "Add 'water the plants' to my to-do list.", policy=check.policy(daily_requests=1))
    finally:
        litellm.completion = _never
    refusal = alc._usage_refusal(caught.value)
    assert refusal is not None and refusal.code == "quota" and refusal.partial
    assert "rest of this answer was not sent" in str(refusal)
    assert len(sent) == 1 and [t.title for t in check.todos["C"].list()] == ["water the plants"]


def test_one_person_cannot_see_or_change_anothers_to_dos_through_the_tools(alc, tmp_path):
    check, fuse, sent = guarded_check(alc, tmp_path, [])
    from personal_agent.tools import build_tools
    tools = {t.name: t for t in build_tools(check.todos["A"], check.notes["A"], groups=frozenset({"todos"}),
                                            full_fallback=False)}
    # to-do numbers are each person's own: A's #1 is A's, and a number only B has finds nothing in A's list
    assert check.todos["A"].get(1).title == "renew passport" and check.todos["B"].get(1).title == "fix the bike"
    result = tools["complete_todo"]._run(todo_id=check.ids["b_only"])
    assert result.startswith("Error") and not check.todos["B"].get(check.ids["b_only"]).done
    assert tools["delete_todo"]._run(todo_id=check.ids["b_only"]).startswith("Error")
    listed = tools["list_todos"]._run()
    assert "fix the bike" not in listed and "plan the weekend" not in listed and "renew passport" in listed


def groq_400(code, message):
    """Groq's 400 as LiteLLM raises it on the agent path (2026-11-13 live check)."""
    return litellm.BadRequestError(
        message=f'GroqException - {{"error":{{"message":"{message}","type":"invalid_request_error","code":"{code}"}}}}',
        llm_provider="groq", model=QWEN)


@pytest.mark.parametrize("code,message,counted", [
    ("tool_use_failed", "Failed to call a function. Please adjust your prompt.", True),  # the model generated it
    ("invalid_api_key", "Invalid API Key", False),  # nothing generated: released, as before
])
def test_a_tool_call_groq_could_not_parse_is_counted_and_a_rejected_key_is_not(alc, tmp_path, code, message,
                                                                                 counted):
    from personal_agent.chat import describe_error
    from personal_agent.failures import TOOL_CALL_REJECTED_TEXT

    check, fuse, sent = guarded_check(alc, tmp_path, [groq_400(code, message)])
    litellm.completion = fuse
    try:
        with pytest.raises(Exception) as caught:
            check.ask("A", "What is on my to-do list?")
    finally:
        litellm.completion = _never
    (record,) = check.records("A")
    totals = check.ledger.today(check.people["A"].id)
    assert len(sent) == 1 and check.ran == []  # one try, nothing ran
    assert {k["model"] for k in sent} == {QWEN}  # no other model
    shown = describe_error(caught.value, check.provider, secrets=[SYNTHETIC_KEY], hosted=True)  # what a visitor reads
    assert shown == (TOOL_CALL_REJECTED_TEXT if counted else
                     "The app's API key was rejected, so nothing was answered: the app is not configured correctly.")
    if counted:  # Groq processed it: the reserved estimate stays, like a timeout's
        assert record["outcome"] == "failed" and record["input"] > 0 and record["output"] == alc.MAX_OUTPUT_TOKENS
        assert (totals.requests, totals.input_tokens) == (1, record["input"]) and totals.cost_usd > 0
    else:
        assert record["outcome"] == "refused" and record["input"] == 0
        assert (totals.requests, totals.input_tokens, totals.cost_usd) == (0, 0, 0.0)


# --- pacing ---

def test_pacing_waits_for_the_per_minute_window_and_gives_up_after_its_limit(alc, tmp_path):
    clock = {"t": 1_000.0}
    slept = []

    def sleep(s):
        slept.append(s)
        clock["t"] += s

    window = budget.TokenBudget(tmp_path / "w.json", 5_800, now=lambda: clock["t"], primary_model=QWEN)
    budget.enable(window)
    check = alc.AgentCheck(tmp_path, alc.glc.Fuse(_never, QWEN), alc.glc.Redactor(""), {}, sleep=sleep)
    check.pace()
    assert slept == []  # an empty window: no wait
    window.settle(window.reserve(4_000), 4_000)  # one scenario's tokens, just finished
    check.pace()
    assert 59 <= sum(slept) <= 75  # until it leaves the 60 s window
    window.rate_limited(10_000)  # held for longer than MAX_WAIT_S
    with pytest.raises(RuntimeError, match="did not clear"):
        check.pace()
