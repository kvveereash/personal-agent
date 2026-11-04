"""G1b.6c: every hosted message gets one decision record in the visitor's own folder, including the help and the
seven exits before ChatSession.reply; a message that goes on into ChatSession.reply still gets exactly one; the
token budget's refusals are classified by code; recording never changes a reply, never costs quota, ledger or a
concurrency slot, and keeps visitors apart. Offline: stand-in model and limits, the network blocked."""
import threading

import pytest
import routing_baseline as baseline
from test_decisions import CANARY, all_bytes, env  # noqa: F401  (env: fixture)
from test_research import make_session as make_research

import personal_agent.decisions as decisions
from personal_agent import evals
from personal_agent.decisions import DecisionLog, Recorder
from personal_agent.demo.config import DemoLimits
from personal_agent.demo.limits import Concurrency, DailyLedger, LimitUnavailable, SessionQuota
from personal_agent.demo.sandbox import new_sandbox
from personal_agent.demo.session import BUDGET_USED, BUSY, UNVERIFIED, DemoChatSession


class Slots:
    """Concurrency, counting what was taken and given back."""

    def __init__(self, free=True):
        self.free, self.acquired, self.released = free, 0, 0

    def acquire(self):
        if self.free:
            self.acquired += 1
        return self.free

    def release(self):
        self.released += 1


class Ledger:
    def __init__(self, allowed=True, broken=False):
        self.allowed, self.broken, self.reserved = allowed, broken, 0

    def reserve(self):
        if self.broken:
            raise LimitUnavailable("the ledger file cannot be read")
        self.reserved += 1
        return self.allowed


class RacingQuota(SessionQuota):
    """Has messages left when first asked, but another tab takes the last one first."""

    def take(self):
        return False


def hosted(tmp_path, quota=None, ledger=None, slots=None):
    root = tmp_path / "demo-root"
    root.mkdir(exist_ok=True)
    return DemoChatSession(new_sandbox(root), lambda _q: False, lambda _t: None, DemoLimits(),
                           quota or SessionQuota(200), ledger or DailyLedger(tmp_path / "usage.json", 1000),
                           slots or Concurrency(4), assistant_factory=baseline.StandIn,
                           research_factory=lambda web: make_research()[0])


def records(s) -> list[dict]:
    import json
    path = s.decisions.path
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


# --- the help and the seven exits: one record each, a code only, and still free ---

EXITS = [
    ("too long", lambda tmp: {}, "x" * (DemoLimits().max_input_chars + 1) + CANARY, "refused_too_long"),
    ("personal data", lambda tmp: {}, f"email {CANARY}.person@example.com about it", "refused_personal_data"),
    ("session used", lambda tmp: {"quota": SessionQuota(0)}, f"what is 2 + 2? {CANARY}", "refused_session_quota"),
    ("busy", lambda tmp: {"slots": Slots(free=False)}, f"what is 2 + 2? {CANARY}", "refused_busy"),
    ("unverified", lambda tmp: {"ledger": Ledger(broken=True)}, f"what is 2 + 2? {CANARY}",
     "refused_limit_unverified"),
    ("daily budget", lambda tmp: {"ledger": Ledger(allowed=False)}, f"what is 2 + 2? {CANARY}",
     "refused_daily_budget"),
    ("quota taken meanwhile", lambda tmp: {"quota": RacingQuota(5)}, f"what is 2 + 2? {CANARY}",
     "refused_session_quota"),
]


@pytest.mark.parametrize("name,limits,message,reason", EXITS, ids=[e[0] for e in EXITS])
def test_each_early_exit_gets_one_record_with_its_code_only(name, limits, message, reason, tmp_path):
    with evals.local_network_only():
        s = hosted(tmp_path, **limits(tmp_path))
        try:
            s.reply(message)
            [record] = records(s)
            assert (record["app"], record["reason"], record["outcome"], record["route"], record["capability"],
                    record["execution"], record["step"]) == ("hosted", reason, "refused", "none", None, "none", None)
            for group in ("model", "tools", "confirmation", "checks", "tokens"):
                assert record[group] == {"status": "not_applicable"}, group
            assert s.decisions.path.is_relative_to(s.sandbox)
        finally:
            s.close()
    text = all_bytes(tmp_path)
    assert CANARY not in text and "example.com" not in text and "email" not in text


def test_the_hosted_help_is_recorded(tmp_path):
    with evals.local_network_only():
        s = hosted(tmp_path)
        try:
            assert s.reply("help").kind == "help"
            [record] = records(s)
            assert (record["capability"], record["reason"], record["outcome"]) == ("command.help", "command_matched",
                                                                                   "success")
        finally:
            s.close()


def test_recording_takes_no_slot_quota_or_ledger(tmp_path, monkeypatch):
    def run(folder, off):
        if off:
            monkeypatch.setenv(decisions.SWITCH_ENV, "off")
        else:
            monkeypatch.delenv(decisions.SWITCH_ENV, raising=False)
        out = []
        for free, allowed in ((False, True), (True, False), (True, True)):
            slots, ledger, quota = Slots(free), Ledger(allowed), SessionQuota(10)
            folder.mkdir(exist_ok=True)
            s = hosted(folder, quota=quota, ledger=ledger, slots=slots)
            try:
                reply = s.reply("what is 2 + 2?")
            finally:
                s.close()
            out.append((reply.kind, reply.text, slots.acquired, slots.released, ledger.reserved, quota.left))
        return out
    with evals.local_network_only():
        on, off = run(tmp_path / "on", False), run(tmp_path / "off", True)
    assert on == off
    busy, budget, answered = on
    assert busy[2:4] == (0, 0)  # busy: nothing acquired, nothing released
    assert busy[1] == BUSY and budget[1] == BUDGET_USED
    assert budget[2:4] == (1, 1) and answered[2:4] == (1, 1)  # released in the existing finally


# --- messages that go on into ChatSession.reply: still exactly one record ---

@pytest.mark.parametrize("message,expected", [
    ("what is 2 + 2?", ("chat", "calc.arithmetic", "step_matched", "success")),
    ('add "buy milk" to my to-dos', ("chat", "todos.add", "step_matched", "success")),
    ("/cloud explain tides", ("cloud", "cloud.send", "cloud_off", "refused")),
    ("/backup explain tides", ("backup", "backup.send", "backup_off", "refused")),
    ("organise my week around the gym", ("chat", "agent.general", "fallback_agent", "success")),
])
def test_a_message_that_reaches_chat_session_reply_has_one_record(message, expected, tmp_path):
    with evals.local_network_only():
        s = hosted(tmp_path)
        try:
            s.reply(message)
            [record] = records(s)
            assert (record["entry"], record["capability"], record["reason"], record["outcome"]) == expected
            assert record["app"] == "hosted"
        finally:
            s.close()


def test_the_timings_line_and_the_record_share_the_id_on_the_hosted_app(tmp_path):
    import json
    with evals.local_network_only():
        s = hosted(tmp_path)
        try:
            s.reply("organise my week around the gym")
            timing = json.loads(s.timings_path.read_text(encoding="utf-8").splitlines()[-1])
            assert timing["id"] == records(s)[-1]["id"]
        finally:
            s.close()


# --- the token budget's refusals, by code ---

class BudgetExhausted(Exception):
    """A stand-in with the attributes of budget.BudgetExhausted (found by class name, as failures.classify does)."""

    def __init__(self, wait_s, reason="full", partial=False):
        super().__init__(f"{CANARY} the budget said no")
        self.wait_s, self.reason, self.partial = wait_s, reason, partial


@pytest.mark.parametrize("refusal,outcome,detail", [
    (BudgetExhausted(12.0), "refused", "token_budget_full"),
    (BudgetExhausted(None), "refused", "token_budget_too_large"),
    (BudgetExhausted(None, "unavailable"), "refused", "token_budget_unavailable"),
    (BudgetExhausted(20.0, partial=True), "partial", "token_budget_full"),
])
def test_token_budget_refusals_are_classified(refusal, outcome, detail, tmp_path):
    def refuse(*_a, **_k):
        raise RuntimeError("the agent stopped") from refusal
    with evals.local_network_only():
        s = hosted(tmp_path)
        s.assistant.ask = refuse
        try:
            assert s.reply("organise my week around the gym").kind == "error"
            [record] = records(s)
            assert record["outcome"] == outcome and record["capability"] == "agent.general"
            assert record["failure"]["kind"] == "budget" and record["failure"]["detail"] == detail
            assert record["reason"] == "fallback_agent"  # the route that was chosen is kept
        finally:
            s.close()
    assert CANARY not in all_bytes(tmp_path)


def test_failure_details_are_allowlisted_and_optional():
    r = Recorder("0" * 32, "hosted", "chat")
    r.failure(RuntimeError(CANARY), "budget")
    r.failure_detail(f"{CANARY} detail")
    record = r.finish("agent", "error")
    assert record["failure"] == {"kind": "budget", "exception": "RuntimeError"}
    record["failure"]["detail"] = CANARY
    assert "detail" not in decisions.validate(record)["failure"]


def test_outcome_precedence_is_cancelled_partial_refused_failure_success():
    def outcome(**state):
        r = Recorder("0" * 32, "hosted", "chat")
        for name, value in state.items():
            setattr(r, name, value)
        return r._outcome(state.pop("_kind", "error"))
    from personal_agent.decisions import Outcome
    assert outcome(outcome_kind=Outcome.CANCELLED, partial_work=True, refused_in_reply=True) == Outcome.CANCELLED
    assert outcome(partial_work=True, refused_in_reply=True) == Outcome.PARTIAL
    assert outcome(refused_in_reply=True) == Outcome.REFUSED
    assert outcome() == Outcome.FAILURE


# --- an exception that leaves the handling ---

def test_an_escaping_exception_is_recorded_and_still_raised(tmp_path):
    with evals.local_network_only():
        s = hosted(tmp_path)

        def broken(_arg):
            raise RuntimeError(f"{CANARY} handler broke")
        s.commands["memory status"] = broken
        try:
            with pytest.raises(RuntimeError):
                s.reply("memory status")
            [record] = records(s)
            assert record["outcome"] == "failure" and record["failure"]["exception"] == "RuntimeError"
            assert record["capability"] == "memory.status"
        finally:
            s.close()
    assert CANARY not in all_bytes(tmp_path)


# --- replies never change ---

MESSAGES = ["help", "x" * (DemoLimits().max_input_chars + 1), "email jane.person@example.com about it",
            "what is 2 + 2?", 'add "buy milk" to my to-dos', "/cloud explain tides", "/backup explain tides",
            "organise my week around the gym", "who are you?"]


def hosted_replies(folder):
    folder.mkdir()
    with evals.local_network_only():
        s = hosted(folder)
        try:
            return [(r.kind, r.text) for r in (s.reply(m) for m in MESSAGES)]
        finally:
            s.close()


@pytest.mark.parametrize("fault", ["finish", "write", "reason", "set_entry", "command", "off"])
def test_hosted_replies_are_the_same_whatever_happens_to_recording(fault, tmp_path, monkeypatch):
    expected = hosted_replies(tmp_path / "a")

    def boom(*_a, **_k):
        raise RuntimeError("recording broke")
    if fault == "write":
        monkeypatch.setattr(DecisionLog, "write", boom)
    elif fault == "off":
        monkeypatch.setenv(decisions.SWITCH_ENV, "off")
    else:
        monkeypatch.setattr(Recorder, fault, boom)
    assert hosted_replies(tmp_path / "b") == expected


def test_hosted_replies_are_the_same_with_limits_refusing_and_recording_broken(tmp_path, monkeypatch):
    def run(folder):
        folder.mkdir()
        out = []
        with evals.local_network_only():
            for limits in ({"slots": Slots(False)}, {"ledger": Ledger(broken=True)}, {"ledger": Ledger(False)},
                           {"quota": SessionQuota(0)}):
                s = hosted(folder, **limits)
                try:
                    r = s.reply("what is 2 + 2?")
                    out.append((r.kind, r.text))
                finally:
                    s.close()
        return out
    expected = run(tmp_path / "a")
    monkeypatch.setattr(Recorder, "reason", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("broke")))
    assert run(tmp_path / "b") == expected
    assert expected[0][1] == BUSY and expected[1][1] == UNVERIFIED


# --- visitors stay apart ---

def test_concurrent_visitors_keep_their_own_records(tmp_path):
    shared_slots, shared_ledger = Concurrency(4), DailyLedger(tmp_path / "usage.json", 1000)
    sessions = []
    with evals.local_network_only():
        for n in range(3):
            folder = tmp_path / f"visitor-{n}"
            folder.mkdir()
            sessions.append(hosted(folder, ledger=shared_ledger, slots=shared_slots))
        try:
            plan = ["help", "x" * (DemoLimits().max_input_chars + 1), "what is 2 + 2?", 'add "task" to my to-dos']

            def visit(s, n):
                for i in range(6):
                    s.reply(plan[i % len(plan)].replace("task", f"task {n}-{i}"))
            threads = [threading.Thread(target=visit, args=(s, n)) for n, s in enumerate(sessions)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            ids = set()
            for s in sessions:
                seen = records(s)
                assert len(seen) == 6 and {r["session"] for r in seen} == {s.session_id}
                assert [r["reason"] for r in seen[:4]] == ["command_matched", "refused_too_long", "step_matched",
                                                           "step_matched"]
                assert s.decisions.path.is_relative_to(s.sandbox)
                ids |= {r["id"] for r in seen}
            assert len(ids) == 18
        finally:
            for s in sessions:
                s.close()
