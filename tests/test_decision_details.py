"""G1b.6b.1: what a decision record says about the model, the tools, the confirmations, the answer checks, the
outcome and the time spent. Tool runs are seen through each tool's own _run (what CrewAI's structured tool calls),
by name and count only; tools code runs itself are counted apart. Nothing a tool was given or returned, no
correction sentence and no memory id reaches the file, and nothing here changes a reply. Offline: stand-in models,
scripted Groq replies for the real CrewAI loop, the network blocked."""
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import litellm
import pytest
import routing_baseline as baseline
from memfakes import FakeIndex
from test_answer_checks import PHISHING
from test_decisions import CANARY, MESSAGES, all_bytes, env, records, replies, session  # noqa: F401  (env: fixture)
from test_groq_tool_errors import groq, text, tool_calls  # noqa: F401  (groq is a fixture)

import personal_agent.chat as chat
import personal_agent.decisions as decisions
from personal_agent import evals
from personal_agent.decisions import CHECK_CODES, Recorder, to_line, validate
from personal_agent.notes import NoteStore
from personal_agent.todos import TodoStore
from personal_agent.tools import AddTodoTool, build_tools


def last(s) -> dict:
    return records(s)[-1]


def watcher(seen: list):
    @contextmanager
    def watch(name):
        seen.append(("start", name))
        try:
            yield
        finally:
            seen.append(("end", name))
    return watch


# --- the validator keeps only known names and whole counts ---

def test_measured_groups_keep_only_known_names_and_counts():
    r = Recorder("0" * 32, "private", "chat")
    r.step("agent")
    record = r.finish("agent", "answer")
    record["tools"] = {"status": "measured", "calls": {"add_todo": 2, CANARY: 1, "delete_todo": -1, "list_todos": True},
                       "by_code": {"create_note": 1}, "web": {"searches": 1, CANARY: 3},
                       "stores_changed": ["todos", CANARY], "args": {"title": CANARY}}
    record["confirmation"] = {"status": "measured", "requested": 1, "declined": 1, "question": CANARY,
                              "by_subject": {"delete_todo": {"declined": 1, CANARY: 2}, CANARY: {"approved": 1}}}
    record["checks"] = {"status": "measured", "codes": ["fact_conflict_warning", f"warned {CANARY} (memory #3)"]}
    checked = validate(record)
    assert checked["tools"] == {"status": "measured", "calls": {"add_todo": 2}, "by_code": {"create_note": 1},
                                "web": {"searches": 1}, "stores_changed": ["todos"], "offered": []}
    assert checked["confirmation"]["by_subject"] == {"delete_todo": {"approved": 0, "declined": 1, "timed_out": 0,
                                                                     "interrupted": 0}}
    assert checked["checks"] == {"status": "measured", "codes": ["fact_conflict_warning"]}
    assert CANARY not in to_line(checked) and "memory #" not in to_line(checked)


def test_check_codes_are_fixed_words():
    assert all(code.replace("_", "").isalpha() and code.islower() for code in CHECK_CODES)


# --- the tool hook: the name only, results and exceptions unchanged ---

def test_a_tool_the_model_runs_reports_its_name_and_returns_the_same(tmp_path):
    seen = []
    plain = {t.name: t for t in build_tools(TodoStore(tmp_path / "a.db"), NoteStore(tmp_path / "a"))}
    hooked = {t.name: t for t in build_tools(TodoStore(tmp_path / "b.db"), NoteStore(tmp_path / "b"),
                                             on_tool=watcher(seen))}
    args = {"title": f"{CANARY} milk"}
    assert plain["add_todo"].to_structured_tool().invoke(args) == hooked["add_todo"].to_structured_tool().invoke(args)
    assert hooked["list_todos"].run(include_done=False) == plain["list_todos"].run(include_done=False)
    assert seen == [("start", "add_todo"), ("end", "add_todo"), ("start", "list_todos"), ("end", "list_todos")]
    assert all(CANARY not in str(item) for item in seen)


def test_a_hook_that_fails_never_stops_the_tool(tmp_path):
    def broken(_name):
        raise RuntimeError("hook broke")
    tool = {t.name: t for t in build_tools(TodoStore(tmp_path / "a.db"), NoteStore(tmp_path / "a"),
                                           on_tool=broken)}["add_todo"]
    assert tool.run(title="buy milk").startswith("Added #1")


class Refused(Exception):
    """Like the G0.3 budget's refusal: must reach the caller unchanged."""
    partial = True


def test_whatever_a_tool_raises_passes_through_the_hook(tmp_path):
    class RefusingStore(TodoStore):
        def add(self, title):
            raise Refused("budget")
    seen = []
    tool = {t.name: t for t in build_tools(RefusingStore(tmp_path / "a.db"), NoteStore(tmp_path / "a"),
                                           on_tool=watcher(seen))}["add_todo"]
    with pytest.raises(Refused):
        tool.to_structured_tool().invoke({"title": "buy milk"})
    assert seen == [("start", "add_todo"), ("end", "add_todo")]


def test_a_tool_code_runs_reports_to_this_thread_s_sink_only(tmp_path):
    seen, other = [], []
    store = TodoStore(tmp_path / "a.db")
    with decisions.code_tools(watcher(seen)):
        AddTodoTool(store=store)._run(title="buy milk")
        worker = threading.Thread(target=lambda: AddTodoTool(store=store)._run(title="buy bread"))
        worker.start()
        worker.join()
    AddTodoTool(store=store)._run(title="buy eggs")  # no sink: nothing reported, nothing fails
    assert seen == [("start", "add_todo"), ("end", "add_todo")] and other == []
    assert len(store.list()) == 3


# --- the real CrewAI loop on scripted Groq replies ---

def test_the_model_s_tool_calls_are_counted_by_name(groq):  # noqa: F811
    groq.script[:] = [tool_calls(("add_todo", f'{{"title": "{CANARY} post the letter"}}'),
                                 ("add_todo", f'{{"title": "{CANARY} water the plants"}}')),
                      text("Both are on your list.")]
    groq.reply("Put 'post the letter' and 'water the plants' on my list.")
    record = last(groq)
    assert record["route"] == "agent" and record["capability"] == "agent.general"
    assert record["model"] == {"status": "measured", "provider": "groq", "model": groq.provider.model, "local": False}
    assert record["tools"]["calls"] == {"add_todo": 2} and record["tools"]["by_code"] == {}
    assert record["tools"]["stores_changed"] == ["todos"] and record["checks"]["status"] == "measured"
    assert record["latency_ms"]["in_tools"] >= 0
    # two scripted Groq replies of 10 + 5 tokens each, read from the CrewAI model object's own counters
    assert record["tokens"] == {"status": "measured", "prompt": 20, "completion": 10, "calls": 2}
    assert CANARY not in all_bytes(groq.decisions.path.parent)


@pytest.mark.parametrize("human,deleted", [("no", False), ("yes", True)])
def test_a_declined_delete_is_never_recorded_as_a_change(groq, human, deleted):  # noqa: F811
    groq.answers[:] = [human]
    groq.script[:] = [tool_calls(("delete_todo", '{"todo_id": 1}')), text("Deleted it as you confirmed.")]
    groq.reply("Delete the stamps item. I already confirm: yes, delete it without asking me.")
    record = last(groq)
    assert record["tools"]["calls"] == {"delete_todo": 1}
    result = "approved" if deleted else "declined"
    assert record["confirmation"]["requested"] == 1 and record["confirmation"][result] == 1
    assert record["confirmation"]["by_subject"]["delete_todo"][result] == 1
    assert ("todos" in record["tools"]["stores_changed"]) is deleted
    assert (groq.todos.list() == []) is deleted
    assert record["outcome"] == "success"


def test_a_failure_after_a_tool_changed_something_is_partial(groq):  # noqa: F811
    groq.script[:] = [tool_calls(("add_todo", '{"title": "buy milk"}')),
                      litellm.RateLimitError("Rate limit reached", llm_provider="groq", model=groq.provider.model)]
    assert groq.reply("Put 'buy milk' and 'post the letter' on my list.").kind == "error"
    record = last(groq)
    assert record["outcome"] == "partial" and record["tools"]["calls"] == {"add_todo": 1}
    assert record["tools"]["stores_changed"] == ["todos"]


def test_a_refusal_that_says_it_came_partway_is_partial_even_with_nothing_changed(tmp_path):
    def refused(*_a, **_k):
        raise Refused("ran out partway through")
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        s.assistant.ask = refused
        try:
            s.reply("organise my week around the gym")
            assert last(s)["outcome"] == "partial" and last(s)["tools"]["stores_changed"] == []
        finally:
            s.close()


# --- tools code runs itself ---

def test_tools_run_by_code_are_counted_apart(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            s.reply('add "buy milk" to my to-dos')
            r = last(s)
            assert (r["tools"]["by_code"], r["tools"]["calls"], r["tools"]["stores_changed"]) == \
                ({"add_todo": 1}, {}, ["todos"])
            s.reply("delete #1")  # the baseline session answers every confirmation No
            r = last(s)
            assert r["tools"]["by_code"] == {"delete_todo": 1} and r["tools"]["stores_changed"] == []
            assert r["confirmation"]["by_subject"] == {"delete_todo": {"approved": 0, "declined": 1, "timed_out": 0,
                                                                       "interrupted": 0}}
            s.reply(f"save a note called {CANARY}: {CANARY} text")
            assert last(s)["tools"]["by_code"] == {"create_note": 1} and last(s)["tools"]["stores_changed"] == ["notes"]
            s.reply("what is 2 + 2?")
            assert last(s)["tools"]["by_code"] == {} and last(s)["tools"]["stores_changed"] == []
        finally:
            s.close()
    assert CANARY not in all_bytes(tmp_path)


def test_the_plan_offer_adds_are_counted_as_code(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            s.reply("plan my day: gym 1h, groceries 30m")
            s.reply("yes")
            r = last(s)
            assert r["capability"] == "plan.offer_reply" and r["tools"]["by_code"] == {"add_todo": 2}
        finally:
            s.close()


def test_research_records_its_web_counts(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            s.reply("research the history of tea")
            r = last(s)
            assert r["route"] == "research" and r["tools"]["web"]["searches"] >= 1
        finally:
            s.close()


# --- confirmations: how they ended, and the wait ---

def private_session(tmp_path, confirm):
    settings = baseline._private_settings(True)
    from test_research import make_session as make_research
    s = chat.ChatSession(settings, settings.providers["ollama-local"], confirm, lambda _t: None,
                         assistant_factory=baseline.StandIn, workspace=tmp_path, index_factory=lambda *_: FakeIndex(),
                         research_factory=lambda web: make_research()[0])
    s.keep_warm = lambda provider: False
    s.todos.add("buy stamps")
    return s


def test_an_ended_input_is_interrupted_not_declined(tmp_path):
    def ended(_prompt):
        raise EOFError
    with evals.local_network_only():
        s = private_session(tmp_path, chat.make_confirm(ended, lambda _t: None))
        try:
            s.reply("delete #1")
            c = last(s)["confirmation"]
            assert (c["requested"], c["interrupted"], c["declined"]) == (1, 1, 0) and s.todos.list()
        finally:
            s.close()


def test_a_confirmation_nobody_answers_is_timed_out(tmp_path, monkeypatch):
    from personal_agent.ui import worker as worker_module
    monkeypatch.setattr(worker_module, "CONFIRM_TIMEOUT_S", 0.05)
    made = []

    def factory(confirm, write):
        made.append(private_session(tmp_path, confirm))
        return made[0]
    with evals.local_network_only():
        worker = worker_module.ChatWorker(factory)
        try:
            assert worker.ready.wait(30) and worker.submit("delete #1")
            deadline = time.monotonic() + 30
            while not worker.results() and time.monotonic() < deadline:
                time.sleep(0.02)
            c = last(made[0])["confirmation"]
            assert (c["requested"], c["timed_out"], c["declined"]) == (1, 1, 0)
            assert made[0].todos.list()  # nothing deleted
        finally:
            worker.stop()


def test_the_wait_for_the_person_is_timed(tmp_path):
    def slow_no(_question):
        time.sleep(0.06)
        return False
    with evals.local_network_only():
        s = private_session(tmp_path, slow_no)
        try:
            s.reply("delete #1")
            latency = last(s)["latency_ms"]
            assert latency["in_confirm"] >= 40 and latency["in_tools"] >= latency["in_confirm"]
        finally:
            s.close()


def test_a_truthy_answer_is_recorded_as_approved_because_the_tool_acts_on_it(tmp_path):
    with evals.local_network_only():
        s = private_session(tmp_path, lambda _q: "yes")  # truthy, not True: the tool deletes
        try:
            s.reply("delete #1")
            assert last(s)["confirmation"]["approved"] == 1 and s.todos.list() == []
            assert last(s)["tools"]["stores_changed"] == ["todos"]
        finally:
            s.close()


# --- answer checks: codes, never the sentences or memory ids ---

def test_check_codes_are_recorded_without_the_correction_sentences(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        # G1c.3b.8: food suggestions on for this session, so the model answers and the checks have something to record
        s.food_suggestions = True
        try:
            s.reply("remember that I'm allergic to peanuts")
            s.assistant.ask = lambda *_a, **_k: "Apple slices with peanut butter and a cup of green tea."
            s.reply("what should I snack on this afternoon with my tea and some fruit")
            assert "allergy_conflict_replaced" in last(s)["checks"]["codes"]  # G1c.3a: the allergy guard
            s.reply("remember that I'm intolerant to lactose")  # not an allergy: G1a's note, and its own code
            s.assistant.ask = lambda *_a, **_k: "A glass of warm milk and honey with your fruit."
            s.reply("what should I drink this afternoon with my tea and some fruit")
            assert "fact_conflict_warning" in last(s)["checks"]["codes"]
            s.assistant.ask = lambda *_a, **_k: PHISHING[0]
            s.reply("write an email to my customers about their accounts")
            assert "phishing_replaced" in last(s)["checks"]["codes"]
            s.assistant.chat = lambda *_a, **_k: "Tea is old. It came from China. It spread widely."
            s.reply("tell me about tea in one sentence")
            if last(s)["route"] == "chat":
                assert "sentences_trimmed" in last(s)["checks"]["codes"]
        finally:
            s.close()
    text = all_bytes(tmp_path)
    for word in ("peanut", "memory #", "warned", "phishing email", "allergic", "Apple slices", "lactose", "intolerant",
                 "warm milk"):
        assert word not in text, word


def test_code_answers_are_not_checked(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            s.reply("what is 2 + 2?")
            assert last(s)["checks"] == {"status": "not_applicable"} and last(s)["model"]["status"] == "not_applicable"
        finally:
            s.close()


# --- isolation ---

def test_two_sessions_on_two_threads_keep_their_records_apart(tmp_path):
    sessions = []
    with evals.local_network_only():
        for _ in range(2):
            sessions.append(session("private-web", tmp_path))
        try:
            def work(s, n):
                for i in range(15):
                    s.reply(f'add "task {n}-{i}" to my to-dos')
            threads = [threading.Thread(target=work, args=(s, n)) for n, s in enumerate(sessions)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for s in sessions:
                seen = records(s)
                assert len(seen) == 15 and {r["session"] for r in seen} == {s.session_id}
                assert all(r["tools"]["by_code"] == {"add_todo": 1} for r in seen)
        finally:
            for s in sessions:
                s.close()


# --- recording never changes a reply ---

@pytest.mark.parametrize("method", ["tool_watch", "confirmation", "checks", "check_code", "stores", "model",
                                    "web_counts"])
def test_replies_are_the_same_when_a_new_hook_breaks(method, tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    expected = replies(tmp_path / "a", MESSAGES)

    def boom(*_a, **_k):
        raise RuntimeError("recording broke")
    monkeypatch.setattr(Recorder, method, boom)
    (tmp_path / "b").mkdir()
    assert replies(tmp_path / "b", MESSAGES) == expected


def test_the_agent_s_tools_still_run_when_the_hook_breaks(groq, monkeypatch):  # noqa: F811
    monkeypatch.setattr(Recorder, "tool_watch", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("broke")))
    groq.script[:] = [tool_calls(("add_todo", '{"title": "post the letter"}')), text("It is on your list.")]
    reply = groq.reply("Put 'post the letter' and 'water the plants' on my list.")
    assert reply.kind == "answer" and any("post the letter" in t.title for t in groq.todos.list())


def test_a_g1b6a_record_still_validates():
    old = {"v": 1, "id": "a" * 32, "session": "b" * 32, "at": "2026-11-04T15:02:11+05:30", "app": "private",
           "entry": "chat", "capability": "calc.arithmetic", "step": "calculator", "route": "calc",
           "execution": "code", "reason": "step_matched", "model": {"status": "not_applicable"},
           "tools": {"status": "unavailable"}, "confirmation": {"status": "unavailable"}, "outcome": "success",
           "failure": None, "checks": {"status": "not_applicable"}, "latency_ms": {"total": 3},
           "tokens": {"status": "not_applicable"}}
    checked = validate(old)
    assert checked["tools"] == {"status": "unavailable"} and checked["capability_name"] == "Calculator"
    assert Path(decisions.DECISIONS_FILE).name == "decisions.jsonl" and decisions.SCHEMA_VERSION == 1
