"""A guest's instant commands (answered by code) take none of the model's slots, so they are answered while the model is
busy with someone else (demo/session.py, ChatSession.instant_step). Checked here: that, and everything that must not
change with it: they count against the guest's day and every guests-wide and app-wide limit; one person's work never runs
beside itself; messages that may need the model still wait their turn; signed-in people are handled as before; and a
message run without a model slot can never send a model call. Offline: the model is a fake that can be held mid-reply.
SQLite, and PostgreSQL when PA_TEST_DATABASE_URL is set."""

from __future__ import annotations

import threading

import litellm
import pytest
from pgtest import fresh_schema, requires_postgres
from test_api_w4 import groq_text, model, wait_question  # noqa: F401
from test_everyday_commands import OLLAMA
from test_guest_mode import OWN, google, make, rows, send, start  # noqa: F401

from personal_agent import usage_controls
from personal_agent.api.chat import BUSY_SELF
from personal_agent.api.deps import GUEST_LIMITS, usage_ledger
from personal_agent.chat import CODE_STEPS, INSTANT_MISSED
from personal_agent.capabilities import route_steps
from personal_agent.demo.config import DemoLimits, demo_provider
from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
from personal_agent.demo.sandbox import demo_root, new_sandbox
from personal_agent.demo.session import BUDGET_USED, BUSY, GUEST_BUSY, DemoChatSession
from personal_agent.usage_controls import PROVIDER_BUSY, SHARE_BUSY, UsageRefused

SETTINGS = {"PA_GUEST_DAILY_MESSAGES": "20", "PA_GUEST_TOTAL_DAILY_MESSAGES": "25", "PA_DEMO_MAX_CONCURRENT": "2",
            "PA_DEMO_DAILY_BUDGET": "60", "PA_GUEST_ATTEMPTS_PER_MINUTE": "600"}
MODEL_MESSAGE = "what makes a good day?"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])])
def app_with(request, make):  # noqa: F811
    """app_with(**settings) -> (cfg, app, fake model), on SQLite or a fresh local PostgreSQL schema."""
    if request.param == "sqlite":
        yield lambda **overrides: make(**{**SETTINGS, **overrides})
        return
    with fresh_schema() as pg:
        made = []

        def build(**overrides):
            built = make(pg=pg, **{**SETTINGS, **overrides})
            made.append(built[1])
            return built

        yield build
        for app in made:
            app.state.chat_hub.close()
            app.state.task_hub.close()


class Held:
    """A message sent on a thread while the fake model holds every call until release()."""

    def __init__(self, fake, client, text=MODEL_MESSAGE):
        self.fake, self.result = fake, []
        if fake.gate is None:
            fake.gate = threading.Event()
        calls = len(fake.sent)
        self.thread = threading.Thread(target=lambda: self.result.append(send(client, text)), daemon=True)
        self.thread.start()
        for _ in range(400):
            if len(fake.sent) > calls:
                return
            threading.Event().wait(0.05)
        raise AssertionError("the held message never reached the model")

    def release(self):
        self.fake.gate.set()
        self.thread.join(60)
        self.fake.gate = None
        assert self.result and self.result[0][0] == 200 and self.result[0][1]["kind"] == "answer", self.result


def todos(client) -> dict:
    return {t["title"]: t["done"] for t in client.get("/api/todos?include_done=true").json()["todos"]}


def by_code(result) -> str:
    status, done = result
    assert status == 200 and done["kind"] != "error" and done["model"] == "", result
    return done["text"]


def answer_the_question(client, text, answer=True) -> tuple:
    """Send a message that asks a question, answer it, and return the message's result."""
    result = []
    thread = threading.Thread(target=lambda: result.append(send(client, text)), daemon=True)
    thread.start()
    wait_question(client)
    assert client.post("/api/chat/confirm", json={"answer": answer}, headers=OWN).status_code == 204
    thread.join(60)
    return result[0]


# --- answered while the model is busy ---------------------------------------------------------------------------------

def test_instant_commands_are_answered_while_another_guests_model_reply_runs(app_with):
    cfg, app, fake = app_with()
    first, second = start(app), start(app)
    held = Held(fake, first)
    try:
        assert by_code(send(second, "add milk to my list")).startswith("Added #")
        assert "milk" in by_code(send(second, "what's on my list?"))
        assert by_code(send(second, "tick off water the office plants")).startswith("Completed #")
        assert by_code(answer_the_question(second, "delete the milk task")).startswith("Deleted #")
        assert by_code(send(second, "make a note that the gym opens at six")).startswith("Saved note")
        assert by_code(send(second, "can you remember I like window seats?")).startswith("Remembered #")
        assert "window seats" in by_code(send(second, "what did I tell you about window seats?"))
        assert by_code(send(second, "what is 15% of 240?"))
        assert by_code(send(second, "who are you?"))
        assert todos(second)["Water the office plants"] is True and "milk" not in todos(second)
        assert len(fake.sent) == 1  # only the first guest's call: nothing of the second's reached the model
        # nothing of the second guest's took a model slot: the only ones are the first guest's
        assert rows(cfg, "SELECT COUNT(*) FROM pa_usage_running WHERE provider NOT LIKE 'pool:%'") == [(1,)]
    finally:
        held.release()
    assert rows(cfg, "SELECT COUNT(*) FROM pa_usage_running") == [(0,)]
    assert rows(cfg, "SELECT COUNT(*) FROM pa_slots") == [(0,)]


def test_a_waiting_delete_question_holds_no_model_slot(app_with):
    cfg, app, fake = app_with()
    asking, other, alice = start(app), start(app), google(app, cfg)
    result = []
    thread = threading.Thread(target=lambda: result.append(send(asking, "delete the printer paper task")), daemon=True)
    thread.start()
    wait_question(asking)
    try:  # while the question waits, another guest's model message and a signed-in person's are both answered
        assert send(other, MODEL_MESSAGE)[1]["kind"] == "answer"
        assert send(alice, MODEL_MESSAGE)[1]["kind"] == "answer"
    finally:
        asking.post("/api/chat/confirm", json={"answer": False}, headers=OWN)
        thread.join(60)
    assert by_code(result[0]).startswith("Deletion cancelled") and "Order more printer paper" in todos(asking)


# --- every limit still applies ----------------------------------------------------------------------------------------

def test_instant_commands_count_against_the_guests_day(app_with):
    cfg, app, fake = app_with(PA_GUEST_DAILY_MESSAGES="2")
    guest = start(app)
    by_code(send(guest, "add one to my list"))
    by_code(send(guest, "add two to my list"))
    status, error = send(guest, "add three to my list")
    assert (status, error["code"], error["message"]) == (429, "guest_limit", GUEST_LIMITS["message"])
    assert "three" not in todos(guest) and fake.sent == []
    assert rows(cfg, "SELECT messages FROM pa_guests") == [(2,)]


def test_instant_commands_stop_at_all_guests_total_even_while_the_model_is_busy(app_with):
    cfg, app, fake = app_with(PA_GUEST_TOTAL_DAILY_MESSAGES="3")
    first, second, third = start(app), start(app), start(app)
    held = Held(fake, first)  # one of the three
    try:
        by_code(send(second, "add one to my list"))
        by_code(send(third, "add two to my list"))
        status, done = send(second, "add three to my list")
        assert status == 200 and done["text"] == BUDGET_USED, done
        assert "three" not in todos(second)
    finally:
        held.release()
    assert rows(cfg, "SELECT requests FROM pa_usage_totals WHERE scope = 'guest_messages'") == [(3,)]


def test_instant_commands_stop_at_the_apps_daily_budget(app_with):
    cfg, app, fake = app_with(PA_DEMO_DAILY_BUDGET="4", PA_GUEST_TOTAL_DAILY_MESSAGES="2")
    alice, guest = google(app, cfg), start(app)
    for n in range(4):  # a signed-in person uses the app's whole day
        assert send(alice, "show my to-dos")[1]["kind"] == "answer"
    status, done = send(guest, "add one to my list")
    assert status == 200 and done["text"] == BUDGET_USED and "one" not in todos(guest), done


@pytest.mark.parametrize("field", ["daily_requests", "daily_tokens"])
def test_instant_commands_go_on_when_the_guests_share_of_the_model_is_used_up(app_with, field):
    cfg, app, fake = app_with()
    guest = start(app)
    object.__setattr__(cfg.guest.policy.pool, field, 0)  # the guests have used all of their share today
    status, done = send(guest, MODEL_MESSAGE)  # the model itself is closed to them
    assert status == 200 and done["kind"] == "error" and "demo's" in done["text"], done
    assert by_code(send(guest, "add milk to my list")).startswith("Added #")
    assert "milk" in todos(guest) and fake.sent == []
    # both messages count: the refusal lasts until midnight, so it is not given back, and the command was answered
    assert rows(cfg, "SELECT messages, refunds FROM pa_guests") == [(2, 0)]
    assert rows(cfg, "SELECT requests FROM pa_usage_totals WHERE scope = 'guest_messages'") == [(1,)]


def test_instant_commands_go_on_when_the_guests_own_model_day_is_used_up(app_with):
    cfg, app, fake = app_with(PA_GUEST_DAILY_MODEL_REQUESTS="1")
    guest = start(app)
    assert send(guest, MODEL_MESSAGE)[1]["kind"] == "answer"
    assert "daily limit" in send(guest, MODEL_MESSAGE)[1]["text"] and len(fake.sent) == 1
    assert by_code(send(guest, "add milk to my list")).startswith("Added #")
    assert "milk" in todos(guest) and len(fake.sent) == 1
    # and it took no model allowance: the day's model requests and tokens are as the one call left them
    assert rows(cfg, "SELECT requests FROM pa_usage_totals WHERE scope = 'user'") == [(1,)]
    assert rows(cfg, "SELECT COUNT(*) FROM pa_usage_running") == [(0,)]


# --- one person's work never runs beside itself -----------------------------------------------------------------------

def test_one_guests_two_messages_never_run_at_once(app_with):
    cfg, app, fake = app_with()
    guest = start(app)
    result = []
    thread = threading.Thread(target=lambda: result.append(send(guest, "delete the printer paper task")), daemon=True)
    thread.start()
    wait_question(guest)
    try:
        status, error = send(guest, "add squeezed in to my list")
        assert (status, error["message"]) == (409, BUSY_SELF)
    finally:
        guest.post("/api/chat/confirm", json={"answer": True}, headers=OWN)
        thread.join(60)
    assert by_code(result[0]).startswith("Deleted #") and "squeezed in" not in todos(guest)


def test_an_instant_command_waits_for_the_guests_own_task_model_call(app_with):
    cfg, app, fake = app_with()
    guest = start(app)
    by_code(send(guest, "add first to my list"))
    [(tenant_id,)] = rows(cfg, "SELECT tenant_id FROM pa_guests")
    ledger = usage_ledger(cfg)
    held = ledger.acquire(tenant_id, "groq", cfg.guest.policy)  # as a task's model call holds it, on any worker
    try:
        status, done = send(guest, "add second to my list")
        assert status == 200 and done["kind"] == "error" and "already have a request running" in done["text"], done
        assert "second" not in todos(guest)
    finally:
        ledger.release_slot(held)
    by_code(send(guest, "add third to my list"))
    assert "third" in todos(guest)


def test_a_code_only_slot_is_the_persons_own_and_no_one_elses(app_with):
    cfg, app, fake = app_with()
    ledger, policy = usage_ledger(cfg), cfg.guest.policy
    # more code-only turns than the provider has slots: none of them counts as one, so the model slot is still free
    turns = policy.providers["groq"].max_concurrent + 1
    waiting = [ledger.acquire(f"code-{n}", "groq", policy, model=False) for n in range(turns)]
    model_slot = ledger.acquire("guest-with-the-model", "groq", policy)  # the guests' one model slot is taken
    for slot in waiting:
        ledger.release_slot(slot)
    try:
        with pytest.raises(UsageRefused) as refused:
            ledger.acquire("another-guest", "groq", policy)
        assert refused.value.code == PROVIDER_BUSY
        code = [ledger.acquire(who, "groq", policy, model=False) for who in ("another-guest", "a-third", "a-fourth")]
        with pytest.raises(UsageRefused) as mine:  # but never beside that person's own
            ledger.acquire("another-guest", "groq", policy, model=False)
        assert mine.value.code == SHARE_BUSY
        with pytest.raises(UsageRefused) as theirs:
            ledger.acquire("a-third", "groq", policy)
        assert theirs.value.code == SHARE_BUSY
        for slot in code:
            ledger.release_slot(slot)
    finally:
        ledger.release_slot(model_slot)
    assert rows(cfg, "SELECT COUNT(*) FROM pa_usage_running") == [(0,)]


def test_many_guests_writing_at_once_while_the_model_is_busy(app_with):
    cfg, app, fake = app_with(PA_GUEST_TOTAL_DAILY_MESSAGES="30", PA_GUEST_MAX_ACTIVE="20")
    first = start(app)
    writers = [start(app) for _ in range(6)]
    held = Held(fake, first)
    results = {}

    def write(i, client):
        results[i] = [send(client, f"add errand {i}-{n} to my list") for n in range(3)]

    try:
        threads = [threading.Thread(target=write, args=(i, c), daemon=True) for i, c in enumerate(writers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(90)
    finally:
        held.release()
    for i, client in enumerate(writers):
        assert all(by_code(r).startswith("Added #") for r in results[i]), results[i]
        mine = [title for title in todos(client) if title.startswith("errand")]
        assert sorted(mine) == [f"errand {i}-{n}" for n in range(3)]  # all of its own, none of anyone else's
        ids = [t["id"] for t in client.get("/api/todos?include_done=true").json()["todos"]]
        assert len(ids) == len(set(ids))
    assert len(fake.sent) == 1
    assert rows(cfg, "SELECT requests FROM pa_usage_totals WHERE scope = 'guest_messages'") == [(19,)]


# --- messages that may need the model still wait their turn -----------------------------------------------------------

def test_messages_that_may_need_the_model_still_wait_their_turn(app_with):
    cfg, app, fake = app_with()
    first, second = start(app), start(app)
    by_code(send(second, "add Write report summary to my list"))
    before = todos(second)
    held = Held(fake, first)
    try:
        for text in (MODEL_MESSAGE,
                     "finish the report for me",  # not the exact title of a to-do: the agent's to decide
                     "what is my favourite colour?",  # nothing saved answers it
                     "plan my day: swim for 1 hour",
                     "When you get a moment, put the bins out on my to-do list, would you?",
                     "add milk to my list and then email it to Sam"):
            status, done = send(second, text)
            assert status == 200 and done["kind"] == "error" and done["text"] == GUEST_BUSY, (text, done)
        assert todos(second) == before and len(fake.sent) == 1
    finally:
        held.release()
    assert send(second, MODEL_MESSAGE)[1]["kind"] == "answer"


# --- signed-in people are handled as before ---------------------------------------------------------------------------

def test_signed_in_people_are_handled_as_before(app_with):
    cfg, app, fake = app_with()
    guest, bob = start(app), google(app, cfg, "bob")
    slots = app.state.chat_hub.concurrency
    assert slots.acquire() and slots.acquire()  # both of the app's answers at once are being given
    try:
        status, done = send(bob, "show my to-dos")  # a signed-in person's code command still needs one
        assert status == 200 and done["text"] == BUSY, done
        by_code(send(guest, "add milk to my list"))  # a guest's instant command needs none
    finally:
        slots.release()
        slots.release()
    assert send(bob, "show my to-dos")[1]["kind"] == "answer" and fake.sent == []
    send(bob, "can you add milk to my shopping list?")  # everyday wording still goes to the model for them
    assert fake.sent and "milk" not in todos(bob)


# --- never a model call without a model slot ---------------------------------------------------------------------------

def test_the_code_steps_are_route_steps():
    assert CODE_STEPS < set(route_steps()) and "agent" not in CODE_STEPS and "chat" not in CODE_STEPS


@pytest.fixture()
def session(tmp_path, monkeypatch):
    """(a guest's session on the local model, every model call made)."""
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    sent = []

    def completion(**kwargs):
        sent.append(kwargs)
        return groq_text("A model's answer.")

    monkeypatch.setattr(litellm, "completion", completion)
    root = demo_root()
    s = DemoChatSession(new_sandbox(root), lambda _q: False, lambda _t: None, DemoLimits(), SessionQuota(500),
                        DailyLedger(root / "u.json", 500), Concurrency(2), provider=demo_provider(OLLAMA),
                        everyday=True)
    s.todos.add("Write report summary")
    s.todos.add("Buy milk")
    s.notes.create("packing", "bring a hat")
    s.service.remember("I like window seats on trains", "general", source="test")
    return s, sent


INSTANT = ["add eggs to my list", "add a to-do called pick up parcel", "what's on my list?", "show my to-dos",
           "tick off the milk", "mark buy milk as done", "complete #1", "delete #2", "delete the report task",
           "finish Buy milk", "clear my list", "remind me to call mom", "make a note that the gym opens at six",
           "save a note called Trip ideas: pack the charger", "list my notes", "read note packing",
           "what's in my packing note?", "remember that I prefer tea", "can you remember I like aisle seats?",
           "show my memories", "what did I tell you about seats?", "which seat do I like on the train?",
           "what do you remember about me?", "what is 15% of 240?", "who are you?"]
NOT_INSTANT = ["what makes a good day?", "finish the report for me", "what is my favourite colour?",
               "plan my day: swim for 1 hour", "verify that the Moon has no air", "help", "memory status",
               "add milk to my list and then email it to Sam", "Tell me about PostgreSQL indexes.",
               "When you get a moment, put the bins out on my to-do list, would you?"]


@pytest.mark.parametrize("text", INSTANT)
def test_what_is_called_instant_is_answered_without_the_model(session, text):
    s, sent = session
    assert s.instant_step(text) is not None
    s.reply(text)
    assert sent == []


@pytest.mark.parametrize("text", NOT_INSTANT)
def test_anything_that_may_need_the_model_is_not_called_instant(session, text):
    s, _sent = session
    assert s.instant_step(text) is None


def test_a_step_that_may_ask_the_model_keeps_its_place_before_the_memory_step(session, monkeypatch):
    s, _sent = session
    question = "which seat do I like on the train?"
    assert s.instant_step(question) == "memory_answer"
    monkeypatch.setattr(s, "_planner", lambda _request: (lambda *_a, **_k: "a plan"))  # as if it wanted this one
    assert s.instant_step(question) is None


def test_asking_whether_a_message_is_instant_changes_nothing(session):
    s, sent = session
    before = (s.todos.list(include_done=True), s.notes.list(), [f.content for f in s.service.list()])
    for text in INSTANT + NOT_INSTANT:
        s.instant_step(text)
    assert (s.todos.list(include_done=True), s.notes.list(), [f.content for f in s.service.list()]) == before
    assert sent == []


def test_a_message_without_a_model_slot_can_never_reach_the_model(session, monkeypatch):
    s, sent = session
    monkeypatch.setattr(s, "_code_answers", lambda _text: True)  # as if the check were wrong
    assert s.reply(MODEL_MESSAGE).text == INSTANT_MISSED and sent == []
    assert s.code_only is False


def test_a_model_call_inside_a_code_only_message_is_refused_before_it_is_sent(app_with):
    cfg, app, fake = app_with()
    scope = usage_controls.UsageScope("a-guest", "groq", usage_ledger(cfg), cfg.guest.policy)
    close = usage_controls.enter(scope, model=False)
    try:
        with pytest.raises(UsageRefused) as refused:
            with usage_controls.guarded({"model": "groq/qwen/qwen3.8-27b", "messages": [], "max_tokens": 10}):
                raise AssertionError("the call was sent")
        assert refused.value.code == PROVIDER_BUSY
    finally:
        close()
    assert rows(cfg, "SELECT COUNT(*) FROM pa_usage_running") == [(0,)]
