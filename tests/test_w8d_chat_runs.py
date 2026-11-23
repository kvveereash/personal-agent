"""W8d: a person's chat run shared by every API worker (api/chat_runs.py; docs/w8-shared-infrastructure-plan.md
§3.7, decisions D1 and D4), offline.

Two (or three) independent app instances in database mode (PA_SHARED_STATE=database) on one database: a SQLite
file, and a fresh schema of the local test PostgreSQL when PA_TEST_DATABASE_URL is set. The model is the fake Groq of
test_api_w4 (it can be held at a gate); nothing leaves this computer.

Checked: one message at a time per person across workers; another worker shows the run's progress and hands over its
finished reply (also after the client disconnected, and after a restart); a question asked on one worker is answered
on another; a worker that stops mid-reply leaves the run interrupted (never resent), after which a new message works;
D1: no per-session count, the person's own daily limits still apply; deleting the chat history or the account clears
the shared row; another person never sees the run; a run store that can't be read refuses (503)."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import closing
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from pgtest import fresh_schema, requires_postgres
from test_api_w2 import claims, tenant
from test_api_w4 import Model, build, done, groq_stream, groq_text, model, parse, run_in_thread, send  # noqa: F401
from test_api_w5 import store  # the person's store on whichever database the app uses

from personal_agent import budget, db
from personal_agent.api import create_app
from personal_agent.api import chat as api_chat
from personal_agent.api.chat_runs import ChatRuns
from personal_agent.demo.config import StorageConfig

BACKENDS = ["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])]


@pytest.fixture(params=BACKENDS)
def pair(request, tmp_path, monkeypatch, model):
    """(cfg, identity, worker A, worker B, model): two instances sharing the person's chat run."""
    cfg, identity, a = build(tmp_path, monkeypatch, PA_SHARED_STATE="database")
    made = [a]

    def instance():
        client = TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)
        made.append(client)
        return client

    try:
        if request.param == "postgres":
            with fresh_schema() as (url, schema):
                a.app.state.chat_hub.close()
                cfg = replace(cfg, storage=StorageConfig("database", url=url), db_schema=schema)
                made.clear()
                yield cfg, identity, instance(), instance(), model, instance
                return
        yield cfg, identity, a, instance(), model, instance
    finally:
        for client in made:
            client.app.state.chat_hub.close()
            client.app.state.task_hub.close()
        budget.disable()


def as_(identity, client, who):
    identity.current = claims(who)
    return client


def wait_for(check, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("the condition never held")


# --- one message at a time, across workers ---

def test_one_message_at_a_time_per_person_across_workers(pair):
    cfg, identity, a, b, model, _ = pair
    model.gate = threading.Event()
    model.script.append(groq_stream(["A short ", "joke."]))
    as_(identity, a, "alice")
    thread, box = run_in_thread(a, "tell me a short joke")
    wait_for(lambda: model.sent)
    r = b.post("/api/chat/messages", json={"text": "tell me another"})  # the same person on another worker
    assert r.status_code == 409 and r.json()["error"]["code"] == "busy"
    assert b.post("/api/chat/new").status_code == 409
    model.gate.set()
    thread.join(30)
    assert box["r"].status_code == 200
    model.script.append(groq_stream(["Another one."]))
    assert done(send(b, "tell me another"))["kind"] == "answer"  # once it is done, any worker
    assert len(model.sent) == 2


# --- another worker shows the run ---

def test_another_worker_shows_the_progress_and_hands_over_the_reply(pair):
    cfg, identity, a, b, model, _ = pair
    model.script.append(groq_stream(["Tea comes ", "from one ", "plant, the tea bush."], pause_s=0.6))
    as_(identity, a, "alice")
    thread, box = run_in_thread(a, "tell me about tea")
    busy = wait_for(lambda: (lambda s: s if s["busy"] and s["progress"] and s["progress"]["text"] else None)(
        b.get("/api/chat").json()))
    assert busy["progress"]["text"].startswith("Tea comes")  # the reply so far, as the answering worker has it
    thread.join(30)
    final = done(parse(box["r"].text))
    after = wait_for(lambda: (lambda s: s if not s["busy"] and s["last"] else None)(b.get("/api/chat").json()))
    assert after["last"]["text"] == final["text"] and after["interrupted"] is False
    restarted = pair[5]()  # a new instance (a restart): the finished reply is still handed over
    assert as_(identity, restarted, "alice").get("/api/chat").json()["last"]["text"] == final["text"]


def test_a_reply_finished_after_the_client_left_is_handed_over_elsewhere(pair):
    """The client on worker A disconnects at once; the reply finishes on A and worker B hands it over."""
    cfg, identity, a, b, model, _ = pair
    model.script.append(groq_stream(["Saved even though ", "nobody was reading."], pause_s=0.3))
    from personal_agent.auth import identify

    user = identify(claims("alice"), cfg.auth)
    hub = a.app.state.chat_hub
    chat = hub.get(user)
    asyncio.run(hub.ready(chat))
    run_id = hub.claim(chat)
    start = hub.submit(chat, "tell me something")
    hub.publish(chat, run_id, start)  # no stream at all: as a client that disconnected straight away
    as_(identity, b, "alice")
    state = wait_for(lambda: (lambda s: s if not s["busy"] and s["last"] else None)(b.get("/api/chat").json()))
    assert "nobody was reading" in state["last"]["text"]
    assert store(cfg, "alice").count_turns() == 2  # saved once, by the worker that answered


# --- questions ---

@pytest.mark.parametrize("answer,left", [(True, []), (False, ["old receipt"])])
def test_a_question_asked_on_one_worker_is_answered_on_another(pair, answer, left):
    cfg, identity, a, b, model, _ = pair
    store(cfg, "alice").add_todo("old receipt")
    as_(identity, a, "alice")
    thread, box = run_in_thread(a, "delete #1")
    question = wait_for(lambda: b.get("/api/chat").json()["pending_confirmation"])
    assert "old receipt" in question
    assert b.post("/api/chat/confirm", json={"answer": answer}).status_code == 204
    thread.join(30)
    assert box["r"].status_code == 200
    assert [t.title for t in store(cfg, "alice").list_todos(include_done=True)] == left
    assert b.post("/api/chat/confirm", json={"answer": True}).status_code == 409  # nothing asked any more
    assert model.sent == []


# --- a worker that stops ---

def test_a_worker_that_stops_mid_reply_leaves_the_run_interrupted(pair, monkeypatch):
    cfg, identity, a, b, model, _ = pair
    monkeypatch.setattr(ChatRuns, "LEASE_S", 1.0)
    monkeypatch.setattr(api_chat, "RENEW_S", 3600.0)  # worker A "stops": nothing renews its run any more
    model.gate = threading.Event()
    model.script.append(groq_stream(["Never finished."]))
    as_(identity, a, "alice")
    thread, _box = run_in_thread(a, "tell me a short joke")
    try:
        wait_for(lambda: model.sent)
        state = wait_for(lambda: (lambda s: s if s["interrupted"] else None)(b.get("/api/chat").json()), 10)
        assert state["busy"] is False and state["last"] is None  # never resent, never shown as done
        reply = done(send(b, "help"))  # a new message is taken by another worker once the run lapsed
        assert reply["kind"] == "help"
        assert len(model.sent) == 1
    finally:
        model.gate.set()
        thread.join(30)


# --- D1: no per-session count ---

def test_shared_limits_replace_the_session_quota(tmp_path, monkeypatch, model):
    cfg, identity, client = build(tmp_path, monkeypatch, PA_SHARED_STATE="database",
                                  PA_DEMO_MAX_MESSAGES_PER_SESSION="2", PA_USAGE_USER_DAILY_REQUESTS="3")
    try:
        identity.current = claims("alice")
        assert "your own daily limits" in done(send(client, "help"))["text"]
        for i in range(3):
            model.script.append(groq_stream([f"Answer {i}."]))
            assert done(send(client, f"tell me fact {i}"))["kind"] == "answer"  # past the old 2-message count
        state = client.get("/api/chat").json()
        assert state["messages_left"] is None and state["messages_limit"] is None
        reply = done(send(client, "tell me one more"))  # the person's own daily limit still holds
        assert "daily limit" in reply["text"] and len(model.sent) == 3
    finally:
        client.app.state.chat_hub.close()
        budget.disable()


# --- clearing and isolation ---

def test_deleting_history_or_the_account_clears_the_shared_run(pair):
    cfg, identity, a, b, model, _ = pair
    model.script.append(groq_stream(["Something personal."]))
    as_(identity, a, "alice")
    send(a, "tell me something")
    fresh_before = pair[5]()  # a worker without the chat in memory hands the reply over from the shared row
    assert as_(identity, fresh_before, "alice").get("/api/chat").json()["last"]["text"] == "Something personal."
    r = as_(identity, b, "alice").request("DELETE", "/api/account/chats", json={"confirm": "DELETE"})
    assert r.status_code == 200
    fresh = pair[5]()
    assert as_(identity, fresh, "alice").get("/api/chat").json()["last"] is None
    assert as_(identity, b, "alice").request("DELETE", "/api/account", json={"confirm": "DELETE"}).status_code == 204
    runs = b.app.state.chat_hub.runs
    with closing(runs.database.connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM pa_chat_runs WHERE tenant_id = ?",
                            (tenant("alice").id,)).fetchone()[0] == 0


def test_another_person_never_sees_the_run(pair):
    cfg, identity, a, b, model, _ = pair
    model.gate = threading.Event()
    model.script.append(groq_stream(["Alice's answer."]))
    as_(identity, a, "alice")
    thread, _box = run_in_thread(a, "tell me a short joke")
    try:
        wait_for(lambda: model.sent)
        bob = as_(identity, b, "bob").get("/api/chat").json()
        assert bob["busy"] is False and bob["progress"] is None and bob["last"] is None
        assert as_(identity, b, "bob").post("/api/chat/confirm", json={"answer": True}).status_code == 409
        model.script.append(groq_stream(["Bob's answer."]))
    finally:
        model.gate.set()
        thread.join(30)
    assert done(send(as_(identity, b, "bob"), "tell me a short joke"))["kind"] == "answer"  # Bob was never blocked


def test_a_run_store_that_cant_be_read_refuses(pair, tmp_path):
    cfg, identity, a, b, model, _ = pair
    runs = b.app.state.chat_hub.runs
    working = runs.database
    if cfg.storage.url:
        runs.database = db.Database.postgres("postgresql://pa_test@127.0.0.1:1/pa_test", schema="pa_test_nowhere")
    else:
        folder = tmp_path / "not-a-database"
        folder.mkdir()
        runs.database = db.Database.sqlite(folder)
    try:
        as_(identity, b, "alice")
        r = b.post("/api/chat/messages", json={"text": "help"})
        assert r.status_code == 503 and r.json()["error"]["code"] == "chat_unavailable"
        assert b.get("/api/chat").status_code == 503
        assert model.sent == []
    finally:
        runs.database = working
