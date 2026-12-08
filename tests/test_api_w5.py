"""W5: the Task Engine through the API (api/tasks.py), on the hosted engine, offline.

The unchanged G2 engine runs behind the API: TaskService, the permission gate and its plan fingerprint, approval
expiry, the executor, recovery and verification, on each person's tenant store in one SQLite database (and on a local
test PostgreSQL when PA_TEST_DATABASE_URL is set). A task runs on the person's own hosted chat session, so its model
calls pass the same admission as chat. Only the model is fake (`litellm.completion`, as in test_api_w4), and every
call to it is recorded: nothing reaches Groq, and the suite's socket guard would stop it anyway.

Checked: sign-in on every route; bodies take only their own fields; a request becomes a plan with no model call and
is stored once per client token; the preview and its fingerprint; nothing runs before approval; approval is for the
plan shown and lapses; execution, verification and the results; duplicate execution refused; cancellation; two
people's tasks apart; the session quota, the daily budget and the concurrency limit refuse a model step before any
call; provider and tool failures, with nothing raw shown; recovery after the app stops mid-step, including an
unknown outcome left to the person; persistence across a restart; the CSRF check on task writes."""

from __future__ import annotations

import contextlib
import datetime
import functools
import json
import threading
import time
import uuid

import litellm
import pytest
from fastapi.testclient import TestClient
from pgtest import fresh_schema, requires_postgres
from test_api_w2 import FAKE_KEY, claims, tenant
from test_api_w4 import MODEL, SECRET_IN_ERROR, as_, build, groq_stream, model  # noqa: F401

from personal_agent import budget
from personal_agent import task_service as ts
from personal_agent import tenant_storage
from personal_agent.api import create_app
from personal_agent.api.deps import _connector
from personal_agent.sql_store import SqlStore
from personal_agent.task_executor import Executor

PLAN = "plan my day: gym for 1 hour, groceries for 30 minutes"  # every duration readable: planned by code, no model
GYM, GROCERIES = "gym for 1 hour", "groceries for 30 minutes"  # the to-dos it adds
MODEL_PLAN = "plan my day: email Sam, buy milk"  # no durations: the plan step asks the model
PLAN_TEXT = "1. Email Sam (first thing)\n2. Buy milk (on the way home)"
ZERO = "0" * 64


class Crash(BaseException):
    """The app stopping mid-step (a process killed, a machine switched off): nothing after it runs."""


BACKENDS = ["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])]


@pytest.fixture(params=BACKENDS)
def world(request, tmp_path, monkeypatch, model):
    """(cfg, identity, client, model) on one shared database: SQLite, or a fresh schema in the local test
    PostgreSQL (dropped afterwards)."""
    from dataclasses import replace

    from personal_agent.demo.config import StorageConfig

    with contextlib.ExitStack() as stack:
        cfg, identity, client = build(tmp_path, monkeypatch)
        if request.param == "postgres":
            url, schema = stack.enter_context(fresh_schema())
            client.app.state.chat_hub.close()
            cfg = replace(cfg, storage=StorageConfig("database", url=url), db_schema=schema)
            client = TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)
        try:
            yield cfg, identity, client, model
        finally:
            client.app.state.chat_hub.close()
            budget.disable()


def store(cfg, who) -> SqlStore:
    """A person's store on whichever database the app uses (as the app opens it)."""
    return SqlStore(_connector(cfg), tenant(who))


def token() -> str:
    return uuid.uuid4().hex


def create(client, request=PLAN, client_token=None) -> dict:
    r = client.post("/api/tasks", json={"request": request, "client_token": client_token or token()})
    assert r.status_code == 201, r.text
    return r.json()


def approve(client, task_id) -> dict:
    fingerprint = client.get(f"/api/tasks/{task_id}/preview").json()["fingerprint"]
    r = client.post(f"/api/tasks/{task_id}/approve", json={"fingerprint": fingerprint})
    assert r.status_code == 200, r.text
    return r.json()


def wait_run(client, task_id, timeout=30.0) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        state = client.get(f"/api/tasks/{task_id}/status").json()
        if not state["running"]:
            return state
        time.sleep(0.05)
    raise AssertionError("the task never stopped running")


def run(client, task_id) -> dict:
    r = client.post(f"/api/tasks/{task_id}/execute")
    assert r.status_code == 202, r.text
    return wait_run(client, task_id)


def todo_titles(cfg, who) -> list[str]:
    return [t.title for t in store(cfg, who).list_todos(include_done=True)]


def no_sleep(monkeypatch):
    """The executor's pause between retries of a transient provider failure, skipped (the policy is unchanged)."""
    monkeypatch.setattr(ts, "Executor", functools.partial(Executor, sleep=lambda _s: None))


def shown(client, task_id) -> str:
    """Everything a client can read about a task."""
    return json.dumps([client.get(f"/api/tasks/{task_id}{p}").json() for p in ("", "/status", "/results",
                                                                                "/preview")])


def hub_entry(client, who):
    return client.app.state.task_hub._entries[tenant(who).id]


# --- sign-in and the requests themselves ---

ROUTES = [("GET", "/api/tasks", None), ("POST", "/api/tasks", {"request": PLAN, "client_token": "abcdefgh"}),
          ("GET", "/api/tasks/x", None), ("GET", "/api/tasks/x/preview", None),
          ("POST", "/api/tasks/x/approve", {"fingerprint": ZERO}), ("POST", "/api/tasks/x/reject", None),
          ("POST", "/api/tasks/x/execute", None), ("GET", "/api/tasks/x/status", None),
          ("POST", "/api/tasks/x/cancel", None), ("GET", "/api/tasks/x/results", None),
          ("POST", "/api/tasks/x/steps/y/confirm", {"answer": True}), ("POST", "/api/tasks/x/steps/y/retry", None),
          ("POST", "/api/tasks/x/steps/y/give-up", None), ("DELETE", "/api/tasks/x", None)]


@pytest.mark.parametrize("method,path,body", ROUTES)
def test_every_task_route_needs_a_signed_in_person(world, method, path, body):
    r = as_(world, None).request(method, path, json=body)
    assert r.status_code == 401 and r.json()["error"]["code"] == "not_signed_in"
    assert world[3].sent == []


def test_bodies_take_only_their_own_fields(world):
    client = as_(world, "alice")
    for body in ({"request": PLAN, "client_token": token(), "tenant_id": tenant("bob").id},
                 {"request": PLAN, "client_token": token(), "owner": "bob"},
                 {"request": PLAN, "client_token": "short"}, {"request": "", "client_token": token()},
                 {"request": "x" * 2001, "client_token": token()}, {"request": PLAN}):
        r = client.post("/api/tasks", json=body)
        assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    task = create(client)["task"]
    for body in ({"fingerprint": "abc"}, {"fingerprint": ZERO, "source": "model"}, {}):
        assert client.post(f"/api/tasks/{task['id']}/approve", json=body).status_code == 422
    assert client.get("/api/tasks").json()["tasks"][0]["status"] == "awaiting_confirmation"
    assert world[3].sent == []


def test_a_tenant_id_from_the_browser_is_never_used(world):
    cfg = world[0]
    task = create(as_(world, "bob"))["task"]
    alice = as_(world, "alice")
    for leak in ({"X-Tenant-ID": tenant("bob").id}, {"X-PA-Owner": tenant("bob").id}):
        assert alice.get("/api/tasks", headers=leak).json()["tasks"] == []
        assert alice.get(f"/api/tasks/{task['id']}", headers=leak).status_code == 404
    assert alice.get("/api/tasks", params={"tenant_id": tenant("bob").id}).json()["tasks"] == []
    assert len(store(cfg, "bob").tasks().list_tasks()) == 1 and store(cfg, "alice").tasks().list_tasks() == []


# --- creating a plan, and the preview ---

def test_a_request_becomes_a_stored_plan_with_no_model_call(world):
    cfg, _identity, client, model = world
    client = as_(world, "alice")
    once = token()
    out = create(client, client_token=once)
    task = out["task"]
    assert task["status"] == "awaiting_confirmation" and task["template"] == "plan_and_add"
    assert [s["capability"] for s in out["steps"]] == ["plan.day", "todos.list", "todos.add", "todos.add"]
    assert out["actions"] == ["approve", "reject", "cancel"] and out["running"] is False
    assert all(s["status"] in ("ready", "pending") and s["needs"] is None for s in out["steps"])
    # the same submission sent again (a retried request, a double click): the same task, never a second one
    assert create(client, client_token=once)["task"]["id"] == task["id"]
    stored = store(cfg, "alice").tasks().list_tasks()
    assert [t.id for t in stored] == [task["id"]] and stored[0].objective == PLAN
    listed = client.get("/api/tasks").json()
    assert [t["id"] for t in listed["tasks"]] == [task["id"]] and listed["open"] == 1 and listed["max_open"] == 5
    assert model.sent == [] and todo_titles(cfg, "alice") == []


def test_a_request_that_is_not_a_task_is_refused_for_free(world):
    client = as_(world, "alice")
    for text in ("what is the capital of France?", "help", "plan my day"):
        r = client.post("/api/tasks", json={"request": text, "client_token": token()})
        assert r.status_code == 422 and r.json()["error"]["code"] == "not_a_task", text
    assert client.get("/api/tasks").json()["tasks"] == [] and world[3].sent == []


def test_research_needs_the_web_this_session_does_not_have(world):
    r = as_(world, "alice").post("/api/tasks", json={"request": "research solar panels and save it in my notes",
                                                     "client_token": token()})
    assert r.status_code == 422 and r.json()["error"]["code"] == "refused" and "Web research isn't available here" in r.text
    assert "condition_unmet" not in r.text  # never the checker's own code
    assert world[3].sent == []


def test_the_preview_shows_every_step_and_the_plans_fingerprint(world):
    cfg = world[0]
    client = as_(world, "alice")
    task = create(client)["task"]
    preview = client.get(f"/api/tasks/{task['id']}/preview").json()
    assert preview["fingerprint"] == store(cfg, "alice").tasks().plan_fingerprint(task["id"])
    assert preview["needs_task_approval"] is True and preview["asks_separately"] == []
    assert [s["writes"] for s in preview["steps"]] == ["nothing", "nothing", "adds one to-do", "adds one to-do"]
    assert {s["external"] for s in preview["steps"]} == {"none (done by the app's own code)"}  # timed: no model
    asking = create(client, MODEL_PLAN)["task"]
    steps = client.get(f"/api/tasks/{asking['id']}/preview").json()["steps"]
    assert "the hosted model" in steps[0]["external"]  # untimed: the plan step asks it
    assert "**Task:** plan my day" in preview["text"] and 'Reply "approve"' in preview["text"]
    assert client.get("/api/tasks/no-such-task/preview").status_code == 404


def test_the_open_task_limit_holds(world):
    client = as_(world, "alice")
    for i in range(5):
        create(client, f"plan my day: task {i} 1h")
    r = client.post("/api/tasks", json={"request": "plan my day: one more 1h", "client_token": token()})
    assert r.status_code == 409 and r.json()["error"]["code"] == "too_many_open"


# --- approval ---

def test_nothing_runs_before_approval(world):
    cfg = world[0]
    client = as_(world, "alice")
    task = create(client)["task"]
    r = client.post(f"/api/tasks/{task['id']}/execute")
    assert r.status_code == 409 and r.json()["error"]["code"] == "not_approved"
    assert client.get(f"/api/tasks/{task['id']}/status").json()["status"] == "awaiting_confirmation"
    assert todo_titles(cfg, "alice") == [] and world[3].sent == []


def test_approval_is_for_exactly_the_plan_that_was_shown(world):
    cfg = world[0]
    client = as_(world, "alice")
    task = create(client)["task"]
    r = client.post(f"/api/tasks/{task['id']}/approve", json={"fingerprint": "a" * 64})
    assert r.status_code == 409 and r.json()["error"]["code"] == "plan_changed"
    assert client.get(f"/api/tasks/{task['id']}/status").json()["status"] == "awaiting_confirmation"
    approved = approve(client, task["id"])
    assert approved["task"]["status"] == "ready" and approved["task"]["approval_expires_at"]
    assert [a["code"] for a in approved["approvals"]] == ["approved:person_ui"]
    r = client.post(f"/api/tasks/{task['id']}/approve", json={"fingerprint": "a" * 64})
    assert r.status_code == 409  # already approved: nothing to approve
    assert todo_titles(cfg, "alice") == []


def test_a_plan_changed_after_approval_never_runs(world):
    cfg = world[0]
    client = as_(world, "alice")
    task = create(client)["task"]
    approve(client, task["id"])
    tasks = store(cfg, "alice").tasks()
    with contextlib.closing(tasks.database.connect()) as conn:  # the stored plan changed behind her back
        conn.begin_write()
        conn.execute("UPDATE task_steps SET arguments = ? WHERE task_id = ? AND position = 2",
                     (json.dumps({"action": "add", "title": "wire money"}), task["id"]))
        conn.commit()
    r = client.post(f"/api/tasks/{task['id']}/execute")
    assert r.status_code == 409 and r.json()["error"]["code"] == "plan_changed"
    assert todo_titles(cfg, "alice") == [] and world[3].sent == []


def test_an_approval_lapses_and_must_be_given_again(world):
    cfg = world[0]
    client = as_(world, "alice")
    task = create(client)["task"]
    approve(client, task["id"])
    entry = hub_entry(client, "alice")
    later = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=16)
    entry.service.store._clock = lambda: later  # sixteen minutes pass: the approval holds for fifteen
    r = client.post(f"/api/tasks/{task['id']}/execute")
    assert r.status_code == 409 and r.json()["error"]["code"] == "approval_expired"
    after = client.get(f"/api/tasks/{task['id']}").json()
    assert after["task"]["status"] == "awaiting_confirmation" and after["actions"][:2] == ["approve", "reject"]
    assert "approval_expired" in [a["code"] for a in after["approvals"]]
    assert todo_titles(cfg, "alice") == []
    # approving it again is allowed, but a hosted task's own deadline (ten minutes from its creation) has passed
    # by now too, so the engine stops it before any step starts
    approve(client, task["id"])
    state = run(client, task["id"])
    assert state["finished"] and state["outcome_code"] == "budget_exhausted", state
    assert todo_titles(cfg, "alice") == [] and world[3].sent == []


def test_an_approval_in_time_runs(world):
    cfg = world[0]
    client = as_(world, "alice")
    task = create(client)["task"]
    approve(client, task["id"])
    later = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=5)
    hub_entry(client, "alice").service.store._clock = lambda: later  # within the approval and the deadline
    assert run(client, task["id"])["status"] == "completed"
    assert todo_titles(cfg, "alice") == [GYM, GROCERIES]


def test_a_rejected_plan_never_runs(world):
    cfg = world[0]
    client = as_(world, "alice")
    task = create(client)["task"]
    out = client.post(f"/api/tasks/{task['id']}/reject").json()
    assert out["task"]["status"] == "cancelled" and out["task"]["outcome_code"] == "rejected"
    assert out["actions"] == ["delete"]
    r = client.post(f"/api/tasks/{task['id']}/execute")
    assert r.status_code == 409 and r.json()["error"]["code"] == "finished"
    assert client.post(f"/api/tasks/{task['id']}/reject").status_code == 409
    assert todo_titles(cfg, "alice") == [] and world[3].sent == []


# --- running, results and verification ---

def test_an_approved_plan_runs_and_is_verified(world):
    cfg, _identity, client, model = world
    client = as_(world, "alice")
    task = create(client)["task"]
    approve(client, task["id"])
    state = run(client, task["id"])
    assert state["status"] == "completed" and state["finished"] and state["verification"] == "verified"
    assert state["step_status"] == {"succeeded": 4} and state["actions"] == ["delete"]
    assert todo_titles(cfg, "alice") == [GYM, GROCERIES]
    results = client.get(f"/api/tasks/{task['id']}/results").json()
    assert results["verification"] == "verified" and results["checks"] and all(c["passed"] for c in results["checks"])
    outputs = [s["output"] for s in results["steps"]]
    assert outputs[0]["by"] == "code" and "gym" in outputs[0]["plan"].lower()
    assert outputs[2]["saved"].startswith("#1") and outputs[3]["saved"].startswith("#2")
    assert "Verification: verified" in results["report"]
    assert model.sent == []  # planned by code: no model call at all
    # it ran once: executing it again is refused, and nothing is added twice
    r = client.post(f"/api/tasks/{task['id']}/execute")
    assert r.status_code == 409 and r.json()["error"]["code"] == "finished"
    assert todo_titles(cfg, "alice") == [GYM, GROCERIES]


def test_what_a_client_sees_never_holds_arguments_or_intent(world):
    client = as_(world, "alice")
    task = create(client)["task"]
    approve(client, task["id"])
    run(client, task["id"])
    seen = shown(client, task["id"]) + json.dumps(client.get("/api/tasks").json())
    for internal in ('"arguments"', '"intent"', "watermark", "idempotency_key", '"key"', "note_content",
                     "client_token", tenant("alice").id):
        assert internal not in seen


def test_a_model_step_is_one_call_on_the_persons_own_limits(world):
    cfg, _identity, client, model = world
    client = as_(world, "alice")
    model.script.append(groq_stream([PLAN_TEXT], prompt=120, completion=30))
    task = create(client, MODEL_PLAN)["task"]
    assert model.sent == []  # planning the steps is code
    approve(client, task["id"])
    state = run(client, task["id"])
    assert state["status"] == "completed" and state["tokens_used"] == 150
    assert len(model.sent) == 1 and model.sent[0]["model"] == MODEL
    results = client.get(f"/api/tasks/{task['id']}/results").json()
    assert results["steps"][0]["output"]["by"] == "model" and "Email Sam" in results["steps"][0]["output"]["plan"]
    assert todo_titles(cfg, "alice") == ["email Sam", "buy milk"]
    # the call counted as one of Alice's messages, was recorded under her name with its cost, and not under Bob's
    assert client.get("/api/chat").json()["messages_left"] == cfg.limits.max_messages_per_session - 1
    today = datetime.datetime.now(datetime.timezone.utc).date()
    records = store(cfg, "alice").usage(today)
    assert [(r.outcome, r.input_tokens, r.output_tokens) for r in records] == [("ok", 120, 30)]
    assert records[0].cost_usd > 0 and store(cfg, "bob").usage(today) == []
    assert client.get("/api/usage").json()["calls_today"] == 1


# --- duplicate execution, cancellation ---

def test_a_task_is_never_run_twice_at_once(world):
    cfg, _identity, client, model = world
    client = as_(world, "alice")
    model.gate = threading.Event()  # the plan step's model call waits until the test lets it go
    model.script.append(groq_stream([PLAN_TEXT]))
    first = create(client, MODEL_PLAN)["task"]
    second = create(client)["task"]
    approve(client, first["id"])
    approve(client, second["id"])
    codes = []

    def execute():
        codes.append(client.post(f"/api/tasks/{first['id']}/execute").status_code)

    threads = [threading.Thread(target=execute) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert sorted(codes) == [202, 409, 409, 409]
    r = client.post(f"/api/tasks/{second['id']}/execute")  # one run at a time per person
    assert r.status_code == 409 and r.json()["error"]["code"] == "already_running"
    r = client.post("/api/chat/new")  # the run is using this chat's session
    assert r.status_code == 409
    assert client.get(f"/api/tasks/{first['id']}/status").json()["running"] is True
    model.gate.set()
    assert wait_run(client, first["id"])["status"] == "completed"
    assert len(model.sent) == 1 and todo_titles(cfg, "alice") == ["email Sam", "buy milk"]
    assert run(client, second["id"])["status"] == "completed"
    assert todo_titles(cfg, "alice") == ["email Sam", "buy milk", GYM, GROCERIES]


def test_cancel_stops_everything_that_has_not_started(world):
    cfg, _identity, client, model = world
    client = as_(world, "alice")
    model.gate = threading.Event()
    model.script.append(groq_stream([PLAN_TEXT]))
    task = create(client, MODEL_PLAN)["task"]
    approve(client, task["id"])
    assert client.post(f"/api/tasks/{task['id']}/execute").status_code == 202
    end = time.monotonic() + 10
    while not model.sent and time.monotonic() < end:  # the plan step is in its model call
        time.sleep(0.02)
    out = client.post(f"/api/tasks/{task['id']}/cancel").json()
    assert out["task"]["status"] == "running"  # the running step finishes and records its result first
    model.gate.set()
    state = wait_run(client, task["id"])
    assert state["status"] == "cancelled" and state["finished"]
    steps = client.get(f"/api/tasks/{task['id']}").json()["steps"]
    assert steps[0]["status"] == "succeeded" and {s["status"] for s in steps[1:]} == {"cancelled"}
    assert todo_titles(cfg, "alice") == [] and len(model.sent) == 1
    assert client.post(f"/api/tasks/{task['id']}/cancel").status_code == 409  # already finished


def test_a_plan_can_be_cancelled_before_it_runs_and_its_record_deleted(world):
    client = as_(world, "alice")
    task = create(client)["task"]
    assert client.delete(f"/api/tasks/{task['id']}").status_code == 409  # still open: cancel first
    assert client.post(f"/api/tasks/{task['id']}/cancel").json()["task"]["status"] == "cancelled"
    assert client.delete(f"/api/tasks/{task['id']}").status_code == 204
    assert client.get(f"/api/tasks/{task['id']}").status_code == 404
    assert client.get("/api/tasks").json()["tasks"] == []


# --- two people ---

def test_two_people_never_reach_each_others_tasks(world):
    cfg = world[0]
    alice = as_(world, "alice")
    task = create(alice)["task"]
    step = alice.get(f"/api/tasks/{task['id']}").json()["steps"][2]["id"]
    fingerprint = alice.get(f"/api/tasks/{task['id']}/preview").json()["fingerprint"]
    bob = as_(world, "bob")
    assert bob.get("/api/tasks").json()["tasks"] == []
    for method, path, body in [("GET", "", None), ("GET", "/preview", None), ("GET", "/status", None),
                               ("GET", "/results", None), ("POST", "/approve", {"fingerprint": fingerprint}),
                               ("POST", "/execute", None), ("POST", "/reject", None), ("POST", "/cancel", None),
                               ("POST", f"/steps/{step}/confirm", {"answer": True}),
                               ("POST", f"/steps/{step}/retry", None), ("POST", f"/steps/{step}/give-up", None),
                               ("DELETE", "", None)]:
        r = bob.request(method, f"/api/tasks/{task['id']}{path}", json=body)
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found", (method, path)
    # Bob's own task can't reach Alice's step either
    own = create(bob)["task"]
    r = bob.post(f"/api/tasks/{own['id']}/steps/{step}/give-up")
    assert r.status_code == 404
    alice = as_(world, "alice")
    assert alice.get(f"/api/tasks/{task['id']}/status").json()["status"] == "awaiting_confirmation"
    approve(alice, task["id"])
    run(alice, task["id"])
    assert todo_titles(cfg, "alice") == [GYM, GROCERIES] and todo_titles(cfg, "bob") == []
    assert [t["id"] for t in as_(world, "bob").get("/api/tasks").json()["tasks"]] == [own["id"]]


# --- the shared limits refuse a model step before any call ---

def test_the_session_quota_refuses_a_model_step(world):
    cfg, _identity, client, model = world
    client = as_(world, "alice")
    task = create(client, MODEL_PLAN)["task"]
    approve(client, task["id"])
    quota = client.app.state.chat_hub._chats[tenant("alice").id].quota
    while quota.left:
        quota.take()  # Alice has used every message of this session
    state = run(client, task["id"])
    steps = client.get(f"/api/tasks/{task['id']}").json()["steps"]
    assert steps[0]["error_class"] == "budget_exhausted" and steps[0]["error_code"] == "session_quota"
    assert state["outcome_code"] == "budget_exhausted" and state["finished"]
    assert model.sent == [] and todo_titles(cfg, "alice") == []


def test_the_daily_budget_refuses_a_model_step(tmp_path, monkeypatch, model):
    cfg, identity, client = build(tmp_path, monkeypatch, PA_DEMO_DAILY_BUDGET="1")
    try:
        identity.current = claims("alice")
        task = create(client, MODEL_PLAN)["task"]
        approve(client, task["id"])
        assert client.app.state.chat_hub.ledger.reserve()  # someone used the app's last message today
        run(client, task["id"])
        step = client.get(f"/api/tasks/{task['id']}").json()["steps"][0]
        assert step["error_code"] == "daily_budget" and model.sent == []
    finally:
        client.app.state.chat_hub.close()
        budget.disable()


def test_the_app_wide_concurrency_limit_refuses_a_model_step(tmp_path, monkeypatch, model):
    cfg, identity, client = build(tmp_path, monkeypatch, PA_DEMO_MAX_CONCURRENT="1", PA_USAGE_CONTROLS=None,
                                  PA_USAGE_PRICE_INPUT_PER_M=None, PA_USAGE_PRICE_OUTPUT_PER_M=None)
    hub = client.app.state.chat_hub
    try:
        identity.current = claims("alice")
        task = create(client, MODEL_PLAN)["task"]
        approve(client, task["id"])
        assert hub.concurrency.acquire()  # someone else's message holds the app's only slot
        run(client, task["id"])
        step = client.get(f"/api/tasks/{task['id']}").json()["steps"][0]
        assert step["error_code"] == "busy" and model.sent == []
        hub.concurrency.release()
        assert hub.concurrency.acquire()  # the task gave back nothing it didn't take
        hub.concurrency.release()
    finally:
        hub.close()
        budget.disable()


# --- provider and tool failures ---

@pytest.mark.parametrize("error,calls,attempts,error_class", [
    # transient: retried once on the same model, within the step's attempts (the engine's policy, as on the page)
    (litellm.ServiceUnavailableError(f"upstream down {SECRET_IN_ERROR}", llm_provider="groq", model=MODEL), 2, 2,
     "provider"),
    # permanent: never retried
    (litellm.AuthenticationError(f"bad key {SECRET_IN_ERROR}", llm_provider="groq", model=MODEL), 1, 1, "provider"),
    # a rate limit is transient too, but after it the shared per-minute budget refuses the retry before it is sent
    (litellm.RateLimitError(f"slow down {SECRET_IN_ERROR}", llm_provider="groq", model=MODEL), 1, 2,
     "budget_exhausted")])
def test_a_provider_failure_never_shows_its_text_or_changes_model(world, monkeypatch, error, calls, attempts,
                                                                  error_class):
    cfg, _identity, client, model = world
    no_sleep(monkeypatch)
    client = as_(world, "alice")
    model.script += [error, error]
    task = create(client, MODEL_PLAN)["task"]
    approve(client, task["id"])
    state = run(client, task["id"])
    assert state["finished"] and state["status"] in ("failed", "partially_completed")
    step = client.get(f"/api/tasks/{task['id']}").json()["steps"][0]
    assert step["status"] == "skipped" and step["error_class"] == error_class and step["attempts"] == attempts
    assert len(model.sent) == calls and {c["model"] for c in model.sent} == {MODEL}  # never another model
    seen = shown(client, task["id"])
    assert SECRET_IN_ERROR not in seen and FAKE_KEY not in seen and "upstream" not in seen
    assert todo_titles(cfg, "alice") == []  # the adds wait for the plan: skipped


def test_a_tool_failure_is_contained_and_never_retried_blindly(world, monkeypatch):
    cfg = world[0]
    client = as_(world, "alice")

    def broken(self, title):
        raise RuntimeError(f"database exploded {SECRET_IN_ERROR}")

    monkeypatch.setattr(tenant_storage.TenantTodos, "add", broken)
    task = create(client)["task"]
    approve(client, task["id"])
    state = run(client, task["id"])
    assert state["finished"] and state["status"] in ("failed", "partially_completed")
    steps = client.get(f"/api/tasks/{task['id']}").json()["steps"]
    adds = [s for s in steps if s["capability"] == "todos.add"]
    # raised mid-write: whether it stored anything is unknown, so it is never retried
    assert all(s["error_class"] == "tool_rejected" and s["effect"] == "unknown" and s["attempts"] == 1 for s in adds)
    assert all(s["error_code"] == "RuntimeError" for s in adds)
    seen = shown(client, task["id"])
    assert SECRET_IN_ERROR not in seen and "exploded" not in seen
    assert world[3].sent == []


# --- recovery after the app stops mid-step ---

def crash_on(monkeypatch, nth: int, before_write: bool = False, twice: bool = False):
    """The app stops during the nth to-do add: after it was stored (or before, or after storing it twice)."""
    original = tenant_storage.TenantTodos.add
    count = {"n": 0}

    def add(self, title):
        count["n"] += 1
        if count["n"] == nth:
            if before_write:
                raise Crash()
            original(self, title)
            if twice:
                original(self, title)
            raise Crash()
        return original(self, title)

    monkeypatch.setattr(tenant_storage.TenantTodos, "add", add)
    monkeypatch.setattr(threading, "excepthook", lambda args: None)  # the stopped run's thread ends silently
    return original


def restart(world, monkeypatch, original):
    """A new process on the same database and folder: the old one's chats, tasks and threads are gone."""
    cfg, identity, client, _model = world
    client.app.state.chat_hub.close()
    monkeypatch.setattr(tenant_storage.TenantTodos, "add", original)
    fresh = TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)
    return fresh


def stopped_mid_step(world, monkeypatch, **crash):
    client = as_(world, "alice")
    original = crash_on(monkeypatch, **crash)
    task = create(client)["task"]
    approve(client, task["id"])
    assert client.post(f"/api/tasks/{task['id']}/execute").status_code == 202
    wait_run(client, task["id"])  # the run's thread stopped with the app, mid-step
    left = store(world[0], "alice").tasks()
    assert left.get_task(task["id"]).status == "running" and len(left.running_steps()) == 1
    return task, restart(world, monkeypatch, original)


def test_a_step_that_was_stored_before_the_stop_is_recognised_not_repeated(world, monkeypatch):
    cfg = world[0]
    task, client = stopped_mid_step(world, monkeypatch, nth=1)
    try:
        after = client.get(f"/api/tasks/{task['id']}").json()  # opening the tasks decides the cut-off step
        assert after["task"]["status"] == "waiting" and after["actions"] == ["execute", "cancel"]
        first_add = after["steps"][2]
        assert first_add["status"] == "succeeded"
        assert client.get(f"/api/tasks/{task['id']}/results").json()["steps"][2]["output"]["reconciled"] is True
        state = run(client, task["id"])
        assert state["status"] == "completed" and state["verification"] == "verified"
        assert todo_titles(cfg, "alice") == [GYM, GROCERIES]  # the first to-do once: recognised, never added again
    finally:
        client.app.state.chat_hub.close()


def test_a_step_cut_off_before_its_write_is_run_again_safely(world, monkeypatch):
    cfg = world[0]
    task, client = stopped_mid_step(world, monkeypatch, nth=1, before_write=True)
    try:
        after = client.get(f"/api/tasks/{task['id']}").json()
        assert after["steps"][2]["status"] == "failed" and after["steps"][2]["effect"] == "none"
        assert run(client, task["id"])["status"] == "completed"
        assert todo_titles(cfg, "alice") == [GYM, GROCERIES]
    finally:
        client.app.state.chat_hub.close()


def test_an_unknown_outcome_waits_for_the_person(world, monkeypatch):
    cfg = world[0]
    task, client = stopped_mid_step(world, monkeypatch, nth=1, twice=True)  # two matching to-dos: can't tell
    try:
        state = client.get(f"/api/tasks/{task['id']}/status").json()
        unknown = client.get(f"/api/tasks/{task['id']}").json()["steps"][2]
        assert unknown["needs"] == "decision" and state["needs_decision"] == [unknown["id"]]
        state = run(client, task["id"])  # everything else runs; the unknown one is never repeated on its own
        assert state["status"] == "waiting" and state["needs_decision"] == [unknown["id"]]
        assert todo_titles(cfg, "alice") == [GYM, GYM, GROCERIES]
        succeeded = client.get(f"/api/tasks/{task['id']}").json()["steps"][3]["id"]
        r = client.post(f"/api/tasks/{task['id']}/steps/{succeeded}/retry")  # only the unknown one waits for this
        assert r.status_code == 409
        out = client.post(f"/api/tasks/{task['id']}/steps/{unknown['id']}/give-up").json()
        assert out["steps"][2]["status"] == "skipped"
        state = run(client, task["id"])
        assert state["finished"] and todo_titles(cfg, "alice") == [GYM, GYM, GROCERIES]
    finally:
        client.app.state.chat_hub.close()


def test_the_person_may_run_an_unknown_step_again(world, monkeypatch):
    cfg = world[0]
    task, client = stopped_mid_step(world, monkeypatch, nth=1, twice=True)
    try:
        unknown = client.get(f"/api/tasks/{task['id']}").json()["steps"][2]
        out = client.post(f"/api/tasks/{task['id']}/steps/{unknown['id']}/retry").json()
        assert out["steps"][2]["status"] == "ready"
        assert run(client, task["id"])["finished"]
        assert todo_titles(cfg, "alice").count(GROCERIES) == 1
    finally:
        client.app.state.chat_hub.close()


def test_tasks_persist_across_a_restart(world, monkeypatch):
    cfg, identity, client, _model = world
    client = as_(world, "alice")
    waiting = create(client)["task"]
    done = create(client, "plan my day: read 1h")["task"]
    approve(client, done["id"])
    run(client, done["id"])
    client.app.state.chat_hub.close()
    fresh = TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)
    try:
        listed = {t["id"]: t["status"] for t in fresh.get("/api/tasks").json()["tasks"]}
        assert listed == {waiting["id"]: "awaiting_confirmation", done["id"]: "completed"}
        approve(fresh, waiting["id"])
        assert run(fresh, waiting["id"])["status"] == "completed"
        assert todo_titles(cfg, "alice") == ["read 1h", GYM, GROCERIES]
    finally:
        fresh.app.state.chat_hub.close()


# --- step questions ---

def test_a_step_question_is_answered_only_where_one_is_asked(world):
    client = as_(world, "alice")
    task = create(client)["task"]
    step = client.get(f"/api/tasks/{task['id']}").json()["steps"][2]["id"]
    r = client.post(f"/api/tasks/{task['id']}/steps/{step}/confirm", json={"answer": True})
    assert r.status_code == 409  # this step doesn't ask on its own
    r = client.post(f"/api/tasks/{task['id']}/steps/nope/confirm", json={"answer": True})
    assert r.status_code == 404
    assert world[3].sent == []


# --- the CSRF check covers task writes (with real sign-in) ---

def test_task_writes_need_the_csrf_header_and_origin(tmp_path, monkeypatch, model):
    from test_api_w3 import APP, build as build_signed_in, no_outgoing_http, sign_in  # noqa: F401

    from personal_agent.demo.config import DEMO_KEY_ENV

    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    world3 = build_signed_in(tmp_path)
    client = world3[2]
    try:
        assert sign_in(world3, "alice").status_code == 303
        body = {"request": PLAN, "client_token": token()}
        for headers in ({}, {"X-PA-CSRF": "1", "Origin": "https://evil.example"}, {"Origin": APP}):
            r = client.post("/api/tasks", json=body, headers=headers)
            assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"
        assert client.get("/api/tasks").json()["tasks"] == []  # reads need no header
        good = {"X-PA-CSRF": "1", "Origin": APP}
        r = client.post("/api/tasks", json=body, headers=good)
        assert r.status_code == 201
        task_id = r.json()["task"]["id"]
        assert client.post(f"/api/tasks/{task_id}/cancel").status_code == 403
        assert client.delete(f"/api/tasks/{task_id}").status_code == 403
        assert client.post(f"/api/tasks/{task_id}/cancel", headers=good).status_code == 200
    finally:
        client.app.state.chat_hub.close()
        budget.disable()
