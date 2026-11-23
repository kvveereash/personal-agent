"""W8c: durable task execution ownership (task_store leases and fencing, lease-aware recovery, the API's sweep;
docs/w8-shared-infrastructure-plan.md §3.8), offline.

On a SQLite file and, when PA_TEST_DATABASE_URL is set, a fresh schema of the local test PostgreSQL. Two "workers" are
two task stores (or two API app instances) with different runner ids on one database; leases expire by an injected
clock, or by a lease shortened to a second. Everything synthetic; the model is fake.

Checked: starting a task takes a lease with a new fence; a worker that doesn't hold the lease can't start a step;
recovery never judges a step another worker is running; a lapsed lease is recovered and its old runner is fenced off
(it can neither start a step nor renew); renewals keep a long run alive, and the keeper renews from its own thread;
releasing never removes another worker's lease; the private app's store (no runner) is unchanged; through the API, a
second instance opening the person's tasks or executing never interrupts the first's run, while a task left by a
stopped worker is recovered (by the sweep, or by an execute) and finishes with nothing repeated."""

from __future__ import annotations

import threading
import time
from contextlib import closing

import pytest
from pgtest import fresh_schema, requires_postgres
from test_api_w2 import tenant
from test_api_w4 import as_, groq_stream, model  # noqa: F401
from test_api_w5 import (GROCERIES, GYM, MODEL_PLAN, PLAN_TEXT, approve, create, crash_on, store,  # noqa: F401
                         todo_titles, wait_run, world)

from personal_agent import db
from personal_agent import tenant_storage
from personal_agent.task_recovery import Recovery
from personal_agent.task_store import StepSpec, TaskStore, TransitionError

BACKENDS = ["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])]
OWNER = tenant("alice").id


class Clock:
    def __init__(self, at: float = 1_800_000_000.0):
        self.at = at

    def __call__(self) -> float:
        return self.at


@pytest.fixture(params=BACKENDS)
def database(request, tmp_path):
    if request.param == "sqlite":
        yield db.Database.sqlite(tmp_path / "shared.db")
        return
    with fresh_schema() as (url, schema):
        yield db.Database.postgres(url, schema=schema)


def worker(database, name: str, clock) -> TaskStore:
    return TaskStore(owner=OWNER, database=database, runner=name, lease_clock=clock)


class Stores:
    """Nothing to recover from: the steps here change nothing (G2's verdict for them is "not applied")."""

    class Empty:
        def list(self, include_done=False):
            return []

    todos = Empty()
    notes = Empty()


def a_task(store: TaskStore) -> str:
    specs = [StepSpec("Read the list", "todos.list", {"action": "list"}),
             StepSpec("Read it again", "todos.list", {"action": "list"})]
    task = store.submit(store.create_task("read my list twice", specs).id)
    assert task.status == "ready"
    return task.id


def lease(database, task_id: str):
    with closing(database.connect()) as conn:
        row = conn.execute("SELECT holder, fence, lease_expires_at FROM pa_task_leases WHERE task_id = ?",
                           (task_id,)).fetchone()
    return tuple(row) if row else None


# --- the task store ---

def test_starting_a_task_takes_a_lease_with_a_new_fence(database):
    clock = Clock()
    w1 = worker(database, "w1", clock)
    task_id = a_task(w1)
    w1.start(task_id)
    holder, fence, expires = lease(database, task_id)
    assert (holder, fence) == ("w1", 1) and expires == clock.at + TaskStore.LEASE_S
    assert "lease_taken:1" in [e["code"] for e in w1.events(task_id)]


def test_a_worker_without_the_lease_cant_start_a_step(database):
    clock = Clock()
    w1, w2 = worker(database, "w1", clock), worker(database, "w2", clock)
    task_id = a_task(w1)
    w1.start(task_id)
    first = w1.steps(task_id)[0]
    with pytest.raises(TransitionError, match="lease"):
        w2.start_step(first.id)  # w2 never took this task's lease
    assert w1.start_step(first.id).status == "running"


def test_recovery_never_judges_a_step_another_worker_is_running(database):
    clock = Clock()
    w1, w2 = worker(database, "w1", clock), worker(database, "w2", clock)
    task_id = a_task(w1)
    w1.start(task_id)
    w1.start_step(w1.steps(task_id)[0].id)
    clock.at += TaskStore.LEASE_S - 1  # still inside the lease
    assert Recovery(w2, Stores.todos, Stores.notes).reconcile() == []
    assert w2.get_task(task_id).status == "running" and w2.steps(task_id)[0].status == "running"


def test_a_lapsed_lease_is_recovered_and_its_old_runner_fenced_off(database):
    clock = Clock()
    w1, w2 = worker(database, "w1", clock), worker(database, "w2", clock)
    task_id = a_task(w1)
    w1.start(task_id)
    first, second = w1.steps(task_id)
    w1.start_step(first.id)
    clock.at += TaskStore.LEASE_S + 1  # w1 stopped renewing: its worker is gone (or stuck)
    items = Recovery(w2, Stores.todos, Stores.notes).reconcile()
    assert [(i.step_id, i.verdict) for i in items] == [(first.id, "not_applied")]
    assert w2.get_task(task_id).status == "waiting"
    w2.start(task_id)  # the task resumes on w2, under a new fence
    assert lease(database, task_id)[:2] == ("w2", 2)
    with pytest.raises(TransitionError):
        w1.start_step(second.id)  # the old runner can't go on...
    assert not w1.renew_lease(task_id)  # ...nor take its lease back
    assert w2.start_step(second.id).status == "running"


def test_renewals_keep_a_long_run_alive(database):
    clock = Clock()
    w1, w2 = worker(database, "w1", clock), worker(database, "w2", clock)
    task_id = a_task(w1)
    w1.start(task_id)
    w1.start_step(w1.steps(task_id)[0].id)
    for _ in range(4):  # four minutes of a slow step, renewed every 50 s
        clock.at += 50
        assert w1.renew_lease(task_id)
    assert Recovery(w2, Stores.todos, Stores.notes).reconcile() == []
    assert w2.live_leases() == {task_id}


def test_the_keeper_renews_from_its_own_thread_and_releases_at_the_end(database, monkeypatch):
    monkeypatch.setattr(TaskStore, "LEASE_S", 1.0)
    monkeypatch.setattr(TaskStore, "RENEW_S", 0.2)
    w1 = TaskStore(owner=OWNER, database=database, runner="w1")  # the database's own clock
    w2 = TaskStore(owner=OWNER, database=database, runner="w2")
    task_id = a_task(w1)
    with w1.keeping_lease(task_id):
        w1.start(task_id)
        w1.start_step(w1.steps(task_id)[0].id)
        time.sleep(2.5)  # more than twice the lease: only the keeper's renewals hold it
        assert w2.live_leases() == {task_id}
        assert Recovery(w2, Stores.todos, Stores.notes).reconcile() == []
    assert lease(database, task_id)[2] == 0 and w2.live_leases() == set()  # released (lapsed) when the run ended


def test_releasing_never_removes_another_workers_lease(database):
    clock = Clock()
    w1, w2 = worker(database, "w1", clock), worker(database, "w2", clock)
    task_id = a_task(w1)
    w1.start(task_id)
    clock.at += TaskStore.LEASE_S + 1
    Recovery(w2, Stores.todos, Stores.notes).reconcile()
    w2.start(task_id)
    w1.release_lease(task_id)  # the stale runner finishing late
    assert lease(database, task_id)[:2] == ("w2", 2)


def test_a_task_running_on_another_worker_cant_be_started_again(database):
    clock = Clock()
    w1, w2 = worker(database, "w1", clock), worker(database, "w2", clock)
    task_id = a_task(w1)
    w1.start(task_id)
    w1.pause(task_id)  # waiting for the person, but w1's run hasn't let go of its lease yet
    with pytest.raises(TransitionError, match="another worker"):
        w2.start(task_id)
    w1.release_lease(task_id)
    w2.start(task_id)
    assert lease(database, task_id)[:2] == ("w2", 2)


def test_the_private_apps_store_is_unchanged(tmp_path):
    private = TaskStore(tmp_path / "tasks.db")  # one person, one process: no runner, no lease table
    task_id = a_task(private)
    private.start(task_id)
    private.start_step(private.steps(task_id)[0].id)
    steps, running = private.abandoned()
    assert [s.task_id for s in steps] == [task_id] and running == [task_id]  # as before W8c: all of it
    assert private.live_leases() == set() and not private.renew_lease(task_id)


def test_the_lease_table_holds_ids_and_times_only(database):
    clock = Clock()
    w1 = worker(database, "w1", clock)
    task_id = a_task(w1)
    w1.start(task_id)
    with closing(database.connect()) as conn:
        row = conn.execute("SELECT * FROM pa_task_leases").fetchone()
        assert sorted(row.keys()) == ["fence", "holder", "lease_expires_at", "owner", "task_id"]
    assert "read my list" not in repr(tuple(row))


# --- through the API: two instances on one database ---

def second_instance(world):
    from fastapi.testclient import TestClient

    from personal_agent.api import create_app

    cfg, identity, _client, _model = world
    return TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)


def test_another_instance_never_interrupts_a_running_task(world):
    cfg, identity, client, model = world
    a = as_(world, "alice")
    b = second_instance(world)
    try:
        model.gate = threading.Event()
        model.script.append(groq_stream([PLAN_TEXT]))
        task = create(a, MODEL_PLAN)["task"]
        approve(a, task["id"])
        assert a.post(f"/api/tasks/{task['id']}/execute").status_code == 202
        end = time.monotonic() + 10
        while not model.sent and time.monotonic() < end:
            time.sleep(0.02)
        # instance B opens Alice's tasks (its recovery runs on opening) and sweeps: nothing of A's run is touched
        seen = b.get(f"/api/tasks/{task['id']}").json()
        assert seen["task"]["status"] == "running" and seen["steps"][0]["status"] == "running"
        assert b.app.state.task_hub.sweep() == 0
        r = b.post(f"/api/tasks/{task['id']}/execute")
        assert r.status_code == 409 and r.json()["error"]["code"] == "already_running"
        model.gate.set()
        assert wait_run(a, task["id"])["status"] == "completed"
        assert b.get(f"/api/tasks/{task['id']}/status").json()["status"] == "completed"
        assert len(model.sent) == 1
    finally:
        b.app.state.chat_hub.close()


def stopped_worker(world, monkeypatch, nth=1):
    """Instance A's run stops mid-step (as its process would die): its lease is NOT released, and lapses."""
    monkeypatch.setattr(TaskStore, "LEASE_S", 1.0)
    monkeypatch.setattr(TaskStore, "RENEW_S", 0.2)
    released = {"on": False}
    real_release = TaskStore.release_lease

    def release(self, task_id):  # a process that dies releases nothing
        if released["on"]:
            real_release(self, task_id)

    monkeypatch.setattr(TaskStore, "release_lease", release)
    a = as_(world, "alice")
    original = crash_on(monkeypatch, nth=nth)
    task = create(a)["task"]
    approve(a, task["id"])
    assert a.post(f"/api/tasks/{task['id']}/execute").status_code == 202
    # the run's thread has stopped; /status still says running while its lease is live (W8e: any worker's run counts)
    end = time.monotonic() + 30
    while a.app.state.task_hub.busy(tenant("alice").id) and time.monotonic() < end:
        time.sleep(0.02)
    assert not a.app.state.task_hub.busy(tenant("alice").id)
    monkeypatch.setattr(tenant_storage.TenantTodos, "add", original)
    released["on"] = True
    return task


def test_a_task_left_by_a_stopped_worker_is_swept_and_finished_elsewhere(world, monkeypatch):
    cfg = world[0]
    task = stopped_worker(world, monkeypatch)
    b = second_instance(world)
    try:
        hub = b.app.state.task_hub
        hub.close()  # this test sweeps by hand
        assert hub.sweep() == 0  # the lease is still live: not yet (a stopped worker looks like a busy one)
        assert store(cfg, "alice").tasks().get_task(task["id"]).status == "running"
        time.sleep(1.3)  # the lease lapses
        assert hub.sweep() == 1
        recovered = store(cfg, "alice").tasks()
        assert recovered.get_task(task["id"]).status == "waiting"
        assert recovered.steps(task["id"])[2].status == "succeeded"  # the write that happened: recognised, kept
        r = b.post(f"/api/tasks/{task['id']}/execute")
        assert r.status_code == 202
        assert wait_run(b, task["id"])["status"] == "completed"
        assert todo_titles(cfg, "alice") == [GYM, GROCERIES]  # nothing repeated
    finally:
        b.app.state.chat_hub.close()


def test_execute_on_another_instance_recovers_an_abandoned_task(world, monkeypatch):
    cfg = world[0]
    task = stopped_worker(world, monkeypatch)
    b = second_instance(world)
    try:
        b.app.state.task_hub.close()
        r = b.post(f"/api/tasks/{task['id']}/execute")
        assert r.status_code == 409  # its lease is still live
        time.sleep(1.3)
        r = b.post(f"/api/tasks/{task['id']}/execute")  # now abandoned: recovered here, then resumed
        assert r.status_code == 202, r.text
        assert wait_run(b, task["id"])["status"] == "completed"
        assert todo_titles(cfg, "alice") == [GYM, GROCERIES]
    finally:
        b.app.state.chat_hub.close()


def test_the_sweep_runs_when_an_instance_starts_serving(world, monkeypatch):
    cfg = world[0]
    task = stopped_worker(world, monkeypatch)
    time.sleep(1.3)
    b = second_instance(world)
    try:
        b.get("/api/tasks")  # B's first request starts its sweeper, which sweeps at once
        end = time.monotonic() + 10
        while store(cfg, "alice").tasks().get_task(task["id"]).status == "running" and time.monotonic() < end:
            time.sleep(0.1)
        assert store(cfg, "alice").tasks().get_task(task["id"]).status == "waiting"
    finally:
        b.app.state.task_hub.close()
        b.app.state.chat_hub.close()
