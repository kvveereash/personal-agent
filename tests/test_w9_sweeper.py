"""W9 stage 2: the task sweeper at startup, and recovery that is safe with several workers (offline; SQLite and, with
PA_TEST_DATABASE_URL, a fresh schema of the local test PostgreSQL).

Recovery decides a step "cut off" from a reading, and a reading can be old by the time it is applied: another worker may
have decided it a moment earlier, and the person may have resumed the task since (a new attempt, a new lease). The task
store now refuses such a decision inside the owner's lock (TaskStore._stale_recovery). Checked here:
- a stale decision never touches a step another worker resumed, nor a later attempt of the same step, nor pauses a task a
  worker is running; the running worker's own transitions are unaffected;
- many workers recovering the same task at once: exactly one decides, the rest skip, no errors, one event;
- two API instances sweeping at once recover a stopped worker's task once, and it finishes with nothing repeated;
- the sweeper's life: started by the app at startup (no request needed), idempotent start, close() waits for the thread
  and a closed hub starts nothing, a sweep stops between people when closing but a manual sweep always finishes, a
  failing sweep does not end the thread, a database nobody has used yet is not a warning, no thread outlives the app;
- two apps starting together on an empty database start and stop cleanly, and recover seeded tasks exactly once."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import closing
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from test_api_w2 import GOOGLE, env_for
from test_api_w3 import APP  # the app's own address: a request naming another host is refused
from test_api_w4 import model  # noqa: F401  (a fixture the world needs)
from test_w8b_revocation import cfg  # noqa: F401  (a config on SQLite, and on a fresh local PostgreSQL schema)
from test_w8c_task_leases import (GROCERIES, GYM, Clock, Stores, a_task, database, second_instance,  # noqa: F401
                                  stopped_worker, store, todo_titles, wait_run, worker, world)
from test_w9_serving import make_app

from personal_agent.api import create_app
from personal_agent.api.config import ApiConfigError, load_config
from personal_agent.api.deps import shared_database
from personal_agent.api.tasks import TaskHub, _no_tasks_table
from personal_agent.task_recovery import Recovery
from personal_agent.task_store import TaskStore, TransitionError
from personal_agent.tenancy import Tenant


def abandon(database, owner: str) -> tuple[str, str]:
    """A task whose worker died mid-step: running, its first step running, its lease long lapsed."""
    dead = TaskStore(owner=owner, database=database, runner="dead-worker", lease_clock=lambda: 1000.0)
    task_id = a_task(dead)
    dead.start(task_id)
    step = dead.steps(task_id)[0]
    dead.start_step(step.id)
    return task_id, step.id


def owner_id(n: int) -> str:
    return Tenant.from_claims(GOOGLE, f"w9-seed-{n}").id


def failed_events(checker: TaskStore, task_id: str, step_id: str) -> list[dict]:
    return [e for e in checker.events(task_id) if e["step_id"] == step_id and e["to_status"] == "failed"]


def wait_until(check, timeout: float = 15.0, step: float = 0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(step)
    return False


def sweepers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "pa-task-sweep" and t.is_alive()]


def pa_threads() -> set[int]:
    return {t.ident for t in threading.enumerate() if t.name.startswith("pa-") and t.is_alive()}


# --- a stale recovery decision is never applied to a step that moved on ---

def resumed_by_another_worker(database):
    """w1's run dies mid-step; w2 takes a reading (attempt 1); then w3 recovers, the person resumes, and w3 runs it again."""
    clock = Clock()
    w1, w2, w3 = (worker(database, name, clock) for name in ("w1", "w2", "w3"))
    task_id = a_task(w1)
    w1.start(task_id)
    first = w1.steps(task_id)[0]
    w1.start_step(first.id)
    clock.at += TaskStore.LEASE_S + 1  # w1's worker is gone
    stale_steps, _running = w2.abandoned()  # w2's reading: abandoned, attempt 1
    assert [(s.id, s.attempts) for s in stale_steps] == [(first.id, 1)]
    Recovery(w3, Stores.todos, Stores.notes).reconcile()
    w3.retry_step(first.id)
    w3.start(task_id)
    assert w3.start_step(first.id).attempts == 2  # a new attempt under a new lease
    return clock, w2, w3, task_id, first


def test_a_stale_decision_never_touches_a_step_another_worker_resumed(database):
    _clock, w2, w3, task_id, first = resumed_by_another_worker(database)
    with pytest.raises(TransitionError):
        w2.fail_step(first.id, "interrupted", "none", "reconciled_not_applied", {}, recovering_attempt=1)
    with pytest.raises(TransitionError):
        w2.succeed_step(first.id, {}, "applied", None, recovering_attempt=1)
    assert w2.pause(task_id, only_if_abandoned=True).status == "running"  # nor a task a worker is running
    now = w3.steps(task_id)[0]
    assert now.status == "running" and now.attempts == 2
    assert w3.succeed_step(first.id, {"ok": 1}, "none").status == "succeeded"  # the running worker's own call: unaffected


def test_a_stale_decision_is_never_applied_to_a_later_attempt(database):
    clock, w2, w3, task_id, first = resumed_by_another_worker(database)
    clock.at += TaskStore.LEASE_S + 1  # the resumed run died too: attempt 2 is abandoned, no live lease
    with pytest.raises(TransitionError):  # w2's reading was of attempt 1: its verdict says nothing about attempt 2
        w2.fail_step(first.id, "interrupted", "none", "reconciled_not_applied", {}, recovering_attempt=1)
    fresh, running = w2.abandoned()
    assert [(s.id, s.attempts) for s in fresh] == [(first.id, 2)] and running == [task_id]
    assert w2.fail_step(first.id, "interrupted", "none", "reconciled_not_applied", {}, recovering_attempt=2).status \
        == "failed"
    assert w2.pause(task_id, only_if_abandoned=True).status == "waiting"


def test_the_guard_is_for_recovery_only(database):
    clock = Clock()
    w1, w2 = worker(database, "w1", clock), worker(database, "w2", clock)
    task_id = a_task(w1)
    w1.start(task_id)
    first = w1.steps(task_id)[0]
    w1.start_step(first.id)  # w1 is running it, under a live lease
    with pytest.raises(TransitionError):  # a recovery decision is refused while a worker holds a live lease...
        w2.fail_step(first.id, "interrupted", "none", recovering_attempt=1)
    assert w1.fail_step(first.id, "interrupted", "none").status == "failed"  # ...the running worker's own call is not
    assert w2.pause(task_id).status == "waiting"  # and pause without the flag is as before


def test_many_workers_recovering_the_same_task_at_once_decide_it_once(database):
    clock = Clock()
    for round_no in range(6):
        dead = worker(database, f"dead{round_no}", clock)
        task_id = a_task(dead)
        dead.start(task_id)
        first = dead.steps(task_id)[0]
        dead.start_step(first.id)
        clock.at += TaskStore.LEASE_S + 1
        stores = [worker(database, f"w{i}", clock) for i in range(4)]
        barrier, results, errors = threading.Barrier(4), [], []

        def recover(one):
            try:
                barrier.wait(10)
                results.append(Recovery(one, Stores.todos, Stores.notes).reconcile())
            except Exception as exc:  # reported below
                errors.append(exc)

        threads = [threading.Thread(target=recover, args=(s,)) for s in stores]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert not errors, errors
        assert sum(len(r) for r in results) == 1, f"round {round_no}: one worker decides, the rest skip"
        assert stores[0].get_task(task_id).status == "waiting"
        assert stores[0].steps(task_id)[0].status == "failed"
        assert len(failed_events(stores[0], task_id, first.id)) == 1


def test_two_instances_sweeping_at_once_recover_a_stopped_workers_task_once(world, monkeypatch):
    cfg_, *_ = world
    task = stopped_worker(world, monkeypatch)
    b, c = second_instance(world), second_instance(world)
    try:
        hubs = [b.app.state.task_hub, c.app.state.task_hub]
        for hub in hubs:
            hub.close()  # this test sweeps by hand
        time.sleep(1.3)  # the lease lapses
        barrier, counts = threading.Barrier(2), []

        def sweep(hub):
            barrier.wait(10)
            counts.append(hub.sweep())

        threads = [threading.Thread(target=sweep, args=(h,)) for h in hubs]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert sum(counts) >= 1
        recovered = store(cfg_, "alice").tasks()
        steps = recovered.steps(task["id"])
        assert recovered.get_task(task["id"]).status == "waiting" and steps[2].status == "succeeded"
        recognised = [e for e in recovered.events(task["id"]) if e["step_id"] == steps[2].id
                      and e["to_status"] == "succeeded"]
        assert len(recognised) == 1  # the write that happened is recognised once, by one of them
        assert b.post(f"/api/tasks/{task['id']}/execute").status_code == 202
        assert wait_run(b, task["id"])["status"] == "completed"
        assert todo_titles(cfg_, "alice") == [GYM, GROCERIES]  # nothing repeated
    finally:
        b.app.state.chat_hub.close()
        c.app.state.chat_hub.close()


# --- the sweeper's life ---

def test_start_is_idempotent_and_close_stops_and_waits(world):
    b = second_instance(world)
    hub: TaskHub = b.app.state.task_hub
    before = len(sweepers())
    try:
        hub.start()
        hub.start()
        assert len(sweepers()) == before + 1
        thread = hub._sweeper
        assert thread.name == "pa-task-sweep" and thread.daemon
        hub.close()
        assert not thread.is_alive()  # close() waited for it
        hub.close()  # twice is fine
        hub.start()  # a closed hub starts nothing
        with hub._lock:
            hub._start_sweeper()
        assert hub._sweeper is thread and len(sweepers()) == before
    finally:
        hub.close()
        b.app.state.chat_hub.close()


def test_close_with_no_sweeper_ever_started_is_fine(world):
    b = second_instance(world)
    try:
        b.app.state.task_hub.close()
        b.app.state.task_hub.close()
        assert b.app.state.task_hub._sweeper is None
    finally:
        b.app.state.chat_hub.close()


def test_close_waits_for_a_sweep_in_progress(world, monkeypatch):
    b = second_instance(world)
    hub: TaskHub = b.app.state.task_hub
    inside, release = threading.Event(), threading.Event()

    def slow(self, *, interruptible=False):
        inside.set()
        release.wait(10)
        return 0

    monkeypatch.setattr(TaskHub, "sweep", slow)
    try:
        hub.start()
        assert inside.wait(5)
        threading.Timer(0.3, release.set).start()
        started = time.monotonic()
        hub.close()
        assert time.monotonic() - started >= 0.25 and not hub._sweeper.is_alive()
    finally:
        release.set()
        b.app.state.chat_hub.close()


def test_close_gives_up_loudly_on_a_sweep_that_will_not_finish(world, monkeypatch, caplog):
    b = second_instance(world)
    hub: TaskHub = b.app.state.task_hub
    inside, release = threading.Event(), threading.Event()

    def stuck(self, *, interruptible=False):
        inside.set()
        release.wait(10)
        return 0

    monkeypatch.setattr(TaskHub, "sweep", stuck)
    caplog.set_level(logging.WARNING, logger="personal_agent.api")
    try:
        hub.start()
        assert inside.wait(5)
        started = time.monotonic()
        hub.close(timeout=0.3)
        assert 0.25 <= time.monotonic() - started < 3 and hub._sweeper.is_alive()
        assert "did not stop" in caplog.text
    finally:
        release.set()
        hub._sweeper.join(5)
        b.app.state.chat_hub.close()
    assert not hub._sweeper.is_alive()  # it ends once the stuck sweep returns: nothing is left behind


def test_a_closing_sweep_stops_between_people_and_a_manual_sweep_finishes_the_rest(world, monkeypatch):
    cfg_, *_ = world
    database = shared_database(cfg_)
    owners = [owner_id(i) for i in range(3)]
    seeded = {o: abandon(database, o) for o in owners}
    b = second_instance(world)
    hub: TaskHub = b.app.state.task_hub  # no thread: this app has served nothing and has no lifespan here
    calls = []
    original = Recovery.reconcile

    def reconcile(self):
        out = original(self)
        calls.append(1)
        hub._stop.set()  # the app is shutting down after the first person
        return out

    monkeypatch.setattr(Recovery, "reconcile", reconcile)
    try:
        assert hub.sweep(interruptible=True) == 1 and len(calls) == 1  # the others are left for the next worker's sweep
        monkeypatch.setattr(Recovery, "reconcile", original)
        assert hub.sweep() == 2  # a manual sweep ignores the flag and finishes
        for owner, (task_id, step_id) in seeded.items():
            checker = TaskStore(owner=owner, database=database, runner="checker")
            assert checker.get_task(task_id).status == "waiting"
            assert len(failed_events(checker, task_id, step_id)) == 1
    finally:
        b.app.state.chat_hub.close()


def test_a_failing_sweep_does_not_end_the_sweeper_and_its_text_is_not_logged(world, monkeypatch, caplog):
    b = second_instance(world)
    hub: TaskHub = b.app.state.task_hub
    hub.SWEEP_S = 0.05
    calls = []

    def flaky(self, *, interruptible=False):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("SECRETDETAIL postgresql://u:hunter2@db/x")
        return 0

    monkeypatch.setattr(TaskHub, "sweep", flaky)
    caplog.set_level(logging.WARNING, logger="personal_agent.api")
    try:
        hub.start()
        assert wait_until(lambda: len(calls) >= 3)
        assert hub._sweeper.is_alive()
    finally:
        hub.close()
        b.app.state.chat_hub.close()
    assert not hub._sweeper.is_alive()
    assert "task sweep failed: RuntimeError" in caplog.text
    assert "SECRETDETAIL" not in caplog.text and "hunter2" not in caplog.text


def test_a_database_nobody_has_used_yet_is_not_a_warning(tmp_path, monkeypatch, caplog):
    app = make_app(tmp_path, monkeypatch)
    caplog.set_level(logging.WARNING, logger="personal_agent.api")
    try:
        assert app.state.task_hub.sweep() == 0
        assert [r for r in caplog.records if "sweep" in r.getMessage()] == []
    finally:
        app.state.chat_hub.close()
        app.state.task_hub.close()


def test_no_tasks_table_is_recognised_by_driver_error_names():
    class UndefinedTable(Exception):
        pass

    assert _no_tasks_table(UndefinedTable("relation \"tasks\" does not exist"))
    assert _no_tasks_table(Exception("no such table: tasks")) and _no_tasks_table(Exception("No Such Table: tasks"))
    assert not _no_tasks_table(Exception("connection refused")) and not _no_tasks_table(RuntimeError("boom"))


# --- the app owns the sweeper ---

def test_the_app_starts_the_sweep_at_startup_and_stops_it_at_shutdown(world):
    cfg_, identity, *_ = world
    app = create_app(cfg_, identity=identity)
    hub: TaskHub = app.state.task_hub
    before = pa_threads()
    assert hub._sweeper is None  # nothing runs until the app starts
    with TestClient(app, raise_server_exceptions=False):  # runs the lifespan
        assert wait_until(lambda: hub._sweeper is not None and hub._sweeper.is_alive(), 5)  # no request was made
        assert hub._entries == {} and len(sweepers()) >= 1
    assert not hub._sweeper.is_alive()
    assert wait_until(lambda: pa_threads() <= before, 5), "a background thread outlived the app"


def test_a_task_left_by_a_stopped_worker_is_recovered_at_startup_with_no_request(world, monkeypatch):
    cfg_, identity, *_ = world
    task = stopped_worker(world, monkeypatch)
    time.sleep(1.3)  # the lease lapses
    app = create_app(cfg_, identity=identity)
    with TestClient(app, raise_server_exceptions=False):
        assert wait_until(lambda: store(cfg_, "alice").tasks().get_task(task["id"]).status == "waiting", 15)
        assert app.state.task_hub._entries == {}  # nobody opened a task page: the sweep did it
    assert not app.state.task_hub._sweeper.is_alive()


# --- how often it runs ---

def test_the_sweep_period_is_a_minute_unless_pa_sweep_seconds_says_otherwise(tmp_path):
    assert load_config(env_for(tmp_path)).sweep_s is None
    assert create_app(load_config(env_for(tmp_path))).state.task_hub.SWEEP_S == TaskHub.SWEEP_S == 60.0
    longer = create_app(load_config(env_for(tmp_path, PA_SWEEP_SECONDS="1800")))
    assert longer.state.task_hub.SWEEP_S == 1800.0 and TaskHub.SWEEP_S == 60.0


@pytest.mark.parametrize("value", ["0", "59", "3601", "-1800", "1800.5", "30m", "١٨٠٠"])
def test_a_sweep_period_out_of_range_or_not_a_whole_number_stops_the_start(tmp_path, value):
    with pytest.raises(ApiConfigError, match="PA_SWEEP_SECONDS"):
        load_config(env_for(tmp_path, PA_SWEEP_SECONDS=value))


def test_with_a_long_period_the_sweep_and_the_clean_up_run_once_at_start_and_then_wait(world, monkeypatch):
    cfg_, identity, *_ = world
    app = create_app(replace(cfg_, sweep_s=3600.0), identity=identity)
    hub: TaskHub = app.state.task_hub
    ran = []
    monkeypatch.setattr(hub, "sweep", lambda **kwargs: ran.append("sweep"))
    hub.housekeeping = lambda: ran.append("clean-up")
    with TestClient(app, raise_server_exceptions=False):
        assert wait_until(lambda: len(ran) >= 2, 5)
        time.sleep(0.5)
        assert ran == ["sweep", "clean-up"]
    assert not hub._sweeper.is_alive()  # shutting down does not wait out the period


# --- several workers starting together ---

def test_two_apps_starting_at_once_on_an_empty_database_start_and_stop_cleanly(cfg):
    errors, apps = [], []
    barrier = threading.Barrier(2)

    def boot():
        try:
            app = create_app(cfg)
            apps.append(app)
            barrier.wait(10)
            with TestClient(app, base_url=APP, raise_server_exceptions=False) as c:
                assert c.get("/healthz").status_code == 200
                assert c.get("/api/me").status_code == 401  # the revocation store's tables are made on first use
                assert wait_until(lambda: app.state.task_hub._sweeper is not None, 5)
                time.sleep(0.3)  # a sweep or two on a database with no tasks table yet
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=boot) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert len(apps) == 2 and all(not a.state.task_hub._sweeper.is_alive() for a in apps)


def test_two_apps_starting_together_recover_seeded_tasks_exactly_once(cfg):
    database = shared_database(cfg)
    seeded = {owner_id(i): abandon(database, owner_id(i)) for i in range(3)}
    errors, apps = [], []
    barrier = threading.Barrier(2)

    def boot():
        try:
            app = create_app(cfg)
            apps.append(app)
            barrier.wait(10)
            with TestClient(app, raise_server_exceptions=False):
                checkers = {o: TaskStore(owner=o, database=database, runner="checker") for o in seeded}
                assert wait_until(lambda: all(checkers[o].get_task(t).status == "waiting"
                                              for o, (t, _s) in seeded.items()), 30)
                time.sleep(0.3)  # let the other app's startup sweep finish too
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=boot) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(90)
    assert not errors, errors
    for owner, (task_id, step_id) in seeded.items():
        checker = TaskStore(owner=owner, database=database, runner="checker")
        assert checker.get_task(task_id).status == "waiting"
        assert len(failed_events(checker, task_id, step_id)) == 1, "two apps, one decision"
    assert all(not a.state.task_hub._sweeper.is_alive() for a in apps)
