"""G2.9: task records, budgets and operational controls, offline. The per-task token ceiling (estimate before,
measured after), its survival across resume, the hosted admission (message quota, shared daily budget, concurrency)
for every task model call, the open-task limit, ownership, retention, cancellation and deletion, and content-free
records. No model or network is used; the hosted limits are the demo's real classes on temporary files."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from personal_agent import decisions
from personal_agent import task_executor as te
from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
from personal_agent.notes import NoteStore
from personal_agent.task_executor import Executor
from personal_agent.task_recovery import Recovery
from personal_agent.task_runners import TaskServices
from personal_agent.task_service import HOSTED_LIMITS, PRIVATE_LIMITS, TaskService, services_for
from personal_agent.task_store import TaskLimits, TaskNotFound, TaskStore, TaskStoreError, TransitionError
from personal_agent.task_validation import ProposedStep, ValidationContext, validate
from personal_agent.todos import TodoStore

CONDITIONS = frozenset({"web", "memory", "model_routes"})
CTX = ValidationContext("private", conditions=CONDITIONS)
PLAN = "plan my day: gym 1h, groceries 30m"


class Model:
    def __init__(self, tokens=150):
        self.calls, self.tokens = 0, tokens

    def plan(self, request, tasks, available, from_todos):
        self.calls += 1
        decisions.note_usage_counts(self.tokens - 30, 30)
        return "\n".join(tasks)


def two_plans(store, limits):
    plan = validate([ProposedStep("a", "plan.day", {"text": PLAN}),
                     ProposedStep("b", "plan.day", {"text": "plan my day: email Sam, buy milk"})], CTX)
    task = store.create_task("Two plans", plan.step_specs(), limits)
    store.submit(task.id)
    return task


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(te, "MODEL_ESTIMATES", {"plan": 100, "research": 100})
    todos, notes, model = TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes"), Model()
    store = TaskStore(tmp_path / "tasks.db")
    services = TaskServices(todos, notes, plan_model=model.plan)
    return SimpleNamespace(path=tmp_path, todos=todos, notes=notes, store=store, model=model, services=services,
                           executor=lambda: Executor(store, services, CTX, sleep=lambda s: None))


# --- the per-task ceiling ---

def test_the_ceiling_stops_the_next_model_call_before_it_is_made(env):
    task = two_plans(env.store, TaskLimits(token_ceiling=200))
    report = env.executor().run(task.id)
    first, second = env.store.steps(task.id)
    assert env.model.calls == 1  # 150 measured + 100 estimated > 200: the second call is never made
    assert (first.status, second.status, second.error_code) == ("succeeded", "skipped", "task_token_ceiling")
    final = env.store.get_task(task.id)
    assert (final.status, final.outcome_code, final.tokens_used) == ("partially_completed", "budget_exhausted", 150)
    assert report.stopped == "budget"
    assert "model_call_refused:task_token_ceiling" in [e["code"] for e in env.store.events(task.id)]


def test_measured_usage_is_charged_not_the_estimate(env):
    task = two_plans(env.store, TaskLimits(token_ceiling=10_000))
    env.executor().run(task.id)
    assert env.store.get_task(task.id).tokens_used == 300 and env.model.calls == 2  # 2 x 150 measured


def test_resume_never_resets_what_was_used(env):
    task = two_plans(env.store, TaskLimits(token_ceiling=200))
    env.executor().run(task.id)
    used = env.store.get_task(task.id).tokens_used
    again = TaskStore(env.path / "tasks.db")  # a restart
    Recovery(again, env.todos, env.notes).reconcile()
    Executor(again, env.services, CTX, sleep=lambda s: None).run(task.id)
    assert again.get_task(task.id).tokens_used == used and env.model.calls == 1


def test_a_ceiling_already_reached_refuses_any_call(env):
    task = two_plans(env.store, TaskLimits(token_ceiling=1_000))
    env.store.add_usage(task.id, 1_000)
    env.executor().run(task.id)
    assert env.model.calls == 0 and {s.status for s in env.store.steps(task.id)} == {"skipped"}


def test_limits_are_never_raised_after_creation(env):
    task = two_plans(env.store, TaskLimits(token_ceiling=200))
    assert not any(hasattr(env.store, name) for name in ("set_limits", "raise_ceiling", "update_limits"))
    svc = TaskService(env.path, "local", "private", CONDITIONS, lambda: env.services,
                      limits=TaskLimits(token_ceiling=99_999))
    assert svc.store.get_task(task.id).limits.token_ceiling == 200  # a new service's limits apply to new tasks only


def test_the_apps_default_limits():
    assert PRIVATE_LIMITS.token_ceiling == 20_000 and HOSTED_LIMITS.token_ceiling == 8_000
    assert HOSTED_LIMITS.max_steps <= PRIVATE_LIMITS.max_steps and HOSTED_LIMITS.time_limit_s < PRIVATE_LIMITS.time_limit_s


# --- the hosted app's shared budget ---

def hosted_session(tmp_path, model, quota=5, daily=100, concurrent=1):
    todos, notes = TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes")
    return SimpleNamespace(todos=todos, notes=notes, service=None, research=None, remote_routes=True,
                           assistant=SimpleNamespace(plan=model.plan),
                           provider=SimpleNamespace(name="groq-demo", is_local=False),
                           quota=SessionQuota(quota), ledger=DailyLedger(tmp_path / "ledger.json", daily),
                           concurrency=Concurrency(concurrent))


def hosted_run(tmp_path, session):
    svc = TaskService(tmp_path, "visitor-1", "hosted", CONDITIONS, lambda: services_for(session), False)
    task = two_plans(svc.store, HOSTED_LIMITS)
    svc.run(task.id)
    return svc.store, task


def test_every_hosted_model_call_counts_as_a_message(tmp_path, monkeypatch):
    monkeypatch.setattr(te, "MODEL_ESTIMATES", {"plan": 100})
    model = Model()
    session = hosted_session(tmp_path, model, quota=5, daily=100)
    store, task = hosted_run(tmp_path, session)
    assert model.calls == 2 and session.quota.used == 2 and session.ledger.remaining() == 98
    assert session.concurrency.acquire()  # the slot was given back after each call
    session.concurrency.release()


@pytest.mark.parametrize("quota,daily,code", [(1, 100, "session_quota"), (5, 1, "daily_budget")])
def test_an_exhausted_hosted_budget_refuses_the_call(tmp_path, monkeypatch, quota, daily, code):
    monkeypatch.setattr(te, "MODEL_ESTIMATES", {"plan": 100})
    model = Model()
    session = hosted_session(tmp_path, model, quota=quota, daily=daily)
    store, task = hosted_run(tmp_path, session)
    first, second = store.steps(task.id)
    assert model.calls == 1 and second.error_code == code and first.status == "succeeded"
    assert store.get_task(task.id).outcome_code == "budget_exhausted"


def test_a_busy_hosted_app_refuses_without_leaking_the_slot(tmp_path, monkeypatch):
    monkeypatch.setattr(te, "MODEL_ESTIMATES", {"plan": 100})
    model = Model()
    session = hosted_session(tmp_path, model, concurrent=1)
    assert session.concurrency.acquire()  # someone else's message holds the only slot
    store, task = hosted_run(tmp_path, session)
    assert model.calls == 0 and store.steps(task.id)[0].error_code == "busy"
    assert session.quota.used == 0 and session.ledger.remaining() == 100
    session.concurrency.release()
    assert session.concurrency.acquire()


# --- open tasks, ownership, retention, deletion ---

def make_service(path, owner="local", **kw):
    todos, notes = TodoStore(path / "todos.db"), NoteStore(path / "notes")
    return TaskService(path, owner, "private", CONDITIONS, lambda: TaskServices(todos, notes, plan_model=Model().plan),
                       **kw)


def test_one_owner_may_have_only_so_many_open_tasks(tmp_path):
    svc = make_service(tmp_path, max_active=2)
    first = svc.start(PLAN, "1")
    svc.start(PLAN, "2")
    with pytest.raises(TaskStoreError, match="2 open tasks"):
        svc.start(PLAN, "3")
    assert svc.start(PLAN, "1").id == first.id  # the same submission is found, not refused
    svc.cancel(first.id)
    assert svc.start(PLAN, "3") is not None


def test_only_finished_tasks_are_deleted_with_everything_recorded_about_them(tmp_path):
    svc = make_service(tmp_path)
    task = svc.start(PLAN, "x")
    with pytest.raises(TransitionError, match="cancel it first"):
        svc.delete(task.id)
    svc.cancel(task.id)
    svc.delete(task.id)
    with sqlite3.connect(tmp_path / "tasks.db") as conn:
        for table in ("tasks", "task_steps", "task_events"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table


def test_another_owner_cannot_delete_or_purge_a_task(tmp_path):
    alice, mallory = make_service(tmp_path, "a"), make_service(tmp_path, "b")
    task = alice.start(PLAN, "x")
    alice.cancel(task.id)
    with pytest.raises(TaskNotFound):
        mallory.delete(task.id)
    assert mallory.store.purge(datetime.now(timezone.utc) + timedelta(days=1)) == 0
    assert alice.store.get_task(task.id).status == "cancelled"


def test_the_retention_rule_deletes_only_old_finished_tasks(tmp_path):
    svc = make_service(tmp_path, retention_days=None)
    old, recent, open_task = (svc.start(PLAN, t) for t in ("old", "recent", "open"))
    svc.cancel(old.id)
    svc.cancel(recent.id)
    with sqlite3.connect(tmp_path / "tasks.db") as conn:
        conn.execute("UPDATE tasks SET finished_at = '2026-01-01T00:00:00+00:00' WHERE id = ?", (old.id,))
    again = make_service(tmp_path, retention_days=30)  # the service purges when it starts
    assert {t.id for t in again.tasks()} == {recent.id, open_task.id}


# --- records ---

def test_task_records_and_events_are_content_free(env):
    secret = "plan my day: see Dr Mensah about the biopsy 1h, pay 4417 rent 30m"
    svc = TaskService(env.path, "local", "private", CONDITIONS, lambda: env.services,
                      limits=TaskLimits(token_ceiling=200))
    task = svc.start(secret, "s")
    svc.approve(task.id, svc.view(task.id).preview.fingerprint)
    svc.run(task.id)
    record = svc.record(task.id)
    for part in ("Mensah", "biopsy", "4417", "rent"):
        assert part not in repr(record)
    codes = record["events"]
    assert "approved:person_ui" in codes and any(c.startswith("attempt_") for c in codes)
    assert record["tokens"] == svc.store.get_task(task.id).tokens_used


def test_a_refused_retry_and_the_verification_are_recorded(env):
    from personal_agent.task_runners import StepOutcome
    task = two_plans(env.store, TaskLimits(token_ceiling=10_000))
    refused = StepOutcome(False, effect="none", error_class="tool_rejected", error_code="x")
    Executor(env.store, env.services, CTX, sleep=lambda s: None,
             runner=lambda *a: refused).run(task.id)
    codes = [e["code"] for e in env.store.events(task.id)]
    assert "retry_refused:tool_rejected" in codes
    done = two_plans(env.store, TaskLimits(token_ceiling=10_000))
    env.executor().run(done.id)
    assert "verified" in [e["code"] for e in env.store.events(done.id) if e["event"] == "verification"]
