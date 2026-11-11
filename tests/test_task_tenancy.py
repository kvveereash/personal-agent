"""G3.3: the G2 task engine on ONE shared database for several synthetic users (sql_store.SqlStore, tasks in the same
SQLite file), offline. The G2 engine is unchanged: TaskService gets each user's TaskStore (owner = tenant id) from the
user's SqlStore. Every test tries to make one user reach, run, cancel, resume or delete another user's task, and checks
that the engine's own rules (state transitions, idempotency, write-ahead intent, recovery, verification, budgets,
confirmations) still hold on the shared database. No real data: pytest's tmp only."""

from __future__ import annotations

import sqlite3
import threading

import pytest

from personal_agent import decisions
from personal_agent import task_executor as te
from personal_agent.notes import NoteStore
from personal_agent.sql_store import SqlStore, sqlite_connector
from personal_agent.task_runners import TaskServices
from personal_agent.task_service import TaskService
from personal_agent.task_store import StepSpec, TaskLimits, TaskNotFound, TaskStoreError, TransitionError
from personal_agent.task_validation import ProposedStep, validate
from personal_agent.tenancy import Tenant
from personal_agent.todos import TodoStore

CONDITIONS = frozenset({"web", "memory", "model_routes"})
PLAN = "plan my day: write the report 2h, email Sam, buy milk"
ISS = "https://accounts.example.test"
ALICE, BOB = Tenant.from_claims(ISS, "alice-0001"), Tenant.from_claims(ISS, "bob-0002")


class Crash(BaseException):
    """The app stopping mid-step."""


class User:
    """One synthetic user of the shared app: their SqlStore (tasks in the shared database), their own to-do and note
    stores for the task steps to act on, a stand-in model, and the unchanged G2 TaskService."""

    def __init__(self, tmp_path, tenant: Tenant, limits=None, crash_on_add=None):
        self.tenant = tenant
        self.store = SqlStore(sqlite_connector(tmp_path / "shared.db"), tenant)
        self.model_calls: list = []
        user = self

        class Todos(TodoStore):
            adds = 0

            def add(self, title):
                todo = super().add(title)
                Todos.adds += 1
                if crash_on_add is not None and Todos.adds == crash_on_add:
                    raise Crash()
                return todo

        folder = tmp_path / "steps" / tenant.id[:12]
        self.todos, self.notes = Todos(folder / "todos.db"), NoteStore(folder / "notes")

        def plan_model(request, tasks, available, from_todos):
            user.model_calls.append(tuple(tasks))
            decisions.note_usage_counts(300, 60)
            return "\n".join(f"{i}. {t}" for i, t in enumerate(tasks, 1))

        self.services = TaskServices(self.todos, self.notes, plan_model=plan_model, research=None)
        self.svc = TaskService(tmp_path / "unused-workspace", tenant.id, "private", CONDITIONS,
                               lambda: self.services, limits=limits, store=self.store.tasks())

    def approved(self, token, request=PLAN):
        task = self.svc.start(request, token)
        assert task is not None, "the request planned nothing"
        self.svc.approve(task.id, self.svc.view(task.id).preview.fingerprint)
        return task

    def custom(self, steps, objective="A task built from steps"):
        plan = validate(steps, self.svc.context(objective))
        assert plan.ok, plan.errors
        task = self.svc.store.create_task(objective, plan.step_specs(), self.svc.limits)
        task = self.svc.store.submit(task.id)
        if task.status == "awaiting_confirmation":
            self.svc.approve(task.id, self.svc.view(task.id).preview.fingerprint)
        return task


def titles(user):
    return [t.title for t in user.todos.list()]


def raw(tmp_path, sql, params=()):
    with sqlite3.connect(tmp_path / "shared.db") as conn:
        return conn.execute(sql, params).fetchall()


# --- the setup: one shared database, the unchanged engine ---

def test_tasks_live_in_the_shared_database_and_not_in_a_workspace(tmp_path):
    alice, bob = User(tmp_path, ALICE), User(tmp_path, BOB)
    alice.approved("a1")
    bob.approved("b1")
    owners = sorted(o for (o,) in raw(tmp_path, "SELECT owner FROM tasks"))
    assert owners == sorted([ALICE.id, BOB.id])  # both users' tasks side by side, in one table
    per_user = len(alice.svc.store.steps(alice.svc.tasks()[0].id))
    assert raw(tmp_path, "SELECT count(*) FROM task_steps")[0][0] == 2 * per_user  # both users' steps, one file
    assert not (tmp_path / "unused-workspace" / "tasks.db").exists()  # no per-workspace task file
    assert {r[0] for r in raw(tmp_path, "SELECT name FROM sqlite_master WHERE type = 'table'")} >= {
        "tasks", "task_steps", "task_step_deps", "task_events", "pa_todos", "pa_facts"}


def test_the_service_refuses_a_store_of_another_owner(tmp_path):
    store = SqlStore(sqlite_connector(tmp_path / "shared.db"), ALICE).tasks()
    with pytest.raises(TaskStoreError, match="another owner"):
        TaskService(tmp_path, BOB.id, "private", CONDITIONS, lambda: None, store=store)


def test_without_a_store_the_service_keeps_its_workspace_file(tmp_path):
    svc = TaskService(tmp_path / "ws", "local", "private", CONDITIONS, lambda: None)  # the private app, unchanged
    assert svc.store.owner == "local" and (tmp_path / "ws" / "tasks.db").exists()


# --- creation, retrieval, steps and dependencies ---

def test_a_task_and_its_steps_and_dependencies_persist_per_user(tmp_path):
    alice = User(tmp_path, ALICE)
    task = alice.approved("a1")
    again = User(tmp_path, ALICE)  # a new session for the same user, on the same database
    steps = again.svc.store.steps(task.id)
    assert steps == alice.svc.store.steps(task.id) and steps[0].capability == "plan.day"
    assert [s.capability for s in steps].count("todos.add") == 3  # one per to-do in the request
    adds = [s for s in steps if s.capability == "todos.add"]
    assert all(s.depends_on for s in adds)  # the dependencies survived the round trip through the database
    assert again.svc.store.get_task(task.id).status == "ready" and len(again.svc.store.events(task.id)) >= 2


def test_a_task_runs_to_a_verified_outcome_on_the_shared_database(tmp_path):
    alice, bob = User(tmp_path, ALICE), User(tmp_path, BOB)
    bob_task = bob.approved("b1")
    task = alice.approved("a1")
    alice.svc.run(task.id)
    final = alice.svc.store.get_task(task.id)
    assert (final.status, final.verification) == ("completed", "verified")
    assert titles(alice) == ["write the report 2h", "email Sam", "buy milk"] and titles(bob) == []
    assert bob.svc.store.get_task(bob_task.id).status == "ready"  # Bob's own task untouched


# --- ownership: nobody runs, resumes, cancels or deletes another user's task ---

def test_another_user_can_do_nothing_with_a_task(tmp_path):
    alice, bob = User(tmp_path, ALICE), User(tmp_path, BOB)
    task = alice.approved("a1")
    step = alice.svc.store.steps(task.id)[0]
    assert bob.svc.tasks() == []
    service_actions = (lambda: bob.svc.view(task.id), lambda: bob.svc.run(task.id), lambda: bob.svc.cancel(task.id),
                       lambda: bob.svc.report(task.id), lambda: bob.svc.delete(task.id),
                       lambda: bob.svc.record(task.id), lambda: bob.svc.approve(task.id, "0" * 64))
    store = bob.svc.store
    store_actions = (lambda: store.get_task(task.id), lambda: store.steps(task.id), lambda: store.events(task.id),
                     lambda: store.summary(task.id), lambda: store.plan_fingerprint(task.id),
                     lambda: store.start(task.id), lambda: store.reject(task.id), lambda: store.pause(task.id),
                     lambda: store.settle(task.id), lambda: store.add_usage(task.id, 10),
                     lambda: store.note_event(task.id, "x"), lambda: store.get_step(step.id),
                     lambda: store.start_step(step.id), lambda: store.record_intent(step.id, {"a": 1}),
                     lambda: store.succeed_step(step.id, {}), lambda: store.fail_step(step.id, "provider", "none"),
                     lambda: store.retry_step(step.id), lambda: store.give_up_step(step.id),
                     lambda: store.ask_step_confirmation(step.id), lambda: store.record_confirmation(step.id, "approved"),
                     lambda: store.person_retry(step.id, "person_ui"))
    for action in service_actions + store_actions:
        with pytest.raises(TaskNotFound):
            action()
    assert alice.svc.store.get_task(task.id).status == "ready" and alice.model_calls == []  # nothing happened
    assert raw(tmp_path, "SELECT count(*) FROM task_events WHERE task_id = ? AND event LIKE '%cancel%'",
               (task.id,))[0][0] == 0


def test_recovery_never_touches_another_users_task(tmp_path):
    alice = User(tmp_path, ALICE, crash_on_add=2)
    task = alice.approved("a1")
    with pytest.raises(Crash):
        alice.svc.run(task.id)  # cut off mid-step: a step is left "running"
    bob = User(tmp_path, BOB)
    assert bob.svc.recover() == [] and bob.svc.store.running_steps() == []
    assert len(alice.svc.store.running_steps()) == 1  # still Alice's to recover
    restarted = User(tmp_path, ALICE)
    items = restarted.svc.recover()
    assert [(i.ref_id, i.verdict) for i in items] == [("add_2", "applied")]  # found done: write-ahead intent
    restarted.svc.run(task.id)
    final = restarted.svc.store.get_task(task.id)
    assert (final.status, final.verification) == ("completed", "verified")
    assert len(alice.model_calls) == 1 and restarted.model_calls == []  # nothing repeated


def test_cancellation_is_per_user(tmp_path):
    alice, bob = User(tmp_path, ALICE), User(tmp_path, BOB)
    a, b = alice.approved("a1"), bob.approved("b1")
    alice.svc.cancel(a.id)
    assert alice.svc.store.get_task(a.id).status == "cancelled"
    assert bob.svc.store.get_task(b.id).status == "ready"


# --- idempotency, budgets, confirmations, limits ---

def test_idempotency_is_per_user(tmp_path):
    alice, bob = User(tmp_path, ALICE), User(tmp_path, BOB)
    first = alice.svc.start(PLAN, "same-token")
    again = alice.svc.start(PLAN, "same-token")
    bobs = bob.svc.start(PLAN, "same-token")  # the same token from another user is a different task
    assert again.id == first.id and bobs.id != first.id
    assert len(alice.svc.tasks()) == 1 and len(bob.svc.tasks()) == 1


def test_budget_exhaustion_stops_only_that_task(tmp_path, monkeypatch):
    monkeypatch.setattr(te, "MODEL_ESTIMATES", {"plan": 400, "research": 2_000})
    alice = User(tmp_path, ALICE, limits=TaskLimits(token_ceiling=300))  # less than one plan step's estimate
    bob = User(tmp_path, BOB)
    a = alice.custom([ProposedStep("plan", "plan.day", {"text": PLAN}),
                      ProposedStep("add", "tool.add_todo", {"title": "read about it"}, ("plan",))])
    b = bob.approved("b1")
    alice.svc.run(a.id)
    done = alice.svc.store.get_task(a.id)
    assert done.outcome_code == "budget_exhausted" and done.status in ("failed", "partially_completed")
    assert alice.model_calls == [] and titles(alice) == []  # refused before the model was asked
    bob.svc.run(b.id)
    assert bob.svc.store.get_task(b.id).status == "completed"  # Bob's budget is his own


def test_a_destructive_step_still_waits_for_its_own_yes(tmp_path):
    alice = User(tmp_path, ALICE)
    alice.todos.add("old task")
    alice.todos.add("keep me")
    task = alice.custom([ProposedStep("list", "tool.list_todos"),
                         ProposedStep("delete", "tool.delete_todo", {"todo_id": 1}, ("list",))])
    alice.svc.run(task.id)
    delete = alice.svc.store.steps(task.id)[1]
    assert delete.status == "awaiting_confirmation" and titles(alice) == ["old task", "keep me"]
    bob = User(tmp_path, BOB)
    with pytest.raises(TaskNotFound):
        bob.svc.confirm_step(delete.id, True)  # another user can't say yes for her
    alice.svc.confirm_step(delete.id, False)
    alice.svc.run(task.id)
    assert titles(alice) == ["old task", "keep me"] and alice.svc.store.get_step(delete.id).status == "skipped"


def test_an_approval_must_match_the_plan_shown(tmp_path):
    alice = User(tmp_path, ALICE)
    task = alice.svc.start(PLAN, "a1")
    with pytest.raises((TransitionError, TaskStoreError)):
        alice.svc.approve(task.id, "0" * 64)  # a fingerprint that isn't this plan's
    assert alice.svc.store.get_task(task.id).status == "awaiting_confirmation"


def test_the_active_task_limit_counts_per_user(tmp_path):
    alice, bob = User(tmp_path, ALICE), User(tmp_path, BOB)
    for n in range(alice.svc.max_active):
        alice.svc.start(PLAN, f"a{n}")
    assert alice.svc.store.count_active() == alice.svc.max_active
    assert bob.svc.store.count_active() == 0
    bob.svc.start(PLAN, "b1")  # Alice's full quota never blocks Bob


# --- concurrency: several users creating and running tasks at the same moment ---

def test_concurrent_users_never_corrupt_or_mix_task_records(tmp_path):
    tenants = [Tenant.from_claims(ISS, f"user-{i}") for i in range(4)]
    users = [User(tmp_path, t) for t in tenants]
    errors, start = [], threading.Barrier(len(users), timeout=30)

    def work(user):
        try:
            start.wait()
            for n in range(5):
                task = user.svc.store.create_task(f"task {n} of {user.tenant.id[:8]}",
                                                  [StepSpec("list", "tool.list_todos")], user.svc.limits)
                user.svc.store.submit(task.id)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(u,)) for u in users]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads) and not errors, errors
    for user in users:
        tasks = user.svc.tasks()
        assert len(tasks) == 5 and all(t.objective.endswith(user.tenant.id[:8]) for t in tasks)
    assert raw(tmp_path, "PRAGMA integrity_check") == [("ok",)]
    assert raw(tmp_path, "SELECT count(*) FROM tasks")[0][0] == 20


# --- account deletion ---

def test_account_deletion_removes_every_task_row_of_that_user_only(tmp_path):
    alice, bob = User(tmp_path, ALICE), User(tmp_path, BOB)
    a_done = alice.approved("a1")
    alice.svc.run(a_done.id)
    alice.approved("a2", "plan my day: call the bank 1h, water the plants")  # one finished, one still open
    b = bob.approved("b1")
    bob_steps = len(bob.svc.store.steps(b.id))
    alice.store.add_todo("an item in the shared database")
    alice.store.delete_account()
    assert raw(tmp_path, "SELECT count(*) FROM tasks WHERE owner = ?", (ALICE.id,))[0][0] == 0
    assert raw(tmp_path, "SELECT count(*) FROM task_steps WHERE task_id NOT IN (SELECT id FROM tasks)")[0][0] == 0
    assert raw(tmp_path, "SELECT count(*) FROM task_events WHERE task_id NOT IN (SELECT id FROM tasks)")[0][0] == 0
    assert raw(tmp_path, "SELECT count(*) FROM pa_todos WHERE tenant_id = ?", (ALICE.id,))[0][0] == 0
    assert bob.svc.store.get_task(b.id).status == "ready" and len(bob.svc.store.steps(b.id)) == bob_steps
    assert User(tmp_path, ALICE).svc.tasks() == []  # a fresh start if she returns


def test_tasks_in_a_separate_file_are_still_supported(tmp_path):
    store = SqlStore(sqlite_connector(tmp_path / "shared.db"), ALICE, tasks_path=tmp_path / "tasks-only.db")
    assert not store.tasks_shared
    task = store.tasks().create_task("x", [StepSpec("list", "tool.list_todos")])
    store.delete_account()
    with pytest.raises(TaskNotFound):
        store.tasks().get_task(task.id)
