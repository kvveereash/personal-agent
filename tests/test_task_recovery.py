"""G2.6: resume, idempotency and recovery (task_recovery.py), offline. A crash is simulated by a runner that stops
the process mid-step (before or after the write). A restart is a new store on the same file. No duplicate action, no
blind retry, and unknown outcomes left to the person."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from personal_agent import decisions
from personal_agent.decomposition import decompose
from personal_agent.notes import NoteStore
from personal_agent.task_executor import Executor
from personal_agent.task_permissions import PermissionGate
from personal_agent.task_recovery import DONE, NEEDS_CONFIRMATION, SAFE, UNKNOWN, Recovery
from personal_agent.task_runners import ResearchFinding, TaskServices, run_step
from personal_agent.task_store import TaskStore, TransitionError
from personal_agent.task_validation import ProposedStep, ValidationContext, validate
from personal_agent.todos import TodoStore

CTX = ValidationContext("private", conditions=frozenset({"web", "memory", "model_routes"}))
PLAN = "plan my day: gym 1h, groceries 30m, call the bank"
RESEARCH = "research the best AI agent frameworks and save the findings in my notes"


class Crash(BaseException):
    """The process stopping mid-step (not an error any code handles)."""


def plan_model(request, tasks, available, from_todos):
    decisions.note_usage_counts(100, 20)
    return "\n".join(tasks)


def research(query, request):
    return ResearchFinding("A summary from the page.", ("https://example.org/a",), 3)


class App:
    """One run of the app: its stores on the shared files."""

    def __init__(self, path, calls=None):
        self.todos, self.notes = TodoStore(path / "todos.db"), NoteStore(path / "notes")
        self.store = TaskStore(path / "tasks.db")
        self.services = TaskServices(self.todos, self.notes, plan_model=plan_model, research=research)
        self.gate = PermissionGate(self.store)
        self.recovery = Recovery(self.store, self.todos, self.notes)
        self.calls = calls if calls is not None else []

    def executor(self, crash=None):
        def runner(capability, args, services, request, confirmed):
            key = args.get("title") or args.get("name") or capability
            self.calls.append(key)
            if crash and crash[0] == key and crash[1] == "before":
                raise Crash()
            outcome = run_step(capability, args, services, request, confirmed)
            if crash and crash[0] == key and crash[1] == "after":
                raise Crash()
            return outcome
        return Executor(self.store, self.services, CTX, sleep=lambda s: None, runner=runner)

    def approved(self, request):
        task = self.gate.create(decompose(request, CTX, [t.title for t in self.todos.list()], self.notes.list()))
        self.gate.approve(task.id, self.store.plan_fingerprint(task.id))
        return task


def crash_run(app, task, key, when):
    with pytest.raises(Crash):
        app.executor((key, when)).run(task.id)


def by_ref(app, task):
    return {s.ref_id: s for s in app.store.steps(task.id)}


# --- restarts ---

def test_a_restart_after_finished_steps_repeats_none_of_them(tmp_path):
    first = App(tmp_path)
    task = first.approved(PLAN)
    first.executor().run(task.id, max_steps=3)  # plan, list, first add: then the app stops cleanly
    second = App(tmp_path)
    assert second.recovery.reconcile() == []
    second.executor().run(task.id)
    assert second.calls == ["groceries 30m", "call the bank"]
    assert [t.title for t in second.todos.list()] == ["gym 1h", "groceries 30m", "call the bank"]


def test_a_crash_after_the_write_is_found_done_and_never_repeated(tmp_path):
    first = App(tmp_path)
    task = first.approved(PLAN)
    crash_run(first, task, "groceries 30m", "after")
    second = App(tmp_path)
    (item,) = second.recovery.reconcile()
    assert (item.verdict, item.ref_id) == ("applied", "add_2")
    step = by_ref(second, task)["add_2"]
    assert (step.status, step.applied_ref, step.result["reconciled"]) == ("succeeded", "todo:2", True)
    assert second.store.get_task(task.id).status == "waiting"
    second.recovery.resume(task.id, second.executor())
    assert [t.title for t in second.todos.list()] == ["gym 1h", "groceries 30m", "call the bank"]
    assert "groceries 30m" not in second.calls


def test_a_crash_before_the_write_is_found_not_done_and_runs_once(tmp_path):
    first = App(tmp_path)
    task = first.approved(PLAN)
    crash_run(first, task, "groceries 30m", "before")
    second = App(tmp_path)
    (item,) = second.recovery.reconcile()
    assert item.verdict == "not_applied"
    assert {i.ref_id: i.category for i in second.recovery.plan(task.id)}["add_2"] == SAFE
    report = second.recovery.resume(task.id, second.executor())
    assert [t.title for t in second.todos.list()] == ["gym 1h", "groceries 30m", "call the bank"]
    assert report.status == "completed" and by_ref(second, task)["add_2"].attempts == 2


@pytest.mark.parametrize("when,verdict,notes", [("after", "applied", 1), ("before", "not_applied", 1)])
def test_a_note_save_is_reconciled_from_the_note_itself(tmp_path, when, verdict, notes):
    first = App(tmp_path)
    task = first.approved(RESEARCH)
    name = by_ref(first, task)["save_note"].arguments["name"]
    crash_run(first, task, name, when)
    second = App(tmp_path)
    (item,) = second.recovery.reconcile()
    assert item.verdict == verdict
    second.recovery.resume(task.id, second.executor())
    assert len(second.notes.list()) == notes and second.store.get_task(task.id).status == "completed"


def test_an_unknown_outcome_waits_for_the_person(tmp_path):
    first = App(tmp_path)
    task = first.approved(PLAN)
    first.executor().run(task.id, max_steps=2)
    add = by_ref(first, task)["add_1"]
    first.store.start_step(add.id)  # claimed, and the app stops before its intent was recorded
    second = App(tmp_path)
    (item,) = second.recovery.reconcile()
    assert (item.verdict, item.evidence) == ("unknown", {"reason": "no_intent"})
    assert {i.ref_id: i.category for i in second.recovery.plan(task.id)}["add_1"] == UNKNOWN
    with pytest.raises(TransitionError, match="never retried blindly"):
        second.store.retry_step(add.id)
    second.recovery.resume(task.id, second.executor())
    assert "gym 1h" not in second.calls  # resume leaves it alone
    with pytest.raises(TransitionError, match="Only the person"):
        second.store.person_retry(add.id, "model")
    second.store.person_retry(add.id, "person_ui")  # after looking, the person decides to run it
    second.executor().run(task.id)
    assert sorted(t.title for t in second.todos.list()) == ["call the bank", "groceries 30m", "gym 1h"]


def test_a_look_alike_added_meanwhile_makes_the_outcome_unknown(tmp_path):
    first = App(tmp_path)
    task = first.approved(PLAN)
    crash_run(first, task, "gym 1h", "after")
    first.todos.add("someone else's to-do")  # numbered above the high-water mark too, but another title
    second = App(tmp_path)
    assert second.recovery.reconcile()[0].verdict == "applied"  # the exact title decides, not position alone
    third_dir = tmp_path / "other"
    third_dir.mkdir()
    other = App(third_dir)
    task2 = other.approved(PLAN)
    crash_run(other, task2, "gym 1h", "after")
    other.todos.store_add = None
    import sqlite3
    with sqlite3.connect(third_dir / "todos.db") as conn:  # the same title twice above the mark: cannot tell
        conn.execute("INSERT INTO todos (title, created_at) VALUES ('gym 1h', '2026-11-10T00:00:00+00:00')")
    again = App(third_dir)
    assert again.recovery.reconcile()[0].evidence == {"reason": "several_matches"}


def test_the_idempotency_key_never_changes(tmp_path):
    first = App(tmp_path)
    task = first.approved(PLAN)
    key = by_ref(first, task)["add_2"].idempotency_key
    crash_run(first, task, "groceries 30m", "before")
    assert by_ref(first, task)["add_2"].intent["key"] == key
    second = App(tmp_path)
    second.recovery.reconcile()
    second.recovery.resume(task.id, second.executor())
    step = by_ref(second, task)["add_2"]
    assert step.idempotency_key == key == f"{task.id}:3" and step.intent["key"] == key


def test_after_recovery_nothing_is_left_running_and_every_decision_is_recorded(tmp_path):
    first = App(tmp_path)
    task = first.approved(PLAN)
    crash_run(first, task, "gym 1h", "after")
    second = App(tmp_path)
    second.recovery.reconcile()
    assert second.store.running_steps() == [] and second.store.get_task(task.id).status == "waiting"
    codes = [e["code"] for e in second.store.events(task.id)]
    assert "applied" in codes and "interrupted" in codes  # the decision, and the pause


def test_two_recoveries_at_once_decide_each_step_once(tmp_path):
    first = App(tmp_path)
    task = first.approved(PLAN)
    crash_run(first, task, "gym 1h", "after")
    apps = [App(tmp_path) for _ in range(4)]
    results: list = []
    barrier = threading.Barrier(4)

    def go(app):
        barrier.wait()
        results.extend(app.recovery.reconcile())

    threads = [threading.Thread(target=go, args=(a,)) for a in apps]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 1 and results[0].verdict == "applied"
    assert [t.title for t in apps[0].todos.list()] == ["gym 1h"]


def test_an_interrupted_confirmation_still_waits_after_a_restart(tmp_path):
    first = App(tmp_path)
    first.todos.add("old")
    plan = validate([ProposedStep("d", "tool.delete_todo", {"todo_id": 1})], CTX)
    task = first.store.create_task("Delete one", plan.step_specs())
    first.store.submit(task.id)
    first.executor().run(task.id)
    assert first.store.get_task(task.id).status == "waiting"  # asked, no answer yet: then the app stops
    second = App(tmp_path)
    second.recovery.reconcile()
    assert [i.category for i in second.recovery.plan(task.id)] == [NEEDS_CONFIRMATION]
    second.recovery.resume(task.id, second.executor())
    assert [t.title for t in second.todos.list()] == ["old"] and second.calls == []


def test_a_crashed_delete_is_never_repeated(tmp_path):
    first = App(tmp_path)
    first.todos.add("old")
    first.todos.add("keep")
    plan = validate([ProposedStep("d", "tool.delete_todo", {"todo_id": 1})], CTX)
    task = first.store.create_task("Delete one", plan.step_specs())
    first.store.submit(task.id)
    first.executor().run(task.id)
    first.gate.confirm_step(first.store.steps(task.id)[0].id, "yes")
    first.store.start(task.id)
    crash_run(first, task, "tool.delete_todo", "after")
    second = App(tmp_path)
    assert second.recovery.reconcile()[0].verdict == "applied"
    second.recovery.resume(task.id, second.executor())
    assert [t.title for t in second.todos.list()] == ["keep"] and second.calls == []
    assert [i.category for i in second.recovery.plan(task.id)] == [DONE]


def test_an_interrupted_model_step_is_safe_to_run_again(tmp_path):
    first = App(tmp_path)
    task = first.approved(PLAN)
    crash_run(first, task, "plan.day", "after")
    second = App(tmp_path)
    assert second.recovery.reconcile()[0].evidence == {"reason": "changes_nothing"}
    report = second.recovery.resume(task.id, second.executor())
    assert report.status == "completed" and len(second.todos.list()) == 3
    assert second.store.get_task(task.id).tokens_used == 240  # both plan calls were spent and are counted
