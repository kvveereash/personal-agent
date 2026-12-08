"""G2.8: the task service (task_service.py), offline. The service against real stores
with a stand-in model and research. State transitions, repeated submissions that never duplicate a task, approval,
step confirmation, cancellation, resume, visitor isolation and a session restart. No model, network or real
workspace is used."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_agent import decisions
from personal_agent.notes import NoteStore
from personal_agent.task_runners import ResearchFinding, TaskServices
from personal_agent.task_service import TaskService
from personal_agent.task_store import TaskNotFound, TaskStoreError
from personal_agent.todos import TodoStore

CONDITIONS = frozenset({"web", "memory", "model_routes"})
PLAN = "plan my day: gym 1h, groceries 30m"


def plan_model(request, tasks, available, from_todos):
    decisions.note_usage_counts(40, 10)
    return "\n".join(tasks)


def make(tmp_path: Path, owner="local", app="private") -> TaskService:
    todos, notes = TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes")
    services = TaskServices(todos, notes, plan_model=plan_model,
                            research=lambda q, r: ResearchFinding("Summary.", ("https://e.org/a",), 2))
    service = TaskService(tmp_path, owner, app, CONDITIONS, lambda: services)
    service.todos, service.notes = todos, notes
    return service


# --- the service ---

def test_a_request_becomes_a_task_awaiting_approval_and_runs_after_it(tmp_path):
    svc = make(tmp_path)
    task = svc.start(PLAN, "tok-1")
    assert task.status == "awaiting_confirmation" and svc.run(task.id).stopped == "not_running"
    assert svc.todos.list() == []
    svc.approve(task.id, svc.view(task.id).preview.fingerprint)
    report = svc.run(task.id)
    assert report.status == "completed" and [t.title for t in svc.todos.list()] == ["gym 1h", "groceries 30m"]
    text = svc.report(task.id)
    assert "Status: completed" in text and "Verification: verified" in text and "Add a to-do: gym 1h: done" in text


def test_the_same_submission_never_creates_two_tasks(tmp_path):
    svc = make(tmp_path)
    first = svc.start(PLAN, "tok-same")
    for _ in range(3):  # the page redrawn, or the button clicked again, with the same submission
        assert svc.start(PLAN, "tok-same").id == first.id
    assert len(svc.tasks()) == 1
    assert svc.start(PLAN, "tok-other").id != first.id  # a new submission is a new task


def test_an_unsupported_request_is_left_to_the_chat(tmp_path):
    svc = make(tmp_path)
    assert svc.start("what's the capital of France?", "tok") is None and svc.tasks() == []


def test_reject_cancel_and_the_approval_history(tmp_path):
    svc = make(tmp_path)
    rejected = svc.start(PLAN, "a")
    svc.reject(rejected.id)
    cancelled = svc.start(PLAN, "b")
    svc.cancel(cancelled.id)
    approved = svc.start(PLAN, "c")
    svc.approve(approved.id, svc.view(approved.id).preview.fingerprint)
    assert svc.store.get_task(rejected.id).outcome_code == "rejected"
    assert svc.store.get_task(cancelled.id).status == "cancelled"
    assert [e["code"] for e in svc.view(approved.id).approvals] == ["approved:person_ui"]


def test_a_step_confirmation_from_the_page(tmp_path):
    from personal_agent.task_validation import ProposedStep, ValidationContext, validate
    svc = make(tmp_path)
    svc.todos.add("old")
    plan = validate([ProposedStep("d", "tool.delete_todo", {"todo_id": 1})],
                    ValidationContext("private", conditions=CONDITIONS))
    task = svc.store.create_task("Delete one", plan.step_specs())
    svc.store.submit(task.id)
    svc.run(task.id)
    (step,) = svc.view(task.id).steps
    assert step.status == "awaiting_confirmation" and [t.title for t in svc.todos.list()] == ["old"]
    svc.confirm_step(step.id, True)
    assert svc.run(task.id).status == "completed" and svc.todos.list() == []


def test_running_in_the_background_and_one_run_at_a_time(tmp_path):
    svc = make(tmp_path)
    task = svc.start(PLAN, "bg")
    svc.approve(task.id, svc.view(task.id).preview.fingerprint)
    assert svc.run_in_background(task.id)
    assert svc.wait(20) and svc.store.get_task(task.id).status == "completed"


def test_one_visitor_cannot_see_cancel_or_resume_another_s_task(tmp_path):
    alice, mallory = make(tmp_path, "visitor-a", "hosted"), make(tmp_path, "visitor-b", "hosted")
    task = alice.start(PLAN, "x")
    assert mallory.tasks() == []
    for action in (lambda: mallory.view(task.id), lambda: mallory.cancel(task.id), lambda: mallory.run(task.id),
                   lambda: mallory.report(task.id), lambda: mallory.reject(task.id)):
        with pytest.raises(TaskNotFound):
            action()
    assert alice.store.get_task(task.id).status == "awaiting_confirmation"


def test_a_session_restart_shows_the_same_tasks_and_recovers_once(tmp_path):
    first = make(tmp_path)
    task = first.start(PLAN, "r")
    first.approve(task.id, first.view(task.id).preview.fingerprint)
    first.store.start(task.id)
    plan_step = first.store.steps(task.id)[0]
    first.store.start_step(plan_step.id)  # running when the app stopped
    second = make(tmp_path)
    assert [t.id for t in second.tasks()] == [task.id]
    assert [i.verdict for i in second.recover()] == ["not_applied"] and second.recover() == []
    assert second.run(task.id).status == "completed"


def test_the_service_refuses_before_the_chat_has_started(tmp_path):
    svc = TaskService(tmp_path, "local", "private", CONDITIONS, lambda: None)
    with pytest.raises(TaskStoreError, match="still starting"):
        svc.start(PLAN, "t")
    assert svc.recover() == []
