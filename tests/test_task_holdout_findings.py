"""G2.10a: what the local holdout (benchmarks/results/g2-task-holdout-1) found in the task engine, fixed:
- a delete in a task built from steps was counted verified however the list looked; it is now read back;
- the preview said "Nothing here changes your data" when a step that asks on its own (a delete) does change it.
(The local model's tokens reaching the task budget: test_task_local_usage.py.)"""

from __future__ import annotations

from personal_agent.notes import NoteStore
from personal_agent.task_permissions import PermissionGate, build_preview, render
from personal_agent.task_store import TaskStore
from personal_agent.task_validation import ProposedStep, ValidationContext, validate
from personal_agent.task_verification import verify
from personal_agent.todos import TodoStore

CTX = ValidationContext("private", conditions=frozenset({"web", "memory", "model_routes"}))


def setup(tmp_path, steps, objective="Remove an item"):
    todos, notes, store = TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes"), TaskStore(tmp_path / "t.db")
    for title in ("renew the library card", "book the dentist", "return the drill"):
        todos.add(title)
    plan = validate(steps, CTX)
    assert plan.ok, plan.errors
    task = store.create_task(objective, plan.step_specs())
    return todos, notes, store, store.submit(task.id)


def test_a_delete_is_verified_only_when_the_item_is_gone(tmp_path):
    todos, notes, store, task = setup(tmp_path, [ProposedStep("delete", "tool.delete_todo", {"todo_id": 3})])
    step = store.steps(task.id)[0]
    # the step's record says it succeeded, whatever happened to the list
    with store._tx() as conn:
        conn.execute("UPDATE task_steps SET status = 'succeeded', applied_ref = NULL WHERE id = ?", (step.id,))
    still_there = verify(store, task.id, todos, notes)
    assert still_there.state == "failed_verification"
    assert still_there.checks[0].detail == "read back: #3 is still on the list"
    todos.delete(3)
    gone = verify(store, task.id, todos, notes)
    assert (gone.state, gone.checks[0].detail) == ("verified", "read back: #3 is gone")


def test_a_reconciled_delete_is_read_back_by_its_reference(tmp_path):
    todos, notes, store, task = setup(tmp_path, [ProposedStep("delete", "tool.delete_todo", {"todo_id": 2})])
    step = store.steps(task.id)[0]
    with store._tx() as conn:
        conn.execute("UPDATE task_steps SET status = 'succeeded', applied_ref = 'todo:2' WHERE id = ?", (step.id,))
    assert verify(store, task.id, todos, notes).state == "failed_verification"  # #2 is still there
    todos.delete(2)
    assert verify(store, task.id, todos, notes).state == "verified"


def test_an_add_is_still_read_back(tmp_path):
    todos, notes, store, task = setup(tmp_path, [ProposedStep("add", "tool.add_todo", {"title": "oil the gate"})])
    step = store.steps(task.id)[0]
    with store._tx() as conn:
        conn.execute("UPDATE task_steps SET status = 'succeeded', applied_ref = 'todo:9' WHERE id = ?", (step.id,))
    assert verify(store, task.id, todos, notes).state == "failed_verification"  # no #9


def test_the_preview_never_says_nothing_changes_when_a_step_deletes(tmp_path):
    todos, notes, store, task = setup(tmp_path, [ProposedStep("list", "tool.list_todos"),
                                                 ProposedStep("delete", "tool.delete_todo", {"todo_id": 3}, ("list",))])
    text = render(build_preview(store, task.id, True))
    assert "Nothing here changes your data" not in text
    assert "Only the steps that ask you on their own change your data." in text
    assert "These steps will still ask you on their own: Delete todo." in text


def test_a_read_only_preview_still_says_nothing_changes(tmp_path):
    todos, notes, store, task = setup(tmp_path, [ProposedStep("list", "tool.list_todos")])
    assert 'Nothing here changes your data. Reply "approve"' in render(build_preview(store, task.id, True))
    assert PermissionGate(store) is not None
