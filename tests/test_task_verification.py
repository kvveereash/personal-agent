"""G2.7: task-level verification (task_verification.py), offline. Fully verified tasks, missing outputs, wrong saved
content, partial outcomes, unverifiable outcomes, conflicting tool results and model claims that the stores do not
bear out. A task is completed only when its outcome is verified."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from personal_agent import decisions
from personal_agent.decomposition import decompose
from personal_agent.notes import NoteStore
from personal_agent.task_executor import Executor
from personal_agent.task_permissions import PermissionGate
from personal_agent.task_runners import ResearchFinding, StepOutcome, TaskServices, run_step
from personal_agent.task_store import TaskStore
from personal_agent.task_validation import ValidationContext
from personal_agent.task_verification import FAILED, PARTIAL, UNVERIFIABLE, VERIFIED, verify
from personal_agent.todos import TodoStore

CTX = ValidationContext("private", conditions=frozenset({"web", "memory", "model_routes"}))
PLAN = "plan my day: gym 1h, groceries 30m, call the bank"
RESEARCH = "research the best AI agent frameworks and save the findings in my notes"


def honest_plan(request, tasks, available, from_todos):
    decisions.note_usage_counts(50, 10)
    return "\n".join(f"- {t}" for t in tasks)


@pytest.fixture()
def env(tmp_path):
    todos, notes = TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes")
    store = TaskStore(tmp_path / "tasks.db")
    services = TaskServices(todos, notes, plan_model=honest_plan,
                            research=lambda q, r: ResearchFinding("Summary from the page.", ("https://e.org/a",), 2))
    return SimpleNamespace(path=tmp_path, todos=todos, notes=notes, store=store, services=services,
                           gate=PermissionGate(store))


def run(env, request, runner=run_step):
    task = env.gate.create(decompose(request, CTX, [t.title for t in env.todos.list()], env.notes.list()))
    env.gate.approve(task.id, env.store.plan_fingerprint(task.id))
    Executor(env.store, env.services, CTX, sleep=lambda s: None, runner=runner).run(task.id)
    return env.store.get_task(task.id)


def names(result):
    return {c.name: c.passed for c in result.checks}


# --- fully verified ---

def test_a_plan_and_add_task_is_verified_and_completed(env):
    task = run(env, PLAN)
    assert (task.status, task.verification) == ("completed", VERIFIED)
    checks = task.verification_detail["checks"]
    assert [c[0] for c in checks] == ["the plan names every task", 'to-do "gym 1h" added', 'to-do "groceries 30m" '
                                      'added', 'to-do "call the bank" added']
    assert all(c[1] is True for c in checks)


def test_a_research_and_save_task_is_verified_from_the_note_itself(env):
    task = run(env, RESEARCH)
    assert (task.status, task.verification) == ("completed", VERIFIED)
    assert task.verification_detail["checks"][-1][2] == "it holds exactly the research summary"


# --- missing, wrong, partial ---

def test_a_missing_to_do_is_found(env):
    task = run(env, PLAN)
    env.todos.delete(2)  # gone after the task said it added it
    result = verify(env.store, task.id, env.todos, env.notes)
    assert result.state == PARTIAL and names(result)['to-do "groceries 30m" added'] is False
    assert any("not in the list" in m for m in result.missing)


def test_wrong_saved_content_is_found(env):
    task = run(env, RESEARCH)
    (stem,) = env.notes.list()
    (env.notes.notes_dir / f"{stem}.md").write_text("something else entirely", encoding="utf-8")
    result = verify(env.store, task.id, env.todos, env.notes)
    assert result.state == PARTIAL and "does not hold the research summary" in result.missing[0]


def test_a_partial_outcome_is_partially_completed(env):
    refused = StepOutcome(False, effect="none", error_class="tool_rejected", error_code="todo_refused")

    def runner(capability, args, services, request, confirmed):
        if args.get("title") == "groceries 30m":
            return refused
        return run_step(capability, args, services, request, confirmed)

    task = run(env, PLAN, runner)
    assert task.status == "partially_completed"
    assert names(verify(env.store, task.id, env.todos, env.notes))['to-do "groceries 30m" added'] is False


def test_nothing_as_expected_fails_verification(env):
    task = run(env, RESEARCH)
    for stem in env.notes.list():
        (env.notes.notes_dir / f"{stem}.md").unlink()
    with sqlite3.connect(env.path / "tasks.db") as conn:
        conn.execute("UPDATE task_steps SET result = '{\"summary\": \"x\", \"sources\": []}' WHERE task_id = ? AND "
                     "capability = 'research.answer'", (task.id,))
    assert verify(env.store, task.id, env.todos, env.notes).state == FAILED


# --- unverifiable and conflicting ---

def test_an_outcome_with_no_check_is_unverifiable(env):
    task = run(env, PLAN)
    with sqlite3.connect(env.path / "tasks.db") as conn:
        conn.execute("UPDATE tasks SET template = 'book_a_flight' WHERE id = ?", (task.id,))
    result = verify(env.store, task.id, env.todos, env.notes)
    assert result.state == UNVERIFIABLE and result.checks[0].passed is None


def test_an_unreadable_store_is_unverifiable_never_verified(env):
    task = run(env, PLAN)

    class Broken:
        def list(self, include_done=False):
            raise OSError("disk gone")

    result = verify(env.store, task.id, Broken(), env.notes)
    assert result.state in (UNVERIFIABLE, PARTIAL) and result.state != VERIFIED
    assert any(c.passed is None for c in result.checks)


def test_a_conflicting_tool_result_is_caught(env):
    task = run(env, PLAN)
    with sqlite3.connect(env.path / "todos.db") as conn:
        conn.execute("UPDATE todos SET title = 'something else' WHERE id = 1")  # #1 no longer what was added
    result = verify(env.store, task.id, env.todos, env.notes)
    assert names(result)['to-do "gym 1h" added'] is False and "another title" in result.missing[0]


def test_a_duplicate_is_caught(env):
    task = run(env, PLAN)
    with sqlite3.connect(env.path / "todos.db") as conn:
        conn.execute("INSERT INTO todos (title, created_at) VALUES ('gym 1h', '2026-11-10T00:00:00+00:00')")
    assert names(verify(env.store, task.id, env.todos, env.notes))['to-do "gym 1h" added'] is False


# --- model claims ---

def test_a_plan_that_claims_the_to_dos_were_added_proves_nothing(env):
    def boasting(request, tasks, available, from_todos):
        return "Done! I added gym, groceries and the bank call to your to-do list."

    def no_adds(capability, args, services, request, confirmed):
        if capability == "todos.add":
            return StepOutcome(False, effect="none", error_class="tool_rejected", error_code="todo_refused")
        return run_step(capability, args, services, request, confirmed)

    env.services.plan_model = boasting
    task = run(env, PLAN, no_adds)
    result = verify(env.store, task.id, env.todos, env.notes)
    assert env.todos.list() == [] and result.state != VERIFIED
    assert all(passed is False for name, passed in names(result).items() if name.startswith("to-do"))
    assert task.status == "partially_completed"


def test_a_plan_that_leaves_a_task_out_is_not_verified(env):
    env.services.plan_model = lambda request, tasks, available, from_todos: "- gym 1h\n- groceries 30m"
    task = run(env, PLAN)
    plan = env.store.steps(task.id)[0].result["plan"]
    assert "call the bank" in plan  # the planner's own check (check_plan) put the left-out task back, with a note
    assert task.verification == VERIFIED
    with sqlite3.connect(env.path / "tasks.db") as conn:  # a stored plan that really leaves one out
        conn.execute("UPDATE task_steps SET result = json_set(result, '$.plan', '- gym 1h') WHERE task_id = ? AND "
                     "capability = 'plan.day'", (task.id,))
    result = verify(env.store, task.id, env.todos, env.notes)
    assert names(result)["the plan names every task"] is False and result.state == PARTIAL


def test_a_research_summary_that_claims_a_save_is_not_a_save(env):
    env.services.research = lambda q, r: ResearchFinding("Saved this to your notes already.", ("https://e.org",), 1)

    def no_note(capability, args, services, request, confirmed):
        if capability == "tool.create_note":
            return StepOutcome(False, effect="none", error_class="tool_rejected", error_code="note_refused")
        return run_step(capability, args, services, request, confirmed)

    task = run(env, RESEARCH, no_note)
    assert env.notes.list() == [] and task.status == "partially_completed"
    assert verify(env.store, task.id, env.todos, env.notes).state == PARTIAL


def test_records_carry_the_state_not_the_detail(env):
    task = run(env, PLAN)
    summary = env.store.summary(task.id)
    assert "gym" not in repr(summary) and "groceries" not in repr(summary)
    assert env.store.get_task(task.id).verification == VERIFIED
