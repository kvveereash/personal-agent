"""G2.4: the permission preview and approval (task_permissions.py, task_store schema v2), offline. The preview of
both templates, approval by the person only, strict answers, rejection, cancellation, change requests, a plan changed
after approval, downgrade attempts, step-level confirmation, missing and lapsed approvals, interruptions, the v1 to v2
migration, and content-free records. Nothing runs a tool or calls a model."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from personal_agent import task_store as ts
from personal_agent.decomposition import decompose
from personal_agent.task_permissions import (PermissionGate, build_preview, parse_answer, parse_step_answer,
                                             render)
from personal_agent.task_store import TaskStore, TaskStoreError, TransitionError
from personal_agent.task_validation import ProposedStep, ValidationContext, validate

CONDITIONS = frozenset({"web", "memory", "model_routes"})
PRIVATE = ValidationContext("private", conditions=CONDITIONS)
PLAN = "plan my day: gym 1h, groceries 30m"
RESEARCH = "research the best AI agent frameworks and save the findings in my notes"


class Clock:
    def __init__(self):
        self.now = datetime(2026, 11, 10, 9, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


@pytest.fixture()
def clock():
    return Clock()


@pytest.fixture()
def store(tmp_path, clock):
    return TaskStore(tmp_path / "tasks.db", owner="local", clock=clock)


@pytest.fixture()
def gate(store):
    return PermissionGate(store)


def plan_task(gate):
    return gate.create(decompose(PLAN, PRIVATE))


# --- the preview ---

def test_the_plan_preview_shows_every_step_in_order(store, gate):
    task = plan_task(gate)
    assert task.status == "awaiting_confirmation" and task.template == "plan_and_add"
    preview = build_preview(store, task.id)
    assert [s.ref_id for s in preview.steps] == ["plan", "check_list", "add_1", "add_2"]
    plan, check, add1, _ = preview.steps
    assert (plan.writes, plan.web, plan.confirm, plan.side_effects) == ("nothing", False, "none", "none")
    assert plan.reads == "the tasks named in your request" and plan.external == "none (stays on this computer)"
    assert check.reads == "your to-do list" and check.writes == "nothing"
    assert add1.writes == "adds one to-do" and add1.confirm == "task" and add1.depends_on == ("Plan the tasks",
                                                                                             "Read the to-do list")
    assert add1.side_effects == "adds one to-do once you approve" and "gym 1h" in add1.name
    assert preview.needs_task_approval and preview.asks_separately == ()
    text = render(preview)
    for part in ("1. **Plan the tasks**", "Reads: your to-do list", "covered by your approval", 'Reply "approve"'):
        assert part in text


def test_the_research_preview_shows_the_web_and_what_leaves_the_computer(store, gate):
    task = gate.create(decompose(RESEARCH, PRIVATE))
    research, save = build_preview(store, task.id).steps
    assert research.web and "never your own data" in research.external and research.writes == "nothing"
    assert save.writes == "creates a new note (never overwrites one)" and not save.web
    hosted = build_preview(store, task.id, model_is_local=False).steps[0]
    assert "hosted model" in hosted.external  # the hosted app's model is not on this computer


def test_a_hosted_plan_that_code_builds_is_not_said_to_reach_the_model(store, gate):
    # every task has a duration, so run_plan builds the plan itself and asks no model
    timed = gate.create(decompose("plan my day: gym 1h, groceries 30 minutes", PRIVATE))
    steps = build_preview(store, timed.id, model_is_local=False).steps
    assert {s.external for s in steps} == {"none (done by the app's own code)"}
    untimed = gate.create(decompose("plan my day: gym, write the report", PRIVATE))
    assert "hosted model" in build_preview(store, untimed.id, model_is_local=False).steps[0].external


def test_a_read_only_task_needs_no_approval(store, gate):
    plan = validate([ProposedStep("list", "todos.list", {"action": "list"})], PRIVATE)
    from personal_agent.decomposition import Draft
    draft = Draft("custom", "Show my list", (), plan)
    with pytest.raises(KeyError):
        gate.create(draft)  # a draft must carry its step descriptions
    task = store.create_task("Show my list", plan.step_specs())
    assert store.submit(task.id).status == "ready"
    assert not build_preview(store, task.id).needs_task_approval


# --- answers ---

@pytest.mark.parametrize("text,action", [
    ("approve", "approve"), ("Approve.", "approve"), ("yes, approve", "approve"), ("APPROVE THE PLAN!", "approve"),
    ("reject", "reject"), ("no", "reject"), ("cancel", "cancel"), ("stop the task", "cancel"),
    ("change it to tomorrow", "change"), ("also add laundry", "change"), ("instead save it as to-dos", "change"),
    ("ok", None), ("sure", None), ("sounds good", None), ("approve?", None), ("yes", None), ("yes please", None),
    ("I don't know", None), ("approve it later maybe", None), ("", None), (None, None), (1, None),
])
def test_only_an_exact_phrase_counts(text, action):
    assert parse_answer(text) == action


def test_the_person_approves_with_the_plan_they_saw(store, gate):
    task = plan_task(gate)
    shown = build_preview(store, task.id).fingerprint
    response = gate.respond(task.id, "approve", shown)
    assert response.action == "approved" and response.task.status == "ready"
    assert response.task.approval_source == "person_typed" and response.task.approval_fingerprint == shown
    assert response.task.approval_expires_at


def test_an_unclear_answer_changes_nothing(store, gate):
    task = plan_task(gate)
    shown = store.plan_fingerprint(task.id)
    for text in ("ok", "sounds good", "approve?", "go"):
        response = gate.respond(task.id, text, shown)
        assert response.action == "unclear" and response.task.status == "awaiting_confirmation"
    assert store.get_task(task.id).approved_at is None


def test_a_model_or_anything_else_cannot_approve(store, gate):
    task = plan_task(gate)
    shown = store.plan_fingerprint(task.id)
    for source in ("model", "agent", "auto", "system"):
        with pytest.raises(TransitionError, match="Only the person"):
            gate.respond(task.id, "approve", shown, source=source)
        with pytest.raises(TransitionError, match="Only the person"):
            store.approve(task.id, shown, source=source)
    assert store.get_task(task.id).status == "awaiting_confirmation"


def test_rejection_and_cancellation_end_the_task_before_anything_runs(store, gate):
    rejected = plan_task(gate)
    r = gate.respond(rejected.id, "reject", store.plan_fingerprint(rejected.id))
    assert (r.action, r.task.status, r.task.outcome_code) == ("rejected", "cancelled", "rejected")
    assert {s.status for s in store.steps(rejected.id)} == {"cancelled"}
    assert all(s.attempts == 0 for s in store.steps(rejected.id))
    cancelled = plan_task(gate)
    c = gate.respond(cancelled.id, "cancel", store.plan_fingerprint(cancelled.id))
    assert (c.action, c.task.status, c.task.outcome_code) == ("cancelled", "cancelled", "cancelled")


def test_asking_for_changes_supersedes_the_plan_and_needs_a_new_preview(store, gate):
    task = plan_task(gate)
    r = gate.respond(task.id, "also add laundry 1h", store.plan_fingerprint(task.id))
    assert (r.action, r.task.status, r.task.outcome_code) == ("change_requested", "cancelled", "superseded")
    new = gate.create(decompose("plan my day: gym 1h, groceries 30m, laundry 1h", PRIVATE))
    assert new.id != task.id and new.status == "awaiting_confirmation"
    assert new.plan_fingerprint != store.get_task(task.id).plan_fingerprint


# --- a plan that changes after it was shown or approved ---

def test_approving_a_plan_that_changed_since_it_was_shown_is_refused(tmp_path, store, gate):
    task = plan_task(gate)
    shown = store.plan_fingerprint(task.id)
    with sqlite3.connect(tmp_path / "tasks.db") as conn:  # e.g. a bug, or an edit, after the preview
        conn.execute("UPDATE task_steps SET arguments = '{\"action\": \"add\", \"title\": \"wire money\"}' "
                     "WHERE task_id = ? AND position = 2", (task.id,))
    with pytest.raises(TransitionError, match="changed since it was shown"):
        gate.respond(task.id, "approve", shown)
    assert store.get_task(task.id).status == "awaiting_confirmation"


def test_a_plan_changed_after_approval_never_runs(tmp_path, store, gate):
    task = plan_task(gate)
    gate.respond(task.id, "approve", store.plan_fingerprint(task.id))
    with sqlite3.connect(tmp_path / "tasks.db") as conn:
        conn.execute("UPDATE task_steps SET confirm = 'none' WHERE task_id = ? AND position = 3", (task.id,))
    with pytest.raises(TransitionError, match="changed since it was approved"):
        store.start(task.id)
    assert store.get_task(task.id).status == "ready"


def test_a_change_between_start_and_a_step_is_caught_too(tmp_path, store, gate):
    task = plan_task(gate)
    gate.respond(task.id, "approve", store.plan_fingerprint(task.id))
    store.start(task.id)
    with sqlite3.connect(tmp_path / "tasks.db") as conn:
        conn.execute("UPDATE task_steps SET arguments = '{\"text\": \"something else\"}' WHERE task_id = ? AND "
                     "position = 0", (task.id,))
    with pytest.raises(TransitionError, match="changed since it was approved"):
        store.start_step(store.steps(task.id)[0].id)


def test_a_confirmation_downgrade_can_never_be_stored(gate):
    bad = validate([ProposedStep("d", "tool.delete_todo", {"todo_id": 3}, (), "task")], PRIVATE)
    assert not bad.ok
    from personal_agent.decomposition import Draft
    with pytest.raises(TaskStoreError, match="did not pass validation"):
        gate.create(Draft("custom", "Delete #3", (), bad))


# --- step-level confirmation ---

def test_a_step_that_asks_on_its_own_still_asks_after_the_task_is_approved(store, gate):
    plan = validate([ProposedStep("list", "tool.list_todos"),
                     ProposedStep("add", "tool.add_todo", {"title": "milk"}, ("list",)),
                     ProposedStep("delete", "tool.delete_todo", {"todo_id": 3}, ("list",))], PRIVATE)
    task = store.create_task("Tidy up", plan.step_specs())
    store.submit(task.id)
    preview = build_preview(store, task.id)
    assert preview.asks_separately == ("Delete todo",) or preview.asks_separately[0].startswith("Delete")
    assert "cannot be undone" in preview.steps[2].side_effects
    gate.respond(task.id, "approve", preview.fingerprint)
    store.start(task.id)
    listed, add, delete = store.steps(task.id)
    store.start_step(listed.id)
    store.succeed_step(listed.id, {"listed": 1}, effect="none")
    with pytest.raises(TransitionError, match="not been approved"):
        store.start_step(delete.id)
    store.ask_step_confirmation(delete.id)
    assert gate.confirm_step(delete.id, "hmm, maybe") is None  # unclear: still waiting
    assert store.get_step(delete.id).status == "awaiting_confirmation"
    assert gate.confirm_step(delete.id, "yes") == "approved"
    store.start(task.id)
    assert store.start_step(delete.id).status == "running"


@pytest.mark.parametrize("text,outcome", [("yes", "approved"), ("confirm", "approved"), ("no", "declined"),
                                          ("skip", "declined"), ("perhaps", None), ("yes?", None)])
def test_step_answers_are_strict_too(text, outcome):
    assert parse_step_answer(text) == outcome


def test_a_model_cannot_confirm_a_step(store, gate):
    plan = validate([ProposedStep("delete", "tool.delete_todo", {"todo_id": 3})], PRIVATE)
    task = store.create_task("Delete one", plan.step_specs())
    store.submit(task.id)
    store.start(task.id)
    (step,) = store.steps(task.id)
    store.ask_step_confirmation(step.id)
    with pytest.raises(TransitionError):
        gate.confirm_step(step.id, "yes", source="model")
    assert store.get_step(step.id).confirmation is None


# --- missing, lapsed and interrupted approvals ---

def test_nothing_starts_without_the_approval(store, gate):
    task = plan_task(gate)
    with pytest.raises(TransitionError):
        store.start(task.id)
    with pytest.raises(TransitionError):
        store.start_step(store.steps(task.id)[0].id)


def test_an_approval_lapses_if_the_task_does_not_start_in_time(store, gate, clock):
    task = plan_task(gate)
    gate.respond(task.id, "approve", store.plan_fingerprint(task.id))
    clock.now += timedelta(seconds=gate.ttl_s + 1)
    with pytest.raises(TransitionError, match="lapsed"):
        store.start(task.id)
    lapsed = store.get_task(task.id)
    assert lapsed.status == "awaiting_confirmation" and lapsed.approved_at is None
    gate.respond(task.id, "approve", store.plan_fingerprint(task.id))  # asked again, approved again
    assert store.start(task.id).status == "running"


def test_a_restart_never_turns_waiting_into_approval(tmp_path, clock):
    first = TaskStore(tmp_path / "tasks.db", clock=clock)
    task = PermissionGate(first).create(decompose(PLAN, PRIVATE))
    second = TaskStore(tmp_path / "tasks.db", clock=clock)
    second.recover_interrupted()
    assert second.get_task(task.id).status == "awaiting_confirmation" and second.get_task(task.id).approved_at is None


def test_an_interrupted_step_confirmation_declines_it(store, gate):
    plan = validate([ProposedStep("delete", "tool.delete_todo", {"todo_id": 3})], PRIVATE)
    task = store.create_task("Delete one", plan.step_specs())
    store.submit(task.id)
    store.start(task.id)
    (step,) = store.steps(task.id)
    store.ask_step_confirmation(step.id)
    skipped = store.record_confirmation(step.id, "interrupted")
    assert (skipped.status, skipped.effect, skipped.attempts) == ("skipped", "none", 0)


# --- migration and records ---

def test_a_version_1_file_is_upgraded_in_place(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path, isolation_level=None) as conn:
        for statement in ts.MIGRATIONS[1].split(";"):
            if statement.strip():
                conn.execute(statement)
        conn.execute("PRAGMA user_version = 1")
        conn.execute("INSERT INTO tasks (id, owner, objective, plan_source, status, max_steps, max_attempts_per_step,"
                     " max_total_attempts, created_at, updated_at) VALUES ('t1', 'local', 'old task', 'code', "
                     "'completed', 5, 3, 10, '2026-11-01T00:00:00+00:00', '2026-11-01T00:00:00+00:00')")
    store = TaskStore(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
    old = store.get_task("t1")
    assert (old.objective, old.status, old.template, old.plan_fingerprint, old.verification) == \
        ("old task", "completed", None, None, None)


def test_approval_records_and_events_hold_no_content(store, gate):
    secret = "plan my day: see Dr Mensah about the biopsy 1h, pay 4417 rent 30m"
    task = gate.create(decompose(secret, PRIVATE))
    gate.respond(task.id, "approve", store.plan_fingerprint(task.id))
    record = repr(gate.record(task.id)) + repr(store.events(task.id)) + repr(store.summary(task.id))
    for part in ("Mensah", "biopsy", "4417", "rent"):
        assert part not in record
    assert "approved:person_typed" in gate.record(task.id)["events"]
