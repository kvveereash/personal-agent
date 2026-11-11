"""G2.1: the task store (task_store.py), offline. Tasks and steps in SQLite with the G2.0 state machine enforced by
code: migrations, dependencies, confirmations, cancellation, restart and recovery, duplicate-run prevention, the retry
floor, partial completion, budgets, owner isolation and content-free records. No model, tool or network is used."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from personal_agent import task_store as ts
from personal_agent.task_store import (BudgetExhausted, StepSpec, TaskLimits, TaskNotFound, TaskStore,
                                       TaskStoreError, TransitionError)

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self):
        self.now = datetime(2026, 11, 10, 9, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture()
def clock() -> Clock:
    return Clock()


@pytest.fixture()
def store(tmp_path, clock) -> TaskStore:
    return TaskStore(tmp_path / "tasks.db", owner="local", clock=clock)


def chain(store: TaskStore, n: int = 3, confirm: str = "none", limits: TaskLimits = TaskLimits(), **kw):
    """n steps, each depending on the one before."""
    specs = [StepSpec(f"step {i}", "tool.add_todo", {"title": f"item {i}"},
                      depends_on=(i - 1,) if i else (), confirm=confirm, **kw) for i in range(n)]
    return store.create_task("Do three things in order", specs, limits)


def running(store: TaskStore, task) -> list:
    task = store.submit(task.id)
    if task.status == "awaiting_confirmation":
        store.approve(task.id)
    store.start(task.id)
    return store.steps(task.id)


def run_ok(store, step, result=None, effect="applied"):
    store.start_step(step.id)
    return store.succeed_step(step.id, result or {"saved": f"done {step.position}"}, effect)


# --- schema and migrations ---

def test_a_new_file_gets_the_current_schema_and_reopening_changes_nothing(tmp_path, store):
    with sqlite3.connect(tmp_path / "tasks.db") as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == ts.SCHEMA_VERSION == 3
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"tasks", "task_steps", "task_step_deps", "task_events"} <= tables
    task = chain(store)
    again = TaskStore(tmp_path / "tasks.db", owner="local")
    assert again.get_task(task.id).objective == "Do three things in order"


def test_a_newer_or_damaged_file_is_refused_not_overwritten(tmp_path):
    newer = tmp_path / "newer.db"
    with sqlite3.connect(newer) as conn:
        conn.execute("PRAGMA user_version = 9")
    with pytest.raises(TaskStoreError, match="newer than this code"):
        TaskStore(newer)
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"this is not a database" * 100)
    with pytest.raises(TaskStoreError, match="damaged"):
        TaskStore(junk)
    assert junk.read_bytes().startswith(b"this is not a database")


def test_a_failed_migration_leaves_no_half_schema(tmp_path, monkeypatch):
    monkeypatch.setitem(ts.MIGRATIONS, 1, ts._SCHEMA_V1 + "; CREATE TABLE broken (x NOT VALID SQL")
    with pytest.raises(TaskStoreError):
        TaskStore(tmp_path / "half.db")
    with sqlite3.connect(tmp_path / "half.db") as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
        assert not conn.execute("SELECT name FROM sqlite_master WHERE name = 'tasks'").fetchall()


def test_the_database_itself_refuses_impossible_values(tmp_path, store):
    task = chain(store)
    with sqlite3.connect(tmp_path / "tasks.db") as conn:
        for sql in ("UPDATE tasks SET status = 'finished'", "UPDATE task_steps SET status = 'done'",
                    "UPDATE task_steps SET effect = 'maybe'", "UPDATE task_steps SET confirm = 'later'",
                    "UPDATE task_steps SET idempotent = 2", "UPDATE tasks SET tokens_used = -1"):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql)
    assert store.get_task(task.id).status == "draft"


# --- creating tasks ---

@pytest.mark.parametrize("specs,message", [
    ([], "at least one step"),
    ([StepSpec("a", "x", depends_on=(0,))], "only on earlier steps"),
    ([StepSpec("a", "x"), StepSpec("b", "x", depends_on=(1,))], "only on earlier steps"),
    ([StepSpec("a", "x"), StepSpec("b", "x", depends_on=(0, 0))], "twice"),
    ([StepSpec("a", "x"), StepSpec("b", "x", depends_on=(True,))], "only on earlier steps"),
    ([StepSpec("a", "x", confirm="maybe")], "unknown confirmation"),
    ([StepSpec("a", "x", arguments={"when": datetime(2026, 1, 1)})], "cannot be stored as JSON"),
    ([StepSpec("a", "x", arguments=["not", "a", "dict"])], "must be an object"),
    ([StepSpec("", "x")], "step description is empty"),
    ([StepSpec("a", "")], "capability is empty"),
    ([StepSpec("a", "x", max_attempts=9)], "max_attempts must be 1 to 3"),
    ([StepSpec("a", "x")] * 21, "its limit is 20"),
])
def test_invalid_tasks_are_refused_before_anything_is_stored(store, specs, message):
    with pytest.raises(TaskStoreError, match=message):
        store.create_task("Objective", specs)
    assert store.list_tasks() == []


def test_objective_and_limits_are_checked(store):
    with pytest.raises(TaskStoreError, match="too long"):
        store.create_task("x" * 2001, [StepSpec("a", "x")])
    for limits in (TaskLimits(max_steps=0), TaskLimits(max_attempts_per_step=11), TaskLimits(token_ceiling=-1),
                   TaskLimits(time_limit_s=0), TaskLimits(max_total_attempts=0)):
        with pytest.raises(TaskStoreError):
            store.create_task("Objective", [StepSpec("a", "x")], limits)
    with pytest.raises(TaskStoreError, match="plan source"):
        store.create_task("Objective", [StepSpec("a", "x")], plan_source="guess")


def test_ids_and_idempotency_keys_are_unique_and_stable(store):
    a, b = chain(store), chain(store)
    keys = [s.idempotency_key for t in (a, b) for s in store.steps(t.id)]
    assert len(set(keys)) == 6 and all(k.startswith((a.id, b.id)) for k in keys)
    assert [s.idempotency_key for s in store.steps(a.id)] == [f"{a.id}:{i}" for i in range(3)]


# --- successful multi-step execution and dependencies ---

def test_a_chain_runs_in_order_and_completes(store):
    task = chain(store)
    steps = running(store, task)
    assert [s.status for s in steps] == ["ready", "pending", "pending"]
    for i in range(3):
        step = store.steps(task.id)[i]
        assert step.status == "ready"
        done = run_ok(store, step)
        assert done.status == "succeeded" and done.result == {"saved": f"done {i}"} and done.attempts == 1
    final = store.settle(task.id, verification="verified")
    assert final.status == "completed" and final.outcome_code == "completed" and final.finished_at
    assert final.attempts_used == 3


def test_a_step_never_starts_before_its_prerequisites_succeed(store):
    task = chain(store)
    first, second, third = running(store, task)
    for step in (second, third):
        with pytest.raises(TransitionError):
            store.start_step(step.id)
    store.start_step(first.id)
    with pytest.raises(TransitionError):
        store.start_step(second.id)  # the prerequisite is running, not succeeded
    store.succeed_step(first.id, {"ok": True})
    assert store.get_step(second.id).status == "ready" and store.get_step(third.id).status == "pending"


def test_a_diamond_waits_for_both_branches(store):
    specs = [StepSpec("root", "x"), StepSpec("left", "x", depends_on=(0,)), StepSpec("right", "x", depends_on=(0,)),
             StepSpec("join", "x", depends_on=(1, 2))]
    task = store.create_task("Diamond", specs)
    root, left, right, join = running(store, task)
    run_ok(store, root)
    run_ok(store, left)
    assert store.get_step(join.id).status == "pending"
    with pytest.raises(TransitionError):
        store.start_step(join.id)
    run_ok(store, right)
    assert store.get_step(join.id).status == "ready"
    assert store.get_step(join.id).depends_on == (left.id, right.id)


def test_steps_only_run_in_a_running_task(store):
    task = chain(store, 1)
    with pytest.raises(TransitionError, match="draft"):
        store.start_step(store.steps(task.id)[0].id)
    store.submit(task.id)
    with pytest.raises(TransitionError, match="ready, not running"):
        store.start_step(store.steps(task.id)[0].id)


# --- failed intermediate steps and partial completion ---

def test_a_failed_middle_step_skips_what_depends_on_it_and_settles_as_partial(store):
    specs = [StepSpec("first", "x"), StepSpec("second", "x", depends_on=(0,)), StepSpec("third", "x", depends_on=(1,)),
             StepSpec("independent", "x")]
    task = store.create_task("Partly works", specs)
    first, second, third, independent = running(store, task)
    run_ok(store, first)
    store.start_step(second.id)
    store.fail_step(second.id, "tool_rejected", "none", "title_too_long")
    assert store.settle(task.id).status == "running"  # the failed step may still be retried or given up
    store.give_up_step(second.id)
    assert store.get_step(third.id).status == "skipped" and store.get_step(third.id).error_class == "dependency_failed"
    assert store.settle(task.id).status == "running"  # the independent step can still run
    run_ok(store, independent)
    final = store.settle(task.id)
    assert final.status == "partially_completed"
    summary = store.summary(task.id)
    assert summary["step_status"] == {"succeeded": 2, "skipped": 2}
    assert summary["errors"] == ["tool_rejected", "dependency_failed"]


def test_a_task_where_nothing_succeeded_fails(store):
    task = chain(store, 2)
    first, _ = running(store, task)
    store.start_step(first.id)
    store.fail_step(first.id, "model_failure", "none")
    store.give_up_step(first.id)
    assert store.settle(task.id).status == "failed"


def test_a_task_is_never_settled_under_a_running_step(store):
    task = chain(store, 1)
    (step,) = running(store, task)
    store.start_step(step.id)
    assert store.settle(task.id).status == "running"
    store.succeed_step(step.id, {"ok": 1})
    assert store.settle(task.id, verification="verified").status == "completed"


def test_terminal_tasks_and_final_steps_never_move_again(store):
    task = chain(store, 1)
    (step,) = running(store, task)
    run_ok(store, step)
    store.settle(task.id, verification="verified")
    for action in (lambda: store.start(task.id), lambda: store.cancel(task.id), lambda: store.approve(task.id),
                   lambda: store.start_step(step.id), lambda: store.retry_step(step.id),
                   lambda: store.fail_step(step.id, "timeout", "none"), lambda: store.give_up_step(step.id)):
        with pytest.raises(TransitionError):
            action()
    assert ts.TERMINAL_TASK.isdisjoint(ts.TASK_TRANSITIONS)
    assert ts.FINAL_STEP.isdisjoint(ts.STEP_TRANSITIONS)
    assert ts.STEP_TRANSITIONS["running"] == {"succeeded", "failed"}  # never cancelled or skipped mid-run


# --- confirmation ---

def test_task_level_changes_need_the_task_approval_first(store):
    task = chain(store, 2, confirm="task")
    assert store.submit(task.id).status == "awaiting_confirmation"
    with pytest.raises(TransitionError):
        store.start(task.id)
    approved = store.approve(task.id)
    assert approved.status == "ready" and approved.approved_at
    with pytest.raises(TransitionError):
        store.approve(task.id)  # only once, and only from awaiting_confirmation
    store.start(task.id)
    run_ok(store, store.steps(task.id)[0])


def test_a_step_that_asks_on_its_own_waits_for_its_own_yes(store):
    specs = [StepSpec("read", "tool.list_todos"), StepSpec("delete", "tool.delete_todo", {"todo_id": 3},
                                                            depends_on=(0,), confirm="step")]
    task = store.create_task("Tidy up", specs)
    read, delete = running(store, task)
    run_ok(store, read, effect="none")
    with pytest.raises(TransitionError, match="not been approved"):
        store.start_step(delete.id)
    store.ask_step_confirmation(delete.id)
    assert store.get_task(task.id).status == "waiting"
    with pytest.raises(TransitionError):
        store.start_step(delete.id)  # the task is waiting, and the step is not approved yet
    store.record_confirmation(delete.id, "approved")
    store.start(task.id)
    run_ok(store, store.get_step(delete.id))
    assert store.settle(task.id, verification="verified").status == "completed"


@pytest.mark.parametrize("outcome", ["declined", "timed_out", "interrupted"])
def test_a_declined_timed_out_or_interrupted_confirmation_changes_nothing(store, outcome):
    specs = [StepSpec("delete", "tool.delete_todo", confirm="step"), StepSpec("report", "x", depends_on=(0,)),
             StepSpec("other", "x")]
    task = store.create_task("Delete then report", specs)
    delete, report, other = running(store, task)
    store.ask_step_confirmation(delete.id)
    step = store.record_confirmation(delete.id, outcome)
    assert (step.status, step.confirmation, step.effect, step.attempts) == ("skipped", outcome, "none", 0)
    assert step.error_class == f"confirmation_{outcome}"
    assert store.get_step(report.id).status == "skipped"
    store.start(task.id)
    run_ok(store, other)
    assert store.settle(task.id).status == "partially_completed"
    with pytest.raises(TransitionError):
        store.start_step(delete.id)


def test_confirmation_requests_are_checked(store):
    task = chain(store, 1)
    (step,) = running(store, task)
    with pytest.raises(TransitionError, match="asks on its own"):
        store.ask_step_confirmation(step.id)
    with pytest.raises(TransitionError, match="not awaiting"):
        store.record_confirmation(step.id, "approved")
    with pytest.raises(TaskStoreError, match="Unknown confirmation"):
        store.record_confirmation(step.id, "probably")


# --- cancellation ---

def test_cancelling_before_anything_runs(store):
    task = chain(store)
    store.submit(task.id)
    cancelled = store.cancel(task.id)
    assert cancelled.status == "cancelled" and cancelled.cancel_requested
    assert {s.status for s in store.steps(task.id)} == {"cancelled"}
    with pytest.raises(TransitionError):
        store.start(task.id)


def test_cancelling_lets_the_running_step_finish_and_record_its_result(store):
    task = chain(store)
    first, second, third = running(store, task)
    store.start_step(first.id)
    assert store.cancel(task.id).status == "running"  # a running step is never cut off in the record
    assert [store.get_step(s.id).status for s in (second, third)] == ["cancelled", "cancelled"]
    with pytest.raises(TransitionError):
        store.start_step(second.id)
    store.succeed_step(first.id, {"saved": "#1 [ ] item 0"})
    final = store.settle(task.id)
    assert final.status == "cancelled" and store.get_step(first.id).status == "succeeded"
    assert store.summary(task.id)["step_status"] == {"succeeded": 1, "cancelled": 2}


# --- restart, recovery and duplicate execution ---

def test_state_survives_a_restart_exactly(tmp_path, clock):
    first_run = TaskStore(tmp_path / "tasks.db", clock=clock)
    task = chain(first_run)
    a, b, _ = running(first_run, task)
    run_ok(first_run, a)
    del first_run
    second_run = TaskStore(tmp_path / "tasks.db", clock=clock)
    assert second_run.recover_interrupted() == []
    steps = second_run.steps(task.id)
    assert [s.status for s in steps] == ["succeeded", "ready", "pending"]
    assert steps[0].result == {"saved": "done 0"} and second_run.get_task(task.id).status == "running"
    with pytest.raises(TransitionError, match="never run again"):
        second_run.start_step(a.id)
    run_ok(second_run, steps[1])
    run_ok(second_run, second_run.steps(task.id)[2])
    assert second_run.settle(task.id, verification="verified").status == "completed"


def test_a_step_cut_off_by_a_crash_is_never_rerun_blindly(tmp_path, clock):
    before = TaskStore(tmp_path / "tasks.db", clock=clock)
    task = chain(before, 2)  # add_todo steps, not idempotent
    first, _ = running(before, task)
    before.start_step(first.id)  # ... and the app stops here
    after = TaskStore(tmp_path / "tasks.db", clock=clock)
    assert after.recover_interrupted() == [first.id]
    step = after.get_step(first.id)
    assert (step.status, step.error_class, step.effect) == ("failed", "interrupted", "unknown")
    assert after.get_task(task.id).status == "waiting"
    with pytest.raises(TransitionError, match="never retried blindly"):
        after.retry_step(first.id)
    after.give_up_step(first.id)
    assert after.settle(task.id).status == "failed"
    assert after.recover_interrupted() == []  # recovery is idempotent


def test_an_idempotent_step_cut_off_by_a_crash_may_resume(tmp_path, clock):
    before = TaskStore(tmp_path / "tasks.db", clock=clock)
    task = chain(before, 2, idempotent=True)
    first, second = running(before, task)
    before.start_step(first.id)
    after = TaskStore(tmp_path / "tasks.db", clock=clock)
    after.recover_interrupted()
    after.retry_step(first.id)
    after.start(task.id)  # waiting -> running
    again = after.start_step(first.id)
    assert again.attempts == 2 and again.idempotency_key == f"{task.id}:0"  # the same key: the tool can deduplicate
    after.succeed_step(first.id, {"saved": "#1"})
    run_ok(after, after.get_step(second.id))
    assert after.settle(task.id, verification="verified").status == "completed"
    assert [e["code"] for e in after.events(task.id) if e["step_id"] == first.id and e["to_status"] == "running"] \
        == ["attempt_1", "attempt_2"]


def test_a_step_cannot_be_claimed_twice(store):
    task = chain(store, 1)
    (step,) = running(store, task)
    store.start_step(step.id)
    with pytest.raises(TransitionError):
        store.start_step(step.id)
    store.succeed_step(step.id, {"ok": 1})
    with pytest.raises(TransitionError, match="never run again"):
        store.start_step(step.id)
    with pytest.raises(TransitionError):
        store.succeed_step(step.id, {"ok": 2})
    assert store.get_step(step.id).result == {"ok": 1}


def test_two_processes_racing_for_one_step_claim_it_once(tmp_path):
    first = TaskStore(tmp_path / "tasks.db")
    task = chain(first, 1)
    (step,) = running(first, task)
    stores = [TaskStore(tmp_path / "tasks.db") for _ in range(8)]
    wins, losses = [], []
    barrier = threading.Barrier(len(stores))

    def claim(s):
        barrier.wait()
        try:
            wins.append(s.start_step(step.id).attempts)
        except TransitionError:
            losses.append(1)

    threads = [threading.Thread(target=claim, args=(s,)) for s in stores]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert wins == [1] and len(losses) == 7
    assert first.get_task(task.id).attempts_used == 1


# --- retries ---

def test_a_retry_is_allowed_only_within_the_rules(store):
    task = chain(store, 1, limits=TaskLimits(max_attempts_per_step=2))
    (step,) = running(store, task)
    store.start_step(step.id)
    store.fail_step(step.id, "provider", "none", "rate_minute")
    retried = store.retry_step(step.id)
    assert retried.status == "ready" and retried.attempts == 1
    store.start_step(step.id)
    store.fail_step(step.id, "provider", "none", "rate_minute")
    with pytest.raises(BudgetExhausted, match="all its attempts"):
        store.retry_step(step.id)
    assert store.summary(task.id)["retries"] == 1


@pytest.mark.parametrize("error_class,effect,idempotent,allowed", [
    ("provider", "none", False, True),
    ("malformed_arguments", "none", False, True),
    ("timeout", "unknown", False, False),
    ("timeout", "unknown", True, True),
    ("tool_rejected", "applied", False, False),
    ("model_failure", "none", True, False),
    ("budget_exhausted", "none", True, False),
])
def test_the_retry_floor(store, error_class, effect, idempotent, allowed):
    task = chain(store, 1, idempotent=idempotent)
    (step,) = running(store, task)
    store.start_step(step.id)
    store.fail_step(step.id, error_class, effect)
    if allowed:
        assert store.retry_step(step.id).status == "ready"
    else:
        with pytest.raises(TransitionError):
            store.retry_step(step.id)
        assert store.get_step(step.id).status == "failed"


def test_failures_are_classified_with_known_codes_only(store):
    task = chain(store, 1)
    (step,) = running(store, task)
    store.start_step(step.id)
    for bad in (("a guess", "none"), ("provider", "maybe")):
        with pytest.raises(TaskStoreError):
            store.fail_step(step.id, *bad)
    with pytest.raises(TaskStoreError):
        store.succeed_step(step.id, {"ok": 1}, effect="unknown")  # a success knows what it did
    assert store.get_step(step.id).status == "running"


# --- budgets ---

def test_the_token_ceiling_stops_the_next_step(store):
    task = chain(store, 3, limits=TaskLimits(token_ceiling=1000))
    a, b, _ = running(store, task)
    store.start_step(a.id)
    store.add_usage(task.id, 700)
    store.succeed_step(a.id, {"ok": 1})
    store.start_step(b.id)
    store.add_usage(task.id, 450)  # recorded although it passes the ceiling: it was spent
    store.succeed_step(b.id, {"ok": 2})
    with pytest.raises(BudgetExhausted, match="token_ceiling"):
        store.start_step(store.steps(task.id)[2].id)
    assert store.get_task(task.id).tokens_used == 1150
    assert any(e["code"] == "token_ceiling_reached" for e in store.events(task.id))
    with pytest.raises(TaskStoreError):
        store.add_usage(task.id, -5)


def test_the_deadline_and_the_attempt_limit_stop_the_next_step(store, clock):
    task = chain(store, 2, limits=TaskLimits(time_limit_s=60))
    a, _ = running(store, task)
    clock.advance(61)
    with pytest.raises(BudgetExhausted, match="deadline"):
        store.start_step(a.id)
    other = chain(store, 3, limits=TaskLimits(max_total_attempts=2))
    x, y, z = running(store, other)
    run_ok(store, x)
    run_ok(store, store.get_step(y.id))
    with pytest.raises(BudgetExhausted, match="attempt_limit"):
        store.start_step(z.id)


# --- isolation and content-free records ---

def test_another_owner_cannot_see_or_touch_a_task_in_the_same_file(tmp_path):
    alice = TaskStore(tmp_path / "tasks.db", owner="visitor-a")
    mallory = TaskStore(tmp_path / "tasks.db", owner="visitor-b")
    task = chain(alice)
    (first, *_) = running(alice, task)
    assert mallory.list_tasks() == [] and len(alice.list_tasks()) == 1
    for action in (lambda: mallory.get_task(task.id), lambda: mallory.steps(task.id),
                   lambda: mallory.get_step(first.id), lambda: mallory.start_step(first.id),
                   lambda: mallory.cancel(task.id), lambda: mallory.events(task.id),
                   lambda: mallory.summary(task.id), lambda: mallory.add_usage(task.id, 1)):
        with pytest.raises(TaskNotFound):
            action()
    alice.start_step(first.id)
    assert mallory.recover_interrupted() == []  # another owner's running step is not touched
    assert alice.get_step(first.id).status == "running"


def test_summaries_and_events_hold_no_content(store):
    secret = "Book the clinic about my allergy results"
    task = store.create_task(secret, [StepSpec("Email Dr Rao the results", "tool.create_note",
                                               {"name": "clinic", "content": "allergy results 4417"})])
    (step,) = running(store, task)
    store.start_step(step.id)
    store.succeed_step(step.id, {"saved": "note 'clinic' with results 4417"})
    store.settle(task.id)
    record = repr(store.summary(task.id)) + repr(store.events(task.id))
    for text in ("clinic", "allergy", "4417", "Rao", "Book"):
        assert text not in record, text
    assert store.get_task(task.id).objective == secret  # the content itself stays in the local file


def test_the_store_is_local_and_not_yet_wired_into_any_route():
    src = ROOT / "src" / "personal_agent"
    users = {p.name for p in src.rglob("*.py") if p.name != "task_store.py"
             and "task_store" in p.read_text(encoding="utf-8")}
    # G2.2: validation hands a valid plan to the store as StepSpecs; no route, session or tool uses either yet (the
    # executor, G2.5, is the first)
    # G2.3+: only the task engine itself uses the store; no chat route does. G2.8: and the Tasks view (ui/tasks.py)
    # G3.2a/b/G3.3: and the tenant storage layer (tenancy.py, sql_store.py, tenant_storage.py: storage scoped to one
    # owner, not a route)
    assert users <= {"task_validation.py", "task_permissions.py", "task_executor.py", "task_runners.py",
                     "task_recovery.py", "task_verification.py", "task_service.py", "tasks.py", "tenancy.py",
                     "sql_store.py", "tenant_storage.py"}
    assert not users & {"chat.py", "tools.py", "routing.py", "agent.py", "llm.py", "cloud_gateway.py"}
    assert "task_validation.py" in users
    text = (src / "task_store.py").read_text(encoding="utf-8")
    for forbidden in ("litellm", "requests", "httpx", "personal_agent.llm", "personal_agent.agent", "cloud_gateway"):
        assert f"import {forbidden}" not in text and f"from {forbidden}" not in text


# --- G2.7: completion needs verification ---

@pytest.mark.parametrize("verification,status,code", [
    ("verified", "completed", "completed"), ("partially_verified", "partially_completed", "partially_verified"),
    ("unverifiable", "partially_completed", "unverifiable"), ("failed_verification", "failed", "failed_verification"),
    (None, "partially_completed", "unverified"),
])
def test_a_task_is_completed_only_when_verified(store, verification, status, code):
    task = chain(store, 1)
    (step,) = running(store, task)
    run_ok(store, step)
    final = store.settle(task.id, verification=verification, verification_detail={"checks": []} if verification
                         else None)
    assert (final.status, final.outcome_code, final.verification) == (status, code, verification)
    with pytest.raises(TaskStoreError):
        store.settle(task.id, verification="probably")
