"""G2.5: the task executor and its retry policy (task_executor.py, task_runners.py), offline. Real to-do and note
stores, a stand-in model and research, and injected failures: sequential and independent steps, dependencies, tool
and provider errors, retries and their exhaustion, unknown outcomes, step confirmations, concurrent executors,
cancellation, revalidation, references, and that success always comes from the tool's own result."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from personal_agent import decisions
from personal_agent import task_runners as tr
from personal_agent.decomposition import decompose
from personal_agent.notes import NoteStore
from personal_agent.task_executor import Executor, RetryPolicy
from personal_agent.task_permissions import PermissionGate
from personal_agent.task_runners import ResearchFinding, StepOutcome, TaskServices, run_step
from personal_agent.task_store import TaskLimits, TaskStore
from personal_agent.task_validation import ProposedStep, ValidationContext, validate
from personal_agent.todos import TodoStore

CONDITIONS = frozenset({"web", "memory", "model_routes"})
CTX = ValidationContext("private", conditions=CONDITIONS)
PLAN = "plan my day: gym 1h, groceries 30m, call the bank"
RESEARCH = "research the best AI agent frameworks and save the findings in my notes"
SUMMARY = "CrewAI and LangGraph are two common agent frameworks (from the page read)."


def fake_plan(request, tasks, available, from_todos):
    decisions.note_usage_counts(120, 30)  # what the provider reported for this call
    return "\n".join(f"{i}. {t}" for i, t in enumerate(tasks, start=1))


def fake_research(query, request):
    decisions.note_usage_counts(900, 100)
    return ResearchFinding(SUMMARY, ("https://example.org/frameworks",), 5)


@pytest.fixture()
def env(tmp_path):
    todos, notes = TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes")
    store = TaskStore(tmp_path / "tasks.db")
    services = TaskServices(todos, notes, plan_model=fake_plan, research=fake_research)
    sleeps: list[float] = []
    return SimpleNamespace(todos=todos, notes=notes, store=store, services=services, gate=PermissionGate(store),
                           sleeps=sleeps, executor=lambda **kw: Executor(store, services, CTX, sleep=sleeps.append,
                                                                         **kw))


def approved(env, request):
    task = env.gate.create(decompose(request, CTX, [t.title for t in env.todos.list()], env.notes.list()))
    if task.status == "awaiting_confirmation":
        env.gate.approve(task.id, env.store.plan_fingerprint(task.id))
    return task


def custom(env, steps, objective="Do several things"):
    plan = validate(steps, CTX)
    assert plan.ok, plan.errors
    task = env.store.create_task(objective, plan.step_specs())
    task = env.store.submit(task.id)
    if task.status == "awaiting_confirmation":
        env.store.approve(task.id, env.store.plan_fingerprint(task.id))
    return task


def statuses(env, task):
    return {s.ref_id or s.description: s.status for s in env.store.steps(task.id)}


def failing(fail: dict):
    """A runner that fails the named capabilities' steps with the outcome given (a list: one per attempt)."""
    calls: list = []

    def runner(capability, args, services, request, confirmed):
        calls.append(capability)
        plan = fail.get(capability)
        if plan:
            outcome = plan.pop(0) if isinstance(plan, list) else plan
            if outcome is not None:
                return outcome
        return run_step(capability, args, services, request, confirmed)
    runner.calls = calls
    return runner


TRANSIENT = StepOutcome(False, effect="none", error_class="provider", error_code="rate_minute", transient=True)
PERMANENT = StepOutcome(False, effect="none", error_class="provider", error_code="rate_day")
REFUSED = StepOutcome(False, effect="none", error_class="tool_rejected", error_code="todo_refused")
UNKNOWN = StepOutcome(False, effect="unknown", error_class="tool_rejected", error_code="OSError")


# --- running whole tasks ---

def test_plan_and_add_runs_every_step_in_order(env):
    task = approved(env, PLAN)
    report = env.executor().run(task.id)
    assert report.status == "completed" and len(report.ran) == 5
    assert [t.title for t in env.todos.list()] == ["gym 1h", "groceries 30m", "call the bank"]
    steps = env.store.steps(task.id)
    assert steps[0].result["by"] == "model" and steps[0].result["tasks"] == ["gym 1h", "groceries 30m", "call the bank"]
    assert [s.applied_ref for s in steps[2:]] == ["todo:1", "todo:2", "todo:3"]
    assert env.store.get_task(task.id).tokens_used == 150  # measured from the provider's report


def test_research_and_save_fills_the_note_only_from_the_research_result(env):
    task = approved(env, RESEARCH)
    report = env.executor().run(task.id)
    assert report.status == "completed"
    research, save = env.store.steps(task.id)
    assert research.result["sources"] == ["https://example.org/frameworks"]
    (name,) = env.notes.list()
    assert env.notes.read(name) == research.result["note_content"] and SUMMARY in env.notes.read(name)
    assert save.applied_ref == f"note:{name}" and env.store.get_task(task.id).tokens_used == 1000


def test_nothing_runs_without_the_approval(env):
    task = env.gate.create(decompose(PLAN, CTX))
    report = env.executor().run(task.id)
    assert report.stopped == "not_running" and report.ran == [] and env.todos.list() == []


def test_a_dependent_step_never_runs_after_its_prerequisite_failed(env):
    env.services.research = lambda q, r: ResearchFinding(None, (), 3)  # nothing could be read
    task = approved(env, RESEARCH)
    report = env.executor().run(task.id)
    assert statuses(env, task) == {"research": "skipped", "save_note": "skipped"}
    assert env.store.steps(task.id)[0].error_class == "tool_rejected" and env.notes.list() == []
    assert report.status == "failed"


def test_independent_work_survives_a_failure(env):
    runner = failing({"tool.create_note": REFUSED})
    task = custom(env, [ProposedStep("a", "tool.add_todo", {"title": "milk"}),
                        ProposedStep("b", "tool.create_note", {"name": "x", "content": "y"}),
                        ProposedStep("c", "tool.add_todo", {"title": "eggs"}),
                        ProposedStep("d", "tool.list_todos", {}, ("b",))])
    report = env.executor(runner=runner).run(task.id)
    assert statuses(env, task) == {"a": "succeeded", "b": "skipped", "c": "succeeded", "d": "skipped"}
    assert [t.title for t in env.todos.list()] == ["milk", "eggs"]
    assert report.status == "partially_completed" and runner.calls.count("tool.create_note") == 1


# --- failures and retries ---

def test_a_tool_refusal_is_not_retried(env):
    runner = failing({"tool.add_todo": REFUSED})
    task = custom(env, [ProposedStep("a", "tool.add_todo", {"title": "milk"})])
    env.executor(runner=runner).run(task.id)
    (step,) = env.store.steps(task.id)
    assert (step.attempts, step.status, step.error_class) == (1, "skipped", "tool_rejected") and env.sleeps == []


def test_a_transient_provider_failure_is_retried_with_a_growing_pause(env):
    runner = failing({"plan.day": [TRANSIENT, TRANSIENT]})
    task = custom(env, [ProposedStep("p", "plan.day", {"text": PLAN})])
    report = env.executor(runner=runner).run(task.id)
    (step,) = env.store.steps(task.id)
    assert (step.status, step.attempts, report.retries) == ("succeeded", 3, 2)
    assert env.sleeps == [1.0, 2.0]
    assert [e["code"] for e in env.store.events(task.id) if e["to_status"] == "ready" and e["step_id"]][-2:] == \
        ["retry", "retry"]


def test_retries_stop_at_the_limit(env):
    runner = failing({"plan.day": [TRANSIENT] * 10})
    task = custom(env, [ProposedStep("p", "plan.day", {"text": PLAN}), ProposedStep("n", "tool.list_todos", {},
                                                                                     ("p",))])
    report = env.executor(runner=runner).run(task.id)
    plan, after = env.store.steps(task.id)
    assert (plan.status, plan.attempts, plan.error_code) == ("skipped", 3, "rate_minute")
    assert after.status == "skipped" and report.status == "failed" and runner.calls.count("plan.day") == 3


@pytest.mark.parametrize("outcome", [PERMANENT, StepOutcome(False, effect="none", error_class="model_failure"),
                                     StepOutcome(False, effect="none", error_class="malformed_arguments")])
def test_permanent_failures_are_never_retried(env, outcome):
    runner = failing({"plan.day": [outcome] * 3})
    task = custom(env, [ProposedStep("p", "plan.day", {"text": PLAN})])
    env.executor(runner=runner).run(task.id)
    assert env.store.steps(task.id)[0].attempts == 1 and runner.calls.count("plan.day") == 1


def test_an_unknown_outcome_on_a_write_is_never_retried(env):
    runner = failing({"tool.add_todo": [UNKNOWN, None]})
    task = custom(env, [ProposedStep("a", "tool.add_todo", {"title": "milk"}),
                        ProposedStep("b", "tool.list_todos", {}, ("a",))])
    report = env.executor(runner=runner).run(task.id)
    first, after = env.store.steps(task.id)
    assert (first.status, first.effect, first.attempts) == ("skipped", "unknown", 1)
    assert after.status == "skipped" and report.status == "failed" and runner.calls.count("tool.add_todo") == 1


def test_a_provider_failure_from_the_real_runner_is_classified(env):
    class RateLimitError(Exception):
        status_code = 429

    def raising(request, tasks, available, from_todos):
        raise RateLimitError("Rate limit reached on tokens per minute (TPM): try again in 2s")
    env.services.plan_model = raising
    outcome = run_step("plan.day", {"text": PLAN}, env.services)
    assert (outcome.ok, outcome.error_class, outcome.transient) == (False, "provider", True)


# --- confirmation, concurrency, cancellation ---

def test_a_step_that_asks_runs_only_after_its_own_yes(env):
    env.todos.add("old")
    task = custom(env, [ProposedStep("l", "tool.list_todos"),
                        ProposedStep("d", "tool.delete_todo", {"todo_id": 1}, ("l",)),
                        ProposedStep("n", "tool.list_todos", {}, ("d",))])
    report = env.executor().run(task.id)
    delete = env.store.steps(task.id)[1]
    assert report.waiting_for == [delete.id] and env.store.get_task(task.id).status == "waiting"
    assert [t.title for t in env.todos.list()] == ["old"]  # nothing deleted before the answer
    env.gate.confirm_step(delete.id, "yes")
    report = env.executor().run(task.id)
    assert report.status == "completed" and env.todos.list() == []


def test_a_declined_step_is_skipped_and_what_needs_it_too(env):
    env.todos.add("old")
    task = custom(env, [ProposedStep("d", "tool.delete_todo", {"todo_id": 1}),
                        ProposedStep("n", "tool.list_todos", {}, ("d",)), ProposedStep("x", "tool.list_notes")])
    env.executor().run(task.id)
    env.gate.confirm_step(env.store.steps(task.id)[0].id, "no")
    report = env.executor().run(task.id)
    assert statuses(env, task) == {"d": "skipped", "n": "skipped", "x": "succeeded"}
    assert report.status == "partially_completed" and [t.title for t in env.todos.list()] == ["old"]


def test_two_executors_never_run_a_step_twice(env):
    task = approved(env, PLAN)
    seen: list = []
    lock = threading.Lock()

    def counting(capability, args, services, request, confirmed):
        with lock:
            seen.append(args.get("title") or capability)
        return run_step(capability, args, services, request, confirmed)

    barrier = threading.Barrier(4)

    def go():
        barrier.wait()
        env.executor(runner=counting).run(task.id)

    threads = [threading.Thread(target=go) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(seen) == sorted(["plan.day", "todos.list", "gym 1h", "groceries 30m", "call the bank"])
    assert [t.title for t in env.todos.list()] == ["gym 1h", "groceries 30m", "call the bank"]
    assert env.store.get_task(task.id).status == "completed"


def test_cancelling_mid_run_stops_after_the_running_step(env):
    task = approved(env, PLAN)

    def cancel_after_first(step_id, status):
        if status == "succeeded" and env.store.get_step(step_id).ref_id == "check_list":
            env.store.cancel(task.id)

    report = env.executor(on_progress=cancel_after_first).run(task.id)
    assert report.stopped == "cancelled" and env.store.get_task(task.id).status == "cancelled"
    assert statuses(env, task)["plan"] == "succeeded" and statuses(env, task)["check_list"] == "succeeded"
    assert {statuses(env, task)[f"add_{i}"] for i in (1, 2, 3)} == {"cancelled"} and env.todos.list() == []


# --- revalidation, references and fabricated success ---

def test_a_step_no_longer_allowed_is_not_run(env, monkeypatch):
    import dataclasses
    import personal_agent.task_validation as tv
    task = approved(env, PLAN)
    hidden = dataclasses.replace(tv.BY_ID["todos.add"], apps=frozenset({"hosted"}))
    monkeypatch.setitem(tv.BY_ID, "todos.add", hidden)  # the registry changed after the approval
    env.executor().run(task.id)
    adds = [s for s in env.store.steps(task.id) if s.capability == "todos.add"]
    assert {s.error_code for s in adds if s.error_code} == {"revalidation_failed"} and env.todos.list() == []


def test_a_reference_with_nothing_to_give_is_not_run(env):
    env.services.research = lambda q, r: ResearchFinding("summary", ("https://example.org",), 1)
    task = approved(env, RESEARCH)
    original = tr.run_research

    def no_content(arguments, services, request=""):
        outcome = original(arguments, services, request)
        return StepOutcome(True, {k: v for k, v in outcome.result.items() if k != "note_content"})

    runner = lambda cap, args, services, request, confirmed: (no_content(args, services, request) if  # noqa: E731
                                                                cap == "research.answer" else
                                                                run_step(cap, args, services, request, confirmed))
    env.executor(runner=runner).run(task.id)
    assert env.store.steps(task.id)[1].error_code == "revalidation_failed" and env.notes.list() == []


def test_success_text_without_the_tool_s_own_result_is_not_success(env, monkeypatch):
    from personal_agent import tools
    monkeypatch.setattr(tools.AddTodoTool, "_run", lambda self, title: f"Added #9 [ ] {title}")  # claims, stores none
    outcome = run_step("tool.add_todo", {"title": "milk"}, env.services)
    assert (outcome.ok, outcome.error_code) == (False, "no_result") and env.todos.list() == []
    task = custom(env, [ProposedStep("a", "tool.add_todo", {"title": "milk"})])
    report = env.executor().run(task.id)
    assert report.status == "failed" and env.store.steps(task.id)[0].result == {"reply": "Added #9 [ ] milk"}


def test_a_plan_changed_after_approval_does_not_run(env, tmp_path):
    import sqlite3
    task = approved(env, PLAN)
    with sqlite3.connect(tmp_path / "tasks.db") as conn:
        conn.execute("UPDATE task_steps SET arguments = '{\"action\": \"add\", \"title\": \"x\"}' "
                     "WHERE task_id = ? AND position = 2", (task.id,))
    report = env.executor().run(task.id)
    assert report.stopped == "plan_changed" and env.todos.list() == []


def test_the_attempt_limit_stops_the_task_and_says_so(env):
    plan = validate([ProposedStep("a", "tool.add_todo", {"title": "milk"}),
                     ProposedStep("b", "tool.add_todo", {"title": "eggs"})], CTX)
    task = env.store.create_task("Two adds", plan.step_specs(), TaskLimits(max_total_attempts=1))
    env.store.submit(task.id)
    env.store.approve(task.id, env.store.plan_fingerprint(task.id))
    report = env.executor().run(task.id)
    assert report.stopped == "budget" and statuses(env, task) == {"Add todo": "skipped"} or \
        [s.status for s in env.store.steps(task.id)] == ["succeeded", "skipped"]
    final = env.store.get_task(task.id)
    assert (final.status, final.outcome_code) == ("partially_completed", "budget_exhausted")
    assert [t.title for t in env.todos.list()] == ["milk"]


def test_the_retry_policy_delays():
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=5.0)
    assert [policy.delay(a, None) for a in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 5.0]
    assert policy.delay(1, 3.5) == 3.5
