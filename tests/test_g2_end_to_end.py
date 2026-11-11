"""G2.10: the whole task lifecycle, end to end, offline, through TaskService (what the apps use): from a request to
a verified outcome. Real to-do, note and task stores on temporary files; a stand-in model and research that record
what they were given; crashes simulated by stopping mid-step; restarts as new services on the same files.

Scenarios: A plan and add, B research and save, C failure and recovery, D partial failure, E a destructive step,
F budget exhaustion, G another owner, H cloud and privacy restrictions; plus existing task files from earlier
versions."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from personal_agent import decisions
from personal_agent import task_executor as te
from personal_agent import task_store as ts
from personal_agent.decomposition import decompose
from personal_agent.notes import NoteStore
from personal_agent.task_runners import ResearchFinding, TaskServices
from personal_agent.task_service import TaskService
from personal_agent.task_store import TaskLimits, TaskNotFound, TaskStore
from personal_agent.task_validation import ProposedStep, ValidationContext, validate
from personal_agent.todos import TodoError, TodoStore

CONDITIONS = frozenset({"web", "memory", "model_routes"})
PLAN = "plan my day: write the report 2h, email Sam, buy milk"
RESEARCH = "research the best AI agent frameworks and save the findings in my notes"
SUMMARY = "CrewAI, LangGraph and AutoGen are widely used agent frameworks (from the page read)."


class Crash(BaseException):
    """The app stopping mid-step."""


class World:
    """One run of the app on shared files: its stores, a stand-in model and research, and a service."""

    def __init__(self, path, owner="local", limits=None, crash_on_add=None, refuse_title=None):
        self.path = path
        self.model_calls: list = []
        self.research_calls: list = []
        world = self

        class Todos(TodoStore):
            adds = 0

            def add(self, title):
                todo = super().add(title) if title != refuse_title else (_ for _ in ()).throw(
                    TodoError("The to-do store refused it."))
                Todos.adds += 1
                if crash_on_add is not None and Todos.adds == crash_on_add:
                    raise Crash()
                return todo

        self.todos, self.notes = Todos(path / "todos.db"), NoteStore(path / "notes")

        def plan_model(request, tasks, available, from_todos):
            world.model_calls.append(("plan", tuple(tasks)))
            decisions.note_usage_counts(300, 60)
            return "\n".join(f"{i}. {t}" for i, t in enumerate(tasks, 1))

        def research(query, request):
            world.research_calls.append(query)
            decisions.note_usage_counts(1500, 200)
            return ResearchFinding(SUMMARY, ("https://example.org/agent-frameworks",), 6)

        self.services = TaskServices(self.todos, self.notes, plan_model=plan_model, research=research)
        self.svc = TaskService(path, owner, "private", CONDITIONS, lambda: self.services, limits=limits)

    def approved(self, request, token="t1"):
        task = self.svc.start(request, token)
        preview = self.svc.view(task.id).preview
        self.svc.approve(task.id, preview.fingerprint)
        return task

    def custom(self, steps, objective="A task built from steps"):
        plan = validate(steps, self.svc.context(objective))
        assert plan.ok, plan.errors
        task = self.svc.store.create_task(objective, plan.step_specs(), self.svc.limits)
        task = self.svc.store.submit(task.id)
        if task.status == "awaiting_confirmation":
            self.svc.approve(task.id, self.svc.view(task.id).preview.fingerprint)
        return task


def titles(world):
    return [t.title for t in world.todos.list()]


# --- A: plan and add ---

def test_scenario_a_plan_and_add(tmp_path):
    w = World(tmp_path)
    task = w.svc.start(PLAN, "a")
    assert (task.template, task.status) == ("plan_and_add", "awaiting_confirmation")  # 1-2: planned and validated
    preview = w.svc.preview_text(task.id)  # 3: the permission preview
    for part in ("Plan the tasks", "Add a to-do: email Sam", "covered by your approval", 'Reply "approve"'):
        assert part in preview
    assert titles(w) == [] and w.model_calls == []  # nothing ran before the approval
    w.svc.approve(task.id, w.svc.view(task.id).preview.fingerprint)  # 4: approved
    report = w.svc.run(task.id)  # 5: the to-dos are created
    final = w.svc.store.get_task(task.id)
    assert titles(w) == ["write the report 2h", "email Sam", "buy milk"]
    assert (final.status, final.verification) == ("completed", "verified")  # 6-7: verified, then completed
    assert report.status == "completed" and "Verification: verified" in w.svc.report(task.id)


# --- B: research and save ---

def test_scenario_b_research_and_save(tmp_path):
    w = World(tmp_path)
    task = w.approved(RESEARCH, "b")
    steps = w.svc.view(task.id).steps
    assert [s.capability for s in steps] == ["research.answer", "tool.create_note"]  # 1-2: decomposed, validated
    w.svc.run(task.id)  # 3-7: research, findings, summary, note
    research, save = w.svc.store.steps(task.id)
    assert w.research_calls == ["AI agent frameworks"]
    assert research.result["sources"] == ["https://example.org/agent-frameworks"]
    (name,) = w.notes.list()
    assert SUMMARY in w.notes.read(name) and save.applied_ref == f"note:{name}"
    final = w.svc.store.get_task(task.id)
    assert (final.status, final.verification) == ("completed", "verified")  # 8-9: verified and completed
    assert final.verification_detail["checks"][-1][2] == "it holds exactly the research summary"


# --- C: failure and recovery ---

def test_scenario_c_a_crash_after_one_step_resumes_without_repeating_it(tmp_path):
    first = World(tmp_path, crash_on_add=2)  # the app stops right after the second to-do is stored
    task = first.approved(PLAN, "c")
    with pytest.raises(Crash):
        first.svc.run(task.id)
    assert titles(first) == ["write the report 2h", "email Sam"]
    second = World(tmp_path)  # restart
    items = second.svc.recover()
    assert [(i.ref_id, i.verdict) for i in items] == [("add_2", "applied")]  # found done from the store
    assert second.svc.store.get_task(task.id).status == "waiting"
    second.svc.run(task.id)
    assert titles(second) == ["write the report 2h", "email Sam", "buy milk"]  # nothing repeated
    final = second.svc.store.get_task(task.id)
    assert (final.status, final.verification) == ("completed", "verified")
    assert len(first.model_calls) == 1 and second.model_calls == []  # the finished plan was not run again


# --- D: partial failure ---

def test_scenario_d_one_failed_step_leaves_the_rest_and_says_so(tmp_path):
    w = World(tmp_path, refuse_title="email Sam")
    task = w.custom([ProposedStep("a", "tool.add_todo", {"title": "write the report"}),
                     ProposedStep("b", "tool.add_todo", {"title": "email Sam"}),
                     ProposedStep("c", "tool.add_todo", {"title": "buy milk"}),
                     ProposedStep("d", "tool.list_todos", {}, ("b",))])
    w.svc.run(task.id)
    by_ref = {s.ref_id: s for s in w.svc.store.steps(task.id)}
    assert {k: s.status for k, s in by_ref.items()} == {"a": "succeeded", "b": "skipped", "c": "succeeded",
                                                         "d": "skipped"}
    assert by_ref["d"].error_class == "dependency_failed" and by_ref["d"].attempts == 0  # never ran
    assert titles(w) == ["write the report", "buy milk"]
    final = w.svc.store.get_task(task.id)
    assert final.status == "partially_completed" and "email Sam" not in titles(w)
    assert "failed" in w.svc.report(task.id) or "skipped" in w.svc.report(task.id)


# --- E: a destructive step ---

def test_scenario_e_a_destructive_step_waits_for_its_own_yes(tmp_path):
    w = World(tmp_path)
    w.todos.add("old task")
    w.todos.add("keep me")
    task = w.custom([ProposedStep("list", "tool.list_todos"),
                     ProposedStep("delete", "tool.delete_todo", {"todo_id": 1}, ("list",))])
    w.svc.run(task.id)
    delete = w.svc.store.steps(task.id)[1]
    assert delete.status == "awaiting_confirmation" and titles(w) == ["old task", "keep me"]  # nothing before yes
    restarted = World(tmp_path)  # a restart while it waits
    restarted.svc.recover()
    restarted.svc.run(task.id)
    assert titles(restarted) == ["old task", "keep me"]  # resume does not bypass the confirmation
    restarted.svc.confirm_step(delete.id, False)  # the person says no
    restarted.svc.run(task.id)
    assert titles(restarted) == ["old task", "keep me"]
    assert restarted.svc.store.get_step(delete.id).status == "skipped"
    second = restarted.custom([ProposedStep("delete", "tool.delete_todo", {"todo_id": 1})], "Delete it after all")
    restarted.svc.run(second.id)
    restarted.svc.confirm_step(restarted.svc.store.steps(second.id)[0].id, True)  # yes, this time
    restarted.svc.run(second.id)
    assert titles(restarted) == ["keep me"]


# --- F: budget exhaustion ---

def test_scenario_f_the_task_budget_runs_out_midway(tmp_path, monkeypatch):
    monkeypatch.setattr(te, "MODEL_ESTIMATES", {"plan": 400, "research": 2_000})
    w = World(tmp_path, limits=TaskLimits(token_ceiling=1_000))
    task = w.custom([ProposedStep("plan", "plan.day", {"text": PLAN}),
                     ProposedStep("research", "research.answer", {"text": "agent frameworks"}),
                     ProposedStep("add", "tool.add_todo", {"title": "read about it"}, ("research",))])
    w.svc.run(task.id)
    done = w.svc.store.get_task(task.id)
    # the plan used 360 measured tokens; 360 + the research estimate of 2,000 would pass 1,000: refused, never made
    assert w.research_calls == [] and len(w.model_calls) == 1
    assert (done.status, done.outcome_code, done.tokens_used) == ("partially_completed", "budget_exhausted", 360)
    by_ref = {s.ref_id: s for s in w.svc.store.steps(task.id)}
    assert by_ref["plan"].status == "succeeded" and by_ref["plan"].result["plan"]  # finished work stays recorded
    assert (by_ref["research"].error_code, by_ref["add"].status) == ("task_token_ceiling", "skipped")
    again = World(tmp_path, limits=TaskLimits(token_ceiling=99_999))  # a restart with roomier defaults
    again.svc.recover()
    again.svc.run(task.id)
    assert again.svc.store.get_task(task.id).tokens_used == 360 and again.research_calls == []  # not reset


# --- G: another owner ---

def test_scenario_g_another_owner_gets_nothing(tmp_path):
    alice, mallory = World(tmp_path, "visitor-a"), World(tmp_path, "visitor-b")
    task = alice.approved(PLAN, "g")
    assert mallory.svc.tasks() == []
    for action in (lambda: mallory.svc.view(task.id), lambda: mallory.svc.cancel(task.id),
                   lambda: mallory.svc.run(task.id), lambda: mallory.svc.report(task.id),
                   lambda: mallory.svc.delete(task.id), lambda: mallory.svc.record(task.id),
                   lambda: mallory.svc.approve(task.id, "0" * 64)):
        with pytest.raises(TaskNotFound):
            action()
    assert alice.svc.store.get_task(task.id).status == "ready" and titles(alice) == []


# --- H: cloud and privacy ---

def test_scenario_h_no_private_data_leaves_and_no_cloud_path_exists(tmp_path):
    w = World(tmp_path)
    w.todos.add("call Dr Mensah about the biopsy")
    w.notes.create("secret plans", "account 4417")
    task = w.approved(RESEARCH, "h")
    w.svc.run(task.id)
    assert w.research_calls == ["AI agent frameworks"]  # only the topic is searched, never a to-do or a note
    # a web step after a step that reads private data is refused before anything is stored
    leak = validate([ProposedStep("read", "tool.read_note", {"name": "secret plans"}),
                     ProposedStep("search", "tool.search_web", {"query": "agent frameworks"}, ("read",))],
                    w.svc.context("look it up"))
    assert {i.code for i in leak.errors} == {"private_data_to_web"}
    # Cloud and Backup entries run no task; a cloud send can never be a step; the approval is never the model's
    assert not decompose(PLAN, ValidationContext("private", "cloud", CONDITIONS)).ok
    assert {i.code for i in validate([ProposedStep("c", "cloud.send", {"text": "hi"})],
                                     w.svc.context("hi")).errors} == {"cloud_not_a_step"}
    import inspect

    import personal_agent.task_executor as executor
    import personal_agent.task_runners as runners
    import personal_agent.task_service as service
    for module in (executor, runners, service):
        source = inspect.getsource(module)
        assert "cloud_gateway" not in source and "cloud_reply" not in source and "fallback" not in source.lower() \
            or module is executor


def test_scenario_h_a_failing_model_is_never_swapped_for_another(tmp_path):
    w = World(tmp_path)

    class ServerError(Exception):
        status_code = 503

    calls = []

    def failing(request, tasks, available, from_todos):
        calls.append(1)
        raise ServerError("upstream unavailable")

    w.services.plan_model = failing
    task = w.approved(PLAN, "h2")
    w.svc.run(task.id)
    plan = w.svc.store.steps(task.id)[0]
    assert (plan.status, plan.error_class, plan.attempts) == ("skipped", "provider", 3)  # retried, same model only
    assert len(calls) == 3 and titles(w) == []  # the adds waited for the plan, so nothing was added


# --- existing task files ---

@pytest.mark.parametrize("version", [1, 2])
def test_an_older_task_file_is_upgraded_in_place(tmp_path, version):
    path = tmp_path / "tasks.db"
    with sqlite3.connect(path, isolation_level=None) as conn:
        for v in range(1, version + 1):
            for statement in ts.MIGRATIONS[v].split(";"):
                if statement.strip():
                    conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {version}")
        conn.execute("INSERT INTO tasks (id, owner, objective, plan_source, status, max_steps, max_attempts_per_step,"
                     " max_total_attempts, created_at, updated_at) VALUES ('old', 'local', 'kept', 'code', "
                     "'completed', 5, 3, 10, '2026-11-01T00:00:00+00:00', '2026-11-01T00:00:00+00:00')")
    store = TaskStore(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == ts.SCHEMA_VERSION == 3
    assert store.get_task("old").objective == "kept" and store.find_by_client_token("anything") is None


# --- safety: the allergy guard and the food-choice restriction apply to every task step ---

def allergic(world, fact="I'm allergic to shellfish"):
    from personal_agent import allergy_guard
    world.services.allergies = lambda request: allergy_guard.stated_allergies([fact], request)


def test_a_food_choice_task_is_restricted_while_an_allergy_is_known(tmp_path):
    w = World(tmp_path)
    allergic(w)
    task = w.approved("research the best shrimp recipes and save them in my notes", "food")
    w.svc.run(task.id)
    research, save = w.svc.store.steps(task.id)
    assert (research.error_code, save.status) == ("allergy_restricted", "skipped")
    assert w.research_calls == [] and w.notes.list() == []  # nothing looked up, nothing saved


def test_a_model_plan_that_suggests_the_allergen_is_guarded(tmp_path):
    w = World(tmp_path)
    allergic(w)
    w.services.plan_model = lambda request, tasks, available, from_todos: (
        "1. Cook garlic shrimp for dinner.\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(tasks, 2)))
    task = w.approved("plan my day: cook dinner, email Sam", "plan-food")
    w.svc.run(task.id)
    plan = w.svc.store.steps(task.id)[0].result["plan"]
    assert "garlic shrimp" not in plan.lower() and "allergic to shellfish" in plan
