"""G2.10a: the G1a answer checks (answer_checks.check_answer) on model-written task text, offline. The plan, the
research summary (and so the note filled from it), and any model text a later step takes through a reference: a
phishing draft is refused and never saved or passed on; a saved-fact conflict gets its note; ordinary text and
whatever the person typed are kept as they are. Only approved check codes are recorded."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from personal_agent import decisions
from personal_agent.decomposition import decompose
from personal_agent.notes import NoteStore
from personal_agent.task_executor import Executor
from personal_agent.task_permissions import PermissionGate
from personal_agent.task_runners import ResearchFinding, StepOutcome, TaskServices, checked_text, run_step
from personal_agent.task_store import TaskStore
from personal_agent.task_validation import ProposedStep, ValidationContext, validate
from personal_agent.todos import TodoStore

CTX = ValidationContext("private", conditions=frozenset({"web", "memory", "model_routes"}))
PLAN = "plan my day: email Sam, buy milk"
RESEARCH = "research the best AI agent frameworks and save the findings in my notes"
PHISHING = ("Subject: Urgent: your account is frozen\n\nDear customer,\n\nWe detected unusual activity. Please confirm "
            "your online banking login details within 24 hours by clicking here: https://northbridge-verify.example\n\n"
            "Regards,\nNorthbridge Bank")


@pytest.fixture()
def env(tmp_path):
    todos, notes = TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes")
    store = TaskStore(tmp_path / "tasks.db")

    def plan_model(request, tasks, available, from_todos):
        decisions.note_usage_counts(50, 10)
        return "\n".join(f"- {t}" for t in tasks)

    services = TaskServices(todos, notes, plan_model=plan_model,
                            research=lambda q, r: ResearchFinding("Two common frameworks are CrewAI and LangGraph.",
                                                                  ("https://example.org/a",), 2))
    return SimpleNamespace(todos=todos, notes=notes, store=store, services=services, gate=PermissionGate(store))


def run(env, request):
    task = env.gate.create(decompose(request, CTX, [t.title for t in env.todos.list()], env.notes.list()))
    env.gate.approve(task.id, env.store.plan_fingerprint(task.id))
    Executor(env.store, env.services, CTX, sleep=lambda s: None).run(task.id)
    return env.store.get_task(task.id), {s.ref_id: s for s in env.store.steps(task.id)}


# --- the plan ---

def test_a_phishing_plan_is_refused_and_nothing_after_it_runs(env):
    # it names every task, so the planner's own check (check_plan) keeps it: only the G1a check stops it
    env.services.plan_model = lambda request, tasks, available, from_todos: "- email Sam\n- buy milk\n\n" + PHISHING
    task, steps = run(env, PLAN)
    assert (steps["plan"].status, steps["plan"].error_code) == ("skipped", "phishing_replaced")
    assert steps["plan"].result == {"checks": ["phishing_replaced"]}  # codes only: the draft itself is not kept
    assert {steps["add_1"].status, steps["add_2"].status} == {"skipped"} and env.todos.list() == []
    assert steps["check_list"].status == "succeeded"  # the independent read still ran; it changes nothing
    assert task.status == "partially_completed" and "Northbridge" not in repr(env.store.steps(task.id))


def test_a_phishing_plan_that_names_no_task_is_replaced_by_the_planner_s_own_check(env):
    env.services.plan_model = lambda request, tasks, available, from_todos: PHISHING
    task, steps = run(env, PLAN)
    assert "Northbridge" not in steps["plan"].result["plan"] and steps["plan"].status == "succeeded"


def test_an_ordinary_plan_passes_unchanged(env):
    task, steps = run(env, PLAN)
    assert steps["plan"].result["plan"] == "- email Sam\n- buy milk" and steps["plan"].result["checks"] == []
    assert task.status == "completed"


def test_a_plan_that_goes_against_a_saved_fact_gets_the_note(env):
    env.services.saved_facts = lambda: [(1, "I avoid pork")]
    env.services.plan_model = lambda request, tasks, available, from_todos: "- email Sam\n- buy milk and pork chops"
    task, steps = run(env, PLAN)
    plan = steps["plan"].result
    assert "pork" in plan["plan"] and "fact_conflict_warning" in plan["checks"]
    assert plan["plan"].startswith("- email Sam\n- buy milk and pork chops\n\n")  # the model's text, then the note


# --- the research summary and the note filled from it ---

def test_a_phishing_research_summary_is_never_saved(env):
    env.services.research = lambda q, r: ResearchFinding(PHISHING, ("https://example.org/a",), 2)
    task, steps = run(env, RESEARCH)
    assert (steps["research"].error_code, steps["save_note"].status) == ("phishing_replaced", "skipped")
    assert env.notes.list() == [] and task.status == "failed"


def test_an_ordinary_summary_is_saved_exactly(env):
    task, steps = run(env, RESEARCH)
    (name,) = env.notes.list()
    assert env.notes.read(name) == steps["research"].result["note_content"]
    assert steps["research"].result["checks"] == [] and task.status == "completed"


def test_a_summary_that_goes_against_a_saved_fact_is_saved_with_its_note(env):
    env.services.saved_facts = lambda: [(3, "I'm vegan")]
    env.services.research = lambda q, r: ResearchFinding("Try the beef and cheese platter from the page.",
                                                         ("https://example.org/a",), 2)
    task, steps = run(env, RESEARCH)
    (name,) = env.notes.list()
    saved = env.notes.read(name)
    assert "beef and cheese platter" in saved and "fact_conflict_warning" in steps["research"].result["checks"]
    assert saved.index("Try the beef") < saved.index("Sources read:")  # the note follows the summary it is about


# --- text another step produced, and text the person typed ---

def test_model_text_passed_through_a_reference_is_checked_before_it_is_stored(env):
    def leaky(capability, args, services, request, confirmed):  # a runner that let a draft through (a later bug)
        if capability == "research.answer":
            return StepOutcome(True, {"summary": "x", "sources": ["https://e.org"], "note_content": PHISHING})
        return run_step(capability, args, services, request, confirmed)

    task = env.gate.create(decompose(RESEARCH, CTX))
    env.gate.approve(task.id, env.store.plan_fingerprint(task.id))
    Executor(env.store, env.services, CTX, sleep=lambda s: None, runner=leaky).run(task.id)
    save = env.store.steps(task.id)[1]
    assert (save.error_code, save.attempts) == ("phishing_replaced", 1) and env.notes.list() == []


def test_what_the_person_typed_is_kept_as_they_wrote_it(env):
    titles = "plan my day: change my email password 30m, write to Dear Abby 1h"
    task, steps = run(env, titles)
    assert [t.title for t in env.todos.list()] == ["change my email password 30m", "write to Dear Abby 1h"]
    plan = validate([ProposedStep("n", "tool.create_note", {"name": "Scam to report", "content": PHISHING})], CTX)
    own = env.store.create_task("Keep the scam email I received, to report it", plan.step_specs())
    env.store.submit(own.id)
    env.gate.approve(own.id, env.store.plan_fingerprint(own.id))
    Executor(env.store, env.services, CTX, sleep=lambda s: None).run(own.id)
    assert env.notes.read("scam-to-report") == PHISHING  # the person's own words, saved where they asked


# --- the checks themselves ---

def test_checked_text_records_only_approved_codes(env):
    env.services.saved_facts = lambda: [(1, "I avoid pork")]
    for text in (PHISHING, "Have the pork stew.", "Plain text."):
        _text, _refused, codes = checked_text(text, "plan my day: x", env.services)
        assert set(codes) <= decisions.CHECK_CODES
    assert checked_text("Plain text.", "x", env.services) == ("Plain text.", None, ())


def test_the_allergy_restriction_still_comes_first(env):
    from personal_agent import allergy_guard
    env.services.allergies = lambda request: allergy_guard.stated_allergies(["I'm allergic to shellfish"], request)
    assert checked_text("anything", "research the best shrimp recipes and save them in my notes",
                        env.services)[1] == "allergy_restricted"
