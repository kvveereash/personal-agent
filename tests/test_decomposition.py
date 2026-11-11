"""G2.3: decomposition templates (decomposition.py), offline. Template selection, arguments, dependencies, stable ids,
whole-plan rejection, missing requirements, privacy, hosted rules, confirmation, references between steps, no
duplicate to-dos, and that nothing runs or is stored. No model, tool or network is used."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from personal_agent import decomposition as dc
from personal_agent.capabilities import BY_ID
from personal_agent.planner import plan_tasks
from personal_agent.research_save import note_name, parse_research_task
from personal_agent.task_validation import ProposedStep, ValidationContext, required_confirmation, validate

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = frozenset({"web", "memory", "model_routes"})
PRIVATE = ValidationContext("private", conditions=CONDITIONS)
HOSTED = ValidationContext("hosted", conditions=CONDITIONS)
PLAN = "plan my day: gym 1h, groceries 30m, call the bank"
RESEARCH = "research the best AI agent frameworks and save the findings in my notes"


def ids(draft):
    return [s.step.id for s in draft.steps]


# --- template selection ---

@pytest.mark.parametrize("request_text,template", [
    (PLAN, dc.PLAN_AND_ADD),
    ("plan my day: write the report 2h, lunch 1h", dc.PLAN_AND_ADD),
    (RESEARCH, dc.RESEARCH_AND_SAVE),
    ("find sources on intermittent fasting and save them to a note", dc.RESEARCH_AND_SAVE),
])
def test_supported_requests_get_their_template(request_text, template):
    draft = dc.decompose(request_text, PRIVATE)
    assert draft is not None and draft.template == template and draft.ok, draft and draft.validation.errors


@pytest.mark.parametrize("request_text", [
    "what is the capital of France?", "plan my week", "research tea and add the key points to my to-dos",
    "research the history of tea", "add buy milk to my to-dos", "delete #3", "", "   ", "save a note called x: y",
])
def test_anything_else_stays_ordinary_chat(request_text):
    assert dc.decompose(request_text, PRIVATE) is None


def test_non_text_is_not_a_task():
    assert dc.decompose(None, PRIVATE) is None and dc.decompose(42, PRIVATE) is None


# --- plan_and_add ---

def test_plan_and_add_steps_arguments_and_dependencies():
    draft = dc.decompose(PLAN, PRIVATE)
    assert ids(draft) == ["plan", "check_list", "add_1", "add_2", "add_3"]
    plan, check, *adds = draft.steps
    assert (plan.step.capability, plan.step.arguments) == ("plan.day", {"text": PLAN})
    assert (check.step.capability, check.step.arguments) == ("todos.list", {"action": "list"})
    assert [a.step.arguments for a in adds] == [{"action": "add", "title": t} for t in plan_tasks(PLAN)]
    assert all(a.step.capability == "todos.add" and a.step.depends_on == ("plan", "check_list") for a in adds)
    assert draft.expected_outcome == {"todo_titles": plan_tasks(PLAN)}
    assert [s.id for s in draft.validation.steps][:2] == ["plan", "check_list"]


def test_plan_and_add_never_adds_what_is_already_on_the_list():
    draft = dc.decompose(PLAN, PRIVATE, existing_todos=["GYM   1h", "something else"])
    assert [s.step.arguments.get("title") for s in draft.steps[2:]] == ["groceries 30m", "call the bank"]
    assert draft.already_done == ("gym 1h",)
    assert dc.decompose(PLAN, PRIVATE, existing_todos=plan_tasks(PLAN)) is None  # all there: just a plan


def test_the_titles_are_the_ones_the_chat_plan_offer_adds():
    # chat._plan_answer: new = [t for t in tasks if " ".join(t.split()).casefold() not in known]
    known = {"groceries 30m"}
    chat_offer = [t for t in plan_tasks(PLAN) if " ".join(t.split()).casefold() not in known]
    draft = dc.decompose(PLAN, PRIVATE, existing_todos=["Groceries 30m"])
    assert [s.step.arguments["title"] for s in draft.steps[2:]] == chat_offer


# --- research_and_save ---

def test_research_and_save_steps_and_the_reference_to_the_research_result():
    draft = dc.decompose(RESEARCH, PRIVATE, existing_notes=["Research AI agent frameworks"])
    research, save = draft.steps
    query = parse_research_task(RESEARCH).query
    assert (research.step.capability, research.step.arguments) == ("research.answer", {"text": query})
    name = note_name(query, {"research-ai-agent-frameworks"})
    assert name != "Research AI agent frameworks"  # an existing note's name is never reused
    assert save.step.capability == "tool.create_note" and save.step.depends_on == ("research",)
    assert save.step.arguments == {"name": name, "content": {"$result": "research", "field": "note_content"}}
    assert draft.expected_outcome == {"note_name": name, "query": query}


def test_no_finding_or_source_is_written_by_the_template():
    draft = dc.decompose(RESEARCH, PRIVATE)
    content = draft.steps[1].step.arguments["content"]
    assert content == {"$result": "research", "field": "note_content"}  # only what the research step produces
    assert "http" not in repr(draft) and "source" not in repr(draft.steps[1].step.arguments)


# --- stable identity, validation and rejection ---

def test_the_same_request_gives_the_same_steps():
    a, b = dc.decompose(PLAN, PRIVATE), dc.decompose(PLAN, PRIVATE)
    assert [s.step for s in a.steps] == [s.step for s in b.steps]
    c, d = dc.decompose(RESEARCH, PRIVATE), dc.decompose(RESEARCH, PRIVATE)
    assert [s.step for s in c.steps] == [s.step for s in d.steps]


def test_every_draft_passes_validation_and_carries_the_registry_s_classes():
    for draft in (dc.decompose(PLAN, PRIVATE), dc.decompose(RESEARCH, PRIVATE)):
        assert draft.ok and validate([s.step for s in draft.steps], PRIVATE).ok
        for s in draft.steps:
            cap = BY_ID[s.step.capability]
            assert s.privacy == str(cap.privacy) and s.required_confirm == required_confirmation(cap)
            assert s.purpose and s.expected


def test_confirmation_levels_are_the_registry_s():
    plan = {s.step.id: s.required_confirm for s in dc.decompose(PLAN, PRIVATE).steps}
    assert plan == {"plan": "none", "check_list": "none", "add_1": "task", "add_2": "task", "add_3": "task"}
    research = {s.step.id: s.required_confirm for s in dc.decompose(RESEARCH, PRIVATE).steps}
    assert research == {"research": "none", "save_note": "task"}
    assert {s.confirm for s in dc.decompose(PLAN, PRIVATE).validation.steps} == {"none", "task"}


def test_privacy_classes_and_flow():
    research = dc.decompose(RESEARCH, PRIVATE)
    assert [s.privacy for s in research.steps] == ["public-web", "private-data"]  # web first, then saved
    assert {s.privacy for s in dc.decompose(PLAN, PRIVATE).steps} == {"private-data"}


@pytest.mark.parametrize("context,request_text,code", [
    (ValidationContext("private", conditions=CONDITIONS - {"web"}), RESEARCH, "condition_unmet"),
    (ValidationContext("private", conditions=CONDITIONS - {"model_routes"}), PLAN, "condition_unmet"),
    (ValidationContext("private", entry="cloud", conditions=CONDITIONS), PLAN, "entry_not_local"),
    (ValidationContext("private", conditions=CONDITIONS, max_steps=3), PLAN, "too_many_steps"),
])
def test_a_draft_with_any_invalid_step_is_refused_whole(context, request_text, code):
    draft = dc.decompose(request_text, context)
    assert draft is not None and not draft.ok and draft.validation.steps == ()
    assert code in {i.code for i in draft.validation.errors}
    with pytest.raises(ValueError):
        draft.validation.step_specs()


def test_both_templates_are_allowed_on_the_hosted_app():
    assert dc.decompose(PLAN, HOSTED).ok
    assert dc.decompose(RESEARCH, HOSTED).ok  # the request names notes: the note tool is offered


def test_a_hosted_template_still_follows_the_minimal_tool_rule(monkeypatch):
    monkeypatch.setattr(dc, "parse_research_task", lambda r: parse_research_task(RESEARCH))
    draft = dc.research_and_save("research AI agent frameworks please", HOSTED)  # names no notes
    assert not draft.ok and {i.code for i in draft.validation.errors} == {"hosted_tool_not_offered"}


# --- references between steps (the G2.2 revision) ---

def test_references_must_point_at_a_dependency_and_fill_text():
    ctx = PRIVATE
    ok = [ProposedStep("r", "research.answer", {"text": "tea"}),
          ProposedStep("n", "tool.create_note", {"name": "Tea", "content": {"$result": "r", "field": "x"}}, ("r",))]
    assert validate(ok, ctx).ok
    not_waiting = [ok[0], dataclasses.replace(ok[1], depends_on=())]
    assert ("invalid_reference", 1) in [(i.code, i.step) for i in validate(not_waiting, ctx).errors]
    to_int = [ok[0], ProposedStep("c", "tool.complete_todo", {"todo_id": {"$result": "r"}}, ("r",))]
    assert any(i.code == "invalid_arguments" for i in validate(to_int, ctx).errors)
    to_nowhere = [ProposedStep("n", "tool.create_note", {"name": "x", "content": {"$result": "ghost"}}, ("ghost",))]
    assert "missing_dependency" in {i.code for i in validate(to_nowhere, ctx).errors}


# --- nothing runs, nothing is stored, nothing is recorded ---

def test_decomposition_runs_nothing_and_stores_nothing(tmp_path, monkeypatch):
    import personal_agent.todos as todos
    for name in ("add", "complete", "delete"):
        monkeypatch.setattr(todos.TodoStore, name, lambda *a, **k: pytest.fail("a store was changed"))
    before = set(tmp_path.iterdir())
    for request_text in (PLAN, RESEARCH):
        assert dc.decompose(request_text, PRIVATE).ok
    assert set(tmp_path.iterdir()) == before
    text = (ROOT / "src" / "personal_agent" / "decomposition.py").read_text(encoding="utf-8")
    for forbidden in ("personal_agent.tools", "personal_agent.llm", "personal_agent.agent", "personal_agent.chat",
                      "task_store import TaskStore", "litellm", "crewai", "personal_agent.web"):
        assert forbidden not in text, forbidden


def test_the_draft_record_holds_no_request_content():
    secret = "plan my day: see Dr Mensah about the biopsy 1h, pay 4417 rent 30m"
    draft = dc.decompose(secret, PRIVATE)
    record = repr(draft.validation.record())
    for part in ("Mensah", "biopsy", "4417"):
        assert part not in record
    assert re.fullmatch(r"\{.*\}", record)
