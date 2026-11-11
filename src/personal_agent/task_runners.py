"""G2.5: how a task step's capability actually runs. Each runner calls the code that capability already uses (the
to-do and note tools, the planner, the research path), and reports what that code itself returned: never a model's
account of it. Nothing here decides whether a step may run (task_validation, task_permissions and task_store do),
and nothing here retries (task_executor's policy does).

A writing tool's own ActionResult (action_claims.py) is the proof that something was stored; text that only sounds
like success is not. A model call goes through the session's own model (assistant.plan, assistant.summarise),
whose provider path already applies the hosted app's shared token budget (budget.guarded), so a task cannot go around
it. Its tokens are measured by the decision record's usage sink and returned, never estimated.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

from personal_agent import decisions
from personal_agent.failures import FailureKind, classify
from personal_agent.planner import available_time, check_plan, plan_tasks, structured_plan

# Provider failures worth another attempt after a pause: the request may well work a moment later. Everything else
# (a daily limit, a refused key, a missing model, a request too large, the app's own budget) fails the same way again.
TRANSIENT_KINDS = frozenset({FailureKind.RATE_MINUTE, FailureKind.TIMEOUT, FailureKind.UNREACHABLE,
                             FailureKind.SERVER})
_TODO_LINE = re.compile(r"#(\d+) \[[ x]\] ")


@dataclass(frozen=True)
class StepOutcome:
    ok: bool
    result: dict = field(default_factory=dict)  # the code's own result, stored with the step
    effect: str = "none"  # none, applied, unknown: what this attempt changed
    error_class: str | None = None
    error_code: str | None = None
    applied_ref: str | None = None  # what was created or changed: "todo:5", "note:trip-ideas"
    tokens: int = 0  # measured, not estimated
    transient: bool = False  # a provider failure that may work on a later attempt
    retry_after_s: float | None = None


@dataclass(frozen=True)
class ResearchFinding:
    """What the research path found: the summary is written only from the pages read, and sources are those pages."""
    summary: str | None
    sources: tuple[str, ...]
    searched: int


@dataclass
class TaskServices:
    """What the runners may use: the person's own stores, and the session's own model and research. Nothing else."""
    todos: object
    notes: object
    facts: object | None = None
    plan_model: Callable[[str, list[str], str | None, bool], str] | None = None  # assistant.plan
    research: Callable[[str, str], ResearchFinding] | None = None  # (query, request) -> finding
    provider_name: str = "local"
    # G2.9: called before every model call; raises BudgetRefused to refuse it, and may return a callable run after
    # the call however it ends (the hosted app's concurrency slot is released there)
    before_model_call: Callable[[str], Callable[[], None] | None] = lambda kind: None
    after_model_call: Callable[[int], None] = lambda tokens: None  # charges measured tokens the moment a call returns
    # G2.10: the allergies the person stated (saved memories and the request), for the allergy guard and the
    # food-choice restriction on every model-written text a task produces, as on every chat answer
    allergies: Callable[[str], list] = lambda request: []
    # G2.10a: the saved facts as (id, text), read locally, for the G1a answer checks (answer_checks.check_answer)
    saved_facts: Callable[[], list] = lambda: []


class BudgetRefused(Exception):
    """A model call refused before it was made: the task's own token ceiling, or the hosted app's message quota,
    daily budget or concurrency limit. code: which (content-free)."""

    def __init__(self, code: str = "task_token_ceiling"):
        super().__init__(code)
        self.code = code


def _model(services: TaskServices, kind: str, call: Callable[[], object]) -> tuple[object, int]:
    """One model call, after the task budget allows it, with its measured tokens."""
    from personal_agent.llm import measured_usage

    release = services.before_model_call(kind)
    previous = decisions.begin_usage()
    try:
        with measured_usage():  # G2.10a: a local stream reports its tokens too (it asks for none in chat)
            value = call()
    finally:
        used = decisions.end_usage(previous)
        tokens = int(used.get("prompt", 0)) + int(used.get("completion", 0))
        if tokens:
            services.after_model_call(tokens)  # spent, so charged now: a crash after this cannot lose it
        if callable(release):
            release()
    return value, tokens


def _failure(exc: BaseException, services: TaskServices, effect: str, tokens: int = 0) -> StepOutcome:
    if isinstance(exc, BudgetRefused):
        return StepOutcome(False, effect="none", error_class="budget_exhausted", error_code=exc.code, tokens=tokens)
    failure = classify(exc, SimpleNamespace(name=services.provider_name))
    if failure.kind == FailureKind.BUDGET:
        return StepOutcome(False, effect="none", error_class="budget_exhausted", error_code="hosted_budget",
                           tokens=tokens, retry_after_s=failure.retry_after_s)
    if failure.kind == FailureKind.EMPTY:
        return StepOutcome(False, effect=effect, error_class="model_failure", error_code="empty", tokens=tokens)
    return StepOutcome(False, effect=effect, error_class="provider", error_code=str(failure.kind), tokens=tokens,
                       transient=failure.kind in TRANSIENT_KINDS, retry_after_s=failure.retry_after_s)


def _write(kind: str, actions: list, call: Callable[[], str]) -> StepOutcome:
    """A writing tool, judged by its own ActionResult only (the tool appends it to `actions`)."""
    try:
        text = call()
    except Exception as exc:  # raised mid-write: whether anything was stored is not known
        return StepOutcome(False, effect="unknown", error_class="tool_rejected", error_code=type(exc).__name__[:60])
    report = actions[-1] if actions else None
    if report is not None and report.rejected:
        return StepOutcome(False, {"refused": report.rejected}, "none", "tool_rejected", f"{kind}_refused")
    if report is not None and report.saved:
        ref = None
        if kind == "todo" and (m := _TODO_LINE.match(report.saved)):
            ref = f"todo:{m.group(1)}"
        elif kind == "note":
            ref = f"note:{report.alias}"
        return StepOutcome(True, {"saved": report.saved, "title": report.title}, "applied", applied_ref=ref)
    if report is not None and report.changed:
        return StepOutcome(True, {"changed": report.changed}, "applied")
    if text.startswith(("Already on the list", "A note with the same text already exists")):
        return StepOutcome(True, {"already": text}, "none")  # it was there before: nothing added, nothing duplicated
    return StepOutcome(False, {"reply": text[:300]}, "none", "tool_rejected", "no_result")


def checked_text(text: str, request: str, services: TaskServices) -> tuple[str | None, str | None, tuple[str, ...]]:
    """A model's text through every check a chat answer gets, in the same order (ChatSession._checked): the allergy
    guard and the food-choice restriction, then the G1a answer checks (answer_checks.check_answer): a phishing draft
    is refused outright, and a conflict with a saved intolerance, food someone avoids or diet gets its note. Invented
    to-dos are not checked here: a plan and a research summary list new items on purpose, as on the chat's own plan
    and research routes. Returns (text, refusal code or None, check codes); the codes are decisions.CHECK_CODES."""
    from personal_agent import allergy_guard
    from personal_agent.answer_checks import _forms, avoid_facts, check_answer

    allergies = services.allergies(request)
    if allergies and allergy_guard.restricted_answer(request, allergies) is not None:
        return None, "allergy_restricted", ()
    codes: tuple[str, ...] = ()
    if allergies:
        guarded = allergy_guard.guard(text, allergies, request=request)
        text, codes = guarded.text, tuple(guarded.codes)
    try:
        saved = list(services.saved_facts())
    except Exception:
        saved = []
    covered = {form for a in allergies for term in a.clear for form in (_forms(term) or (term,))}
    facts = [f for f in avoid_facts(saved) if not set(f.terms) <= covered]  # what the guard covers is not noted twice
    result = check_answer(text, facts=facts, check_todos=False)
    if "phishing_replaced" in result.codes:
        return None, "phishing_replaced", codes + result.codes
    return result.text, None, codes + result.codes


def run_plan(arguments: dict, services: TaskServices) -> StepOutcome:
    request = arguments["text"]
    tasks = plan_tasks(request)
    from_todos = False
    if not tasks:
        tasks, from_todos = [t.title for t in services.todos.list()], True
    if not tasks:
        return StepOutcome(False, effect="none", error_class="tool_rejected", error_code="nothing_to_plan")
    plan = structured_plan(request, tasks)  # every task has a duration: code plans, no model call
    if plan is not None:
        return StepOutcome(True, {"plan": plan, "by": "code", "tasks": tasks})
    if services.plan_model is None:
        return StepOutcome(False, effect="none", error_class="tool_rejected", error_code="no_model")
    try:
        answer, tokens = _model(services, "plan",
                                lambda: services.plan_model(request, tasks, available_time(request), from_todos))
    except Exception as exc:
        return _failure(exc, services, "none")
    kept, refused, codes = checked_text(check_plan(answer, tasks, request), request, services)
    if refused:
        return StepOutcome(False, {"checks": list(codes)}, effect="none", error_class="tool_rejected",
                           error_code=refused, tokens=tokens)
    return StepOutcome(True, {"plan": kept, "by": "model", "tasks": tasks, "checks": list(codes)}, tokens=tokens)


def run_research(arguments: dict, services: TaskServices, request: str = "") -> StepOutcome:
    if services.research is None:
        return StepOutcome(False, effect="none", error_class="tool_rejected", error_code="research_off")
    query = arguments["text"]
    if checked_text("", request or query, services)[1]:  # a food choice while an allergy is known: nothing looked up
        return StepOutcome(False, effect="none", error_class="tool_rejected", error_code="allergy_restricted")
    try:
        finding, tokens = _model(services, "research", lambda: services.research(query, request or query))
    except Exception as exc:
        return _failure(exc, services, "none")
    if not finding.sources or not finding.summary:
        # nothing was read, so nothing may be summarised or saved: the note step that waits for this is skipped
        return StepOutcome(False, {"searched": finding.searched, "sources": list(finding.sources)}, "none",
                           "tool_rejected", "nothing_read" if not finding.sources else "no_summary", tokens=tokens)
    summary, refused, codes = checked_text(finding.summary, request or query, services)
    if refused:  # nothing unsafe is kept, so the note that waits for this summary is never written
        return StepOutcome(False, {"checks": list(codes), "sources": list(finding.sources)}, "none",
                           "tool_rejected", refused, tokens=tokens)
    finding = ResearchFinding(summary, finding.sources, finding.searched)
    note = (f"{finding.summary}\n\nSources read: " + ", ".join(finding.sources) +
            f"\nRequest: {request or query}\nSearched the web for: {query}")
    return StepOutcome(True, {"summary": finding.summary, "sources": list(finding.sources),
                              "searched": finding.searched, "note_content": note, "checks": list(codes)},
                       tokens=tokens)


def run_step(capability: str, arguments: dict, services: TaskServices, request: str = "",
             confirmed: bool = False) -> StepOutcome:
    """Run one validated, claimed step. confirmed: the store shows this step's own approval (for a tool that asks)."""
    from personal_agent import tools as t

    confirm = (lambda _question: confirmed)  # a tool that asks gets the person's recorded answer, never a yes of its own
    todos, notes = services.todos, services.notes
    if capability == "plan.day":
        return run_plan(arguments, services)
    if capability == "research.answer":
        return run_research(arguments, services, request)
    if capability in ("todos.list", "tool.list_todos"):
        include = bool(arguments.get("include_done", False))
        text = t.ListTodosTool(store=todos)._run(include_done=include)
        return StepOutcome(True, {"items": [x.line() for x in todos.list(include_done=include)], "reply": text[:2000]})
    if capability in ("todos.add", "tool.add_todo"):
        tool = t.AddTodoTool(store=todos, actions=(acts := []))
        return _write("todo", acts, lambda: tool._run(title=arguments["title"]))
    if capability in ("todos.complete", "tool.complete_todo"):
        tool = t.CompleteTodoTool(store=todos, actions=(acts := []))
        return _write("todo", acts, lambda: tool._run(todo_id=arguments["todo_id"]))
    if capability in ("todos.delete", "tool.delete_todo"):
        tool = t.DeleteTodoTool(store=todos, confirm=confirm, actions=(acts := []))
        outcome = _write("todo", acts, lambda: tool._run(todo_id=arguments["todo_id"]))
        if not outcome.ok and outcome.error_code == "no_result" and not confirmed:
            return StepOutcome(False, outcome.result, "none", "confirmation_declined", "not_confirmed")
        return outcome
    if capability in ("tool.create_note", "notes.save"):
        tool = t.CreateNoteTool(store=notes, actions=(acts := []))
        return _write("note", acts, lambda: tool._run(name=arguments["name"], content=arguments["content"]))
    if capability in ("tool.read_note", "notes.read"):
        text = t.ReadNoteTool(store=notes)._run(name=arguments["name"])
        ok = not text.startswith("Error")
        return StepOutcome(ok, {"reply": text[:5000]}, "none", None if ok else "tool_rejected",
                           None if ok else "not_found")
    if capability in ("tool.list_notes", "notes.list"):
        return StepOutcome(True, {"notes": list(notes.list())})
    return StepOutcome(False, effect="none", error_class="tool_rejected", error_code="no_runner")


SUPPORTED = frozenset({"plan.day", "research.answer", "todos.list", "tool.list_todos", "todos.add", "tool.add_todo",
                       "todos.complete", "tool.complete_todo", "todos.delete", "tool.delete_todo",
                       "tool.create_note", "notes.save", "tool.read_note", "notes.read", "tool.list_notes",
                       "notes.list"})

__all__ = ["BudgetRefused", "ResearchFinding", "StepOutcome", "SUPPORTED", "TRANSIENT_KINDS", "TaskServices",
           "run_plan", "run_research", "run_step"]
