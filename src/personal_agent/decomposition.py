"""G2.3: decomposition. A supported request becomes a draft task: a short list of steps, each a registered capability
with typed arguments, its dependencies, what it is for, what it should produce, its privacy class and the confirmation
the registry requires. Code templates only; nothing here runs a tool, calls a model or stores anything.

Two templates, the two multi-step paths the app already has (docs/g2.3-decomposition.md):
- plan_and_add: the planner's request with its tasks ("plan my day: gym 1h, groceries 30m") becomes the plan, a read
  of the to-do list, and one add per task not already on it (the same titles the chat's plan offer adds).
- research_and_save: a research request that asks for a note ("research X and save the findings in my notes")
  becomes the research step (search, the page read, a summary written only from that page) and the note that saves
  it, filled from the research step's own result. Nothing is invented: the content is a reference to what the
  research step produces, and the step that saves it waits for it.
Any other request is not a task: decompose() returns None and the ordinary chat answers it. Every draft is checked by
task_validation.validate() before anyone sees it; a draft with any invalid step is refused whole (Draft.ok False).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from personal_agent.capabilities import BY_ID
from personal_agent.planner import is_planning_request, plan_tasks
from personal_agent.research_save import NOTE, note_name, parse_research_task
from personal_agent.task_validation import (ProposedStep, ValidationContext, ValidationResult, required_confirmation,
                                            validate)

PLAN_AND_ADD = "plan_and_add"
RESEARCH_AND_SAVE = "research_and_save"
TEMPLATES = (PLAN_AND_ADD, RESEARCH_AND_SAVE)


@dataclass(frozen=True)
class DraftStep:
    step: ProposedStep
    purpose: str  # one plain sentence, written by code
    expected: str  # what the step should produce, checked later from its own result (G2.7)
    privacy: str  # the capability's registry privacy class
    required_confirm: str  # the registry's minimum (task_validation.required_confirmation)


@dataclass(frozen=True)
class Draft:
    template: str
    objective: str
    steps: tuple[DraftStep, ...]
    validation: ValidationResult
    # what the whole task should achieve, for task-level verification (G2.7): code-built, never a model's words
    expected_outcome: dict = field(default_factory=dict)
    already_done: tuple[str, ...] = ()  # items left out because they are already there (no duplicate to-dos)

    @property
    def ok(self) -> bool:
        return self.validation.ok


def _draft(template: str, objective: str, steps: list[tuple[ProposedStep, str, str]], context: ValidationContext,
           expected_outcome: dict, already_done: Iterable[str] = ()) -> Draft:
    drafted = tuple(DraftStep(p, purpose, expected, str(BY_ID[p.capability].privacy),
                              required_confirmation(BY_ID[p.capability])) for p, purpose, expected in steps)
    checked = validate([d.step for d in drafted], ValidationContext(context.app, context.entry, context.conditions,
                                                                    objective, context.max_steps))
    return Draft(template, objective, drafted, checked, expected_outcome, tuple(already_done))


def plan_and_add(request: str, context: ValidationContext, existing_todos: Iterable[str] = ()) -> Draft | None:
    """The planner's request with tasks: plan, read the list, add each task that is not on it yet. None when the
    request is not a planning request with tasks, or every task is already on the list (then it is just a plan)."""
    if not is_planning_request(request):
        return None
    tasks = plan_tasks(request)
    if not tasks:
        return None
    known = {" ".join(t.split()).casefold() for t in existing_todos}
    new = [t for t in tasks if " ".join(t.split()).casefold() not in known]
    done = [t for t in tasks if t not in new]
    if not new:
        return None
    steps = [(ProposedStep("plan", "plan.day", {"text": request}, (), None, "Plan the tasks"),
              "Put the tasks in order with their times (by code when every task has a duration, otherwise by the "
              "local model, checked by code). Changes nothing.",
              "an ordered plan naming every task"),
             (ProposedStep("check_list", "todos.list", {"action": "list"}, (), None, "Read the to-do list"),
              "Read the to-do list so nothing already on it is added twice. Changes nothing.",
              "the current to-do list")]
    for i, title in enumerate(new, start=1):
        # the same code path the chat's plan offer uses (run_todo_request with an "add" TodoRequest)
        steps.append((ProposedStep(f"add_{i}", "todos.add", {"action": "add", "title": title},
                                   ("plan", "check_list"), None, f"Add a to-do: {title}"),
                      f"Add \"{title}\" to the to-do list.",
                      f"a to-do titled \"{title}\""))
    return _draft(PLAN_AND_ADD, request, steps, context, {"todo_titles": list(new)}, done)


def research_and_save(request: str, context: ValidationContext, existing_notes: Iterable[str] = ()) -> Draft | None:
    """Research that asks for a note: research (search, read a page, summarise only that page), then save the summary
    as a new note. None for any other request (research to to-dos, or research with nowhere to save it)."""
    task = parse_research_task(request)
    if task is None or task.destination != NOTE:
        return None
    from personal_agent.notes import note_filename  # names or file stems: compared as the notes store names files

    taken = set()
    for existing in existing_notes:
        try:
            taken.add(note_filename(existing)[:-3])
        except ValueError:
            continue
    name = note_name(task.query, taken)
    steps = [(ProposedStep("research", "research.answer", {"text": task.query}, (), None, "Research the topic"),
              f"Search the web for \"{task.query}\", read a page from the results, and summarise only what that "
              "page says. Sends the search words only, never your notes, to-dos or memories.",
              "a summary written from at least one page that was read, with that page as its source"),
             (ProposedStep("save_note", "tool.create_note",
                           {"name": name, "content": {"$result": "research", "field": "note_content"}},
                           ("research",), None, f"Save the note \"{name}\""),
              f"Save the research summary as a new note called \"{name}\". An existing note is never overwritten.",
              f"a note called \"{name}\" holding exactly the summary the research step produced")]
    return _draft(RESEARCH_AND_SAVE, request, steps, context, {"note_name": name, "query": task.query})


def decompose(request: str, context: ValidationContext, existing_todos: Iterable[str] = (),
              existing_notes: Iterable[str] = ()) -> Draft | None:
    """The draft task for a supported request, or None: then it is not a task, and the ordinary chat answers it.
    existing_todos and existing_notes (titles and note names) are read locally by the caller, to leave out what is
    already there; they are never sent anywhere."""
    if not isinstance(request, str) or not request.strip():
        return None
    for build in (lambda: plan_and_add(request, context, existing_todos),
                  lambda: research_and_save(request, context, existing_notes)):
        draft = build()
        if draft is not None:
            return draft
    return None


__all__ = ["Draft", "DraftStep", "PLAN_AND_ADD", "RESEARCH_AND_SAVE", "TEMPLATES", "decompose", "plan_and_add",
           "research_and_save"]
