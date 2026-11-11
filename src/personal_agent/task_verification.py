"""G2.7: task-level verification. Did the task achieve what it set out to do? Steps that each reported success do not
answer that; the stores do. Every check here reads the person's own stores back (read-after-write) and compares them
with what the template expected and what each step recorded. A model's words are never evidence.

States:
- verified: every expected outcome is there, exactly as expected;
- partially_verified: some are, some are missing or wrong;
- failed_verification: none of the expected outcomes could be found as expected;
- unverifiable: an expected outcome could not be checked at all (a store could not be read, or the task names an
  outcome code has no way to check).
Only a verified task is completed (task_store.settle). Each check says what it looked for and what it found, so the
report can say exactly what is missing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from personal_agent.planner import missing_tasks
from personal_agent.task_store import TaskStore

VERIFIED, PARTIAL, FAILED, UNVERIFIABLE = "verified", "partially_verified", "failed_verification", "unverifiable"


@dataclass(frozen=True)
class Check:
    name: str  # what was checked, in plain words (code-written)
    passed: bool | None  # None: could not be checked
    detail: str = ""  # what was found, code-written


@dataclass(frozen=True)
class Verification:
    state: str
    checks: tuple[Check, ...] = ()
    missing: tuple[str, ...] = field(default_factory=tuple)

    def detail(self) -> dict:
        """For the store's verification_detail: the checks' names and results, which may name the person's own
        items (it stays in the local task store); task summaries and records carry only the state."""
        return {"checks": [[c.name, c.passed, c.detail] for c in self.checks], "missing": list(self.missing)}


def _norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _state(checks: list[Check]) -> str:
    if not checks:
        return UNVERIFIABLE
    if any(c.passed is None for c in checks):
        return UNVERIFIABLE if not any(c.passed for c in checks) else PARTIAL
    passed = sum(bool(c.passed) for c in checks)
    return VERIFIED if passed == len(checks) else PARTIAL if passed else FAILED


def _todo_checks(steps, todos, titles: list[str]) -> list[Check]:
    checks = []
    open_titles = [_norm(t.title) for t in todos.list()]
    by_id = {t.id: t for t in todos.list(include_done=True)}
    adds = {_norm(s.arguments.get("title", "")): s for s in steps if s.capability in ("todos.add", "tool.add_todo")}
    for title in titles:
        step = adds.get(_norm(title))
        count = open_titles.count(_norm(title))
        if step is None or step.status != "succeeded":
            checks.append(Check(f'to-do "{title}" added', False, "its step did not succeed"))
            continue
        if step.applied_ref and (m := re.fullmatch(r"todo:(\d+)", step.applied_ref)):
            item = by_id.get(int(m.group(1)))
            if item is None:
                checks.append(Check(f'to-do "{title}" added', False, f"#{m.group(1)} is not in the list"))
            elif _norm(item.title) != _norm(title):
                checks.append(Check(f'to-do "{title}" added', False, f"#{item.id} holds another title"))
            elif count != 1:
                checks.append(Check(f'to-do "{title}" added', False, f"it is on the list {count} times"))
            else:
                checks.append(Check(f'to-do "{title}" added', True, f"#{item.id} is on the list"))
        elif count == 1:  # it was already there before the task: nothing added, nothing duplicated
            checks.append(Check(f'to-do "{title}" added', True, "already on the list once"))
        else:
            checks.append(Check(f'to-do "{title}" added', False, f"it is on the list {count} times"))
    return checks


def _deleted_id(step) -> int | None:
    """The to-do a delete step removed: its recorded reference, else its own literal argument."""
    if step.applied_ref and (m := re.fullmatch(r"todo:(\d+)", step.applied_ref)):
        return int(m.group(1))
    value = (step.arguments or {}).get("todo_id")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def verify(store: TaskStore, task_id: str, todos, notes) -> Verification:
    """The task's outcome, read back from the stores. Never raises: a check that cannot run is "not checked"."""
    try:
        task = store.get_task(task_id)
        steps = store.steps(task_id)
    except Exception:
        return Verification(UNVERIFIABLE, (Check("the task record", None, "could not be read"),))
    expected = task.expected_outcome or {}
    checks: list[Check] = []
    try:
        if task.template == "plan_and_add":
            plan = next((s for s in steps if s.capability == "plan.day"), None)
            if plan is None or plan.status != "succeeded" or not (plan.result or {}).get("plan"):
                checks.append(Check("the plan was made", False, "no plan was produced"))
            else:
                left_out = missing_tasks(plan.result["plan"], plan.result.get("tasks", []))
                checks.append(Check("the plan names every task", not left_out,
                                    "all named" if not left_out else f"{len(left_out)} not named"))
            checks += _todo_checks(steps, todos, list(expected.get("todo_titles", [])))
        elif task.template == "research_and_save":
            research = next((s for s in steps if s.capability == "research.answer"), None)
            result = (research.result or {}) if research is not None else {}
            read = research is not None and research.status == "succeeded" and bool(result.get("sources"))
            checks.append(Check("research read at least one page", read,
                                f"{len(result.get('sources', []))} page(s) read" if read else "no page was read"))
            name = expected.get("note_name", "")
            save = next((s for s in steps if s.capability in ("tool.create_note", "notes.save")), None)
            stem = (save.applied_ref or "").removeprefix("note:") if save is not None else ""
            if save is None or save.status != "succeeded" or not stem:
                checks.append(Check(f'note "{name}" saved', False, "its step did not succeed"))
            elif stem not in set(notes.list()):
                checks.append(Check(f'note "{name}" saved', False, "the note is not in your notes"))
            elif notes.read(stem) != result.get("note_content"):
                checks.append(Check(f'note "{name}" saved', False, "the note does not hold the research summary"))
            else:
                checks.append(Check(f'note "{name}" saved', True, "it holds exactly the research summary"))
        elif task.template:
            checks.append(Check(f"outcome of {task.template}", None, "no check is defined for this template"))
        else:  # a task built from steps: each change is read back by its reference
            for s in steps:
                if s.status != "succeeded":
                    checks.append(Check(f"step {s.position + 1}", False, f"it {s.status}"))
                elif s.capability in ("todos.delete", "tool.delete_todo"):
                    # G2.10a (local holdout): a delete is read back too: the item must be gone from the list
                    target = _deleted_id(s)
                    if target is None:
                        checks.append(Check(f"step {s.position + 1}", None, "which item was deleted is not known"))
                    else:
                        gone = target not in {t.id for t in todos.list(include_done=True)}
                        checks.append(Check(f"step {s.position + 1}", gone,
                                            f"read back: #{target} is gone" if gone else
                                            f"read back: #{target} is still on the list"))
                elif s.applied_ref and s.applied_ref.startswith("todo:"):
                    found = int(s.applied_ref[5:]) in {t.id for t in todos.list(include_done=True)}
                    checks.append(Check(f"step {s.position + 1}", found, "read back"))
                elif s.applied_ref and s.applied_ref.startswith("note:"):
                    checks.append(Check(f"step {s.position + 1}", s.applied_ref[5:] in set(notes.list()),
                                        "read back"))
                else:
                    checks.append(Check(f"step {s.position + 1}", True, "its own result"))
    except Exception:
        checks.append(Check("the stores", None, "could not be read"))
    missing = tuple(f"{c.name}: {c.detail}" for c in checks if c.passed is not True)
    return Verification(_state(checks), tuple(checks), missing)


__all__ = ["Check", "FAILED", "PARTIAL", "UNVERIFIABLE", "VERIFIED", "Verification", "verify"]
