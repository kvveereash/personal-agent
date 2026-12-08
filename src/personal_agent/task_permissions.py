"""G2.4: the permission preview. Before a task runs, the person sees every step, what it reads, what it creates or
changes, whether it uses the web or sends anything off the computer, what it asks, what it waits for and what can go
wrong, and then approves the plan, rejects it, cancels it or asks for a different one.

Only the person approves. An approval comes from a button in the app (source "person_ui") or from the person's own
typed answer (source "person_typed"), and it holds the fingerprint of the exact plan that was shown. Nothing a model
writes is ever passed to respond(), and an unclear answer changes nothing. A task approval covers only the steps the
registry lets it cover ("task"); a step that asks on its own ("step") still asks, separately, before it runs. Any change
to a stored plan breaks its fingerprint, so an earlier approval no longer counts (task_store.start refuses it), and an
approval lapses if the task has not started within its time. Records here are codes only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from personal_agent.capabilities import BY_ID, Execution, Privacy
from personal_agent.decomposition import Draft
from personal_agent.planner import plan_tasks, structured_plan
from personal_agent.task_store import (APPROVAL_SOURCES, StepSpec, Task, TaskStore, TaskStoreError,
                                       TransitionError)

APPROVAL_TTL_S = 15 * 60  # an approval not acted on within this time lapses: the plan is shown and asked again

_APPROVE = {"approve", "approve task", "approve the task", "approve plan", "approve the plan", "approve it",
            "yes approve", "yes, approve", "yes approve the task", "yes, approve the task", "i approve"}
_REJECT = {"reject", "reject task", "reject the task", "reject plan", "reject the plan", "no", "no thanks",
           "don't do it", "do not do it"}
_CANCEL = {"cancel", "cancel task", "cancel the task", "stop", "stop the task"}
_CHANGE = re.compile(r"^(?:change|edit|instead|make it|replace|also|don't|do not|only|remove|add)\b")
_STEP_YES = {"yes", "approve", "confirm", "yes, delete it", "yes delete it", "go ahead"}
_STEP_NO = {"no", "decline", "skip", "don't", "do not", "cancel"}


def _norm(text: object) -> str:
    if not isinstance(text, str):
        return ""
    text = " ".join(text.replace("’", "'").split()).casefold()
    return re.sub(r"[.!]+$", "", text).strip()  # "approve." counts; "approve?" is a question, not a yes


def parse_answer(text: object) -> str | None:
    """approve, reject, cancel or change for the person's whole answer to a preview; None when unclear. Only an exact
    approval phrase approves: "ok", "sure", "sounds good" or "approve?" never do."""
    answer = _norm(text)
    if answer in _APPROVE:
        return "approve"
    if answer in _REJECT:
        return "reject"
    if answer in _CANCEL:
        return "cancel"
    if answer and _CHANGE.match(answer):
        return "change"
    return None


def parse_step_answer(text: object) -> str | None:
    """approved or declined for the person's answer to one step's own question; None when unclear."""
    answer = _norm(text)
    if answer in _STEP_YES:
        return "approved"
    if answer in _STEP_NO:
        return "declined"
    return None


@dataclass(frozen=True)
class StepPreview:
    position: int
    ref_id: str
    name: str
    purpose: str
    capability: str
    capability_name: str
    reads: str
    writes: str
    web: bool
    external: str
    confirm: str
    confirm_note: str
    depends_on: tuple[str, ...]
    side_effects: str
    expected: str


@dataclass(frozen=True)
class Preview:
    task_id: str
    objective: str
    template: str | None
    fingerprint: str
    status: str
    steps: tuple[StepPreview, ...]
    needs_task_approval: bool
    asks_separately: tuple[str, ...]


def _area(cap_id: str) -> str | None:
    if "todo" in cap_id:
        return "your to-do list"
    if "note" in cap_id:
        return "your notes"
    if "memor" in cap_id or "remember" in cap_id or "fact" in cap_id:
        return "your saved memories"
    return None


_READS = {"plan.day": "the tasks named in your request", "research.answer": "public web pages: search results "
          "and up to the pages the research limit allows", "tool.search_web": "public search results",
          "tool.fetch_webpage": "one public web page", "chat.fast": "only the text of this step",
          "calc.arithmetic": "only the sum in this step"}
_WRITES = {"todos.add": "adds one to-do", "tool.add_todo": "adds one to-do", "todos.complete": "marks a to-do done",
           "tool.complete_todo": "marks a to-do done", "todos.delete": "deletes a to-do",
           "tool.delete_todo": "deletes a to-do", "notes.save": "creates a new note (never overwrites one)",
           "tool.create_note": "creates a new note (never overwrites one)",
           "tool.remember_fact": "saves a memory", "memory.remember": "saves a memory",
           "tool.update_memory": "changes a saved memory", "tool.forget_memory": "forgets a saved memory",
           "research.task": "saves the research"}


def _planned_by_code(cap_id: str, arguments) -> bool:
    """A daily plan whose every task has a duration is built by code (task_runners.run_plan): no model is asked."""
    if cap_id != "plan.day":
        return False
    request = str((arguments or {}).get("text") or "")
    tasks = plan_tasks(request)
    return bool(tasks) and structured_plan(request, tasks) is not None


def step_preview(spec, position: int, names: dict[str, str], model_is_local: bool) -> StepPreview:
    """One step's preview, from the registry and the stored step (spec: a task_store.Step)."""
    cap = BY_ID[spec.capability]
    area = _area(cap.id)
    reads = _READS.get(cap.id) or (area or "nothing stored")
    writes = _WRITES.get(cap.id, cap.description) if cap.changes else "nothing"
    web = cap.privacy == Privacy.PUBLIC_WEB
    external = []
    if web:
        external.append("sends the search words, never your own data, to the web search service and reads public "
                        "pages")
    if (cap.execution in (Execution.MODEL, Execution.RESEARCH) and not model_is_local
            and not _planned_by_code(cap.id, spec.arguments)):
        external.append("the text of this step goes to the hosted model")
    confirm_note = {"none": "no confirmation: it changes nothing",
                    "task": "covered by your approval of this task",
                    "step": "asks you separately, just before it runs, even after you approve the task"}[spec.confirm]
    if spec.confirm == "step":
        effects = f"{writes}; this cannot be undone"
    elif cap.changes:
        effects = f"{writes} once you approve"
    else:
        effects = "none"
    # on the web app the reader's computer is not the one the work is done on
    stays = "none (stays on this computer)" if model_is_local else "none (done by the app's own code)"
    leaves = "; ".join(external) if external else stays
    return StepPreview(position, spec.ref_id or str(position), spec.description, spec.purpose or cap.description,
                       cap.id, cap.name, reads, writes, web, leaves, spec.confirm, confirm_note,
                       tuple(names.get(d, d) for d in spec.depends_on), effects, spec.expected or "")


def build_preview(store: TaskStore, task_id: str, model_is_local: bool = True) -> Preview:
    """The preview of a stored task, as it is now (the fingerprint is the stored plan's)."""
    task = store.get_task(task_id)
    steps = store.steps(task_id)
    names = {s.id: s.description for s in steps}
    previews = tuple(step_preview(s, i, names, model_is_local) for i, s in enumerate(steps))
    return Preview(task.id, task.objective, task.template, store.plan_fingerprint(task_id), task.status, previews,
                   any(s.confirm == "task" for s in steps), tuple(p.name for p in previews if p.confirm == "step"))


def render(preview: Preview) -> str:
    """The preview as Markdown, for the app and the command line."""
    lines = [f"**Task:** {preview.objective}", "", "Here is what I would do, in this order:"]
    for i, s in enumerate(preview.steps, start=1):
        after = f" (after: {', '.join(s.depends_on)})" if s.depends_on else ""
        lines += [f"{i}. **{s.name}**{after} - {s.purpose}",
                  f"   - Uses: {s.capability_name} (`{s.capability}`)",
                  f"   - Reads: {s.reads}",
                  f"   - Creates or changes: {s.writes}",
                  f"   - Web: {'yes' if s.web else 'no'}; leaves this computer: {s.external}",
                  f"   - Confirmation: {s.confirm_note}",
                  f"   - Side effects: {s.side_effects}"]
    lines.append("")
    if preview.needs_task_approval:
        lines.append('Reply "approve" to run it, "reject" to drop it, "cancel" to stop, or say what to change.')
    else:
        # G2.10a (local holdout): a step that asks on its own (a delete) does change data, so the line says so
        lines.append(('Only the steps that ask you on their own change your data. ' if preview.asks_separately else
                      'Nothing here changes your data. ') + 'Reply "approve" to run it, or "reject" to drop it.')
    if preview.asks_separately:
        lines.append("These steps will still ask you on their own: " + ", ".join(preview.asks_separately) + ".")
    return "\n".join(lines)


@dataclass(frozen=True)
class Response:
    action: str  # approved, rejected, cancelled, change_requested, unclear
    task: Task


class PermissionGate:
    """Creates tasks from validated drafts and records the person's answer. Never approves on its own."""

    def __init__(self, store: TaskStore, ttl_s: int = APPROVAL_TTL_S):
        self.store = store
        self.ttl_s = ttl_s

    def create(self, draft: Draft) -> Task:
        """A validated draft as a stored task awaiting the person's answer (or ready, if nothing in it changes
        data). A draft with any invalid step is refused: nothing is stored."""
        if not isinstance(draft, Draft) or not draft.ok:
            raise TaskStoreError("The plan did not pass validation; nothing was stored.")
        meta = {d.step.id: d for d in draft.steps}
        specs = []
        for spec, valid in zip(draft.validation.step_specs(), draft.validation.steps):
            d = meta[valid.id]
            specs.append(StepSpec(spec.description, spec.capability, spec.arguments, spec.depends_on, spec.confirm,
                                  spec.idempotent, None, valid.id, d.purpose, d.expected, d.privacy))
        task = self.store.create_task(draft.objective, specs, template=draft.template,
                                      expected_outcome=draft.expected_outcome)
        return self.store.submit(task.id)

    def respond(self, task_id: str, text: str, shown_fingerprint: str, source: str = "person_typed") -> Response:
        """The person's typed answer to the preview they were shown. An unclear answer changes nothing."""
        if source not in APPROVAL_SOURCES:
            raise TransitionError("Only the person can answer a preview.")
        action = parse_answer(text)
        if action == "approve":
            return self.approve(task_id, shown_fingerprint, source)
        if action == "reject":
            return Response("rejected", self.store.reject(task_id, "rejected"))
        if action == "cancel":
            return Response("cancelled", self.store.cancel(task_id))
        if action == "change":
            return Response("change_requested", self.store.reject(task_id, "superseded"))
        return Response("unclear", self.store.get_task(task_id))

    def approve(self, task_id: str, shown_fingerprint: str, source: str = "person_ui") -> Response:
        """The approve button (or an exact approval phrase): for the plan whose fingerprint was shown, only."""
        task = self.store.get_task(task_id)
        if task.status == "ready" and not any(s.confirm == "task" for s in self.store.steps(task_id)):
            return Response("approved", task)  # nothing needed the task's approval
        return Response("approved", self.store.approve(task_id, shown_fingerprint, source, self.ttl_s))

    def confirm_step(self, step_id: str, text: object, source: str = "person_typed") -> str | None:
        """The person's answer to one step's own question. Unclear: nothing is recorded and it keeps waiting."""
        if source not in APPROVAL_SOURCES:
            raise TransitionError("Only the person can confirm a step.")
        outcome = parse_step_answer(text) if not isinstance(text, bool) else ("approved" if text else "declined")
        if outcome is None:
            return None
        self.store.record_confirmation(step_id, outcome)
        return outcome

    def record(self, task_id: str) -> dict:
        """The approval's metadata, codes only: for decision records and the task history."""
        task = self.store.get_task(task_id)
        events = [e for e in self.store.events(task_id) if e["event"] in ("task", "confirmation")]
        return {"task": task.id, "status": task.status, "template": task.template,
                "approval_source": task.approval_source, "approved": bool(task.approved_at),
                "fingerprint": (task.approval_fingerprint or task.plan_fingerprint or "")[:16],
                "events": [e["code"] for e in events if e["code"]]}


__all__ = ["APPROVAL_TTL_S", "PermissionGate", "Preview", "Response", "StepPreview", "build_preview",
           "parse_answer", "parse_step_answer", "render", "step_preview"]
