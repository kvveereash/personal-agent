"""G2.6: resume, idempotency and recovery. A task survives a restart, and nothing it already did is done twice.

Before a step that changes data runs, the executor records its intent (record_intent): the step's idempotency key,
which never changes across retries, restarts or resumes; what it is about to create or change; and the store's
high-water mark at that moment (the highest to-do number, or whether the note file already existed). After a restart,
a step still marked running was cut off mid-attempt, and reconcile() reads the store itself to decide:

- applied: what the intent describes exists and was not there before (a to-do with the exact title, numbered above
  the high-water mark; the note file, absent before, now holding the exact content). The step is recorded as
  succeeded from that evidence, with its reference, and is never run again.
- not applied: nothing the intent describes exists. Nothing changed, so it is recorded as failed with effect "none"
  and may run again within its limits.
- unknown: anything else (no intent recorded, a partial or different item, a store that cannot be read). It is
  recorded as failed with an unknown outcome, and only the person may decide what happens (person_retry or give up),
  after seeing what happened.
A step that changes nothing (a read, a plan, research) is recorded as not applied: running it again is safe.

The decision is made from the stores, not from titles alone and never from a model. Every recovery decision is a
store transition, so two recoveries at once cannot both apply it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from personal_agent.capabilities import BY_ID
from personal_agent.notes import note_filename
from personal_agent.task_store import Step, TaskStore, TransitionError

SAFE, DONE, PERMANENT, NEEDS_CONFIRMATION, UNKNOWN = ("safe_to_retry", "already_completed", "failed_permanently",
                                                     "requires_confirmation", "unknown_outcome")
_TODO_ADDS = ("todos.add", "tool.add_todo")
_NOTE_CREATES = ("tool.create_note", "notes.save")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def intent_for(step: Step, arguments: dict, todos, notes) -> dict | None:
    """What a writing step is about to do, with the store's state just before. None for a step that changes
    nothing. Recorded before the tool runs."""
    cap = BY_ID.get(step.capability)
    if cap is None or not cap.changes:
        return None
    base = {"key": step.idempotency_key, "capability": step.capability}
    if step.capability in _TODO_ADDS:
        high = max((t.id for t in todos.list(include_done=True)), default=0)
        return {**base, "kind": "todo_add", "title": " ".join(str(arguments.get("title", "")).split()),
                "watermark": high}
    if step.capability in _NOTE_CREATES:
        stem = note_filename(arguments.get("name", ""))[:-3]
        return {**base, "kind": "note_create", "stem": stem, "existed": stem in set(notes.list()),
                "content_sha": _sha(str(arguments.get("content", "")))}
    if step.capability in ("todos.complete", "tool.complete_todo", "todos.delete", "tool.delete_todo"):
        todo_id = arguments.get("todo_id")
        current = next((t for t in todos.list(include_done=True) if t.id == todo_id), None)
        return {**base, "kind": "todo_complete" if "complete" in step.capability else "todo_delete",
                "todo_id": todo_id, "existed": current is not None, "was_done": bool(current and current.done)}
    return {**base, "kind": "other"}


def verdict(intent: dict | None, step: Step, todos, notes) -> tuple[str, str | None, dict]:
    """applied, not_applied or unknown for an interrupted step, from the stores; with the reference and the evidence."""
    cap = BY_ID.get(step.capability)
    if cap is not None and not cap.changes:
        return "not_applied", None, {"reason": "changes_nothing"}
    if not intent:
        return "unknown", None, {"reason": "no_intent"}
    try:
        kind = intent.get("kind")
        if kind == "todo_add":
            new = [t for t in todos.list(include_done=True) if t.id > int(intent["watermark"])]
            matches = [t for t in new if " ".join(t.title.split()) == intent["title"]]
            if len(matches) == 1:
                return "applied", f"todo:{matches[0].id}", {"saved": matches[0].line()}
            if not matches:
                return "not_applied", None, {"reason": "no_new_item"}
            return "unknown", None, {"reason": "several_matches"}
        if kind == "note_create":
            exists = intent["stem"] in set(notes.list())
            if not exists:
                return "not_applied", None, {"reason": "no_note"}
            if intent.get("existed"):
                return "unknown", None, {"reason": "note_was_there_before"}
            if _sha(notes.read(intent["stem"])) == intent["content_sha"]:
                return "applied", f"note:{intent['stem']}", {"saved": f"note '{intent['stem']}'"}
            return "unknown", None, {"reason": "different_content"}
        if kind in ("todo_complete", "todo_delete"):
            current = next((t for t in todos.list(include_done=True) if t.id == intent["todo_id"]), None)
            if kind == "todo_delete":
                if intent["existed"] and current is None:
                    return "applied", f"todo:{intent['todo_id']}", {"changed": "deleted"}
                return ("not_applied", None, {"reason": "still_there"}) if current is not None else \
                    ("unknown", None, {"reason": "was_not_there"})
            if current is not None and current.done and not intent["was_done"]:
                return "applied", f"todo:{intent['todo_id']}", {"changed": "completed"}
            if current is not None and not current.done:
                return "not_applied", None, {"reason": "still_open"}
            return "unknown", None, {"reason": "cannot_tell"}
    except Exception:  # a store that cannot be read: the person decides
        return "unknown", None, {"reason": "store_unreadable"}
    return "unknown", None, {"reason": "unrecognised"}


@dataclass(frozen=True)
class RecoveryItem:
    task_id: str
    step_id: str
    ref_id: str | None
    verdict: str  # applied, not_applied, unknown
    evidence: dict


@dataclass(frozen=True)
class ResumeItem:
    step_id: str
    ref_id: str | None
    status: str
    category: str  # safe_to_retry, already_completed, failed_permanently, requires_confirmation, unknown_outcome


class Recovery:
    """Reconciles a store's interrupted steps against the person's own stores, and resumes what is safe."""

    def __init__(self, store: TaskStore, todos, notes):
        self.store, self.todos, self.notes = store, todos, notes

    def reconcile(self) -> list[RecoveryItem]:
        """At start-up: every step this owner left running is decided from the stores. Tasks that were running wait
        for a resume. Safe to run twice and from two places: the second finds nothing running.
        W8c: with leases (the shared database), only what nobody holds a live lease on: a step another worker is
        running right now is never judged cut off (TaskStore.abandoned)."""
        items = []
        tasks = set()
        leased = hasattr(self.store, "abandoned")
        steps, running = self.store.abandoned() if leased else (
            self.store.running_steps(), [t.id for t in self.store.list_tasks(("running",))])
        for step in steps:
            result, ref, evidence = verdict(step.intent, step, self.todos, self.notes)
            # W9: the reading above may be old by now (another worker recovering at the same moment, a person
            # resuming): each decision is applied only if the step is still on this attempt and nobody holds a live
            # lease on its task (TaskStore._stale_recovery, inside the owner's lock); otherwise it is skipped
            guard = {"recovering_attempt": step.attempts} if leased else {}
            try:
                if result == "applied":
                    self.store.succeed_step(step.id, {**evidence, "reconciled": True}, "applied", ref, **guard)
                elif result == "not_applied":
                    self.store.fail_step(step.id, "interrupted", "none", "reconciled_not_applied", evidence, **guard)
                else:
                    self.store.fail_step(step.id, "interrupted", "unknown", "needs_person", evidence, **guard)
            except TransitionError:
                continue  # another recovery decided it first, or the step was resumed since
            tasks.add(step.task_id)
            items.append(RecoveryItem(step.task_id, step.id, step.ref_id, result, evidence))
        for task_id in running:
            if leased:
                self.store.pause(task_id, only_if_abandoned=True)
            else:
                self.store.pause(task_id)
        for task_id in tasks:
            if self.store.get_task(task_id).cancel_requested:
                self.store.settle(task_id)
        return items

    def plan(self, task_id: str) -> list[ResumeItem]:
        """What a resume would do with each step, for the person to inspect first."""
        out = []
        for s in self.store.steps(task_id):
            if s.status == "succeeded":
                category = DONE
            elif s.status == "failed" and s.error_class == "interrupted" and s.effect == "unknown":
                category = UNKNOWN
            elif s.status == "failed" and (s.effect == "none" or s.idempotent) and \
                    s.error_class in ("interrupted", "provider", "timeout") and s.attempts < s.max_attempts:
                category = SAFE
            elif s.confirm == "step" and s.confirmation != "approved" and s.status in ("pending", "ready",
                                                                                       "awaiting_confirmation"):
                category = NEEDS_CONFIRMATION
            elif s.status in ("failed", "skipped", "cancelled"):
                category = PERMANENT
            else:
                category = SAFE  # pending or ready: not started yet
            out.append(ResumeItem(s.id, s.ref_id, s.status, category))
        return out

    def resume(self, task_id: str, executor) -> object:
        """Retry what is safe, leave unknown outcomes and confirmations to the person, then run what can run."""
        for item in self.plan(task_id):
            if item.category == SAFE and item.status == "failed":
                try:
                    self.store.retry_step(item.step_id)
                except TransitionError:
                    pass
        return executor.run(task_id)


__all__ = ["DONE", "NEEDS_CONFIRMATION", "PERMANENT", "Recovery", "RecoveryItem", "ResumeItem", "SAFE", "UNKNOWN",
           "intent_for", "verdict"]
