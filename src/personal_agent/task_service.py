"""G2.8: the task service, the one place the apps use the task engine. It ties together decomposition, the
permission preview, the executor, recovery and verification for one owner's task file, and reads everything it shows
back from that file, so what the page draws is always the persisted state (never Streamlit's session state alone).

One service per owner: the private app's person (owner "local", the workspace's tasks.db), or one hosted visitor
(their own sandbox's tasks.db, owner = their sandbox name). The store refuses another owner's tasks, and a hosted
visitor's file is in their own sandbox, so one visitor can never see, cancel or resume another's tasks.

Runs happen on one background thread per service (one task at a time), so the page stays responsive and shows
progress from the store. Model calls go through the session's own model, so the hosted app's message and token
budgets (G0.3) apply to every step exactly as they do to chat.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from personal_agent.decomposition import RESEARCH_AND_SAVE, decompose
from personal_agent.task_executor import Executor, RunReport
from personal_agent.task_permissions import PermissionGate, Preview, Response, build_preview, render
from personal_agent.task_recovery import Recovery, ResumeItem
from personal_agent.task_runners import ResearchFinding, TaskServices
from personal_agent.task_store import (Step, StepSpec, Task, TaskLimits, TaskStore, TaskStoreError,
                                       TransitionError)
from personal_agent.task_validation import ValidationContext

TASKS_FILE = "tasks.db"
ACTIVE = ("draft", "awaiting_confirmation", "ready", "running", "waiting")
# G2.9: the limits each task gets. The private app may pass its own (Profile.task_limits); a limit is never raised by
# a failure, and a resume keeps what the task already used. The hosted ceiling sits inside the shared G0.3 budget:
# every hosted model call must also pass the visitor's message quota, the app's daily budget and its concurrency.
PRIVATE_LIMITS = TaskLimits(max_steps=20, max_attempts_per_step=3, max_total_attempts=40, token_ceiling=20_000,
                            time_limit_s=30 * 60)
HOSTED_LIMITS = TaskLimits(max_steps=10, max_attempts_per_step=2, max_total_attempts=20, token_ceiling=8_000,
                           time_limit_s=10 * 60)
MAX_ACTIVE_TASKS = 5  # open tasks one owner may have at a time
RETENTION_DAYS = 30  # finished tasks older than this are deleted when the service starts


@dataclass(frozen=True)
class TaskView:
    task: Task
    steps: tuple[Step, ...]
    preview: Preview
    resume_plan: tuple[ResumeItem, ...]
    approvals: tuple[dict, ...]  # the approval history: when, what, how (codes only)


class TaskService:
    def __init__(self, workspace: Path, owner: str, app: str, conditions: frozenset[str],
                 services: Callable[[], TaskServices | None], model_is_local: bool = True,
                 limits: TaskLimits | None = None, max_active: int = MAX_ACTIVE_TASKS,
                 retention_days: int | None = RETENTION_DAYS, store: TaskStore | None = None):
        # G3.3: a TaskStore can be passed in (a tenant's store in the shared database, sql_store.SqlStore.tasks());
        # without one, the workspace's own tasks.db, exactly as before. It must belong to this owner.
        if store is not None and store.owner != owner:
            raise TaskStoreError("The task store belongs to another owner.")
        self.store = store if store is not None else TaskStore(Path(workspace) / TASKS_FILE, owner=owner)
        self.limits = (limits or (HOSTED_LIMITS if app == "hosted" else PRIVATE_LIMITS)).check()
        self.max_active = max_active
        if retention_days is not None:  # the retention rule: this owner's old finished tasks only
            self.store.purge(datetime.now(timezone.utc) - timedelta(days=retention_days))
        self.gate = PermissionGate(self.store)
        self.app, self.conditions, self.model_is_local = app, frozenset(conditions), model_is_local
        self._services = services
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._recovered = False

    # --- what the page shows ---

    def context(self, objective: str = "") -> ValidationContext:
        return ValidationContext(self.app, "local", self.conditions, objective)

    def tasks(self) -> list[Task]:
        return list(reversed(self.store.list_tasks()))  # newest first

    def view(self, task_id: str) -> TaskView:
        task = self.store.get_task(task_id)
        steps = tuple(self.store.steps(task_id))
        services = self._services()
        recovery = Recovery(self.store, services.todos, services.notes) if services else None
        approvals = tuple(e for e in self.store.events(task_id)
                          if (e["code"] or "").startswith(("approved", "approval_expired", "rejected", "superseded",
                                                           "person_retry")) or e["event"] == "confirmation")
        return TaskView(task, steps, build_preview(self.store, task_id, self.model_is_local),
                        tuple(recovery.plan(task_id)) if recovery else (), approvals)

    def preview_text(self, task_id: str) -> str:
        return render(build_preview(self.store, task_id, self.model_is_local))

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # --- the person's actions ---

    def start(self, request: str, client_token: str) -> Task | None:
        """A request as a task awaiting the person's answer, or None when it is not a task (the chat answers it).
        client_token: the page's id for this submission, so a redraw never creates the same task twice."""
        services = self._services()
        if services is None:
            raise TaskStoreError("The chat is still starting; try again in a moment.")
        draft = decompose(request, self.context(request), [t.title for t in services.todos.list()],
                          services.notes.list())
        if draft is None:
            return None
        existing = self.store.find_by_client_token(client_token)
        if existing is not None:
            return existing  # the same submission, drawn again: never a second task
        if self.store.count_active() >= self.max_active:
            raise TaskStoreError(f"You already have {self.max_active} open tasks; finish or cancel one first.")
        if not draft.ok:  # in the person's words: never the checker's own codes
            if draft.template == RESEARCH_AND_SAVE and "condition_unmet" in {i.code for i in draft.validation.errors}:
                raise TaskStoreError("Web research isn't available here, so this task can't be planned. Nothing was changed.")
            raise TaskStoreError("This task can't run here, so no plan was made. Nothing was changed.")
        meta = {d.step.id: d for d in draft.steps}
        specs = [StepSpec(s.description, s.capability, s.arguments, s.depends_on, s.confirm, s.idempotent, None,
                          v.id, meta[v.id].purpose, meta[v.id].expected, meta[v.id].privacy)
                 for s, v in zip(draft.validation.step_specs(), draft.validation.steps)]
        task = self.store.create_task(draft.objective, specs, self.limits, template=draft.template,
                                      expected_outcome=draft.expected_outcome, client_token=client_token)
        return self.store.submit(task.id) if task.status == "draft" else task

    def delete(self, task_id: str) -> None:
        """Delete a finished task's record (the person's choice, or the retention rule). Open tasks are refused."""
        self.store.delete_task(task_id)

    def record(self, task_id: str) -> dict:
        """The task's record for observability: codes, counts and tokens; never its objective, arguments or
        results."""
        summary = self.store.summary(task_id)
        task = self.store.get_task(task_id)
        events = [e["code"] for e in self.store.events(task_id) if e["code"]]
        return {**summary, "verification": task.verification, "approval_source": task.approval_source,
                "events": events}

    def approve(self, task_id: str, shown_fingerprint: str) -> Response:
        return self.gate.approve(task_id, shown_fingerprint, "person_ui")

    def answer(self, task_id: str, text: str, shown_fingerprint: str) -> Response:
        return self.gate.respond(task_id, text, shown_fingerprint, "person_typed")

    def reject(self, task_id: str) -> Task:
        return self.store.reject(task_id, "rejected")

    def cancel(self, task_id: str) -> Task:
        return self.store.cancel(task_id)

    def confirm_step(self, step_id: str, yes: bool) -> str | None:
        return self.gate.confirm_step(step_id, yes, "person_ui")

    def person_retry(self, step_id: str) -> Step:
        return self.store.person_retry(step_id, "person_ui")

    def give_up(self, step_id: str) -> Step:
        return self.store.give_up_step(step_id)

    # --- running ---

    def recover(self) -> list:
        """Once per service, before anything runs: steps a restart cut off are decided from the stores."""
        if self._recovered:
            return []
        services = self._services()
        if services is None:
            return []
        self._recovered = True
        return Recovery(self.store, services.todos, services.notes).reconcile()

    def run(self, task_id: str) -> RunReport:
        """Run what can run now, on this thread (the tests, the command line)."""
        services = self._services()
        if services is None:
            raise TaskStoreError("The chat is still starting; try again in a moment.")
        self.recover()
        with self._lock:
            executor = Executor(self.store, services, self.context(self.store.get_task(task_id).objective))
            recovery = Recovery(self.store, services.todos, services.notes)
            # W8c: on the shared database, the run holds the task's lease, renewed while it goes and released after
            with self.store.keeping_lease(task_id):
                return recovery.resume(task_id, executor)

    def run_in_background(self, task_id: str) -> bool:
        """Run on the service's own thread; False when a run is already going (one at a time per owner)."""
        if self.busy:
            return False
        self._thread = threading.Thread(target=self._background, args=(task_id,), daemon=True,
                                        name=f"task-{task_id[:8]}")
        self._thread.start()
        return True

    def _background(self, task_id: str) -> None:
        try:
            self.run(task_id)
        except (TaskStoreError, TransitionError):
            pass  # the store's refusal is the state the page reads

    def wait(self, timeout: float = 30) -> bool:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.busy

    # --- the final report ---

    def report(self, task_id: str) -> str:
        """What happened, from the store: each step's outcome, what was created, what failed, and the verification."""
        task = self.store.get_task(task_id)
        lines = [f"**{task.objective}**", f"Status: {task.status.replace('_', ' ')}"
                 + (f" ({task.outcome_code.replace('_', ' ')})" if task.outcome_code and task.outcome_code !=
                    task.status else "")]
        for s in self.store.steps(task_id):
            mark = {"succeeded": "done", "failed": "failed", "skipped": "skipped", "cancelled": "cancelled"}.get(
                s.status, s.status.replace("_", " "))
            what = ""
            if s.status == "succeeded" and s.result:
                what = s.result.get("saved") or s.result.get("changed") or s.result.get("already") or ""
            elif s.error_class:
                what = s.error_class.replace("_", " ") + (f" ({s.error_code})" if s.error_code else "")
            lines.append(f"- {s.description}: {mark}" + (f" - {what}" if what else ""))
        if task.verification:
            lines.append(f"Verification: {task.verification.replace('_', ' ')}")
            for name, passed, detail in (task.verification_detail or {}).get("checks", []):
                lines.append(f"  - {name}: {'yes' if passed else 'not checked' if passed is None else 'no'}"
                             + (f" ({detail})" if detail else ""))
        return "\n".join(lines)


def research_with(session) -> Callable[[str, str], ResearchFinding]:
    """The research step's path in a real session: search, read one page, summarise only that page (the same
    parts as ChatSession._researched), with names the page does not contain noted."""
    def research(query: str, request: str) -> ResearchFinding:
        from personal_agent.research_save import NOTE, UNSUPPORTED_NOTE, unsupported_terms

        r = session.research
        if r is None or r.unavailable_reason() is not None:
            return ResearchFinding(None, (), 0)
        web = r.settings
        fetches = min(web.local_research_fetches if session.provider.is_local else web.max_fetches_per_request,
                      web.max_fetches_per_request)
        log = r.new_request(request)
        r.search(query, log, web.research_results)
        page = None
        for url, _snippet in list(log.search_snippets):
            if log.pages or log.fetches >= fetches:
                break
            text = r.fetch(url, log)
            if log.pages:
                page = text
        if page is None:
            return ResearchFinding(None, (), len(log.search_snippets))
        summary = session.assistant.summarise(request, NOTE, page)
        unsupported = unsupported_terms(summary, page)
        if unsupported:
            summary += "\n\n" + UNSUPPORTED_NOTE.format(", ".join(unsupported))
        return ResearchFinding(summary, tuple(p.url for p in log.pages), len(log.search_snippets))
    return research


def hosted_admission(session) -> Callable[[str], Callable[[], None]]:
    """G2.9: every model call a hosted task makes is admitted exactly as a chat message is (DemoChatSession's own
    order): the visitor's message quota, a concurrency slot, a signed-in person's usage limits (G3.4, when the session
    has them), the app's shared daily budget, then the quota taken. Inside the call, the person's and the shared limits
    (usage_controls.guarded) and the G0.3 per-minute token budget (budget.guarded) still apply. Refused: BudgetRefused,
    and no call is made. Returns what releases the slots, run after the call in the same thread."""
    from personal_agent import usage_controls
    from personal_agent.demo.limits import LimitUnavailable
    from personal_agent.task_runners import BudgetRefused

    def admit(kind: str):
        if session.quota.left <= 0:
            raise BudgetRefused("session_quota")
        try:
            acquired = session.concurrency.acquire()
        except LimitUnavailable:  # W8a: the shared slots are in the database; unreadable means refused
            raise BudgetRefused("limit_unverified") from None
        if not acquired:
            raise BudgetRefused("busy")
        close_usage = lambda: None  # noqa: E731
        try:
            usage = getattr(session, "usage", None)
            if usage is not None:
                try:
                    close_usage = usage_controls.enter(usage)
                except usage_controls.UsageRefused as exc:
                    raise BudgetRefused(f"usage_{exc.code}") from None
            if not session.ledger.reserve():
                raise BudgetRefused("daily_budget")
            if not session.quota.take():
                raise BudgetRefused("session_quota")
        except LimitUnavailable:
            close_usage()
            session.concurrency.release()
            raise BudgetRefused("limit_unverified")
        except BudgetRefused:
            close_usage()
            session.concurrency.release()
            raise

        def release() -> None:
            close_usage()
            session.concurrency.release()
        return release
    return admit


def allergies_for(session) -> Callable[[str], list]:
    """The allergies the person stated, read the way ChatSession._checked reads them (its saved facts and the
    request), so a task's model text is guarded exactly as a chat answer is. Never raises: no facts, no allergies."""
    from personal_agent import allergy_guard

    def allergies(request: str) -> list:
        try:
            saved = session._saved_facts()  # the chat's own reader of saved facts (local, never sent anywhere)
        except Exception:
            saved = []
        return allergy_guard.stated_allergies((text for _id, text in saved), request)
    return allergies


def saved_facts_for(session) -> Callable[[], list]:
    """The saved facts as (id, text), read the way ChatSession._checked reads them, for the G1a checks."""
    def saved() -> list:
        try:
            return list(session._saved_facts())
        except Exception:
            return []
    return saved


def services_for(session) -> TaskServices:
    """A real chat session's stores, model and research, for the task runners. A hosted session (one with a
    message quota and a daily ledger) also gets its admission before every model call."""
    assistant = session.assistant
    services = TaskServices(session.todos, session.notes, getattr(session, "service", None),
                            plan_model=getattr(assistant, "plan", None),
                            research=research_with(session) if hasattr(assistant, "summarise") else None,
                            provider_name=session.provider.name, allergies=allergies_for(session),
                            saved_facts=saved_facts_for(session))
    if all(hasattr(session, name) for name in ("quota", "ledger", "concurrency")):
        services.before_model_call = hosted_admission(session)
    return services


def conditions_for(session) -> frozenset[str]:
    """The registry conditions that hold in this session (as test_capability_routes' configurations)."""
    held = set()
    if session.research is not None and session.research.unavailable_reason() is None:
        held.add("web")
    if getattr(session, "service", None) is not None:
        held.add("memory")
    if session.provider.is_local or getattr(session, "remote_routes", False):
        held.add("model_routes")
    return frozenset(held)


__all__ = ["ACTIVE", "HOSTED_LIMITS", "MAX_ACTIVE_TASKS", "PRIVATE_LIMITS", "RETENTION_DAYS", "TASKS_FILE",
           "TaskService", "TaskView", "conditions_for", "hosted_admission", "research_with", "services_for"]
