"""W5: the Task Engine through the API, on the hosted app's own engine.

Nothing here decides anything about a task. Every rule is the G2 engine's, reached through the same `TaskService` the
Streamlit Tasks view uses (task_service.py): decomposition (code templates), the permission preview and its plan
fingerprint, approval by the person only, the approval's expiry, the executor and its retry policy, the write-ahead
intent and recovery, read-after-write verification, the task's own limits, and the store's state transitions. This
module only says who is asking and turns the engine's answers into HTTP.

Who: only the signed-in session (deps.current_user). Each person's tasks are in their own tenant store in the shared
database (owner = tenant id), so another person's task id behaves exactly like one that doesn't exist (404). No route
takes a tenant id, user id or owner; every request body forbids extra fields.

Running: a task runs on the person's own hosted chat session (api/chat.py), exactly as on the hosted page, so every
model call a task makes passes the same admission as a chat message: the session's message quota, the app-wide
concurrency limit, the person's usage limits, the daily budget and the per-minute token budget. One task runs at a
time per person, on the service's own thread; a client that stops polling changes nothing.

    GET    /api/tasks                                   the person's tasks, newest first
    POST   /api/tasks                {"request", "client_token"}   a request as a plan awaiting approval (201)
    GET    /api/tasks/{id}                              the task with its steps and what can be done next
    GET    /api/tasks/{id}/preview                      the permission preview, with the plan's fingerprint
    POST   /api/tasks/{id}/approve   {"fingerprint"}    approve exactly the plan that was shown
    POST   /api/tasks/{id}/reject                       drop the plan before it runs
    POST   /api/tasks/{id}/execute                      run an approved plan, or resume a waiting one (202)
    GET    /api/tasks/{id}/status                       progress, for polling
    POST   /api/tasks/{id}/cancel                       cancel a task that hasn't finished
    GET    /api/tasks/{id}/results                      the report, each step's output and the verification
    POST   /api/tasks/{id}/steps/{step}/confirm {"answer"}   answer a step that asks on its own
    POST   /api/tasks/{id}/steps/{step}/retry           run a step cut off with an unknown outcome again
    POST   /api/tasks/{id}/steps/{step}/give-up         leave that step
    DELETE /api/tasks/{id}                              delete a finished task's record (to-dos and notes stay)

The preview is a GET: it reads the stored plan and changes nothing."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from personal_agent.api import chat as api_chat
from personal_agent.api.config import ApiConfig
from personal_agent.api.deps import _connector, current_user, give_back_allowance, take_allowance
from personal_agent.api.errors import ApiError
from personal_agent.api.guests import is_guest
from personal_agent.auth import AuthUser
from personal_agent.task_store import (MAX_OBJECTIVE_CHARS, TERMINAL_TASK, BudgetExhausted, TaskNotFound,
                                       TaskStoreError, TransitionError)

log = logging.getLogger("personal_agent.api")

IDLE_S = api_chat.IDLE_S  # a person's task service nobody used for this long is dropped (everything is stored)
MAX_SERVICES = 256  # people with a task service open in this process (each is small; a run holds one thread)
TOKEN_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"
FINGERPRINT_PATTERN = r"^[0-9a-f]{64}$"

NOT_A_TASK = ("That isn't a multi-step task I can plan yet, so ask it in the chat. Tasks today: \"plan my day: ...\" "
              "with your tasks, or \"research ... and save it in my notes\".")
NOT_A_TASK_GUEST = ("That isn't a multi-step task I can plan yet, so ask it in the chat. A task in this demo: \"plan my "
                    "day: ...\" with your tasks.")  # a demo account has no web research to offer
NOT_FOUND = "No such task."
NO_STEP = "No such step in this task."
UNAVAILABLE = "Your tasks can't be opened right now. Nothing was changed."
RUNNING_OTHER = "One of your tasks is already running. Wait for it to finish, or cancel it, then try again."
RUNNING_THIS = "This task is already running."
NOT_APPROVED = "This plan hasn't been approved yet. Look at the preview, then approve it."
EXPIRED = "The approval lapsed before the task started. Look at the plan again and approve it."
CHANGED = "The plan changed since it was approved. Look at the new plan and approve it."
FINISHED = "This task has already finished."

# What a step's stored result may show: the person's own output. Never its arguments, its write-ahead intent, the
# tool's raw reply or the note's full text with the request (all stay in the store).
SHOWN_RESULT_KEYS = ("plan", "by", "tasks", "items", "summary", "sources", "saved", "changed", "already", "title",
                     "refused", "reconciled")


class CreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a tenant id, owner or limits in the body is refused (422)
    request: str = Field(min_length=1, max_length=MAX_OBJECTIVE_CHARS)
    client_token: str = Field(pattern=TOKEN_PATTERN)  # the client's id for this submission: sent again, no second task


class ApproveIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fingerprint: str = Field(pattern=FINGERPRINT_PATTERN)  # the preview's fingerprint: approval is for that plan only


class StepAnswerIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: bool


# --- what a client sees ---

def task_summary(task) -> dict:
    return {"id": task.id, "objective": task.objective, "status": task.status, "outcome_code": task.outcome_code,
            "template": task.template, "created_at": task.created_at, "updated_at": task.updated_at,
            "finished_at": task.finished_at, "verification": task.verification,
            "approval_expires_at": task.approval_expires_at if task.status == "ready" else None,
            "tokens_used": task.tokens_used, "token_ceiling": task.limits.token_ceiling}


def _needs(step) -> str | None:
    if step.status == "awaiting_confirmation" and step.confirmation is None:
        return "confirmation"  # the step asks on its own: POST .../confirm
    if step.status == "failed" and step.error_class == "interrupted" and step.effect == "unknown":
        return "decision"  # cut off, outcome unknown: POST .../retry or .../give-up
    return None


def step_out(step) -> dict:
    return {"id": step.id, "ref_id": step.ref_id, "position": step.position, "description": step.description,
            "purpose": step.purpose, "capability": step.capability, "status": step.status, "confirm": step.confirm,
            "confirmation": step.confirmation, "attempts": step.attempts, "max_attempts": step.max_attempts,
            "effect": step.effect, "error_class": step.error_class, "error_code": step.error_code,
            "depends_on": list(step.depends_on), "started_at": step.started_at, "finished_at": step.finished_at,
            "needs": _needs(step)}


def step_output(step) -> dict | None:
    if not step.result:
        return None
    return {k: step.result[k] for k in SHOWN_RESULT_KEYS if k in step.result} or None


def preview_out(preview, text: str) -> dict:
    return {"task_id": preview.task_id, "objective": preview.objective, "template": preview.template,
            "status": preview.status, "fingerprint": preview.fingerprint,
            "needs_task_approval": preview.needs_task_approval, "asks_separately": list(preview.asks_separately),
            "steps": [{"position": s.position, "ref_id": s.ref_id, "name": s.name, "purpose": s.purpose,
                       "capability": s.capability, "capability_name": s.capability_name, "reads": s.reads,
                       "writes": s.writes, "web": s.web, "external": s.external, "confirm": s.confirm,
                       "confirm_note": s.confirm_note, "depends_on": list(s.depends_on),
                       "side_effects": s.side_effects, "expected": s.expected} for s in preview.steps],
            "text": text}


def refusal(exc: Exception) -> ApiError:
    """The engine's refusal as an HTTP error. Its messages are written for people (the Streamlit page shows them)."""
    if isinstance(exc, TaskNotFound):
        return ApiError(404, "not_found", NOT_FOUND)
    if isinstance(exc, BudgetExhausted):
        return ApiError(409, "budget_exhausted", str(exc))
    if isinstance(exc, TransitionError):
        text = str(exc)
        if "lapsed" in text:
            return ApiError(409, "approval_expired", EXPIRED)
        if "changed since" in text:
            return ApiError(409, "plan_changed", CHANGED if "approved" in text else text)
        return ApiError(409, "not_allowed_now", text)
    if "open tasks" in str(exc):
        return ApiError(409, "too_many_open", str(exc))
    return ApiError(422, "refused", str(exc))


def _no_tasks_table(exc: Exception) -> bool:
    """The task tables don't exist yet (a database no one has opened a task page on): SQLite says "no such table",
    PostgreSQL's UndefinedTable. Checked by the type's name and the message, so no driver is imported here."""
    return type(exc).__name__ == "UndefinedTable" or "no such table" in str(exc).lower()


# --- one person's task service ---

@dataclass
class Entry:
    tenant_id: str
    service: object  # task_service.TaskService
    used: float
    running: str | None = None  # the task this service's thread was started for
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    storage: object = None  # tenant_storage.TenantStorage: the person's stores, for recovery
    guest: bool = False  # a temporary demo account's: only so many of these are open at once

    @property
    def busy(self) -> bool:
        return self.service.busy


class TaskHub:
    """One TaskService per signed-in person in this process, on their tenant store in the shared database.

    W8c: on the shared database every run holds its task's LEASE (task_store), so any number of workers can serve the
    same person: recovery (on opening a person's service, before an execute, and in the sweep) decides only steps whose
    worker stopped renewing its lease, never a step another worker is running. The sweep runs on its own thread, every
    SWEEP_S, on every worker: it finds running tasks nobody holds a live lease on, in anybody's store, and recovers
    them (G2's verdicts from the person's own stores), so an abandoned task waits for its person instead of looking
    "running" for ever.

    W9: the sweep starts with the app (api/app.py lifespan), not with the first task request, so a restart recovers what
    the stopped worker left with no one needing to open a task page. Several workers sweeping at once is safe, by
    construction and not by luck: each decision is applied only if the step is still on the attempt that was read and
    nobody holds a live lease on its task, checked inside the owner's transaction (TaskStore._stale_recovery, the lock
    every task write takes), so one of them decides and the others skip, and a task resumed meanwhile is never touched.
    There is deliberately no elected sweeper: a leader that stalls would stop everyone's recovery, and a repeated
    sweep of a few indexed rows costs less than that risk. close() stops the thread and waits for it."""

    SWEEP_S = 60.0

    def __init__(self, cfg: ApiConfig, chats: api_chat.ChatHub, *, idle_s: float = IDLE_S,
                 max_services: int = MAX_SERVICES, clock=time.monotonic):
        self.cfg, self.chats, self.idle_s, self.max_services, self._clock = cfg, chats, idle_s, max_services, clock
        if cfg.sweep_s is not None:
            self.SWEEP_S = cfg.sweep_s
        self._entries: dict[str, Entry] = {}
        self._lock = threading.Lock()
        self._sweeper: threading.Thread | None = None
        self._stop = threading.Event()
        chats.in_use = self.busy  # a person's chat session is kept while their task runs on it
        self.housekeeping = None  # run after each sweep on the same thread (the guest demo's removal of expired guests)

    # --- W8c: recovering tasks whose worker stopped ---

    def sweep(self, *, interruptible: bool = False) -> int:
        """Recover every running task nobody holds a live lease on, whoever it belongs to. Returns how many people's
        tasks were looked at. Errors are logged by type and the next sweep tries again. interruptible: the background
        thread only: stop between people when the hub is closing (a manual sweep always runs to the end)."""
        from contextlib import closing

        from personal_agent.api.deps import shared_database
        from personal_agent.shared_state import database_now, ensure_schema
        from personal_agent.sql_store import SqlStore
        from personal_agent.task_recovery import Recovery
        from personal_agent.tenancy import Tenant, TenantError
        from personal_agent.tenant_storage import storage_for

        database = shared_database(self.cfg)
        try:
            ensure_schema(database)
            with closing(database.connect()) as conn:
                now = database_now(conn)
                owners = [r[0] for r in conn.execute(
                    "SELECT DISTINCT t.owner FROM tasks t WHERE t.status = 'running' AND NOT EXISTS "
                    "(SELECT 1 FROM pa_task_leases l WHERE l.task_id = t.id AND l.lease_expires_at >= ?)",
                    (now,)).fetchall()]
        except Exception as exc:  # no tasks yet, or the database unreachable: the next sweep tries again
            if not _no_tasks_table(exc):  # a database nobody has used yet has nothing to recover: not a warning
                log.warning("task sweep could not read: %s", type(exc).__name__)
            return 0
        done = 0
        for owner in owners:
            if interruptible and self._stop.is_set():
                break  # shutting down: the next worker's sweep finds the rest
            try:
                storage = storage_for(SqlStore(_connector(self.cfg), Tenant(owner)))
                Recovery(storage.tasks, storage.todos, storage.notes).reconcile()
                done += 1
            except TenantError:
                continue  # not a signed-in person's tasks (never on the shared database)
            except Exception as exc:
                log.warning("task sweep failed for one person: %s", type(exc).__name__)
        return done

    def _sweep_forever(self) -> None:
        while not self._stop.is_set():  # once at once (a restart finds what the stopped worker left), then each period
            try:
                self.sweep(interruptible=True)
            except Exception as exc:  # whatever went wrong, the sweeper outlives it: the next period tries again
                log.warning("task sweep failed: %s", type(exc).__name__)
            if self.housekeeping is not None and not self._stop.is_set():
                try:
                    self.housekeeping()
                except Exception as exc:
                    log.warning("housekeeping failed: %s", type(exc).__name__)
            if self._stop.wait(self.SWEEP_S):
                return

    def _start_sweeper(self) -> None:
        """Caller holds self._lock. Never after close(): a stopped hub starts nothing."""
        if self._stop.is_set():
            return
        if self._sweeper is None or not self._sweeper.is_alive():
            self._sweeper = threading.Thread(target=self._sweep_forever, daemon=True, name="pa-task-sweep")
            self._sweeper.start()

    @property
    def sweeping(self) -> bool:
        """The sweep thread is running."""
        return self._sweeper is not None and self._sweeper.is_alive()

    def start(self) -> None:
        """Start the sweep (once; calling again is harmless). The app calls this when it starts. entry() still calls the
        same thing, for an app built without a lifespan (tests)."""
        with self._lock:
            self._start_sweeper()

    def close(self, timeout: float = 10.0) -> None:
        """Stop the sweep and wait for its thread, so no recovery runs after the app has shut down. A sweep in
        progress finishes the person it is on (never a step half decided) and stops before the next. Safe to call
        twice, or when the sweep never started."""
        self._stop.set()
        with self._lock:
            thread = self._sweeper
        if thread is not None and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout)
            if thread.is_alive():
                log.warning("the task sweep did not stop within %.0f s", timeout)

    def _recover(self, entry: Entry) -> None:
        from personal_agent.task_recovery import Recovery

        storage = entry.storage
        Recovery(storage.tasks, storage.todos, storage.notes).reconcile()

    def busy(self, tenant_id: str) -> bool:
        entry = self._entries.get(tenant_id)
        return entry is not None and entry.busy

    def _services(self, user: AuthUser):
        """The person's chat session's stores, model and admission (task_service.services_for), or None while the
        chat isn't open and ready."""
        from personal_agent.task_service import services_for

        chat = self.chats.peek(user)
        worker = chat.worker if chat is not None else None
        if worker is None or not worker.ready.is_set() or worker.unavailable or worker.session is None:
            return None
        return services_for(worker.session)

    def _open(self, user: AuthUser) -> Entry:
        from personal_agent.sql_store import SqlStore
        from personal_agent.task_recovery import Recovery
        from personal_agent.task_service import TaskService
        from personal_agent.tenant_storage import storage_for

        tenant = user.tenant
        try:
            storage = storage_for(SqlStore(_connector(self.cfg), tenant))
            logs = (Path(self.cfg.root) / "tenant-logs" / tenant.id).resolve()
            service = TaskService(logs, tenant.id, "hosted", frozenset(), lambda: self._services(user),
                                  model_is_local=False, store=storage.tasks)
            # a step a previous run of the app left running is decided from the person's stores now, so what is
            # shown is never a run nobody is doing; the task then waits for the person
            Recovery(storage.tasks, storage.todos, storage.notes).reconcile()
        except TaskStoreError:
            raise ApiError(503, "data_unavailable", UNAVAILABLE) from None
        except ApiError:
            raise
        except Exception:  # unreachable, misconfigured or no driver: nothing about it is shown
            raise ApiError(503, "data_unavailable", UNAVAILABLE) from None
        return Entry(tenant.id, service, self._clock(), storage=storage)

    def entry(self, user: AuthUser) -> Entry:
        with self._lock:
            self._start_sweeper()
            entry = self._entries.get(user.tenant.id)
            if entry is None:
                now = self._clock()
                for tenant_id, old in list(self._entries.items()):
                    if now - old.used >= self.idle_s and not old.busy:
                        del self._entries[tenant_id]
                guest = is_guest(user)
                if len(self._entries) >= self.max_services or (
                        guest and sum(e.guest for e in self._entries.values()) >= self.cfg.guest.shared(self.max_services)):
                    raise ApiError(503, "busy", api_chat.FULL)  # guests never fill the places signed-in people need
                entry = self._entries[user.tenant.id] = self._open(user)
                entry.guest = guest
            entry.used = self._clock()
            return entry

    def drop(self, tenant_id: str) -> None:
        """W6: forget this person's task service (sign-out, account deletion); their tasks stay stored. Refused while
        one of their tasks is running."""
        with self._lock:
            entry = self._entries.get(tenant_id)
            if entry is None:
                return
            if entry.busy:
                raise ApiError(409, "busy", RUNNING_OTHER)
            del self._entries[tenant_id]

    # --- the person's actions that need their chat session ---

    def _bind(self, entry: Entry, chat) -> None:
        from personal_agent.task_service import conditions_for

        entry.service.conditions = conditions_for(chat.worker.session)  # what this session can do (web, memory)

    def create(self, user: AuthUser, chat, body: CreateIn):
        entry = self.entry(user)
        with entry.lock:
            self._bind(entry, chat)
            try:
                task = entry.service.start(body.request, body.client_token)
            except TaskStoreError as exc:
                raise refusal(exc) from None
        if task is None:
            raise ApiError(422, "not_a_task", NOT_A_TASK_GUEST if is_guest(user) else NOT_A_TASK)
        return entry, task

    def execute(self, user: AuthUser, chat, task_id: str):
        entry = self.entry(user)
        service = entry.service
        with entry.lock:  # one start at a time per person: checked, started and handed to the thread together
            try:
                task = service.store.get_task(task_id)
            except TaskStoreError as exc:
                raise refusal(exc) from None
            if entry.busy:
                raise ApiError(409, "already_running", RUNNING_THIS if entry.running == task_id else RUNNING_OTHER)
            if task.status in TERMINAL_TASK:
                raise ApiError(409, "finished", FINISHED)
            if task.status in ("draft", "awaiting_confirmation"):
                raise ApiError(409, "not_approved", NOT_APPROVED)
            if task.status == "running":
                # W8c: another worker may be running it (its lease is live: refused), or its worker stopped (no live
                # lease): then it is recovered here first, as the sweep would, and can be resumed at once
                if task_id not in service.store.abandoned()[1]:
                    raise ApiError(409, "already_running", RUNNING_THIS)
                self._recover(entry)
                task = service.store.get_task(task_id)
                if task.status != "waiting":
                    raise ApiError(409, "already_running", RUNNING_THIS)
            self._bind(entry, chat)
            service.recover()  # once per service, before anything of this person runs here
            try:
                service.store.start(task_id)  # the engine's own checks: approval expiry, plan fingerprint, cancel
            except TaskStoreError as exc:
                raise refusal(exc) from None
            entry.running = task_id
            if not service.run_in_background(task_id):  # cannot happen under the lock; never leave it marked running
                service.store.pause(task_id)
                raise ApiError(409, "already_running", RUNNING_OTHER)
        return entry, service.store.get_task(task_id)


def task_hub(request: Request) -> TaskHub:
    return request.app.state.task_hub


def _call(fn, *args):
    try:
        return fn(*args)
    except TaskStoreError as exc:
        raise refusal(exc) from None


def _step(service, task_id: str, step_id: str):
    try:
        step = service.store.get_step(step_id)
    except TaskStoreError:
        raise ApiError(404, "not_found", NO_STEP) from None
    if step.task_id != task_id:
        raise ApiError(404, "not_found", NO_STEP)
    return step


def _actions(task, running: bool) -> list[str]:
    status = task.status
    actions = []
    if status == "awaiting_confirmation":
        actions += ["approve", "reject"]
    if status == "ready":
        actions += ["execute", "reject"]
    if status == "waiting" and not running:
        actions.append("execute")
    if status not in TERMINAL_TASK:
        actions.append("cancel")
    else:
        actions.append("delete")
    return actions


def _running(entry: Entry, task_id: str) -> tuple[bool, bool]:
    """(this task is running, this person has a run going), read BEFORE the store: so when it says no, everything
    read after it is the run's final state (a run that ends between the two reads is reported as still running, and
    polled again). W8e: on any worker. A run on another worker holds the task's lease until after its last write,
    so a live lease means it is still going; a lease store that can't be read counts as running (poll again)."""
    busy = entry.busy
    if busy and entry.running == task_id:
        return True, True
    try:
        elsewhere = task_id in entry.service.store.live_leases()
    except Exception:  # unreadable: never report a run as over when it may not be
        elsewhere = True
    return elsewhere, busy or elsewhere


def detail(entry: Entry, task_id: str) -> dict:
    running, busy = _running(entry, task_id)
    view = _call(entry.service.view, task_id)
    task = view.task
    return {"task": task_summary(task), "running": running,
            "actions": _actions(task, busy), "steps": [step_out(s) for s in view.steps],
            "approvals": [{"at": e["at"], "event": e["event"], "code": e["code"]} for e in view.approvals],
            "resume_plan": [{"step_id": r.step_id, "ref_id": r.ref_id, "status": r.status, "category": r.category}
                            for r in view.resume_plan]}


def status(entry: Entry, task_id: str) -> dict:
    running, busy = _running(entry, task_id)
    store = entry.service.store
    task = _call(store.get_task, task_id)
    steps = store.steps(task_id)
    counts: dict[str, int] = {}
    for s in steps:
        counts[s.status] = counts.get(s.status, 0) + 1
    return {"id": task.id, "status": task.status, "outcome_code": task.outcome_code,
            "running": running, "finished": task.status in TERMINAL_TASK,
            "steps": len(steps), "step_status": counts,
            "waiting_for": [s.id for s in steps if _needs(s) == "confirmation"],
            "needs_decision": [s.id for s in steps if _needs(s) == "decision"],
            "tokens_used": task.tokens_used, "token_ceiling": task.limits.token_ceiling,
            "attempts_used": task.attempts_used, "max_total_attempts": task.limits.max_total_attempts,
            "approval_expires_at": task.approval_expires_at if task.status == "ready" else None,
            "verification": task.verification, "updated_at": task.updated_at, "actions": _actions(task, busy)}


router = APIRouter(prefix="/api/tasks")


@router.get("")
def list_tasks(user: AuthUser = Depends(current_user), hub: TaskHub = Depends(task_hub)) -> dict:
    entry = hub.entry(user)
    service = entry.service
    return {"tasks": [task_summary(t) for t in service.tasks()], "open": service.store.count_active(),
            "max_open": service.max_active}


@router.post("", status_code=201)
async def create_task(body: CreateIn, request: Request, user: AuthUser = Depends(current_user),
                      hub: TaskHub = Depends(task_hub)):
    taken = await run_in_threadpool(take_allowance, request, user, "task")  # a demo account's tasks per day
    try:
        chat = hub.chats.get(user)  # the plan is checked against what this person's session can do
        await hub.chats.ready(chat)
        entry, task = await run_in_threadpool(hub.create, user, chat, body)
    except ApiError:  # refused before a task was made: it doesn't count
        if taken:
            await run_in_threadpool(give_back_allowance, request, user, "task")
        raise
    return await run_in_threadpool(detail, entry, task.id)


@router.get("/{task_id}")
def get_task(task_id: str, user: AuthUser = Depends(current_user), hub: TaskHub = Depends(task_hub)) -> dict:
    return detail(hub.entry(user), task_id)


@router.get("/{task_id}/preview")
def preview(task_id: str, user: AuthUser = Depends(current_user), hub: TaskHub = Depends(task_hub)) -> dict:
    from personal_agent.task_permissions import build_preview, render

    service = hub.entry(user).service
    shown = _call(build_preview, service.store, task_id, service.model_is_local)
    return preview_out(shown, render(shown))


@router.post("/{task_id}/approve")
def approve(task_id: str, body: ApproveIn, user: AuthUser = Depends(current_user),
            hub: TaskHub = Depends(task_hub)) -> dict:
    entry = hub.entry(user)
    _call(entry.service.approve, task_id, body.fingerprint)  # person_ui: only the signed-in person's own request
    return detail(entry, task_id)


@router.post("/{task_id}/reject")
def reject(task_id: str, user: AuthUser = Depends(current_user), hub: TaskHub = Depends(task_hub)) -> dict:
    entry = hub.entry(user)
    _call(entry.service.reject, task_id)
    return detail(entry, task_id)


@router.post("/{task_id}/execute", status_code=202)
async def execute(task_id: str, request: Request, user: AuthUser = Depends(current_user),
                  hub: TaskHub = Depends(task_hub)):
    taken = await run_in_threadpool(take_allowance, request, user, "task_run")  # a demo account's runs per day
    try:
        chat = hub.chats.get(user)  # the run uses this person's session: its quota, limits and model
        await hub.chats.ready(chat)
        entry, _task = await run_in_threadpool(hub.execute, user, chat, task_id)
    except ApiError:  # refused before anything ran: it doesn't count
        if taken:
            await run_in_threadpool(give_back_allowance, request, user, "task_run")
        raise
    return await run_in_threadpool(status, entry, task_id)


@router.get("/{task_id}/status")
def task_status(task_id: str, user: AuthUser = Depends(current_user), hub: TaskHub = Depends(task_hub)) -> dict:
    return status(hub.entry(user), task_id)


@router.post("/{task_id}/cancel")
def cancel(task_id: str, user: AuthUser = Depends(current_user), hub: TaskHub = Depends(task_hub)) -> dict:
    entry = hub.entry(user)
    _call(entry.service.cancel, task_id)  # a running step finishes and records its result; nothing else starts
    return detail(entry, task_id)


@router.get("/{task_id}/results")
def results(task_id: str, user: AuthUser = Depends(current_user), hub: TaskHub = Depends(task_hub)) -> dict:
    entry = hub.entry(user)
    service = entry.service
    task = _call(service.store.get_task, task_id)
    checks = [{"name": name, "passed": passed, "detail": info}
              for name, passed, info in (task.verification_detail or {}).get("checks", [])]
    return {"id": task.id, "status": task.status, "outcome_code": task.outcome_code,
            "finished": task.status in TERMINAL_TASK, "report": service.report(task_id),
            "verification": task.verification, "checks": checks,
            "steps": [{"id": s.id, "ref_id": s.ref_id, "description": s.description, "status": s.status,
                       "error_class": s.error_class, "error_code": s.error_code, "output": step_output(s)}
                      for s in service.store.steps(task_id)]}


@router.post("/{task_id}/steps/{step_id}/confirm")
def confirm_step(task_id: str, step_id: str, body: StepAnswerIn, user: AuthUser = Depends(current_user),
                 hub: TaskHub = Depends(task_hub)) -> dict:
    entry = hub.entry(user)
    _step(entry.service, task_id, step_id)
    _call(entry.service.confirm_step, step_id, body.answer)
    return detail(entry, task_id)


@router.post("/{task_id}/steps/{step_id}/retry")
def retry_step(task_id: str, step_id: str, user: AuthUser = Depends(current_user),
               hub: TaskHub = Depends(task_hub)) -> dict:
    entry = hub.entry(user)
    _step(entry.service, task_id, step_id)
    _call(entry.service.person_retry, step_id)  # only a step cut off with an unknown outcome; then execute
    return detail(entry, task_id)


@router.post("/{task_id}/steps/{step_id}/give-up")
def give_up_step(task_id: str, step_id: str, user: AuthUser = Depends(current_user),
                 hub: TaskHub = Depends(task_hub)) -> dict:
    entry = hub.entry(user)
    _step(entry.service, task_id, step_id)
    _call(entry.service.give_up, step_id)
    return detail(entry, task_id)


@router.delete("/{task_id}", status_code=204)
def delete(task_id: str, user: AuthUser = Depends(current_user), hub: TaskHub = Depends(task_hub)):
    entry = hub.entry(user)
    _call(entry.service.delete, task_id)  # open tasks are refused: cancel first
    return Response(status_code=204)
