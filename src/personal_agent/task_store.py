"""G2.1: the task store. Multi-step tasks and their steps in SQLite, with the state machine of the G2.0 design record
(docs/g2.0-task-model.md) enforced by code.

What this module owns, and nothing else: whether a task or step may move from one state to another, and the record
that it did. It runs no tool and calls no model; the executor (G2.5), decomposition (G2.3) and permission preview
(G2.4) are later milestones that use it. Every rule below holds whatever calls the store, so a later bug in the
executor cannot repeat a finished action, skip a confirmation or overrun a budget through it:

- a step that succeeded is final: it is never run again, on resume or otherwise;
- a step runs only when every step it depends on succeeded, its task is running, and its confirmation is in place
  (the task's approval for "task" steps, its own "approved" for "step" steps);
- a failed step goes back to ready only within its attempt limit, and only if nothing was changed (effect "none") or
  the step is idempotent; an unknown outcome on a non-idempotent step is never retried;
- a step is claimed (ready -> running) in one write transaction, so two callers can never both run it;
- no step starts once the task's token ceiling, attempt limit or deadline is reached, or a cancel was asked;
- every transition is one transaction and leaves an event row (codes only), so a crash leaves the last committed
  state, and a step found running after a restart is marked interrupted with an unknown outcome;
- each store is bound to one owner: another owner's tasks are invisible to it, even in the same file.

Content (the objective, step descriptions, arguments, results) stays in this local file, like the to-dos and notes;
summary() and the events are content-free. Every query uses `?` placeholders.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from personal_agent import db

SCHEMA_VERSION = 3

TASK_STATES = ("draft", "awaiting_confirmation", "ready", "running", "waiting", "partially_completed", "failed",
               "completed", "cancelled")
TERMINAL_TASK = frozenset({"partially_completed", "failed", "completed", "cancelled"})
STEP_STATES = ("pending", "ready", "awaiting_confirmation", "running", "succeeded", "failed", "skipped", "cancelled")
FINAL_STEP = frozenset({"succeeded", "skipped", "cancelled"})  # failed may still be retried, within the rules
DONE_STEP = FINAL_STEP | {"failed"}  # nothing more happens unless a retry is allowed and asked for

# Allowed transitions. Anything else is refused (TransitionError), whatever calls the store.
TASK_TRANSITIONS = {
    "draft": {"awaiting_confirmation", "ready", "cancelled"},
    "awaiting_confirmation": {"ready", "cancelled"},
    "ready": {"running", "awaiting_confirmation", "cancelled"},  # back to awaiting: the approval expired
    "running": {"waiting", "partially_completed", "failed", "completed", "cancelled"},
    "waiting": {"running", "partially_completed", "failed", "completed", "cancelled"},
}
STEP_TRANSITIONS = {
    "pending": {"ready", "skipped", "cancelled"},
    "ready": {"awaiting_confirmation", "running", "skipped", "cancelled"},
    "awaiting_confirmation": {"running", "skipped", "cancelled"},
    "running": {"succeeded", "failed"},  # a running step is never cancelled or skipped: its effect may be happening
    "failed": {"ready", "skipped"},  # ready only by retry_step's rule; skipped when given up
}

CONFIRM_KINDS = ("none", "task", "step")  # none: reads or changes nothing; task: covered by the task's approval;
#                                           step: irreversible, asks on its own (G2.4)
CONFIRM_RESULTS = ("approved", "declined", "timed_out", "interrupted")  # as decisions.CONFIRM_RESULTS
EFFECTS = ("none", "applied", "unknown")  # what a step's attempt changed: nothing, something, or not known
ERROR_CLASSES = (
    "provider",  # the model provider failed (error_code: a failures.FailureKind value)
    "malformed_arguments",  # the tool refused the arguments' shape
    "tool_rejected",  # the tool refused the request (its own reason, from code)
    "model_failure",  # the model's own failure (no call made, a wrong claim): never retried silently
    "timeout",  # the step's own time limit
    "interrupted",  # found running after a restart: the outcome is unknown
    "confirmation_declined", "confirmation_timed_out", "confirmation_interrupted",
    "dependency_failed",  # a step it depends on did not succeed
    "budget_exhausted",  # the task's token, attempt or time limit was reached first
    "cancelled",  # the person cancelled the task
)
PLAN_SOURCES = ("code", "template", "model")  # who proposed the steps (a model's plan is validated first, G2.2/G2.3)

MAX_OBJECTIVE_CHARS = 2000
MAX_DESCRIPTION_CHARS = 500
MAX_ARGUMENT_CHARS = 20_000
MAX_RESULT_CHARS = 20_000
HARD_MAX_STEPS = 50

_SCHEMA_V1 = """
CREATE TABLE tasks (
    id                    TEXT    PRIMARY KEY,
    owner                 TEXT    NOT NULL CHECK (length(owner) BETWEEN 1 AND 200),
    objective             TEXT    NOT NULL CHECK (length(objective) BETWEEN 1 AND 2000),
    plan_source           TEXT    NOT NULL CHECK (plan_source IN ('code', 'template', 'model')),
    status                TEXT    NOT NULL CHECK (status IN ('draft', 'awaiting_confirmation', 'ready', 'running',
                                  'waiting', 'partially_completed', 'failed', 'completed', 'cancelled')),
    max_steps             INTEGER NOT NULL CHECK (max_steps BETWEEN 1 AND 50),
    max_attempts_per_step INTEGER NOT NULL CHECK (max_attempts_per_step BETWEEN 1 AND 10),
    max_total_attempts    INTEGER NOT NULL CHECK (max_total_attempts >= 1),
    token_ceiling         INTEGER CHECK (token_ceiling IS NULL OR token_ceiling >= 0),
    deadline_at           TEXT,
    tokens_used           INTEGER NOT NULL DEFAULT 0 CHECK (tokens_used >= 0),
    attempts_used         INTEGER NOT NULL DEFAULT 0 CHECK (attempts_used >= 0),
    approved_at           TEXT,
    cancel_requested      INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)),
    outcome_code          TEXT,
    created_at            TEXT    NOT NULL,
    updated_at            TEXT    NOT NULL,
    finished_at           TEXT
);
CREATE INDEX tasks_by_owner ON tasks (owner, status);

CREATE TABLE task_steps (
    id               TEXT    PRIMARY KEY,
    task_id          TEXT    NOT NULL REFERENCES tasks (id) ON DELETE CASCADE,
    position         INTEGER NOT NULL CHECK (position >= 0),
    description      TEXT    NOT NULL CHECK (length(description) BETWEEN 1 AND 500),
    capability       TEXT    NOT NULL CHECK (length(capability) BETWEEN 1 AND 100),
    arguments        TEXT    NOT NULL DEFAULT '{}',
    status           TEXT    NOT NULL CHECK (status IN ('pending', 'ready', 'awaiting_confirmation', 'running',
                             'succeeded', 'failed', 'skipped', 'cancelled')),
    confirm          TEXT    NOT NULL CHECK (confirm IN ('none', 'task', 'step')),
    confirmation     TEXT    CHECK (confirmation IS NULL OR confirmation IN ('approved', 'declined', 'timed_out',
                             'interrupted')),
    idempotent       INTEGER NOT NULL CHECK (idempotent IN (0, 1)),
    idempotency_key  TEXT    NOT NULL UNIQUE,
    attempts         INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts     INTEGER NOT NULL CHECK (max_attempts BETWEEN 1 AND 10),
    result           TEXT,
    effect           TEXT    CHECK (effect IS NULL OR effect IN ('none', 'applied', 'unknown')),
    error_class      TEXT,
    error_code       TEXT,
    created_at       TEXT    NOT NULL,
    updated_at       TEXT    NOT NULL,
    started_at       TEXT,
    finished_at      TEXT,
    UNIQUE (task_id, position)
);

CREATE TABLE task_step_deps (
    step_id    TEXT NOT NULL REFERENCES task_steps (id) ON DELETE CASCADE,
    depends_on TEXT NOT NULL REFERENCES task_steps (id) ON DELETE CASCADE,
    PRIMARY KEY (step_id, depends_on),
    CHECK (step_id <> depends_on)
);

CREATE TABLE task_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     TEXT    NOT NULL REFERENCES tasks (id) ON DELETE CASCADE,
    step_id     TEXT,
    at          TEXT    NOT NULL,
    event       TEXT    NOT NULL,
    from_status TEXT,
    to_status   TEXT,
    code        TEXT
);
CREATE INDEX task_events_by_task ON task_events (task_id, id);
"""
# G2.4 to G2.9: what the permission preview, executor, recovery and verification record. Added columns only: a version 1
# file keeps every row, and its tasks read as having no template, fingerprint, approval or verification yet.
_SCHEMA_V2 = """
ALTER TABLE tasks ADD COLUMN template TEXT;
ALTER TABLE tasks ADD COLUMN plan_fingerprint TEXT;
ALTER TABLE tasks ADD COLUMN approval_fingerprint TEXT;
ALTER TABLE tasks ADD COLUMN approval_source TEXT;
ALTER TABLE tasks ADD COLUMN approval_expires_at TEXT;
ALTER TABLE tasks ADD COLUMN expected_outcome TEXT;
ALTER TABLE tasks ADD COLUMN verification TEXT CHECK (verification IS NULL OR verification IN ('verified',
    'partially_verified', 'failed_verification', 'unverifiable'));
ALTER TABLE tasks ADD COLUMN verification_detail TEXT;
ALTER TABLE task_steps ADD COLUMN ref_id TEXT;
ALTER TABLE task_steps ADD COLUMN purpose TEXT;
ALTER TABLE task_steps ADD COLUMN expected TEXT;
ALTER TABLE task_steps ADD COLUMN privacy TEXT;
ALTER TABLE task_steps ADD COLUMN intent TEXT;
ALTER TABLE task_steps ADD COLUMN applied_ref TEXT
"""
# G2.8: the token of the request that created a task, so a page drawn twice (a Streamlit rerun) or a double click
# finds the task it already created instead of making a second one.
_SCHEMA_V3 = """
ALTER TABLE tasks ADD COLUMN client_token TEXT;
CREATE UNIQUE INDEX tasks_by_client_token ON tasks (owner, client_token) WHERE client_token IS NOT NULL
"""
MIGRATIONS: dict[int, str] = {1: _SCHEMA_V1, 2: _SCHEMA_V2, 3: _SCHEMA_V3}  # version -> the script that brings version - 1 up to it
APPROVAL_SOURCES = ("person_ui", "person_typed")  # only the person approves: a button, or their own typed answer
VERIFICATION_STATES = ("verified", "partially_verified", "failed_verification", "unverifiable")


class _Existing(Exception):
    def __init__(self, task_id: str):
        super().__init__(task_id)
        self.task_id = task_id


class TaskStoreError(ValueError):
    """Invalid input, or a store this code cannot use; the message is safe to show."""


class TaskNotFound(TaskStoreError):
    """No such task or step for this owner (another owner's tasks are reported the same way)."""


class TransitionError(TaskStoreError):
    """A state change the state machine does not allow, or whose conditions are not met."""


class BudgetExhausted(TransitionError):
    """The task's token ceiling, attempt limit or deadline is reached: no further step may start."""


@dataclass(frozen=True)
class TaskLimits:
    max_steps: int = 20
    max_attempts_per_step: int = 3
    max_total_attempts: int = 40
    token_ceiling: int | None = None  # tokens across every step's model calls; None: no task ceiling
    time_limit_s: int | None = None  # from creation; None: no deadline

    def check(self) -> "TaskLimits":
        if not 1 <= self.max_steps <= HARD_MAX_STEPS:
            raise TaskStoreError(f"max_steps must be 1 to {HARD_MAX_STEPS}.")
        if not 1 <= self.max_attempts_per_step <= 10:
            raise TaskStoreError("max_attempts_per_step must be 1 to 10.")
        if self.max_total_attempts < 1:
            raise TaskStoreError("max_total_attempts must be at least 1.")
        if self.token_ceiling is not None and self.token_ceiling < 0:
            raise TaskStoreError("token_ceiling may not be negative.")
        if self.time_limit_s is not None and self.time_limit_s <= 0:
            raise TaskStoreError("time_limit_s must be positive.")
        return self


@dataclass(frozen=True)
class StepSpec:
    """One step as proposed, before it is stored. depends_on: positions of earlier steps in the same task."""
    description: str
    capability: str
    arguments: dict = field(default_factory=dict)
    depends_on: tuple[int, ...] = ()
    confirm: str = "none"
    idempotent: bool = False
    max_attempts: int | None = None  # None: the task's max_attempts_per_step
    ref_id: str | None = None  # G2.4: the step's id in the plan it came from ("add_1")
    purpose: str | None = None  # G2.4: shown in the permission preview
    expected: str | None = None
    privacy: str | None = None


@dataclass(frozen=True)
class Task:
    id: str
    objective: str
    plan_source: str
    status: str
    limits: TaskLimits
    tokens_used: int
    attempts_used: int
    deadline_at: str | None
    approved_at: str | None
    cancel_requested: bool
    outcome_code: str | None
    created_at: str
    updated_at: str
    finished_at: str | None
    template: str | None = None
    plan_fingerprint: str | None = None
    approval_fingerprint: str | None = None
    approval_source: str | None = None
    approval_expires_at: str | None = None
    expected_outcome: dict | None = None
    verification: str | None = None
    verification_detail: dict | None = None


@dataclass(frozen=True)
class Step:
    id: str
    task_id: str
    position: int
    description: str
    capability: str
    arguments: dict
    depends_on: tuple[str, ...]
    status: str
    confirm: str
    confirmation: str | None
    idempotent: bool
    idempotency_key: str
    attempts: int
    max_attempts: int
    result: dict | None
    effect: str | None
    error_class: str | None
    error_code: str | None
    created_at: str
    updated_at: str
    started_at: str | None
    finished_at: str | None
    ref_id: str | None = None
    purpose: str | None = None
    expected: str | None = None
    privacy: str | None = None
    intent: dict | None = None
    applied_ref: str | None = None


def _loads(text: str | None):
    return json.loads(text) if text else None


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _text(value: object, what: str, limit: int) -> str:
    if not isinstance(value, str):
        raise TaskStoreError(f"The {what} must be text.")
    value = " ".join(value.split())
    if not value:
        raise TaskStoreError(f"The {what} is empty.")
    if len(value) > limit:
        raise TaskStoreError(f"The {what} is too long ({len(value)} characters, limit {limit}).")
    return value


def _json(value: object, what: str, limit: int) -> str:
    if not isinstance(value, dict):
        raise TaskStoreError(f"The {what} must be an object.")
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TaskStoreError(f"The {what} cannot be stored as JSON.") from exc
    if len(text) > limit:
        raise TaskStoreError(f"The {what} is too large ({len(text)} characters, limit {limit}).")
    return text


MIGRATION_LOCK = "personal_agent:task_store:migrate"


def migrate(conn) -> int:
    """Bring the store's schema up to SCHEMA_VERSION, one version per transaction; refuse a newer store.

    G3.2c: `conn` is a db.Connection (SQLite or PostgreSQL); a raw sqlite3 connection is wrapped. Each step re-reads the
    version inside its write lock, so two processes opening a new store at once never apply a step twice (on SQLite
    the second used to fail with "damaged" because the table already existed)."""
    if isinstance(conn, sqlite3.Connection):
        conn = db.Connection(conn, "sqlite")
    current = conn.schema_version("tasks")
    if current > SCHEMA_VERSION:
        raise TaskStoreError(f"The task store is version {current}, newer than this code ({SCHEMA_VERSION}).")
    if current == SCHEMA_VERSION:
        return SCHEMA_VERSION
    for version in range(1, SCHEMA_VERSION + 1):
        for attempt in range(db.SCHEMA_RETRIES):
            # G3.6+: the migration lock is transaction-scoped (begin_write takes it as the transaction's first
            # statement; COMMIT or ROLLBACK releases it), so a transaction-mode pooler can never leave it held. The
            # version is re-read inside the lock; a step that still collides with a table another process created a
            # moment earlier ("already exists") rolls back and is tried again, and then finds the step done.
            conn.begin_write(MIGRATION_LOCK)
            try:
                current = conn.schema_version("tasks")
                if current > SCHEMA_VERSION:
                    raise TaskStoreError(f"The task store is version {current}, newer than this code "
                                         f"({SCHEMA_VERSION}).")
                if current < version:
                    for statement in MIGRATIONS[version].split(";"):
                        if statement.strip():
                            conn.execute(conn.ddl(statement))
                    for statement in conn.after_migration("tasks", version):
                        conn.execute(statement)
                    conn.set_schema_version("tasks", version)
                conn.commit()
                break
            except BaseException as exc:
                conn.rollback()
                if not db.already_exists(exc) or attempt == db.SCHEMA_RETRIES - 1:
                    raise
    return SCHEMA_VERSION


class TaskStore:
    """Tasks and steps for one owner: in one SQLite file (the workspace's tasks.db), or (G3.2c) a db.Database, SQLite
    or PostgreSQL, shared by many owners.

    W8c: with a `runner` (this process's id, shared_state.WORKER_ID), a running task is held by a LEASE in the shared
    database (pa_task_leases): start() takes it with a new fence, a keeper renews it (keeping_lease), and every
    start_step() checks that this runner still holds it with that fence. A lease nobody renews lapses after LEASE_S;
    only then does recovery treat the task's running step as cut off (abandoned()), so another worker never judges a
    step that is still running. Without a runner (the private app's own tasks.db: one process), nothing changes."""

    LEASE_S = 60.0  # a lease not renewed for this long was left by a worker that stopped
    RENEW_S = 15.0

    def __init__(self, db_path: Path | None = None, owner: str = "local", clock: Callable[[], datetime] | None = None,
                 *, database: db.Database | None = None, runner: str | None = None,
                 lease_clock: Callable[[], float] | None = None):
        if database is None:
            if db_path is None:
                raise TaskStoreError("A task store needs a file or a database.")
            database = db.Database.sqlite(Path(db_path), timeout=5)
        self.database = database
        self.db_path = database.path  # None on PostgreSQL
        self.owner = _text(owner, "owner", 200)
        if clock is None and runner is not None:  # W8: on the shared database, its clock (shared_state.DatabaseClock):
            from personal_agent.shared_state import database_clock  # approval expiry and the deadline agree on
                                                                    # every worker, however their own clocks drift
            clock = database_clock(database)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        try:
            with closing(self._connect()) as conn:
                migrate(conn)
        except db.DatabaseError as exc:
            raise TaskStoreError(f"The task store can't be opened: {exc}") from None
        except database.errors as exc:
            raise TaskStoreError("The task store file is damaged or not a task store.") from exc
        self.runner, self._lease_clock = runner, lease_clock
        self._fences: dict[str, int] = {}  # the fence of each lease this store took (W8c)
        if runner is not None:
            from personal_agent.shared_state import ensure_schema  # the lease table: additive, outside the versions

            ensure_schema(self.database)

    # --- plumbing ---

    def _connect(self) -> db.Connection:
        return self.database.connect()  # SQLite: rows by name and position, foreign keys on, explicit transactions

    @contextmanager
    def _tx(self) -> Iterator[db.Connection]:
        """One write transaction, taken before anything is read: check-then-write can never race another caller. On
        SQLite the whole file is locked; on PostgreSQL everything of this owner is (an advisory lock), so one owner's
        task changes still run one at a time while other owners' don't wait."""
        with closing(self._connect()) as conn:
            conn.begin_write(lock=f"personal_agent:task_store:owner:{self.owner}")
            try:
                yield conn
            except BaseException:
                conn.rollback()
                raise
            conn.commit()

    def _now(self) -> str:
        return _iso(self._clock())

    def _event(self, conn, task_id: str, event: str, step_id: str | None = None, from_status: str | None = None,
               to_status: str | None = None, code: str | None = None) -> None:
        conn.execute("INSERT INTO task_events (task_id, step_id, at, event, from_status, to_status, code) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?)", (task_id, step_id, self._now(), event, from_status, to_status,
                                                      code))

    def _task_row(self, conn, task_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM tasks WHERE id = ? AND owner = ?", (str(task_id), self.owner)).fetchone()
        if row is None:
            raise TaskNotFound("No such task.")
        return row

    def _step_row(self, conn, step_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT s.* FROM task_steps s JOIN tasks t ON t.id = s.task_id "
                           "WHERE s.id = ? AND t.owner = ?", (str(step_id), self.owner)).fetchone()
        if row is None:
            raise TaskNotFound("No such step.")
        return row

    @staticmethod
    def _deps(conn, step_id: str) -> list[sqlite3.Row]:
        return conn.execute("SELECT d.depends_on AS id, s.status FROM task_step_deps d "
                            "JOIN task_steps s ON s.id = d.depends_on WHERE d.step_id = ? ORDER BY s.position",
                            (step_id,)).fetchall()

    def _set_task(self, conn, row: sqlite3.Row, status: str, code: str | None = None, **columns) -> None:
        if status != row["status"] and status not in TASK_TRANSITIONS.get(row["status"], set()):
            raise TransitionError(f"A task cannot go from {row['status']} to {status}.")
        now = self._now()
        values = {"status": status, "updated_at": now, **columns}
        if status in TERMINAL_TASK:
            values.setdefault("finished_at", now)
            values.setdefault("outcome_code", code or status)
        sets = ", ".join(f"{k} = ?" for k in values)
        conn.execute(f"UPDATE tasks SET {sets} WHERE id = ?", (*values.values(), row["id"]))  # keys are code's own
        if status != row["status"]:
            self._event(conn, row["id"], "task", None, row["status"], status, code)

    def _set_step(self, conn, row: sqlite3.Row, status: str, code: str | None = None, **columns) -> None:
        if status not in STEP_TRANSITIONS.get(row["status"], set()):
            raise TransitionError(f"A step cannot go from {row['status']} to {status}.")
        values = {"status": status, "updated_at": self._now(), **columns}
        sets = ", ".join(f"{k} = ?" for k in values)
        conn.execute(f"UPDATE task_steps SET {sets} WHERE id = ?", (*values.values(), row["id"]))
        self._event(conn, row["task_id"], "step", row["id"], row["status"], status, code)

    @staticmethod
    def _to_task(row: sqlite3.Row) -> Task:
        limits = TaskLimits(row["max_steps"], row["max_attempts_per_step"], row["max_total_attempts"],
                            row["token_ceiling"], None)
        return Task(row["id"], row["objective"], row["plan_source"], row["status"], limits, row["tokens_used"],
                    row["attempts_used"], row["deadline_at"], row["approved_at"], bool(row["cancel_requested"]),
                    row["outcome_code"], row["created_at"], row["updated_at"], row["finished_at"], row["template"],
                    row["plan_fingerprint"], row["approval_fingerprint"], row["approval_source"],
                    row["approval_expires_at"], _loads(row["expected_outcome"]), row["verification"],
                    _loads(row["verification_detail"]))

    def _to_step(self, conn, row: sqlite3.Row) -> Step:
        return Step(row["id"], row["task_id"], row["position"], row["description"], row["capability"],
                    json.loads(row["arguments"]), tuple(d["id"] for d in self._deps(conn, row["id"])), row["status"],
                    row["confirm"], row["confirmation"], bool(row["idempotent"]), row["idempotency_key"],
                    row["attempts"], row["max_attempts"], json.loads(row["result"]) if row["result"] else None,
                    row["effect"], row["error_class"], row["error_code"], row["created_at"], row["updated_at"],
                    row["started_at"], row["finished_at"], row["ref_id"], row["purpose"], row["expected"],
                    row["privacy"], _loads(row["intent"]), row["applied_ref"])

    # --- reading ---

    def get_task(self, task_id: str) -> Task:
        with closing(self._connect()) as conn:
            return self._to_task(self._task_row(conn, task_id))

    def list_tasks(self, statuses: Sequence[str] | None = None) -> list[Task]:
        with closing(self._connect()) as conn:
            rows = conn.execute(f"SELECT * FROM tasks WHERE owner = ? ORDER BY created_at, "
                                f"{conn.insertion_order('tasks')}", (self.owner,)).fetchall()
        return [self._to_task(r) for r in rows if statuses is None or r["status"] in statuses]

    def steps(self, task_id: str) -> list[Step]:
        with closing(self._connect()) as conn:
            self._task_row(conn, task_id)
            rows = conn.execute("SELECT * FROM task_steps WHERE task_id = ? ORDER BY position", (task_id,)).fetchall()
            return [self._to_step(conn, r) for r in rows]

    def get_step(self, step_id: str) -> Step:
        with closing(self._connect()) as conn:
            return self._to_step(conn, self._step_row(conn, step_id))

    def events(self, task_id: str) -> list[dict]:
        """The task's transitions, oldest first: codes only, never content."""
        with closing(self._connect()) as conn:
            self._task_row(conn, task_id)
            rows = conn.execute("SELECT step_id, at, event, from_status, to_status, code FROM task_events "
                                "WHERE task_id = ? ORDER BY id", (task_id,)).fetchall()
        return [dict(r) for r in rows]

    def summary(self, task_id: str) -> dict:
        """A content-free view for records and reports: statuses, counts, attempts, tokens and codes. No objective,
        description, argument or result."""
        task = self.get_task(task_id)
        steps = self.steps(task_id)
        counts: dict[str, int] = {}
        for s in steps:
            counts[s.status] = counts.get(s.status, 0) + 1
        return {"task": task.id, "status": task.status, "outcome_code": task.outcome_code,
                "plan_source": task.plan_source, "steps": len(steps), "step_status": counts,
                "attempts": task.attempts_used, "retries": sum(max(0, s.attempts - 1) for s in steps),
                "tokens": task.tokens_used, "token_ceiling": task.limits.token_ceiling,
                "capabilities": [s.capability for s in steps],
                "errors": [s.error_class for s in steps if s.error_class],
                "created_at": task.created_at, "finished_at": task.finished_at}

    # --- creating and starting a task ---

    def create_task(self, *args, **kwargs) -> Task:
        """A draft task with its steps, all in one transaction (see _create). With a client_token already used by this
        owner, the task it created is returned instead: nothing is created twice."""
        try:
            return self._create(*args, **kwargs)
        except _Existing as found:
            return self.get_task(found.task_id)

    def _create(self, objective: str, steps: Sequence[StepSpec], limits: TaskLimits = TaskLimits(),
                    plan_source: str = "code", template: str | None = None,
                    expected_outcome: dict | None = None, client_token: str | None = None) -> Task:
        """A draft task with its steps, all in one transaction. Dependencies name earlier positions only, so the
        graph can have no cycle."""
        objective = _text(objective, "objective", MAX_OBJECTIVE_CHARS)
        limits = limits.check()
        if plan_source not in PLAN_SOURCES:
            raise TaskStoreError(f"Unknown plan source {plan_source!r}.")
        if not steps:
            raise TaskStoreError("A task needs at least one step.")
        if len(steps) > limits.max_steps:
            raise TaskStoreError(f"The task has {len(steps)} steps; its limit is {limits.max_steps}.")
        rows = []
        for position, spec in enumerate(steps):
            if not isinstance(spec, StepSpec):
                raise TaskStoreError("Each step must be a StepSpec.")
            deps = tuple(spec.depends_on)
            if any(isinstance(d, bool) or not isinstance(d, int) or not 0 <= d < position for d in deps):
                raise TaskStoreError(f"Step {position} may depend only on earlier steps.")
            if len(set(deps)) != len(deps):
                raise TaskStoreError(f"Step {position} names a dependency twice.")
            if spec.confirm not in CONFIRM_KINDS:
                raise TaskStoreError(f"Step {position}: unknown confirmation {spec.confirm!r}.")
            max_attempts = spec.max_attempts if spec.max_attempts is not None else limits.max_attempts_per_step
            if not 1 <= max_attempts <= limits.max_attempts_per_step:
                raise TaskStoreError(f"Step {position}: max_attempts must be 1 to {limits.max_attempts_per_step}.")
            meta = tuple(None if v is None else _text(v, what, MAX_DESCRIPTION_CHARS) for v, what in (
                (spec.ref_id, "step id"), (spec.purpose, "purpose"), (spec.expected, "expected result"),
                (spec.privacy, "privacy class")))
            rows.append((position, _text(spec.description, "step description", MAX_DESCRIPTION_CHARS),
                         _text(spec.capability, "capability", 100), _json(spec.arguments, "arguments",
                                                                          MAX_ARGUMENT_CHARS),
                         deps, spec.confirm, bool(spec.idempotent), max_attempts, meta))
        if template is not None:
            template = _text(template, "template", 60)
        outcome = _json(expected_outcome, "expected outcome", MAX_RESULT_CHARS) if expected_outcome is not None \
            else None
        now = self._clock()
        deadline = _iso(now + timedelta(seconds=limits.time_limit_s)) if limits.time_limit_s else None
        task_id = uuid.uuid4().hex
        if client_token is not None:
            client_token = _text(client_token, "client token", 100)
        with self._tx() as conn:
            if client_token is not None:
                existing = conn.execute("SELECT id FROM tasks WHERE owner = ? AND client_token = ?",
                                        (self.owner, client_token)).fetchone()
                if existing is not None:
                    task_id = existing["id"]
                    raise _Existing(task_id)
            conn.execute("INSERT INTO tasks (id, owner, objective, plan_source, status, max_steps, "
                         "max_attempts_per_step, max_total_attempts, token_ceiling, deadline_at, created_at, "
                         "updated_at, template, expected_outcome) VALUES (?, ?, ?, ?, 'draft', ?, ?, ?, ?, ?, ?, ?, "
                         "?, ?)",
                         (task_id, self.owner, objective, plan_source, limits.max_steps, limits.max_attempts_per_step,
                          limits.max_total_attempts, limits.token_ceiling, deadline, _iso(now), _iso(now), template,
                          outcome))
            ids = []
            for position, description, capability, arguments, deps, confirm, idempotent, max_attempts, meta in rows:
                step_id = uuid.uuid4().hex
                ids.append(step_id)
                conn.execute("INSERT INTO task_steps (id, task_id, position, description, capability, arguments, "
                             "status, confirm, idempotent, idempotency_key, max_attempts, created_at, updated_at, "
                             "ref_id, purpose, expected, privacy) "
                             "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             (step_id, task_id, position, description, capability, arguments, confirm,
                              int(idempotent), f"{task_id}:{position}", max_attempts, _iso(now), _iso(now), *meta))
                for dep in deps:
                    conn.execute("INSERT INTO task_step_deps (step_id, depends_on) VALUES (?, ?)", (step_id, ids[dep]))
            conn.execute("UPDATE tasks SET plan_fingerprint = ?, client_token = ? WHERE id = ?",
                         (self._fingerprint(conn, task_id), client_token, task_id))
            self._event(conn, task_id, "created", to_status="draft", code=plan_source)
        return self.get_task(task_id)

    def submit(self, task_id: str) -> Task:
        """Draft -> awaiting_confirmation when any step changes something under the task's approval, else ready.
        Steps with no dependencies become ready."""
        with self._tx() as conn:
            row = self._task_row(conn, task_id)
            needs = conn.execute("SELECT 1 FROM task_steps WHERE task_id = ? AND confirm = 'task' LIMIT 1",
                                 (task_id,)).fetchone()
            self._set_task(conn, row, "awaiting_confirmation" if needs else "ready")
            self._promote(conn, task_id)
        return self.get_task(task_id)

    def _fingerprint(self, conn, task_id: str) -> str:
        """The plan as stored, hashed: objective, and each step's position, capability, arguments, dependencies and
        confirmation. An approval holds the fingerprint it was given for; any change to the plan breaks the match."""
        task = conn.execute("SELECT objective FROM tasks WHERE id = ?", (task_id,)).fetchone()
        steps = conn.execute("SELECT id, position, capability, arguments, confirm FROM task_steps WHERE task_id = ? "
                             "ORDER BY position", (task_id,)).fetchall()
        position = {s["id"]: s["position"] for s in steps}
        plan = [task["objective"] if task else None] + [
            [s["position"], s["capability"], json.loads(s["arguments"]), s["confirm"],
             sorted(position.get(d["id"], -1) for d in self._deps(conn, s["id"]))] for s in steps]
        return hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def plan_fingerprint(self, task_id: str) -> str:
        """The current plan's fingerprint, recomputed from the stored steps (what a preview shows and approves)."""
        with closing(self._connect()) as conn:
            self._task_row(conn, task_id)
            return self._fingerprint(conn, task_id)

    def approve(self, task_id: str, fingerprint: str | None = None, source: str = "person_ui",
                ttl_s: int | None = None) -> Task:
        """The person's yes to the task's reversible changes (the G2.4 preview): awaiting_confirmation -> ready.
        fingerprint: the plan the person was shown; refused if the stored plan differs. source: how the person said
        yes (APPROVAL_SOURCES; nothing else can approve). ttl_s: the approval lapses if the task has not started by
        then."""
        if source not in APPROVAL_SOURCES:
            raise TransitionError("Only the person can approve a task.")
        with self._tx() as conn:
            row = self._task_row(conn, task_id)
            if row["status"] != "awaiting_confirmation":
                raise TransitionError(f"Only a task awaiting confirmation can be approved (it is {row['status']}).")
            current = self._fingerprint(conn, task_id)
            if fingerprint is not None and fingerprint != current:
                raise TransitionError("The plan changed since it was shown: show the new plan and ask again.")
            expires = _iso(self._clock() + timedelta(seconds=ttl_s)) if ttl_s else None
            self._set_task(conn, row, "ready", f"approved:{source}", approved_at=self._now(),
                           approval_fingerprint=current, approval_source=source, approval_expires_at=expires)
        return self.get_task(task_id)

    def reject(self, task_id: str, code: str = "rejected") -> Task:
        """The person says no to the plan (rejected) or asks for a different one (superseded): nothing ran, and the
        task ends cancelled with that code. Only before it starts."""
        if code not in ("rejected", "superseded"):
            raise TaskStoreError("A plan is rejected or superseded.")
        with self._tx() as conn:
            row = self._task_row(conn, task_id)
            if row["status"] not in ("draft", "awaiting_confirmation", "ready"):
                raise TransitionError(f"A task that is {row['status']} cannot be rejected; cancel it instead.")
            conn.execute("UPDATE tasks SET cancel_requested = 1 WHERE id = ?", (task_id,))
            for step in conn.execute("SELECT * FROM task_steps WHERE task_id = ? AND status IN "
                                     "('pending', 'ready', 'awaiting_confirmation')", (task_id,)).fetchall():
                self._set_step(conn, step, "cancelled", code, error_class="cancelled", effect="none",
                               finished_at=self._now())
            self._set_task(conn, row, "cancelled", code)
        return self.get_task(task_id)

    def _approval_problem(self, conn, row: sqlite3.Row) -> str | None:
        """Why an approved plan may not run now: it changed since approval, or the approval lapsed before start."""
        if row["approval_fingerprint"] and row["approval_fingerprint"] != self._fingerprint(conn, row["id"]):
            return "plan_changed"
        if row["status"] == "ready" and row["approval_expires_at"] and self._now() >= row["approval_expires_at"]:
            return "approval_expired"
        return None

    def start(self, task_id: str) -> Task:
        """ready -> running, or waiting -> running (after a step's confirmation or a recovery). An approval that
        lapsed sends the task back to awaiting_confirmation; a plan changed since its approval is refused."""
        with self._tx() as conn:
            row = self._task_row(conn, task_id)
            if row["status"] not in ("ready", "waiting"):
                raise TransitionError(f"A task cannot start from {row['status']}.")
            if row["cancel_requested"]:
                raise TransitionError("The task was cancelled.")
            if self.runner is not None:
                self._check_no_other_runner(conn, task_id)
            problem = self._approval_problem(conn, row)
            if problem == "approval_expired":
                self._set_task(conn, row, "awaiting_confirmation", problem, approved_at=None,
                               approval_fingerprint=None, approval_source=None, approval_expires_at=None)
            elif problem is None:
                self._set_task(conn, row, "running")
                if self.runner is not None:
                    self._take_lease(conn, task_id)
        if problem is not None:
            raise TransitionError("The approval lapsed: show the plan and ask again." if problem == "approval_expired"
                                  else "The plan changed since it was approved: show it and ask again.")
        return self.get_task(task_id)

    # --- running steps ---

    def _promote(self, conn, task_id: str) -> None:
        """pending -> ready for every step whose dependencies all succeeded."""
        for step in conn.execute("SELECT * FROM task_steps WHERE task_id = ? AND status = 'pending' "
                                 "ORDER BY position", (task_id,)).fetchall():
            if all(d["status"] == "succeeded" for d in self._deps(conn, step["id"])):
                self._set_step(conn, step, "ready")

    def _budget_problem(self, task: sqlite3.Row) -> str | None:
        if task["cancel_requested"]:
            return "cancelled"
        if task["token_ceiling"] is not None and task["tokens_used"] >= task["token_ceiling"]:
            return "token_ceiling"
        if task["attempts_used"] >= task["max_total_attempts"]:
            return "attempt_limit"
        if task["deadline_at"] and self._now() >= task["deadline_at"]:
            return "deadline"
        return None

    def ask_step_confirmation(self, step_id: str) -> Step:
        """A step that asks on its own (confirm 'step'): ready -> awaiting_confirmation, and the task waits."""
        with self._tx() as conn:
            step = self._step_row(conn, step_id)
            if step["confirm"] != "step":
                raise TransitionError("Only a step that asks on its own waits for its own confirmation.")
            if step["status"] != "ready":
                raise TransitionError(f"A step cannot ask for confirmation from {step['status']}.")
            self._set_step(conn, step, "awaiting_confirmation")
            task = self._task_row(conn, step["task_id"])
            if task["status"] == "running":
                self._set_task(conn, task, "waiting", "confirmation")
            return self._to_step(conn, self._step_row(conn, step_id))

    def record_confirmation(self, step_id: str, outcome: str) -> Step:
        """The person's answer for a step awaiting its own confirmation. approved: it may now start. Anything else:
        it is skipped, nothing is changed, and steps that depend on it are skipped too."""
        if outcome not in CONFIRM_RESULTS:
            raise TaskStoreError(f"Unknown confirmation outcome {outcome!r}.")
        with self._tx() as conn:
            step = self._step_row(conn, step_id)
            if step["status"] != "awaiting_confirmation":
                raise TransitionError(f"The step is not awaiting confirmation (it is {step['status']}).")
            if outcome == "approved":
                conn.execute("UPDATE task_steps SET confirmation = 'approved', updated_at = ? WHERE id = ?",
                             (self._now(), step_id))
                self._event(conn, step["task_id"], "confirmation", step_id, code="approved")
            else:
                self._set_step(conn, step, "skipped", f"confirmation_{outcome}", confirmation=outcome,
                               error_class=f"confirmation_{outcome}", effect="none", finished_at=self._now())
                self._skip_blocked(conn, step["task_id"])
            return self._to_step(conn, self._step_row(conn, step_id))

    def start_step(self, step_id: str) -> Step:
        """Claim the step: ready (or approved and awaiting) -> running, attempts + 1, in one write transaction.
        Refused when a dependency has not succeeded, the task is not running, the confirmation is missing, or a
        limit is reached (BudgetExhausted). A step that already succeeded is never started again."""
        with self._tx() as conn:
            step = self._step_row(conn, step_id)
            task = self._task_row(conn, step["task_id"])
            if step["status"] == "succeeded":
                raise TransitionError("The step already succeeded; it is never run again.")
            if task["status"] != "running":
                raise TransitionError(f"The task is {task['status']}, not running.")
            if self.runner is not None and not self._holds_lease(conn, task["id"]):
                raise TransitionError("This worker no longer holds the task's lease: another may be running it.")
            unmet = [d["id"] for d in self._deps(conn, step_id) if d["status"] != "succeeded"]
            if unmet:
                raise TransitionError("A step it depends on has not succeeded.")
            if step["confirm"] == "task" and not task["approved_at"]:
                raise TransitionError("The task's changes have not been approved.")
            if task["approval_fingerprint"] and task["approval_fingerprint"] != self._fingerprint(conn, task["id"]):
                raise TransitionError("The plan changed since it was approved.")
            if step["confirm"] == "step" and step["confirmation"] != "approved":
                raise TransitionError("The step has not been approved.")
            if step["status"] == "awaiting_confirmation" and step["confirmation"] != "approved":
                raise TransitionError("The step is awaiting confirmation.")
            if step["status"] not in ("ready", "awaiting_confirmation"):
                raise TransitionError(f"A step cannot start from {step['status']}.")
            if step["attempts"] >= step["max_attempts"]:
                raise BudgetExhausted("The step has used all its attempts.")
            problem = self._budget_problem(task)
            if problem is not None:
                raise BudgetExhausted(f"The task cannot start another step ({problem}).")
            now = self._now()
            self._set_step(conn, step, "running", f"attempt_{step['attempts'] + 1}", attempts=step["attempts"] + 1,
                           started_at=now, finished_at=None, error_class=None, error_code=None, effect=None)
            conn.execute("UPDATE tasks SET attempts_used = attempts_used + 1, updated_at = ? WHERE id = ?",
                         (now, task["id"]))
            return self._to_step(conn, self._step_row(conn, step_id))

    def record_intent(self, step_id: str, intent: dict) -> Step:
        """G2.6: what a running writing step is about to do (its idempotency key, the item it will create, the
        store's high-water mark), recorded before the tool runs, so a restart can tell whether it happened."""
        payload = _json(intent, "intent", MAX_RESULT_CHARS)
        with self._tx() as conn:
            step = self._step_row(conn, step_id)
            if step["status"] != "running":
                raise TransitionError(f"An intent is recorded only for a running step (it is {step['status']}).")
            conn.execute("UPDATE task_steps SET intent = ?, updated_at = ? WHERE id = ?",
                         (payload, self._now(), step_id))
            self._event(conn, step["task_id"], "intent", step_id, code=str(intent.get("kind", "write"))[:30])
            return self._to_step(conn, self._step_row(conn, step_id))

    def succeed_step(self, step_id: str, result: dict, effect: str = "applied",
                     applied_ref: str | None = None, *, recovering_attempt: int | None = None) -> Step:
        """running -> succeeded with the tool's own result; steps waiting only on it become ready. applied_ref: what
        the tool created or changed ("todo:5", "note:trip-ideas"), for verification and recovery.
        recovering_attempt: recovery only (task_recovery), see _stale_recovery."""
        if effect not in ("none", "applied"):
            raise TaskStoreError("A succeeded step changed nothing or something: effect 'none' or 'applied'.")
        payload = _json(result, "result", MAX_RESULT_CHARS)
        if applied_ref is not None:
            applied_ref = _text(applied_ref, "applied reference", 200)
        with self._tx() as conn:
            step = self._step_row(conn, step_id)
            if step["status"] != "running":
                raise TransitionError(f"Only a running step can succeed (it is {step['status']}).")
            self._stale_recovery(conn, step, recovering_attempt)
            self._set_step(conn, step, "succeeded", effect, result=payload, effect=effect, finished_at=self._now(),
                           applied_ref=applied_ref)
            self._promote(conn, step["task_id"])
            return self._to_step(conn, self._step_row(conn, step_id))

    def fail_step(self, step_id: str, error_class: str, effect: str, error_code: str | None = None,
                  result: dict | None = None, *, recovering_attempt: int | None = None) -> Step:
        """running -> failed, with what the attempt changed: none, applied (partly) or unknown. result: what the
        code itself returned (a tool's refusal), kept for the person to inspect.
        recovering_attempt: recovery only (task_recovery), see _stale_recovery."""
        if error_class not in ERROR_CLASSES:
            raise TaskStoreError(f"Unknown error class {error_class!r}.")
        if effect not in EFFECTS:
            raise TaskStoreError(f"Unknown effect {effect!r}.")
        if error_code is not None:
            error_code = _text(error_code, "error code", 60)
        with self._tx() as conn:
            step = self._step_row(conn, step_id)
            if step["status"] != "running":
                raise TransitionError(f"Only a running step can fail (it is {step['status']}).")
            self._stale_recovery(conn, step, recovering_attempt)
            self._set_step(conn, step, "failed", error_class, error_class=error_class, error_code=error_code,
                           effect=effect, finished_at=self._now(),
                           result=_json(result, "result", MAX_RESULT_CHARS) if result else step["result"])
            return self._to_step(conn, self._step_row(conn, step_id))

    def retry_step(self, step_id: str) -> Step:
        """failed -> ready, only within the step's attempts and the task's limits, and only when the failed attempt
        changed nothing or the step is idempotent. Which failures deserve a retry is the executor's policy (G2.5);
        this is the floor no policy can go below."""
        with self._tx() as conn:
            step = self._step_row(conn, step_id)
            task = self._task_row(conn, step["task_id"])
            if step["status"] != "failed":
                raise TransitionError(f"Only a failed step can be retried (it is {step['status']}).")
            if task["status"] in TERMINAL_TASK:
                raise TransitionError(f"The task is {task['status']}.")
            if step["effect"] != "none" and not step["idempotent"]:
                raise TransitionError("The failed attempt may have changed something and the step is not "
                                      "idempotent: it is never retried blindly.")
            if step["error_class"] in ("model_failure", "cancelled", "budget_exhausted", "dependency_failed"):
                raise TransitionError(f"A step that failed with {step['error_class']} is not retried.")
            if step["attempts"] >= step["max_attempts"]:
                raise BudgetExhausted("The step has used all its attempts.")
            problem = self._budget_problem(task)
            if problem is not None:
                raise BudgetExhausted(f"The task cannot retry ({problem}).")
            self._set_step(conn, step, "ready", "retry")
            return self._to_step(conn, self._step_row(conn, step_id))

    def give_up_step(self, step_id: str) -> Step:
        """failed -> skipped (final): the step will not be retried; steps that depend on it are skipped."""
        with self._tx() as conn:
            step = self._step_row(conn, step_id)
            if step["status"] != "failed":
                raise TransitionError(f"Only a failed step can be given up (it is {step['status']}).")
            self._set_step(conn, step, "skipped", "given_up", finished_at=self._now())
            self._skip_blocked(conn, step["task_id"])
            return self._to_step(conn, self._step_row(conn, step_id))

    def stop_open_steps(self, task_id: str, reason: str = "budget_exhausted") -> Task:
        """A limit was reached: every step not yet started is skipped with that reason (nothing was changed by
        them), so the task can settle with what it did. Running steps are left to record their own result."""
        if reason not in ERROR_CLASSES:
            raise TaskStoreError(f"Unknown error class {reason!r}.")
        with self._tx() as conn:
            self._task_row(conn, task_id)
            for step in conn.execute("SELECT * FROM task_steps WHERE task_id = ? AND status IN "
                                     "('pending', 'ready', 'awaiting_confirmation')", (task_id,)).fetchall():
                self._set_step(conn, step, "skipped", reason, error_class=reason, effect="none",
                               finished_at=self._now())
            self._event(conn, task_id, "budget" if reason == "budget_exhausted" else "stopped", code=reason)
        return self.get_task(task_id)

    def _skip_blocked(self, conn, task_id: str) -> None:
        """Steps that can never run because something they depend on ended without success."""
        changed = True
        while changed:
            changed = False
            for step in conn.execute("SELECT * FROM task_steps WHERE task_id = ? AND status IN "
                                     "('pending', 'ready', 'awaiting_confirmation') ORDER BY position",
                                     (task_id,)).fetchall():
                if any(d["status"] in FINAL_STEP - {"succeeded"} for d in self._deps(conn, step["id"])):
                    self._set_step(conn, step, "skipped", "dependency_failed", error_class="dependency_failed",
                                   effect="none", finished_at=self._now())
                    changed = True

    # --- usage, cancellation, recovery and the outcome ---

    def add_usage(self, task_id: str, tokens: int) -> Task:
        """Tokens a step's model call used. Recorded even past the ceiling (they were spent); no step starts after."""
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise TaskStoreError("Tokens must be a whole number, zero or more.")
        with self._tx() as conn:
            row = self._task_row(conn, task_id)
            conn.execute("UPDATE tasks SET tokens_used = tokens_used + ?, updated_at = ? WHERE id = ?",
                         (tokens, self._now(), row["id"]))
            if row["token_ceiling"] is not None and row["tokens_used"] + tokens >= row["token_ceiling"] > \
                    row["tokens_used"]:
                self._event(conn, row["id"], "budget", code="token_ceiling_reached")
        return self.get_task(task_id)

    def cancel(self, task_id: str) -> Task:
        """The person cancels. Steps not started are cancelled now; a running step is left to finish and record its
        result (its effect may already be happening), and the task settles as cancelled once nothing is running."""
        with self._tx() as conn:
            row = self._task_row(conn, task_id)
            if row["status"] in TERMINAL_TASK:
                raise TransitionError(f"The task is already {row['status']}.")
            conn.execute("UPDATE tasks SET cancel_requested = 1, updated_at = ? WHERE id = ?", (self._now(), task_id))
            self._event(conn, task_id, "cancel_requested")
            for step in conn.execute("SELECT * FROM task_steps WHERE task_id = ? AND status IN "
                                     "('pending', 'ready', 'awaiting_confirmation')", (task_id,)).fetchall():
                self._set_step(conn, step, "cancelled", "cancelled", error_class="cancelled", effect="none",
                               finished_at=self._now())
            self._settle(conn, task_id)
        return self.get_task(task_id)

    def note_event(self, task_id: str, code: str, step_id: str | None = None) -> None:
        """A content-free event (G2.9): a retry refused, a model call refused by the budget, a deletion."""
        code = _text(code, "event code", 80)
        with self._tx() as conn:
            self._task_row(conn, task_id)
            self._event(conn, task_id, "note", step_id, code=code)

    def find_by_client_token(self, client_token: str) -> Task | None:
        """The task this owner created for that submission, if any (G2.8: a redraw finds it again)."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM tasks WHERE owner = ? AND client_token = ?",
                               (self.owner, str(client_token))).fetchone()
            return self._to_task(row) if row else None

    def count_active(self) -> int:
        """This owner's tasks that are not finished (G2.9: a limit on how many one person may have open)."""
        with closing(self._connect()) as conn:
            return conn.execute("SELECT COUNT(*) FROM tasks WHERE owner = ? AND status NOT IN ('partially_completed', "
                                "'failed', 'completed', 'cancelled')", (self.owner,)).fetchone()[0]

    def delete_task(self, task_id: str) -> None:
        """Delete a finished task and everything recorded about it. A task still open must be cancelled first."""
        with self._tx() as conn:
            row = self._task_row(conn, task_id)
            if row["status"] not in TERMINAL_TASK:
                raise TransitionError(f"A task that is {row['status']} cannot be deleted; cancel it first.")
            conn.execute("DELETE FROM tasks WHERE id = ? AND owner = ?", (task_id, self.owner))

    def purge(self, finished_before: datetime) -> int:
        """The retention rule: delete this owner's finished tasks that ended before the given time. Open tasks and
        other owners' tasks are never touched. Returns how many were deleted."""
        cutoff = _iso(finished_before)
        with self._tx() as conn:
            rows = conn.execute("SELECT id FROM tasks WHERE owner = ? AND finished_at IS NOT NULL AND finished_at < ? "
                                "AND status IN ('partially_completed', 'failed', 'completed', 'cancelled')",
                                (self.owner, cutoff)).fetchall()
            for row in rows:
                conn.execute("DELETE FROM tasks WHERE id = ?", (row["id"],))
            return len(rows)

    # --- W8c: leases ---

    def _lease_now(self, conn) -> float:
        if self._lease_clock is not None:
            return self._lease_clock()
        from personal_agent.shared_state import database_now

        return database_now(conn)

    def _check_no_other_runner(self, conn, task_id: str) -> None:
        row = conn.execute("SELECT holder, lease_expires_at FROM pa_task_leases WHERE task_id = ?",
                           (task_id,)).fetchone()
        if row is not None and row["lease_expires_at"] >= self._lease_now(conn) and row["holder"] != self.runner:
            raise TransitionError("The task is running on another worker.")

    def _take_lease(self, conn, task_id: str) -> None:
        now = self._lease_now(conn)
        # leases of this owner's deleted tasks go; others stay, so a fence never starts again from 1
        conn.execute("DELETE FROM pa_task_leases WHERE owner = ? AND lease_expires_at < ? AND task_id NOT IN "
                     "(SELECT id FROM tasks WHERE owner = ?)", (self.owner, now, self.owner))
        row = conn.execute("SELECT fence FROM pa_task_leases WHERE task_id = ?", (task_id,)).fetchone()
        fence = (int(row["fence"]) if row is not None else 0) + 1
        conn.execute("INSERT INTO pa_task_leases (task_id, owner, holder, fence, lease_expires_at) VALUES (?, ?, ?, ?, ?) "
                     "ON CONFLICT (task_id) DO UPDATE SET holder = excluded.holder, fence = excluded.fence, "
                     "lease_expires_at = excluded.lease_expires_at",
                     (task_id, self.owner, self.runner, fence, now + self.LEASE_S))
        self._event(conn, task_id, "lease", code=f"lease_taken:{fence}")
        self._fences[task_id] = fence

    def _nobody_runs(self, conn, task_id: str) -> bool:
        """No worker holds a live lease on the task. Without a runner (the private app: one process, no leases)
        always."""
        if self.runner is None:
            return True
        row = conn.execute("SELECT 1 FROM pa_task_leases WHERE task_id = ? AND lease_expires_at >= ?",
                           (task_id, self._lease_now(conn))).fetchone()
        return row is None

    def _stale_recovery(self, conn, step, recovering_attempt: int | None) -> None:
        """W9: recovery decides a cut-off step from a reading taken earlier, possibly by another worker at the same
        moment. Applied inside this owner's transaction (the lock every task write takes), the decision is refused
        unless the step is still on the attempt that was read and nobody holds a live lease on its task: a step
        another worker resumed since (a new attempt, a new lease) is never marked cut off, and a stale verdict is
        never applied to a later attempt. Always allowed when recovering_attempt is None (the running worker's own
        transitions)."""
        if recovering_attempt is None:
            return
        if int(step["attempts"]) != int(recovering_attempt) or not self._nobody_runs(conn, step["task_id"]):
            raise TransitionError("The step was started again, or a worker is running it: not decided from an old "
                                  "reading.")

    def _holds_lease(self, conn, task_id: str) -> bool:
        fence = self._fences.get(task_id)
        if fence is None:
            return False
        row = conn.execute("SELECT holder, fence, lease_expires_at FROM pa_task_leases WHERE task_id = ?",
                           (task_id,)).fetchone()
        return (row is not None and row["holder"] == self.runner and int(row["fence"]) == fence
                and row["lease_expires_at"] >= self._lease_now(conn))

    def renew_lease(self, task_id: str) -> bool:
        """Extend this runner's lease; False when it no longer holds a live one (lapsed or taken over): the run then
        stops before its next step (start_step refuses)."""
        if self.runner is None or task_id not in self._fences:
            return False
        with self._tx() as conn:
            if not self._holds_lease(conn, task_id):
                return False
            conn.execute("UPDATE pa_task_leases SET lease_expires_at = ? WHERE task_id = ? AND holder = ? AND fence = ?",
                         (self._lease_now(conn) + self.LEASE_S, task_id, self.runner, self._fences[task_id]))
            return True

    def release_lease(self, task_id: str) -> None:
        """The run ended (settled, waiting for the person, or stopped): this runner's lease goes. Another runner's
        lease, or a later one, is never touched."""
        fence = self._fences.pop(task_id, None)
        if self.runner is None or fence is None:
            return
        with self._tx() as conn:  # lapsed at once, the row kept: the next lease's fence goes on from this one
            conn.execute("UPDATE pa_task_leases SET lease_expires_at = 0 WHERE task_id = ? AND holder = ? AND fence = ?",
                         (task_id, self.runner, fence))

    @contextmanager
    def keeping_lease(self, task_id: str) -> Iterator[None]:
        """While a run goes: renew its lease every RENEW_S (from a thread), then release it. Nothing without a
        runner. A lease that can't be renewed lapses: the run stops before its next step (fail closed)."""
        if self.runner is None:
            yield
            return
        import threading

        stop = threading.Event()

        def renew() -> None:
            while not stop.wait(self.RENEW_S):
                try:
                    self.renew_lease(task_id)
                except Exception:
                    continue  # the next round tries again; a lease that keeps failing lapses

        keeper = threading.Thread(target=renew, daemon=True, name=f"task-lease-{task_id[:8]}")
        keeper.start()
        try:
            yield
        finally:
            stop.set()
            try:
                self.release_lease(task_id)
            except Exception:
                pass  # not released: it lapses after LEASE_S

    def live_leases(self) -> set[str]:
        """This owner's tasks someone holds a live lease on (any worker)."""
        if self.runner is None:
            return set()
        with closing(self._connect()) as conn:
            now = self._lease_now(conn)
            rows = conn.execute("SELECT task_id FROM pa_task_leases WHERE owner = ? AND lease_expires_at >= ?",
                                (self.owner, now)).fetchall()
            return {r["task_id"] for r in rows}

    def abandoned(self) -> tuple[list[Step], list[str]]:
        """For recovery, read together under this owner's lock: the steps still marked running, and the tasks marked
        running, that NOBODY holds a live lease on (their worker stopped). Without leases (one process), every running
        step and task, as before W8c."""
        with self._tx() as conn:
            if self.runner is None:
                live: set[str] = set()
            else:
                now = self._lease_now(conn)
                live = {r["task_id"] for r in conn.execute(
                    "SELECT task_id FROM pa_task_leases WHERE owner = ? AND lease_expires_at >= ?",
                    (self.owner, now)).fetchall()}
            steps = conn.execute("SELECT s.* FROM task_steps s JOIN tasks t ON t.id = s.task_id "
                                 "WHERE t.owner = ? AND s.status = 'running' ORDER BY s.task_id, s.position",
                                 (self.owner,)).fetchall()
            tasks = conn.execute("SELECT id FROM tasks WHERE owner = ? AND status = 'running'",
                                 (self.owner,)).fetchall()
            return ([self._to_step(conn, r) for r in steps if r["task_id"] not in live],
                    [r["id"] for r in tasks if r["id"] not in live])

    def running_steps(self) -> list[Step]:
        """Every step of this owner still marked running (after a restart: cut off mid-attempt)."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT s.* FROM task_steps s JOIN tasks t ON t.id = s.task_id "
                                "WHERE t.owner = ? AND s.status = 'running' ORDER BY s.task_id, s.position",
                                (self.owner,)).fetchall()
            return [self._to_step(conn, r) for r in rows]

    def pause(self, task_id: str, code: str = "interrupted", *, only_if_abandoned: bool = False) -> Task:
        """running -> waiting: the task stops until the person or a resume starts it again.
        only_if_abandoned: recovery only: leave a task alone that some worker holds a live lease on now (it was
        resumed since recovery read it as abandoned)."""
        with self._tx() as conn:
            row = self._task_row(conn, task_id)
            if row["status"] == "running" and not (only_if_abandoned and not self._nobody_runs(conn, task_id)):
                self._set_task(conn, row, "waiting", code)
        return self.get_task(task_id)

    def person_retry(self, step_id: str, source: str) -> Step:
        """The person, having seen that a step was cut off with an unknown outcome, decides to run it again. Only for
        that case (interrupted, effect unknown), only from the person, and still within the step's attempts and the
        task's limits; every other retry goes through retry_step's rules."""
        if source not in APPROVAL_SOURCES:
            raise TransitionError("Only the person can decide to run an unknown outcome again.")
        with self._tx() as conn:
            step = self._step_row(conn, step_id)
            task = self._task_row(conn, step["task_id"])
            if step["status"] != "failed" or step["error_class"] != "interrupted" or step["effect"] != "unknown":
                raise TransitionError("Only a step cut off with an unknown outcome waits for the person's decision.")
            if task["status"] in TERMINAL_TASK:
                raise TransitionError(f"The task is {task['status']}.")
            if step["attempts"] >= step["max_attempts"]:
                raise BudgetExhausted("The step has used all its attempts.")
            problem = self._budget_problem(task)
            if problem is not None:
                raise BudgetExhausted(f"The task cannot retry ({problem}).")
            self._set_step(conn, step, "ready", f"person_retry:{source}")
            return self._to_step(conn, self._step_row(conn, step_id))

    def recover_interrupted(self) -> list[str]:
        """After a restart: every step of this owner still marked running was cut off mid-attempt, so its outcome is
        unknown. It is marked failed (interrupted, effect unknown) and its task waits for a decision. Nothing is
        re-run here; retry_step will refuse a non-idempotent one."""
        with self._tx() as conn:
            rows = conn.execute("SELECT s.* FROM task_steps s JOIN tasks t ON t.id = s.task_id "
                                "WHERE t.owner = ? AND s.status = 'running'", (self.owner,)).fetchall()
            if self.runner is not None:  # W8c: a step another worker is still running is not cut off
                now = self._lease_now(conn)
                live = {r["task_id"] for r in conn.execute(
                    "SELECT task_id FROM pa_task_leases WHERE owner = ? AND lease_expires_at >= ?",
                    (self.owner, now)).fetchall()}
                rows = [r for r in rows if r["task_id"] not in live]
            for step in rows:
                self._set_step(conn, step, "failed", "interrupted", error_class="interrupted", effect="unknown",
                               finished_at=self._now())
            for task_id in sorted({r["task_id"] for r in rows}):
                task = self._task_row(conn, task_id)
                if task["cancel_requested"]:
                    self._settle(conn, task_id)  # it was being cancelled: nothing runs now, so it is cancelled
                elif task["status"] == "running":
                    self._set_task(conn, task, "waiting", "interrupted")
            return sorted(r["id"] for r in rows)

    def settle(self, task_id: str, code: str | None = None, verification: str | None = None,
               verification_detail: dict | None = None) -> Task:
        """Work out the task's outcome from its steps, once nothing more can happen. Until then, nothing changes.
        code: why it ended, when a limit ended it (budget_exhausted); the outcome itself still comes from the steps.
        G2.7: a task whose steps all succeeded is completed only when its verification (task_verification) says
        "verified"; partially verified or unverifiable makes it partially completed, failed verification makes it
        failed, and no verification at all leaves it partially completed ("unverified")."""
        if verification is not None and verification not in VERIFICATION_STATES:
            raise TaskStoreError(f"Unknown verification state {verification!r}.")
        detail = _json(verification_detail, "verification detail", MAX_RESULT_CHARS) if verification_detail else None
        with self._tx() as conn:
            self._settle(conn, task_id, code, verification, detail)
        return self.get_task(task_id)

    def _settle(self, conn, task_id: str, reason: str | None = None, verification: str | None = None,
                detail: str | None = None) -> None:
        task = self._task_row(conn, task_id)
        if task["status"] in TERMINAL_TASK:
            return
        self._skip_blocked(conn, task_id)
        statuses = [r["status"] for r in conn.execute("SELECT status FROM task_steps WHERE task_id = ?",
                                                      (task_id,)).fetchall()]
        if "running" in statuses:
            return  # never settled under a running step
        if task["cancel_requested"]:
            self._set_task(conn, task, "cancelled", "cancelled")
            return
        open_steps = [s for s in statuses if s not in DONE_STEP]
        if open_steps:
            return  # steps can still run
        undecided = conn.execute("SELECT 1 FROM task_steps WHERE task_id = ? AND status = 'failed' AND "
                                 "error_class = 'interrupted' AND effect = 'unknown' LIMIT 1", (task_id,)).fetchone()
        if undecided:  # G2.6: an unknown outcome waits for the person's decision; the task is not over
            if task["status"] == "running":
                self._set_task(conn, task, "waiting", "needs_person")
            return
        succeeded = statuses.count("succeeded")
        if succeeded == len(statuses):
            if verification == "verified":
                outcome, code = "completed", "completed"
            elif verification == "failed_verification":
                outcome, code = "failed", verification
            else:  # every step reported success, but the outcome itself was not (fully) confirmed
                outcome, code = "partially_completed", verification or "unverified"
        elif succeeded:
            outcome, code = "partially_completed", "partially_completed"
        else:
            outcome, code = "failed", "failed"
        if task["status"] not in ("running", "waiting"):
            return  # a draft or unapproved task is not settled by its steps
        self._set_task(conn, task, outcome, reason if reason and outcome != "completed" else code,
                       verification=verification, verification_detail=detail)
        if verification is not None:
            self._event(conn, task_id, "verification", code=verification)


__all__ = ["APPROVAL_SOURCES", "VERIFICATION_STATES", "BudgetExhausted", "CONFIRM_KINDS", "CONFIRM_RESULTS", "EFFECTS", "ERROR_CLASSES", "FINAL_STEP",
           "MIGRATIONS", "PLAN_SOURCES", "SCHEMA_VERSION", "STEP_STATES", "STEP_TRANSITIONS", "Step", "StepSpec",
           "TASK_STATES", "TASK_TRANSITIONS", "TERMINAL_TASK", "Task", "TaskLimits", "TaskNotFound", "TaskStore",
           "TaskStoreError", "TransitionError", "migrate"]
