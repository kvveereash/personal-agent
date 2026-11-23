"""G3.2b: the multi-user TenantStore on one shared SQL database (docs/g3-architecture.md §5, §14).

Every table has `tenant_id`, and **every statement filters on it**, so a row of another tenant is unreachable: an id
guessed from someone else behaves exactly like one that doesn't exist (a static test checks every statement). The
numbers people see (#1, #2…) count per tenant, from a small counter table updated inside the same transaction.

It speaks Python's DB-API 2.0 directly, with no new dependency:
- `sqlite` (built into Python): offline tests, and a single-machine deployment;
- `postgres` (a DB-API driver such as psycopg, installed and configured only with your approval): the hosted app.
The SQL is written once with `?` placeholders and only portable features (CREATE TABLE IF NOT EXISTS, INSERT …
RETURNING, ON CONFLICT DO NOTHING); `?` becomes `%s` for PostgreSQL. User text is always a parameter, never SQL.

Behaviour matches LocalStore and today's stores: the same validation (to-do titles, note names, fact text and
categories, the credential refusal, settings, usage), duplicate facts not added, forgotten facts tombstoned, notes
never overwritten, chat history trimmed to the retention. Two deliberate differences: memory search is the keyword
match (no SQLite FTS5 ranking; PostgreSQL full-text search can come later).

G3.3: tasks live in the same shared database. The G2 TaskStore (unchanged) creates its own tables there (tasks,
task_steps, task_step_deps, task_events) and is bound to owner = tenant id: every task and step operation checks the
owner inside its transaction, ids are random (uuid4), and steps, dependencies and history belong to their task (ON
DELETE CASCADE).

G3.2c: PostgreSQL. `postgres_connector(url)` (the optional psycopg driver) gives the same store on a PostgreSQL server,
tasks included: the TaskStore runs there through db.Database. First-time schema setup takes an advisory lock, so
several server processes starting at once can't race. Tests run only against a database named by PA_TEST_DATABASE_URL.
"""

from __future__ import annotations

import datetime
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from personal_agent import db
from personal_agent.memory import (
    FORGOTTEN,
    MAX_FACTS_STORED,
    MAX_TURN_CHARS,
    Fact,
    MemoryStoreError,
    Turn,
    content_key,
    search_tokens,
    validate_category,
    validate_fact,
    validate_memory_id,
)
from personal_agent.notes import MAX_NOTE_CHARS, NoteError, note_filename
from personal_agent.task_store import TERMINAL_TASK, TaskStore
from personal_agent.tenancy import (
    Tenant,
    TenantError,
    TenantStore,
    UsageRecord,
    validate_settings,
    validate_usage,
)
from personal_agent.todos import Todo, TodoError, validate_id, validate_title

DIALECTS = {"sqlite", "postgres"}
SCHEMA_VERSION = 1
# One statement each. Every table starts with tenant_id and every primary key leads with it.
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS pa_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS pa_counters (tenant_id TEXT NOT NULL CHECK (length(tenant_id) = 64), "
    "name TEXT NOT NULL, value INTEGER NOT NULL, PRIMARY KEY (tenant_id, name))",
    "CREATE TABLE IF NOT EXISTS pa_turns (tenant_id TEXT NOT NULL CHECK (length(tenant_id) = 64), "
    "id INTEGER NOT NULL, session_id TEXT NOT NULL, role TEXT NOT NULL CHECK (role IN ('user', 'assistant')), "
    "content TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (tenant_id, id))",
    "CREATE TABLE IF NOT EXISTS pa_facts (tenant_id TEXT NOT NULL CHECK (length(tenant_id) = 64), "
    "id INTEGER NOT NULL, uid TEXT NOT NULL, content TEXT NOT NULL, content_key TEXT NOT NULL, "
    "category TEXT NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('active', 'deleted')), "
    "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT, PRIMARY KEY (tenant_id, id))",
    "CREATE TABLE IF NOT EXISTS pa_todos (tenant_id TEXT NOT NULL CHECK (length(tenant_id) = 64), "
    "id INTEGER NOT NULL, title TEXT NOT NULL, done INTEGER NOT NULL CHECK (done IN (0, 1)), "
    "created_at TEXT NOT NULL, completed_at TEXT, PRIMARY KEY (tenant_id, id))",
    "CREATE TABLE IF NOT EXISTS pa_notes (tenant_id TEXT NOT NULL CHECK (length(tenant_id) = 64), "
    "name TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (tenant_id, name))",
    "CREATE TABLE IF NOT EXISTS pa_settings (tenant_id TEXT NOT NULL CHECK (length(tenant_id) = 64), "
    "key TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (tenant_id, key))",
    "CREATE TABLE IF NOT EXISTS pa_usage (tenant_id TEXT NOT NULL CHECK (length(tenant_id) = 64), "
    "ts TEXT NOT NULL, day TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, "
    "input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL, outcome TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS pa_usage_tenant_day ON pa_usage (tenant_id, day)",
)
TENANT_TABLES = ("pa_counters", "pa_turns", "pa_facts", "pa_todos", "pa_notes", "pa_settings", "pa_usage")
# Several users opening the shared database at the same moment would each run TaskStore's migration on a new file at
# once, and SQLite reports the clash as a damaged file (found by the G3.2b concurrency test). Opening it one at a time
# in this process avoids that; across processes, the database should be created once at deployment (ensure_schema
# and one TaskStore open), before users arrive.
_TASK_STORE_OPEN = threading.Lock()
# PostgreSQL databases (URL, schema) whose shared schema this process has already set up
_SCHEMA_READY: set[tuple] = set()


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _clip(text: object, limit: int) -> str:
    return text.strip()[:limit] if isinstance(text, str) else ""


class SqliteConnector:
    """A DB-API connection factory for a SQLite file (tests, single-machine use). `path` is also where the G2
    TaskStore keeps the tasks (G3.3: the same shared database)."""

    dialect = "sqlite"

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.database = db.Database.sqlite(self.path, timeout=5)  # the TaskStore's view of the same file

    def __call__(self):
        import sqlite3

        return sqlite3.connect(self.path, timeout=30, isolation_level=None)  # transactions are explicit


def sqlite_connector(path: Path) -> SqliteConnector:
    return SqliteConnector(path)


class PostgresConnector:
    """A DB-API connection factory for a PostgreSQL server (G3.2c; the optional `postgres` extra, psycopg). `schema`
    keeps everything in one schema of the database (tests use a fresh one each). The URL's password is never shown."""

    dialect = "postgres"

    def __init__(self, url: str, schema: str | None = None, timeout: float = 10):
        self.database = db.Database.postgres(url, timeout=timeout, schema=schema)  # validates the URL and schema
        self.url, self.schema, self.timeout = url, schema, timeout

    def __call__(self):
        """A connection with psycopg's implicit transactions, borrowed from the process's bounded pool for this
        database (shared with the task store and the usage ledger; pg_pool). Its close() gives it back."""
        return self.database.raw_connection(autocommit=False)


def postgres_connector(url: str, schema: str | None = None) -> PostgresConnector:
    return PostgresConnector(url, schema=schema)


class SqlStore(TenantStore):
    """One tenant's view of the shared database. `connect` returns a new DB-API connection. Tasks: in the same SQLite
    database by default (G3.3); `tasks_path` names another SQLite file for them (kept for older callers)."""

    def __init__(self, connect: Callable[[], object], tenant: Tenant, *, tasks_path: Path | None = None,
                 dialect: str | None = None, history_retention: int = 200):
        if not isinstance(tenant, Tenant):
            raise TenantError("a SqlStore needs a Tenant, never a raw id")
        if tenant.is_local:
            raise TenantError("the local tenant uses LocalStore (today's workspace), not the shared database")
        dialect = dialect or getattr(connect, "dialect", "sqlite")
        if dialect not in DIALECTS:
            raise TenantError(f"dialect must be one of {sorted(DIALECTS)}")
        self.tenant, self.dialect, self._connect = tenant, dialect, connect
        self.history_retention = max(2, int(history_retention))
        database = getattr(connect, "database", None)
        if tasks_path is not None:  # tasks in a separate SQLite file (kept for older callers)
            database = db.Database.sqlite(Path(tasks_path), timeout=5)
            self.tasks_shared = dialect == "sqlite" and Path(tasks_path) == Path(getattr(connect, "path", "") or "")
        elif database is not None and database.dialect == dialect:  # the same database (G3.3 / G3.2c)
            self.tasks_shared = True
        else:
            raise TenantError("tasks need a database: use sqlite_connector or postgres_connector, or pass tasks_path")
        self.ensure_schema()  # before the TaskStore: one process sets the schema up, under a lock (PostgreSQL)
        with _TASK_STORE_OPEN:  # TaskStore migrates on open; its version re-check makes this safe across processes
            from personal_agent.shared_state import WORKER_ID  # W8c: tasks on a shared database run under leases

            self._tasks = TaskStore(owner=tenant.id, database=database, runner=WORKER_ID)

    # --- plumbing ---

    def _sql(self, statement: str) -> str:
        return statement.replace("?", "%s") if self.dialect == "postgres" else statement

    @contextmanager
    def _tx(self, lock: str | None = None) -> Iterator[object]:
        """One transaction: committed on success, rolled back on any error. SQLite takes its write lock up front
        (BEGIN IMMEDIATE), so two writers never interleave a read and an update of the same counter. PostgreSQL locks
        rows as it updates them (the counter row), and `lock` takes an advisory lock for the whole transaction."""
        with closing(self._connect()) as conn:
            cur = conn.cursor()
            if self.dialect == "sqlite":
                cur.execute("BEGIN IMMEDIATE")
            elif lock is not None:
                cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (lock,))
            try:
                yield cur
            except BaseException:
                conn.rollback()
                raise
            conn.commit()

    def _rows(self, cur, statement: str, params: tuple = ()) -> list[dict]:
        cur.execute(self._sql(statement), params)
        if cur.description is None:
            return []
        names = [getattr(d, "name", None) or d[0] for d in cur.description]
        return [dict(zip(names, row)) for row in cur.fetchall()]

    def _run(self, statement: str, params: tuple = ()) -> list[dict]:
        with self._tx() as cur:
            return self._rows(cur, statement, params)

    def ensure_schema(self) -> None:
        if self.dialect == "postgres":
            # Several processes starting at once: ONE transaction whose first statement takes a transaction-scoped
            # lock (released by its own COMMIT or ROLLBACK, so a transaction-mode pooler can't leave it held; G3.6).
            # The CREATE ... IF NOT EXISTS statements after it see what the previous holder committed. A process that
            # still collides with another's new table ("already exists") rolls back and tries again. Done once per
            # database per process: every later store opened on it skips the step.
            database = getattr(self._connect, "database", None)
            key = (database.url, database.schema) if database is not None else None
            if key is not None and key in _SCHEMA_READY:
                return
            for attempt in range(db.SCHEMA_RETRIES):
                try:
                    with closing(self._connect()) as conn:
                        with conn.transaction():
                            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                                         ("personal_agent:sql_store:schema",))
                            for statement in SCHEMA:
                                conn.execute(statement)
                            conn.execute(self._sql("INSERT INTO pa_meta (key, value) VALUES (?, ?) "
                                                   "ON CONFLICT DO NOTHING"), ("schema_version", str(SCHEMA_VERSION)))
                    break
                except Exception as exc:
                    if not db.already_exists(exc) or attempt == db.SCHEMA_RETRIES - 1:
                        raise
            if key is not None:
                _SCHEMA_READY.add(key)
            return
        with self._tx() as cur:
            for statement in SCHEMA:
                cur.execute(statement)
            cur.execute(self._sql("INSERT INTO pa_meta (key, value) VALUES (?, ?) ON CONFLICT DO NOTHING"),
                        ("schema_version", str(SCHEMA_VERSION)))

    def _next_id(self, cur, name: str) -> int:
        """The tenant's next number for `name`, inside the caller's transaction."""
        t = self.tenant.id
        cur.execute(self._sql("INSERT INTO pa_counters (tenant_id, name, value) VALUES (?, ?, 0) "
                              "ON CONFLICT DO NOTHING"), (t, name))
        rows = self._rows(cur, "UPDATE pa_counters SET value = value + 1 WHERE tenant_id = ? AND name = ? "
                               "RETURNING value", (t, name))
        return int(rows[0]["value"])

    # --- chat history ---

    def add_exchange(self, session_id: str, user: str, assistant: str) -> None:
        user, assistant = _clip(user, MAX_TURN_CHARS), _clip(assistant, MAX_TURN_CHARS)
        if not session_id or not user or not assistant:
            raise MemoryStoreError("An exchange needs a session, a request and an answer.")
        t, now = self.tenant.id, _now()
        with self._tx() as cur:
            for role, text in (("user", user), ("assistant", assistant)):
                cur.execute(self._sql("INSERT INTO pa_turns (tenant_id, id, session_id, role, content, created_at) "
                                      "VALUES (?, ?, ?, ?, ?, ?)"),
                            (t, self._next_id(cur, "turn"), session_id, role, text, now))
            cur.execute(self._sql("DELETE FROM pa_turns WHERE tenant_id = ? AND id NOT IN (SELECT id FROM pa_turns "
                                  "WHERE tenant_id = ? ORDER BY id DESC LIMIT ?)"), (t, t, self.history_retention))

    def recent_turns(self, exchanges: int, session_id: str | None = None) -> list[Turn]:
        limit = max(0, int(exchanges)) * 2
        if limit == 0:
            return []
        if session_id is None:
            rows = self._run("SELECT * FROM pa_turns WHERE tenant_id = ? ORDER BY id DESC LIMIT ?",
                             (self.tenant.id, limit))
        else:
            rows = self._run("SELECT * FROM pa_turns WHERE tenant_id = ? AND session_id = ? ORDER BY id DESC LIMIT ?",
                             (self.tenant.id, session_id, limit))
        turns = [Turn(r["id"], r["session_id"], r["role"], r["content"], r["created_at"]) for r in reversed(rows)]
        if turns and turns[0].role == "assistant":  # never start mid-exchange
            turns = turns[1:]
        return turns

    def clear_history(self) -> int:
        with self._tx() as cur:
            cur.execute(self._sql("DELETE FROM pa_turns WHERE tenant_id = ?"), (self.tenant.id,))
            return cur.rowcount

    # --- long-term memory ---

    @staticmethod
    def _fact(r: dict) -> Fact:
        return Fact(r["id"], r["uid"], r["content"], r["category"], r["source"], r["status"], "synced",
                    r["created_at"], r["updated_at"], r["deleted_at"])

    def add_fact(self, content: str, category: str = "general", source: str = "user request") -> tuple[Fact, bool]:
        content, category = validate_fact(content), validate_category(category)
        source = (source if isinstance(source, str) and source.strip() else "user request")[:200]
        key, t = content_key(content), self.tenant.id
        with self._tx() as cur:
            existing = self._rows(cur, "SELECT * FROM pa_facts WHERE tenant_id = ? AND content_key = ? "
                                       "AND status = 'active'", (t, key))
            if existing:
                return self._fact(existing[0]), False
            count = self._rows(cur, "SELECT count(*) AS n FROM pa_facts WHERE tenant_id = ? AND status = 'active'",
                               (t,))[0]["n"]
            if count >= MAX_FACTS_STORED:
                raise MemoryStoreError(f"Memory is full ({MAX_FACTS_STORED} facts). Forget some first.")
            now = _now()
            rows = self._rows(cur, "INSERT INTO pa_facts (tenant_id, id, uid, content, content_key, category, source, "
                                   "status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?) "
                                   "RETURNING *",
                              (t, self._next_id(cur, "fact"), uuid.uuid4().hex, content, key, category,
                               source, now, now))
        return self._fact(rows[0]), True

    def get_fact(self, fact_id: int, include_deleted: bool = False) -> Fact:
        fact_id = validate_memory_id(fact_id)
        rows = self._run("SELECT * FROM pa_facts WHERE tenant_id = ? AND id = ?", (self.tenant.id, fact_id))
        if not rows or (rows[0]["status"] != "active" and not include_deleted):
            raise MemoryStoreError(f"No memory with id {fact_id}.")
        return self._fact(rows[0])

    def list_facts(self, category: str | None = None, limit: int = MAX_FACTS_STORED) -> list[Fact]:
        limit = max(1, min(int(limit), MAX_FACTS_STORED))
        if category is None:
            rows = self._run("SELECT * FROM pa_facts WHERE tenant_id = ? AND status = 'active' ORDER BY id LIMIT ?",
                             (self.tenant.id, limit))
        else:
            rows = self._run("SELECT * FROM pa_facts WHERE tenant_id = ? AND status = 'active' AND category = ? "
                             "ORDER BY id LIMIT ?", (self.tenant.id, validate_category(category), limit))
        return [self._fact(r) for r in rows]

    def all_facts(self) -> list[Fact]:
        """Every fact of this tenant, forgotten ones (tombstones) included."""
        return [self._fact(r) for r in self._run("SELECT * FROM pa_facts WHERE tenant_id = ? ORDER BY id",
                                                 (self.tenant.id,))]

    def count_facts(self) -> int:
        return int(self._run("SELECT count(*) AS n FROM pa_facts WHERE tenant_id = ? AND status = 'active'",
                             (self.tenant.id,))[0]["n"])

    def facts_by_uid(self, uids: list[str]) -> dict[str, Fact]:
        if not uids:
            return {}
        marks = ", ".join("?" for _ in uids)
        rows = self._run(f"SELECT * FROM pa_facts WHERE tenant_id = ? AND status = 'active' AND uid IN ({marks})",
                         (self.tenant.id, *uids))
        return {r["uid"]: self._fact(r) for r in rows}

    def update_fact(self, fact_id: int, content: str) -> Fact:
        fact = self.get_fact(fact_id)
        content = validate_fact(content)
        key = content_key(content)
        clash = self._run("SELECT id FROM pa_facts WHERE tenant_id = ? AND content_key = ? AND status = 'active' "
                          "AND id <> ?", (self.tenant.id, key, fact.id))
        if clash:
            raise MemoryStoreError(f"That is already saved as memory #{clash[0]['id']}.")
        rows = self._run("UPDATE pa_facts SET content = ?, content_key = ?, updated_at = ? WHERE tenant_id = ? "
                         "AND id = ? RETURNING *", (content, key, _now(), self.tenant.id, fact.id))
        return self._fact(rows[0])

    def count_turns(self) -> int:
        return int(self._run("SELECT count(*) AS n FROM pa_turns WHERE tenant_id = ?", (self.tenant.id,))[0]["n"])

    def search_facts(self, query: str, limit: int = 5) -> list[Fact]:
        limit = max(0, min(int(limit), 50))
        tokens = search_tokens(query if isinstance(query, str) else "")
        if not tokens or limit == 0:
            return []
        clause = " OR ".join("content_key LIKE ?" for _ in tokens)  # tokens are [a-z0-9] words: no LIKE syntax
        rows = self._run(f"SELECT * FROM pa_facts WHERE tenant_id = ? AND status = 'active' AND ({clause})",
                         (self.tenant.id, *(f"%{t}%" for t in tokens)))
        facts = [self._fact(r) for r in rows]
        facts.sort(key=lambda f: (-sum(t in f.content.lower() for t in tokens), -f.id))
        return facts[:limit]

    def forget_fact(self, fact_id: int) -> Fact:
        fact = self.get_fact(fact_id)
        now = _now()
        self._run("UPDATE pa_facts SET status = 'deleted', content = ?, content_key = uid, deleted_at = ?, "
                  "updated_at = ? WHERE tenant_id = ? AND id = ?", (FORGOTTEN, now, now, self.tenant.id, fact.id))
        return fact

    # --- to-dos ---

    @staticmethod
    def _todo(r: dict) -> Todo:
        return Todo(r["id"], r["title"], bool(r["done"]), r["created_at"], r["completed_at"])

    def add_todo(self, title: str) -> Todo:
        title = validate_title(title)
        with self._tx() as cur:
            rows = self._rows(cur, "INSERT INTO pa_todos (tenant_id, id, title, done, created_at) "
                                   "VALUES (?, ?, ?, 0, ?) RETURNING *",
                              (self.tenant.id, self._next_id(cur, "todo"), title, _now()))
        return self._todo(rows[0])

    def get_todo(self, todo_id: int) -> Todo:
        todo_id = validate_id(todo_id)
        rows = self._run("SELECT * FROM pa_todos WHERE tenant_id = ? AND id = ?", (self.tenant.id, todo_id))
        if not rows:
            raise TodoError(f"No to-do with id {todo_id}.")
        return self._todo(rows[0])

    def list_todos(self, include_done: bool = False) -> list[Todo]:
        if include_done:
            rows = self._run("SELECT * FROM pa_todos WHERE tenant_id = ? ORDER BY id", (self.tenant.id,))
        else:
            rows = self._run("SELECT * FROM pa_todos WHERE tenant_id = ? AND done = 0 ORDER BY id", (self.tenant.id,))
        return [self._todo(r) for r in rows]

    def complete_todo(self, todo_id: int) -> Todo:
        todo = self.get_todo(todo_id)
        if todo.done:
            return todo
        rows = self._run("UPDATE pa_todos SET done = 1, completed_at = ? WHERE tenant_id = ? AND id = ? RETURNING *",
                         (_now(), self.tenant.id, todo.id))
        return self._todo(rows[0])

    def delete_todo(self, todo_id: int) -> Todo:
        todo = self.get_todo(todo_id)
        self._run("DELETE FROM pa_todos WHERE tenant_id = ? AND id = ?", (self.tenant.id, todo.id))
        return todo

    # --- notes (the stem of today's file name is the key: "Shopping list" -> "shopping-list") ---

    def create_note(self, name: str, content: str) -> str:
        if not isinstance(content, str):
            raise NoteError("The note content must be text.")
        if not content.strip():
            raise NoteError("The note content is empty.")
        if len(content) > MAX_NOTE_CHARS:
            raise NoteError(f"The note is too long ({len(content)} characters, limit {MAX_NOTE_CHARS}).")
        stem = note_filename(name)[:-3]
        with self._tx() as cur:
            rows = self._rows(cur, "INSERT INTO pa_notes (tenant_id, name, content, created_at) VALUES (?, ?, ?, ?) "
                                   "ON CONFLICT DO NOTHING RETURNING name", (self.tenant.id, stem, content, _now()))
        if not rows:  # notes are never overwritten
            raise NoteError(f"A note named '{stem}' already exists. Choose another name.")
        return stem

    def read_note(self, name: str) -> str:
        stem = note_filename(name)[:-3]
        rows = self._run("SELECT content FROM pa_notes WHERE tenant_id = ? AND name = ?", (self.tenant.id, stem))
        if not rows:
            raise NoteError(f"No note named '{stem}'.")
        return rows[0]["content"]

    def list_notes(self) -> list[str]:
        return [r["name"] for r in self._run("SELECT name FROM pa_notes WHERE tenant_id = ? ORDER BY name",
                                             (self.tenant.id,))]

    # --- tasks ---

    def tasks(self) -> TaskStore:
        return self._tasks

    # --- settings ---

    def get_settings(self) -> dict:
        rows = self._run("SELECT key, value FROM pa_settings WHERE tenant_id = ?", (self.tenant.id,))
        return {r["key"]: r["value"] for r in rows}

    def update_settings(self, **changes) -> dict:
        validate_settings(changes)
        with self._tx() as cur:
            for key, value in changes.items():
                cur.execute(self._sql("DELETE FROM pa_settings WHERE tenant_id = ? AND key = ?"),
                            (self.tenant.id, key))
                if value is not None:
                    cur.execute(self._sql("INSERT INTO pa_settings (tenant_id, key, value) VALUES (?, ?, ?)"),
                                (self.tenant.id, key, value))
        return self.get_settings()

    # --- usage ---

    def record_usage(self, provider: str, model: str, input_tokens: int, output_tokens: int, cost_usd: float,
                     outcome: str) -> UsageRecord:
        validate_usage(provider, model, input_tokens, output_tokens, cost_usd, outcome)
        now = datetime.datetime.now(datetime.timezone.utc)
        record = UsageRecord(now.isoformat(timespec="seconds"), provider, model, input_tokens, output_tokens,
                             float(cost_usd), outcome)
        self._run("INSERT INTO pa_usage (tenant_id, ts, day, provider, model, input_tokens, output_tokens, cost_usd, "
                  "outcome) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                  (self.tenant.id, record.ts, str(now.date()), provider, model, input_tokens, output_tokens,
                   record.cost_usd, outcome))
        return record

    def usage(self, day: datetime.date) -> list[UsageRecord]:
        rows = self._run("SELECT ts, provider, model, input_tokens, output_tokens, cost_usd, outcome FROM pa_usage "
                         "WHERE tenant_id = ? AND day = ? ORDER BY ts", (self.tenant.id, str(day)))
        return [UsageRecord(r["ts"], r["provider"], r["model"], r["input_tokens"], r["output_tokens"],
                            r["cost_usd"], r["outcome"]) for r in rows]

    # --- account ---

    def delete_account(self) -> None:
        """Every row of this tenant. With the tasks in the same database (the default): everything in ONE transaction,
        the tasks included (their steps, dependencies and history go with them: ON DELETE CASCADE, so foreign keys
        are switched on for it). A step running at that moment finds its task gone at its next store call and stops.
        With tasks in another file: the rows first, then each task through TaskStore (cancelled first if open)."""
        if self.tasks_shared and self.dialect == "postgres":  # one transaction; PostgreSQL's foreign keys are always on
            with self._tx() as cur:
                for table in TENANT_TABLES:
                    cur.execute(self._sql(f"DELETE FROM {table} WHERE tenant_id = ?"), (self.tenant.id,))
                cur.execute(self._sql("DELETE FROM tasks WHERE owner = ?"), (self.tenant.id,))  # this owner's tasks
            return
        if self.tasks_shared:
            with closing(self._connect()) as conn:
                cur = conn.cursor()
                cur.execute("PRAGMA foreign_keys = ON")  # outside the transaction, as SQLite requires
                cur.execute("BEGIN IMMEDIATE")
                try:
                    for table in TENANT_TABLES:
                        cur.execute(f"DELETE FROM {table} WHERE tenant_id = ?", (self.tenant.id,))
                    cur.execute("DELETE FROM tasks WHERE owner = ?", (self.tenant.id,))  # the G2 tasks of this owner
                except BaseException:
                    conn.rollback()
                    raise
                conn.commit()
            return
        with self._tx() as cur:
            for table in TENANT_TABLES:
                cur.execute(self._sql(f"DELETE FROM {table} WHERE tenant_id = ?"), (self.tenant.id,))
        for task in self._tasks.list_tasks():
            if task.status not in TERMINAL_TASK:
                self._tasks.cancel(task.id)
            self._tasks.delete_task(task.id)
