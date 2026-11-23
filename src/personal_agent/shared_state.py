"""W8a: the hosted app's shared limits in the database, so every worker, every host and both apps (Streamlit and the
FastAPI backend) on one database count against the same limits (docs/w8-shared-infrastructure-plan.md §3.3-3.5).

    SharedDailyLedger   the app's messages per UTC day        (was demo/limits.DailyLedger: a JSON file per host)
    SharedConcurrency   requests answered at the same time    (was demo/limits.Concurrency: a semaphore per process)
    DbTokenBudget       the G0.3 per-minute token window      (was budget.TokenBudget: a JSON file per host)

Each keeps the interface of the class it replaces, so the engine and both apps change only where the object is made.

Rules (the plan's principles):
- The database's clock: windows, leases and the UTC day come from PostgreSQL's clock_timestamp(), so workers with
  skewed clocks agree. SQLite (one machine) uses the process clock. Tests may inject a clock.
- Short transactions. The daily budget is one conditional UPDATE ... RETURNING (the row lock does the work); the
  concurrency slots and the token window take one transaction-scoped advisory lock as their first statement
  (db.Connection.begin_write), which COMMIT or ROLLBACK releases: safe through a transaction-mode pooler (G3.6).
- Leases. A concurrency slot expires unless its process renews it, so a worker that dies gives its slots back within
  LEASE_S instead of holding them.
- Fail closed. A database error refuses: LimitUnavailable for the budget and the slots, BudgetExhausted("unavailable")
  for the token window, in the same words as before.
- Additive schema: new tables only, created on first use under a lock (CREATE TABLE IF NOT EXISTS), never a change to
  an existing table or store version. The daily message count is a row of G3.4's pa_usage_totals.
"""

from __future__ import annotations

import datetime
import os
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from personal_agent import db
from personal_agent.budget import DEFAULT_TOKENS_PER_MINUTE, WINDOW_S, BudgetExhausted, TokenBudget
from personal_agent.demo.limits import LimitUnavailable

SHARED_STATE_ENV = "PA_SHARED_STATE"  # "local" (files and memory, one process) or "database"
MODES = ("local", "database")
SCHEMA_LOCK = "personal_agent:shared:schema"
SLOTS_LOCK = "personal_agent:slots"
TOKENS_LOCK = "personal_agent:tokens:"
LEASE_S = 90.0  # a concurrency slot not renewed for this long was left by a process that stopped
RENEW_S = 30.0
APP_MESSAGES = "app_messages"  # pa_usage_totals scope of the daily message budget

# This process, for leases only (never shown): host, pid and a random part, so two processes never share one.
WORKER_ID = f"{socket.gethostname()[:40]}:{os.getpid()}:{uuid.uuid4().hex[:8]}"

SCHEMA = (
    # G3.4's daily totals (created here too, so the daily message budget works with usage controls off)
    "CREATE TABLE IF NOT EXISTS pa_usage_totals (day TEXT NOT NULL, scope TEXT NOT NULL, key TEXT NOT NULL, "
    "requests INTEGER NOT NULL DEFAULT 0, input_tokens INTEGER NOT NULL DEFAULT 0, "
    "output_tokens INTEGER NOT NULL DEFAULT 0, cost_usd REAL NOT NULL DEFAULT 0, neurons REAL NOT NULL DEFAULT 0, "
    "PRIMARY KEY (day, scope, key))",
    # running requests: one row each, renewed by the process that holds it
    "CREATE TABLE IF NOT EXISTS pa_slots (id TEXT PRIMARY KEY, kind TEXT NOT NULL, key TEXT NOT NULL, "
    "holder TEXT NOT NULL, expires_at DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS pa_slots_kind_key ON pa_slots (kind, key)",
    # the G0.3 window of one model, as the JSON its file used to hold
    "CREATE TABLE IF NOT EXISTS pa_token_state (model TEXT PRIMARY KEY, state TEXT NOT NULL, "
    "updated_at DOUBLE PRECISION NOT NULL)",
    # W8d: one person's chat run across workers: who answers (holder, lease), its progress, the question it asks, the
    # answer given on any worker, and the finished reply for a client that disconnected. The person's own text, kept
    # briefly: cleared by the next run, after an hour, by deleting the chat history, and with the account.
    "CREATE TABLE IF NOT EXISTS pa_chat_runs (tenant_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, chat_id TEXT, "
    "holder TEXT NOT NULL, lease_expires_at DOUBLE PRECISION NOT NULL, status TEXT NOT NULL, stage TEXT, "
    "partial TEXT, question TEXT, answer INTEGER, reply TEXT, updated_at DOUBLE PRECISION NOT NULL)",
    # W8b: API sessions ended by sign-out, by a salted hash of their random id (never the id or the cookie), kept until
    # the session would have expired anyway
    "CREATE TABLE IF NOT EXISTS pa_session_revoked (sid_hash TEXT PRIMARY KEY, "
    "expires_at DOUBLE PRECISION NOT NULL)",
    # W8c: which worker runs a task right now (G2 tasks on the shared database): the holder (shared_state.WORKER_ID),
    # a fence that grows with every new lease, and when the lease lapses unless renewed. Ids and times only.
    "CREATE TABLE IF NOT EXISTS pa_task_leases (task_id TEXT PRIMARY KEY, owner TEXT NOT NULL, holder TEXT NOT NULL, "
    "fence BIGINT NOT NULL, lease_expires_at DOUBLE PRECISION NOT NULL)",
    # W8b: account deletion: every API session of that person issued before not_before is refused, until expires_at
    "CREATE TABLE IF NOT EXISTS pa_session_floor (tenant_id TEXT PRIMARY KEY, not_before DOUBLE PRECISION NOT NULL, "
    "expires_at DOUBLE PRECISION NOT NULL)",
)


def load_mode(env=None) -> str:
    """PA_SHARED_STATE, or "" when unset (each app decides its default)."""
    env = os.environ if env is None else env
    value = (env.get(SHARED_STATE_ENV) or "").strip().lower()
    if value and value not in MODES:
        raise ValueError(f"{SHARED_STATE_ENV} must be one of {MODES}")
    return value


def database_now(conn: db.Connection) -> float:
    """Seconds since the epoch by the database's clock (PostgreSQL), or this process's (SQLite: one machine)."""
    if conn.dialect == "postgres":
        return float(conn.execute("SELECT EXTRACT(EPOCH FROM clock_timestamp())").fetchone()[0])
    return time.time()


def utc_day(seconds: float) -> str:
    return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc).date().isoformat()


_ready: set[tuple] = set()
_ready_lock = threading.Lock()


def _identity(database: db.Database) -> tuple:
    """Which database this is: its file, or its URL and schema (never an object id: a freed object's id is reused by
    the next one, which would skip setting up a different database)."""
    where = str(Path(database.path).resolve()) if database.path is not None else database.url
    return database.dialect, where, getattr(database, "schema", None)


def ensure_schema(database: db.Database) -> None:
    """The shared tables, once per database (per process). Another process creating them a moment earlier ("already
    exists") is retried, as every store here does."""
    key = _identity(database)
    with _ready_lock:
        if key in _ready:
            return
        for attempt in range(db.SCHEMA_RETRIES):
            try:
                with closing(database.connect()) as conn:
                    conn.begin_write(SCHEMA_LOCK)
                    try:
                        for statement in SCHEMA:
                            conn.execute(statement)
                        conn.commit()
                    except BaseException:
                        conn.rollback()
                        raise
                break
            except (db.DatabaseError, *database.errors) as exc:
                if db.already_exists(exc) and attempt < db.SCHEMA_RETRIES - 1:
                    continue
                raise
        _ready.add(key)


@contextmanager
def transaction(database: db.Database, lock: str | None = None) -> Iterator[db.Connection]:
    """One write transaction (the lock, when given, as its first statement); rolled back on any error."""
    ensure_schema(database)
    with closing(database.connect()) as conn:
        conn.begin_write(lock)
        try:
            yield conn
        except BaseException:
            conn.rollback()
            raise
        conn.commit()


# --- the app's daily message budget ---

class SharedDailyLedger:
    """User messages per UTC day for the whole app, every worker and both apps together. reserve() counts one, or
    refuses; never more than `budget` in a day, whatever runs at once (one conditional UPDATE: the row lock decides)."""

    def __init__(self, database: db.Database, budget: int, clock: Callable[[], float] | None = None):
        self.database, self.budget, self._clock = database, int(budget), clock
        self.path = None  # no file (the local ledger has one)

    def _day(self, conn: db.Connection) -> str:
        return utc_day(self._clock() if self._clock else database_now(conn))

    def reserve(self) -> bool:
        try:
            with transaction(self.database) as conn:
                day = self._day(conn)
                conn.execute("INSERT INTO pa_usage_totals (day, scope, key) VALUES (?, ?, 'app') "
                             "ON CONFLICT DO NOTHING", (day, APP_MESSAGES))
                row = conn.execute("UPDATE pa_usage_totals SET requests = requests + 1 WHERE day = ? AND scope = ? "
                                   "AND key = 'app' AND requests < ? RETURNING requests",
                                   (day, APP_MESSAGES, self.budget)).fetchone()
                return row is not None
        except Exception as exc:  # unreachable, misconfigured, locked: refuse
            raise LimitUnavailable(type(exc).__name__) from exc

    def remaining(self) -> int | None:
        """Messages left today, or None when it can't be read."""
        try:
            ensure_schema(self.database)
            with closing(self.database.connect()) as conn:
                row = conn.execute("SELECT requests FROM pa_usage_totals WHERE day = ? AND scope = ? AND key = 'app'",
                                   (self._day(conn), APP_MESSAGES)).fetchone()
            return self.budget - (int(row[0]) if row else 0)
        except Exception:
            return None


# --- requests answered at the same time ---

class SharedConcurrency:
    """At most `limit` requests at once across every worker and app on the database. Never waits: a full app says so.
    acquire() and release() are paired in the same thread (as with the semaphore it replaces): each thread keeps a
    stack of the slots it holds. While any slot is held, a background thread renews this process's slots every
    RENEW_S; a process that stops renewing loses them after LEASE_S."""

    def __init__(self, database: db.Database, limit: int, *, kind: str = "app", key: str = "app",
                 holder: str = WORKER_ID, lease_s: float = LEASE_S, renew_s: float = RENEW_S,
                 clock: Callable[[], float] | None = None):
        self.database, self.limit, self.kind, self.key, self.holder = database, int(limit), kind, key, holder
        self.lease_s, self.renew_s, self._clock = lease_s, renew_s, clock
        self._local = threading.local()
        self._held: set[str] = set()
        self._lock = threading.Lock()
        self._heartbeat: threading.Thread | None = None
        self._stop = threading.Event()

    def _now(self, conn: db.Connection) -> float:
        return self._clock() if self._clock else database_now(conn)

    def _stack(self) -> list[str]:
        if not hasattr(self._local, "slots"):
            self._local.slots = []
        return self._local.slots

    def acquire(self) -> bool:
        """A slot, or False when the app is full. LimitUnavailable when the slots can't be checked (fail closed)."""
        slot = uuid.uuid4().hex
        try:
            with transaction(self.database, SLOTS_LOCK) as conn:
                now = self._now(conn)
                conn.execute("DELETE FROM pa_slots WHERE expires_at < ?", (now,))
                taken = conn.execute("SELECT COUNT(*) FROM pa_slots WHERE kind = ? AND key = ?",
                                     (self.kind, self.key)).fetchone()[0]
                if taken >= self.limit:
                    return False
                conn.execute("INSERT INTO pa_slots (id, kind, key, holder, expires_at) VALUES (?, ?, ?, ?, ?)",
                             (slot, self.kind, self.key, self.holder, now + self.lease_s))
        except Exception as exc:
            raise LimitUnavailable(type(exc).__name__) from exc
        self._stack().append(slot)
        with self._lock:
            self._held.add(slot)
            if self._heartbeat is None or not self._heartbeat.is_alive():
                self._heartbeat = threading.Thread(target=self._renew, daemon=True, name="pa-slot-lease")
                self._heartbeat.start()
        return True

    def release(self) -> None:
        stack = self._stack()
        if not stack:
            return
        slot = stack.pop()
        with self._lock:
            self._held.discard(slot)
        try:
            with transaction(self.database) as conn:
                conn.execute("DELETE FROM pa_slots WHERE id = ?", (slot,))
        except Exception:
            pass  # not renewed any more: the slot lapses after its lease

    def _renew(self) -> None:
        while not self._stop.wait(self.renew_s):
            with self._lock:
                held = sorted(self._held)
                if not held:
                    self._heartbeat = None
                    return
            try:
                with transaction(self.database) as conn:
                    expires = self._now(conn) + self.lease_s
                    for slot in held:
                        conn.execute("UPDATE pa_slots SET expires_at = ? WHERE id = ?", (expires, slot))
            except Exception:
                continue  # the next round tries again; a slot that keeps failing lapses: fail closed

    def taken(self) -> int:
        """Live slots of this kind and key (for checks and tests)."""
        with transaction(self.database) as conn:
            now = self._now(conn)
            return conn.execute("SELECT COUNT(*) FROM pa_slots WHERE kind = ? AND key = ? AND expires_at >= ?",
                                (self.kind, self.key, now)).fetchone()[0]

    def close(self) -> None:
        self._stop.set()


# --- the G0.3 per-minute token window ---

class DbTokenBudget(TokenBudget):
    """budget.TokenBudget with its window in the database instead of a file: one row per model holding exactly the
    JSON the file held, read and written in one transaction under that model's lock. Every decision (the window, the
    agent-run hold, settling at the finish time, the 429 block, Groq's headers) is TokenBudget's own, unchanged."""

    def __init__(self, database: db.Database, tokens_per_minute: int = DEFAULT_TOKENS_PER_MINUTE,
                 window_s: float = WINDOW_S, now: Callable[[], float] | None = None,
                 primary_model: str | None = None, admission: bool = False, key: str | None = None):
        self.database = database
        self.path = None
        self.limit, self.window_s, self._clock = int(tokens_per_minute), window_s, now
        self.primary_model, self.admission = primary_model, admission
        self.key = key or primary_model or "default"

    def for_model(self, model: str | None) -> TokenBudget:
        if not model or self.primary_model is None or model == self.primary_model:
            return self
        return DbTokenBudget(self.database, self.limit, self.window_s, self._clock, primary_model=model,
                             admission=self.admission, key=model)

    @contextmanager
    def _state(self) -> Iterator[tuple[dict, float]]:
        try:
            ensure_schema(self.database)
            with closing(self.database.connect()) as conn:
                conn.begin_write(TOKENS_LOCK + self.key)
                committed = False
                try:
                    now = self._clock() if self._clock else database_now(conn)
                    row = conn.execute("SELECT state FROM pa_token_state WHERE model = ?", (self.key,)).fetchone()
                    data = self._parse(row[0] if row else None, now)
                    try:
                        yield data, now
                    finally:
                        # committed also after a refusal, as the file was written: old calls pruned, and a damaged
                        # row replaced (an empty window that refuses for one window), never left to block for good
                        conn.execute("INSERT INTO pa_token_state (model, state, updated_at) VALUES (?, ?, ?) "
                                     "ON CONFLICT (model) DO UPDATE SET state = excluded.state, "
                                     "updated_at = excluded.updated_at", (self.key, self._dump(data), now))
                        conn.commit()
                        committed = True
                finally:
                    if not committed:
                        conn.rollback()
        except BudgetExhausted:
            raise
        except Exception as exc:  # unreachable, locked, misconfigured: refuse
            raise BudgetExhausted(None, "unavailable") from exc


class DatabaseClock:
    """W8 completion: "now" by the database's clock, as an aware UTC datetime, for code that stamps and compares
    times many times per operation (the G2 task store: approval expiry, the hosted deadline, its records). It is this
    process's clock plus the database's offset from it, measured at most every refresh_s, so every worker agrees
    without a query per timestamp. SQLite (one machine): the offset is 0 and nothing is queried. A refresh that fails
    keeps the last offset (the operation around it fails on the database anyway); with no offset yet, it raises."""

    def __init__(self, database: db.Database, refresh_s: float = 30.0):
        self.database, self.refresh_s = database, refresh_s
        self._offset: float | None = 0.0 if database.dialect == "sqlite" else None
        self._measured = float("-inf")
        self._lock = threading.Lock()

    def offset(self) -> float:
        if self.database.dialect == "sqlite":
            return 0.0
        with self._lock:
            if self._offset is None or time.monotonic() - self._measured >= self.refresh_s:
                try:
                    with closing(self.database.connect()) as conn:
                        local = time.time()
                        self._offset = database_now(conn) - local
                    self._measured = time.monotonic()
                except Exception:
                    if self._offset is None:
                        raise
            return self._offset

    def __call__(self) -> datetime.datetime:
        return datetime.datetime.fromtimestamp(time.time() + self.offset(), datetime.timezone.utc)


_CLOCKS: dict[tuple, DatabaseClock] = {}
_CLOCKS_LOCK = threading.Lock()


def database_clock(database: db.Database) -> DatabaseClock:
    """One DatabaseClock per database, per process."""
    key = _identity(database)
    with _CLOCKS_LOCK:
        if key not in _CLOCKS:
            _CLOCKS[key] = DatabaseClock(database)
        return _CLOCKS[key]


class SessionFloor:
    """W8b/W8f: an account deletion's cut-off (pa_session_floor), shared by the API and the Streamlit app so that
    deleting an account in either ends that person's sessions in both. Sessions issued before the cut-off are ended;
    a sign-in after it is not. Times are the database's clock (PostgreSQL), so every worker and app agrees. Errors
    are raised as they are: callers refuse (fail closed). The API's api.session.Revocations uses this for its floor;
    the Streamlit app uses it directly (no FastAPI there)."""

    def __init__(self, database: db.Database, clock: Callable[[], float] | None = None):
        self.database, self._clock = database, clock

    def _now(self, conn: db.Connection) -> float:
        return self._clock() if self._clock else database_now(conn)

    @staticmethod
    def prune(conn: db.Connection, now: float) -> None:
        conn.execute("DELETE FROM pa_session_revoked WHERE expires_at < ?", (now,))
        conn.execute("DELETE FROM pa_session_floor WHERE expires_at < ?", (now,))

    def end_all(self, tenant_id: str, max_age_s: float) -> None:
        """Every session of this person issued before now ends (kept until the longest session would have expired)."""
        with transaction(self.database) as conn:
            now = self._now(conn)
            self.prune(conn, now)
            conn.execute("INSERT INTO pa_session_floor (tenant_id, not_before, expires_at) VALUES (?, ?, ?) "
                         "ON CONFLICT (tenant_id) DO UPDATE SET not_before = excluded.not_before, "
                         "expires_at = excluded.expires_at", (tenant_id, now, now + float(max_age_s) + 60))

    def read(self, conn: db.Connection, tenant_id: str, now: float) -> float | None:
        row = conn.execute("SELECT not_before FROM pa_session_floor WHERE tenant_id = ? AND expires_at >= ?",
                           (tenant_id, now)).fetchone()
        return float(row[0]) if row is not None else None

    def ended(self, tenant_id: str, issued: float | None) -> bool:
        """Whether a session of this person issued at `issued` (epoch seconds) was ended by an account deletion."""
        ensure_schema(self.database)
        with closing(self.database.connect()) as conn:
            floor = self.read(conn, tenant_id, self._now(conn))
        return floor is not None and float(issued or 0.0) < floor


__all__ = ["DatabaseClock", "DbTokenBudget", "SessionFloor", "database_clock", "MODES", "SHARED_STATE_ENV", "SharedConcurrency", "SharedDailyLedger", "WORKER_ID",
           "database_now", "ensure_schema", "load_mode", "transaction", "utc_day"]
