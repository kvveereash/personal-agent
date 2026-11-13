"""The bounded PostgreSQL connection pool and pooler-safe locking (pg_pool.py, db.py; docs/g3-database.md §7).

Part 1 needs no server: settings, the release rules (rollback, discard, autocommit), the off switch, and a static
check that no session-level advisory lock is left in the code. Part 2 runs only with PA_TEST_DATABASE_URL (a LOCAL
test database; tests/pgtest.py refuses anything else), each test in a fresh schema: limits, reuse, cleanup, recovery,
concurrent initialisation, transaction-scoped locks, the transaction boundary every lock is taken in (what a
transaction-mode pooler such as PgBouncer depends on), isolation, persistence and shutdown. No staging or production
credential is ever used.
"""

from __future__ import annotations

import re
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest
from pgtest import fresh_schema
from test_storage_integration import ALICE, BOB

from personal_agent import db, pg_pool
from personal_agent.task_store import StepSpec

STEP = StepSpec("add a to-do", "tool.add_todo", {"title": "buy stamps"})

SRC = Path(__file__).resolve().parents[1] / "src" / "personal_agent"


@pytest.fixture(autouse=True)
def clean_pools():
    pg_pool.close_all()
    pg_pool.reset_counters()
    yield
    pg_pool.close_all()


# --- part 1: no server --------------------------------------------------------------------------------------------

def test_settings_are_explicit_bounded_and_fail_closed():
    s = pg_pool.settings_from_env({})
    assert (s.enabled, s.min_size, s.max_size, s.timeout_s, s.max_idle_s, s.check) == (True, 1, 5, 10.0, 120.0, True)
    assert pg_pool.settings_from_env({"PA_DB_POOL": "off"}).enabled is False
    tuned = pg_pool.settings_from_env({"PA_DB_POOL_MAX_SIZE": "8", "PA_DB_POOL_MIN_SIZE": "2",
                                       "PA_DB_POOL_TIMEOUT_S": "3", "PA_DB_POOL_CHECK": "off"})
    assert (tuned.max_size, tuned.min_size, tuned.timeout_s, tuned.check) == (8, 2, 3.0, False)
    for bad in ({"PA_DB_POOL_MAX_SIZE": "500"}, {"PA_DB_POOL_MAX_SIZE": "0"}, {"PA_DB_POOL_MAX_SIZE": "many"},
                {"PA_DB_POOL": "maybe"}, {"PA_DB_POOL_MIN_SIZE": "9"}, {"PA_DB_POOL_TIMEOUT_S": "0"},
                {"PA_DB_POOL_CHECK": "sometimes"}):
        with pytest.raises(ValueError):
            pg_pool.settings_from_env(bad)
    assert pg_pool.MAX_SIZE_CEILING == 20


class FakeConn:
    def __init__(self, status="IDLE", broken=False, closed=False):
        from psycopg import pq
        self.info = type("I", (), {"transaction_status": getattr(pq.TransactionStatus, status)})()
        self.broken, self.closed, self.autocommit, self.rolled_back = broken, closed, True, False

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


class FakePool:
    def __init__(self):
        self.returned = []

    def putconn(self, conn):
        self.returned.append(conn)


def test_a_lease_given_back_mid_transaction_is_rolled_back_first():
    conn, pool = FakeConn("INTRANS"), FakePool()
    conn.autocommit = False
    pg_pool.Lease(conn, pool).release()
    assert conn.rolled_back and conn.autocommit is True and pool.returned == [conn]
    assert pg_pool.COUNTERS.snapshot()["rollbacks_on_release"] == 1


def test_a_failed_transaction_is_rolled_back_too():
    conn, pool = FakeConn("INERROR"), FakePool()
    pg_pool.Lease(conn, pool).release()
    assert conn.rolled_back and pool.returned == [conn]


def test_a_broken_or_closed_lease_is_handed_back_for_disposal_not_reuse():
    for conn in (FakeConn(broken=True), FakeConn(closed=True)):
        pool = FakePool()
        pg_pool.Lease(conn, pool).release()
        assert pool.returned == [conn] and not conn.rolled_back  # psycopg_pool drops a closed/broken connection
    assert pg_pool.COUNTERS.snapshot()["discarded"] == 2


def test_a_lease_is_released_once_and_unusable_after():
    conn, pool = FakeConn(), FakePool()
    held = pg_pool.Lease(conn, pool)
    held.release()
    held.close()  # a second release does nothing
    assert pool.returned == [conn]
    with pytest.raises(RuntimeError, match="given back"):
        held.execute("SELECT 1")


def test_a_lease_that_cannot_be_cleaned_is_closed_and_still_handed_back():
    class Stubborn(FakeConn):
        def rollback(self):
            raise OSError("connection lost")

    conn, pool = Stubborn("INTRANS"), FakePool()
    pg_pool.Lease(conn, pool).release()
    assert conn.closed and pool.returned == [conn]


def test_the_off_switch_opens_a_direct_connection_and_counts_it(monkeypatch):
    psycopg = pytest.importorskip("psycopg")
    opened = []
    monkeypatch.setenv("PA_DB_POOL", "off")
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: opened.append(k) or FakeConn())
    database = db.Database.postgres("postgresql://u:p@127.0.0.1/pa_test")
    database.raw_connection()
    assert opened and opened[0]["prepare_threshold"] is None and opened[0]["application_name"] == "personal-agent"
    assert pg_pool.COUNTERS.snapshot()["connections_opened"] == 1 and pg_pool.stats() == []


def test_a_bad_pool_setting_stops_the_connection_without_a_password(monkeypatch):
    monkeypatch.setenv("PA_DB_POOL_MAX_SIZE", "999")
    with pytest.raises(db.DatabaseError, match="pool") as refused:
        db.Database.postgres("postgresql://u:secretpw@127.0.0.1/pa_test").raw_connection()
    assert "secretpw" not in str(refused.value)


def test_no_session_level_advisory_lock_is_left_in_the_code():
    """A session-level lock (pg_advisory_lock / unlock) taken through a transaction-mode pooler can stay held on
    another server connection (the G3.6 staging hang). Only transaction-scoped locks are allowed."""
    session_lock = re.compile(r"pg_(try_)?advisory_lock\s*\(|pg_advisory_unlock|lock_session|unlock_session")
    offenders = [f"{p.relative_to(SRC)}:{n}" for p in SRC.rglob("*.py")
                 for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if session_lock.search(line)]
    assert offenders == []
    xact = [p.name for p in SRC.rglob("*.py") if "pg_advisory_xact_lock" in p.read_text(encoding="utf-8")]
    assert sorted(xact) == ["db.py", "sql_store.py"]  # every lock goes through begin_write or SqlStore's transactions


# --- part 2: a real local PostgreSQL ------------------------------------------------------------------------------

@pytest.fixture
def pg():
    if not _has_url():
        pytest.skip("set PA_TEST_DATABASE_URL to a local test PostgreSQL database to run this")
    with fresh_schema() as (url, schema):
        yield url, schema


def _has_url() -> bool:
    import os
    return bool(os.environ.get("PA_TEST_DATABASE_URL"))


def _settings(**overrides):
    return pg_pool.PoolSettings(**{"min_size": 1, "max_size": 3, "timeout_s": 2.0, **overrides})


def _app_backends(url) -> int:
    import psycopg
    with psycopg.connect(url, autocommit=True) as conn:
        return conn.execute("SELECT count(*) FROM pg_stat_activity WHERE application_name = %s",
                            (pg_pool.APPLICATION_NAME,)).fetchone()[0]


def _store(url, schema, tenant):
    from personal_agent.sql_store import SqlStore, postgres_connector
    return SqlStore(postgres_connector(url, schema=schema), tenant)


def test_the_pool_never_lends_more_than_its_maximum(pg, monkeypatch):
    url, schema = pg
    monkeypatch.setenv("PA_DB_POOL_MAX_SIZE", "2")
    monkeypatch.setenv("PA_DB_POOL_TIMEOUT_S", "0.5")
    others = _app_connections(url)  # tagged connections that aren't this test's (e.g. a pooler's own, on a shared server)
    database = db.Database.postgres(url, schema=schema)
    first, second = database.raw_connection(), database.raw_connection()
    started = time.perf_counter()
    with pytest.raises(db.DatabaseError, match="no free connection"):
        database.raw_connection()
    assert 0.4 < time.perf_counter() - started < 3  # waited for its timeout, then refused: never a third connection
    first.release()
    third = database.raw_connection()  # the freed one is lent again
    assert pg_pool.COUNTERS.snapshot()["connections_opened"] <= 2 and _app_connections(url) - others <= 2
    second.release()
    third.release()


def test_many_threads_share_a_few_connections_without_errors(pg, monkeypatch):
    url, schema = pg
    monkeypatch.setenv("PA_DB_POOL_MAX_SIZE", "3")
    stores = {t: _store(url, schema, t) for t in (ALICE, BOB)}
    pg_pool.reset_counters()
    errors, done = [], []

    def work(n):
        tenant = (ALICE, BOB)[n % 2]
        try:
            for i in range(10):
                stores[tenant].add_todo(f"t{n}-{i}")
            done.append(n)
        except Exception as exc:  # pragma: no cover - shown by the assert
            errors.append(repr(exc))

    threads = [threading.Thread(target=work, args=(n,)) for n in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert errors == [] and len(done) == 10
    counts = pg_pool.COUNTERS.snapshot()
    assert counts["connections_opened"] <= 3 and counts["leases"] >= 100  # 100 writes on at most 3 connections
    assert len(stores[ALICE].list_todos()) == 50 and len(stores[BOB].list_todos()) == 50
    assert all(t.title.startswith(("t0", "t2", "t4", "t6", "t8")) for t in stores[ALICE].list_todos())


def test_sequential_operations_reuse_one_connection(pg):
    url, schema = pg
    store = _store(url, schema, ALICE)
    pg_pool.reset_counters()
    for i in range(30):
        store.add_todo(f"item {i}")
        store.list_todos()
    counts = pg_pool.COUNTERS.snapshot()
    assert counts["leases"] >= 60 and counts["connections_opened"] <= 1  # reused, not reopened


def test_a_failed_operation_returns_its_connection_rolled_back_and_the_next_one_works(pg):
    url, schema = pg
    store = _store(url, schema, ALICE)
    database = db.Database.postgres(url, schema=schema)
    with pytest.raises(ZeroDivisionError):
        with closing(database.connect()) as conn:
            conn.begin_write("test-lock")
            conn.execute("INSERT INTO pa_meta (key, value) VALUES (?, ?)", ("half-done", "x"))
            1 / 0  # the caller fails mid-transaction and never commits or rolls back
    assert pg_pool.COUNTERS.snapshot()["rollbacks_on_release"] == 1
    with closing(database.connect()) as conn:
        assert conn.execute("SELECT count(*) FROM pa_meta WHERE key = ?", ("half-done",)).fetchone()[0] == 0
    store.add_todo("after the failure")
    assert [t.title for t in store.list_todos()] == ["after the failure"]
    assert all(p["pool_available"] == p["pool_size"] for p in pg_pool.stats())  # every connection back in the pool


def test_a_connection_killed_on_the_server_is_replaced_not_lent(pg):
    import psycopg
    url, schema = pg
    store = _store(url, schema, ALICE)
    store.add_todo("before")
    with psycopg.connect(url, autocommit=True) as admin:  # the provider ends idle connections (e.g. Neon suspending)
        killed = admin.execute("SELECT count(pg_terminate_backend(pid)) FROM pg_stat_activity "
                               "WHERE application_name = %s", (pg_pool.APPLICATION_NAME,)).fetchone()[0]
    assert killed >= 1
    store.add_todo("after")  # the check on lending finds it dead and opens a fresh one
    assert [t.title for t in store.list_todos()] == ["before", "after"]


def test_concurrent_first_initialisation_creates_everything_once(pg):
    """12 sessions open the shared store, the task store and the usage ledger on an empty schema at the same time."""
    from personal_agent.sql_store import _SCHEMA_READY
    from personal_agent.tenancy import Tenant
    from personal_agent.usage_controls import UsageLedger

    url, schema = pg
    _SCHEMA_READY.clear()
    errors, barrier = [], threading.Barrier(12)

    def open_all(n):
        try:
            barrier.wait(10)
            store = _store(url, schema, Tenant.from_claims("https://accounts.google.com", f"user-{n}"))
            store.add_fact(f"fact {n}")
            UsageLedger(db.Database.postgres(url, schema=schema))._ensure_schema()
        except Exception as exc:  # pragma: no cover - shown by the assert
            errors.append(repr(exc))

    threads = [threading.Thread(target=open_all, args=(n,)) for n in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert errors == []
    with closing(db.Database.postgres(url, schema=schema).connect()) as conn:
        assert conn.schema_version("tasks") == 3
        assert conn.execute("SELECT count(*) FROM pa_meta WHERE key = 'schema_version'").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM pa_facts").fetchone()[0] == 12
        assert conn.execute("SELECT to_regclass('pa_usage_totals') IS NOT NULL").fetchone()[0]


def test_concurrent_schema_version_checks_on_a_ready_store(pg):
    from personal_agent.task_store import TaskStore

    url, schema = pg
    _store(url, schema, ALICE)  # migrated once
    errors = []

    def check():
        try:
            for _ in range(5):
                TaskStore(owner=BOB.id, database=db.Database.postgres(url, schema=schema))
        except Exception as exc:  # pragma: no cover
            errors.append(repr(exc))

    threads = [threading.Thread(target=check) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert errors == []


def test_no_lock_is_left_held_after_initialisation_and_operations(pg):
    import psycopg
    url, schema = pg
    store = _store(url, schema, ALICE)
    store.add_todo("x")
    store.tasks()
    from personal_agent.usage_controls import UsageLedger
    UsageLedger(db.Database.postgres(url, schema=schema))._ensure_schema()
    with psycopg.connect(url, autocommit=True) as admin:
        held = admin.execute("SELECT count(*) FROM pg_locks l JOIN pg_stat_activity a USING (pid) "
                             "WHERE l.locktype = 'advisory' AND a.application_name = %s",
                             (pg_pool.APPLICATION_NAME,)).fetchone()[0]
    assert held == 0  # transaction-scoped locks ended with their transactions; pooled connections hold none


def test_every_advisory_lock_is_taken_inside_a_transaction(pg, monkeypatch):
    """The boundary a transaction-mode pooler (PgBouncer) depends on: a lock taken inside a transaction stays with
    that transaction's server connection and is released by its COMMIT/ROLLBACK. Recorded on every statement the app
    sends while it initialises and works."""
    import psycopg
    from psycopg import pq

    from personal_agent.sql_store import _SCHEMA_READY
    from personal_agent.usage_controls import Estimate, UsageLedger, UsagePolicy, UserLimits, ProviderLimits, Price

    url, schema = pg
    _SCHEMA_READY.clear()
    seen = []
    real_conn_exec, real_cur_exec = psycopg.Connection.execute, psycopg.Cursor.execute

    def note(conn, query):
        text = str(query)
        if "advisory" in text:
            seen.append((text, conn.autocommit, conn.info.transaction_status))

    def conn_exec(self, query, *a, **k):
        note(self, query)
        return real_conn_exec(self, query, *a, **k)

    def cur_exec(self, query, *a, **k):
        note(self.connection, query)
        return real_cur_exec(self, query, *a, **k)

    monkeypatch.setattr(psycopg.Connection, "execute", conn_exec)
    monkeypatch.setattr(psycopg.Cursor, "execute", cur_exec)
    store = _store(url, schema, ALICE)
    store.add_todo("a")
    store.tasks().create_task("t", [STEP])
    ledger = UsageLedger(db.Database.postgres(url, schema=schema))
    policy = UsagePolicy(UserLimits(), {"groq": ProviderLimits(1000, 1_000_000, 4)},
                         {("groq", "m"): Price(1, 1)}, 10.0)
    ledger.admit(ALICE.id, "groq", policy, Estimate(1, 1, 0.0, 0.0))
    assert len(seen) >= 4
    for text, autocommit, status in seen:
        assert "pg_advisory_xact_lock" in text, text
        # either an explicit BEGIN already ran (autocommit) or psycopg opens the transaction with this statement
        assert status == pq.TransactionStatus.INTRANS or not autocommit, (text, autocommit, status)


def test_a_transaction_scoped_lock_serialises_and_is_released_by_rollback(pg):
    url, schema = pg
    database = db.Database.postgres(url, schema=schema)
    holder_ready, waited = threading.Event(), []

    def holder():
        with closing(database.connect()) as conn:
            conn.begin_write("the-same-key")
            holder_ready.set()
            time.sleep(0.6)
            conn.rollback()  # an error path: the lock must go with the transaction

    def waiter():
        holder_ready.wait(5)
        started = time.perf_counter()
        with closing(database.connect()) as conn:
            conn.begin_write("the-same-key")
            waited.append(time.perf_counter() - started)
            conn.commit()

    threads = [threading.Thread(target=holder), threading.Thread(target=waiter)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert waited and 0.4 < waited[0] < 5  # blocked while held, free as soon as the holder rolled back


def test_server_side_prepared_statements_are_off(pg):
    url, schema = pg
    database = db.Database.postgres(url, schema=schema)
    with closing(database.connect()) as conn:
        assert conn.raw.prepare_threshold is None
        for _ in range(12):  # psycopg would normally prepare after 5 runs of the same query
            conn.execute("SELECT count(*) FROM pg_class WHERE relname = ?", ("x",)).fetchone()
        assert conn.execute("SELECT count(*) FROM pg_prepared_statements").fetchone()[0] == 0


def test_alice_and_bob_stay_apart_and_their_data_persists_through_pool_restarts(pg):
    url, schema = pg
    alice, bob = _store(url, schema, ALICE), _store(url, schema, BOB)
    alice.add_todo("renew passport")
    alice.add_fact("my locker code is 4471")
    alice.create_note("trip", "a lakeside cabin")
    alice.add_exchange("s1", "hello", "hi Alice")
    alice.record_usage("groq", "m", 10, 5, 0.0001, "ok")
    task = alice.tasks().create_task("plan", [STEP])
    bob.add_todo("fix the bike")
    pg_pool.close_all()  # the app restarts: every pooled connection closed
    alice, bob = _store(url, schema, ALICE), _store(url, schema, BOB)
    assert [t.title for t in alice.list_todos()] == ["renew passport"]
    assert [f.content for f in alice.list_facts()] == ["my locker code is 4471"]
    assert alice.list_notes() == ["trip"] and [t.content for t in alice.recent_turns(5)] == ["hello", "hi Alice"]
    assert len(alice.usage(__import__("datetime").datetime.now(__import__("datetime").timezone.utc).date())) == 1
    assert alice.tasks().get_task(task.id).id == task.id
    assert [t.title for t in bob.list_todos()] == ["fix the bike"] and bob.list_facts() == []
    assert bob.list_notes() == [] and bob.recent_turns(5) == [] and bob.tasks().list_tasks() == []


def _app_connections(url) -> int:
    """The app's open connections. Direct: its server processes. Behind a pooler (PA_TEST_PGBOUNCER_ADMIN_URL set):
    its CLIENT connections at the pooler, since the pooler rightly keeps its own server connections open."""
    import os
    admin = os.environ.get("PA_TEST_PGBOUNCER_ADMIN_URL")
    if not admin:
        return _app_backends(url)
    import psycopg
    with psycopg.connect(admin, autocommit=True, prepare_threshold=None) as conn:
        cur = conn.execute("SHOW CLIENTS")
        names = [d.name for d in cur.description]
        rows = [dict(zip(names, r)) for r in cur.fetchall()]
    return sum(1 for r in rows if r.get("application_name") == pg_pool.APPLICATION_NAME)


def test_shutdown_closes_every_pooled_connection(pg):
    url, schema = pg
    others = _app_connections(url)  # tagged connections that aren't this test's
    store = _store(url, schema, ALICE)
    store.add_todo("x")
    assert _app_connections(url) - others >= 1
    pg_pool.close_all()
    deadline = time.monotonic() + 5
    while _app_connections(url) > others and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _app_connections(url) <= others and pg_pool.stats() == []
    store.add_todo("after a restart")  # a new pool is made on demand
    assert len(store.list_todos()) == 2


def test_a_reloaded_module_finds_the_same_pools(pg):
    """The hosted entry point drops and re-imports the app's modules after a code update: the pools (and their open
    connections) must not be orphaned."""
    import importlib
    import sys

    url, schema = pg
    store = _store(url, schema, ALICE)
    store.add_todo("x")
    before = [p["name"] for p in pg_pool.stats()]
    del sys.modules["personal_agent.pg_pool"]
    reloaded = importlib.import_module("personal_agent.pg_pool")
    try:
        assert [p["name"] for p in reloaded.stats()] == before and before
    finally:
        sys.modules["personal_agent.pg_pool"] = pg_pool
