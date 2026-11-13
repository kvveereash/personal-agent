"""The app through a REAL PgBouncer in transaction mode (docs/g3-database.md §8).

Runs only when all three are set, each to a LOCAL test database (tests/pgtest.py refuses anything else):
- PA_TEST_DATABASE_URL: the PostgreSQL server directly (to read locks and server state);
- PA_TEST_PGBOUNCER_URL: the same database through PgBouncer with pool_mode = transaction;
- PA_TEST_PGBOUNCER_ADMIN_URL: PgBouncer's admin console (database "pgbouncer").

What it shows: the pooler really is in transaction mode (a negative control reproduces the old session-lock leak
through it), and the app's own pool and transaction-scoped locks work through it: concurrent first initialisation,
locks serialising and never left held, bounded client connections, rollback, isolation and shutdown. The whole
database suites also run through the pooler by pointing PA_TEST_DATABASE_URL at it.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from contextlib import closing
from urllib.parse import urlsplit

import pytest
from pgtest import LOOPBACK, test_url
from test_storage_integration import ALICE, BOB

from personal_agent import db, pg_pool

POOLED, ADMIN = os.environ.get("PA_TEST_PGBOUNCER_URL"), os.environ.get("PA_TEST_PGBOUNCER_ADMIN_URL")
pytestmark = pytest.mark.skipif(not (POOLED and ADMIN and os.environ.get("PA_TEST_DATABASE_URL")),
                                reason="set PA_TEST_DATABASE_URL, PA_TEST_PGBOUNCER_URL and "
                                       "PA_TEST_PGBOUNCER_ADMIN_URL to a local PostgreSQL and a local PgBouncer")


def _local(url: str, database_word: str) -> str:
    parts = urlsplit(url or "")
    if parts.scheme not in ("postgresql", "postgres") or (parts.hostname or "") not in LOOPBACK:
        raise RuntimeError("PgBouncer test URLs must point at this machine")
    if database_word not in parts.path.lower():
        raise RuntimeError(f"PgBouncer test URL must name a database containing {database_word!r}")
    return url


@pytest.fixture(autouse=True)
def clean_pools():
    pg_pool.close_all()
    pg_pool.reset_counters()
    yield
    pg_pool.close_all()


@pytest.fixture
def bouncer():
    """(pooled url, schema): a fresh schema made directly on the server, used through the pooler."""
    import psycopg

    direct, pooled = test_url(), _local(POOLED, "test")
    schema = f"pa_bnc_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(direct, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield pooled, schema
    finally:
        pg_pool.close_all()
        with psycopg.connect(direct, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def _admin(query: str) -> list[dict]:
    import psycopg
    with psycopg.connect(_local(ADMIN, "pgbouncer"), autocommit=True, prepare_threshold=None) as conn:
        cur = conn.execute(query)
        names = [d.name for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]


def _app_clients() -> int:
    return sum(1 for r in _admin("SHOW CLIENTS") if r.get("application_name") == pg_pool.APPLICATION_NAME)


def _advisory_locks_held() -> int:
    import psycopg
    with psycopg.connect(test_url(), autocommit=True) as conn:
        return conn.execute("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND granted").fetchone()[0]


def _busy(stop: threading.Event):
    import psycopg
    with psycopg.connect(POOLED, autocommit=True, prepare_threshold=None) as conn:
        while not stop.is_set():
            conn.execute("SELECT pg_sleep(0.005)")


def _with_load(work):
    stop = threading.Event()
    others = [threading.Thread(target=_busy, args=(stop,)) for _ in range(4)]
    for t in others:
        t.start()
    try:
        return work()
    finally:
        stop.set()
        for t in others:
            t.join(10)


def _store(url, schema, tenant):
    from personal_agent.sql_store import SqlStore, postgres_connector
    return SqlStore(postgres_connector(url, schema=schema), tenant)


# --- the pooler is real ----------------------------------------------------------------------------------------------

def test_the_pooler_is_in_transaction_mode():
    config = {r["key"]: r["value"] for r in _admin("SHOW CONFIG")}
    assert config["pool_mode"] == "transaction"
    import psycopg

    def pids():
        with psycopg.connect(POOLED, autocommit=True, prepare_threshold=None) as conn:
            return {conn.execute("SELECT pg_backend_pid()").fetchone()[0] for _ in range(60)}

    assert len(_with_load(pids)) > 1  # one client connection, several server processes


def test_negative_control_the_old_session_lock_leaks_through_this_pooler():
    """The G3.6 failure, reproduced: a session-level lock outside a transaction, released by a statement that runs on
    another server process, stays held. (The app no longer does this; see the tests below.)"""
    import psycopg
    key = 900_000 + uuid.uuid4().int % 99_999

    def old_pattern():
        # each attempt takes the lock afresh and releases it with its FIRST unlock; an attempt whose unlock ran on the
        # same server process released it normally, so try again until one runs on another process
        for _ in range(40):
            with psycopg.connect(POOLED, autocommit=True, prepare_threshold=None) as conn:
                taken_on = conn.execute("SELECT pg_advisory_lock(%s), pg_backend_pid()", (key,)).fetchone()[1]
                released, ran_on = conn.execute("SELECT pg_advisory_unlock(%s), pg_backend_pid()", (key,)).fetchone()
            if ran_on != taken_on:
                return released
        return None

    released = _with_load(old_pattern)
    try:
        assert released is False  # the unlock found nothing to release on that other server process
        assert _advisory_locks_held() >= 1  # and the lock is still held: what hung the app on Neon
    finally:
        with psycopg.connect(test_url(), autocommit=True) as conn:
            conn.execute("SELECT pg_terminate_backend(pid) FROM pg_locks WHERE locktype = 'advisory' AND objid = %s",
                         (key,))


# --- the app through it -----------------------------------------------------------------------------------------------

def test_concurrent_first_initialisation_through_the_pooler_leaves_no_lock(bouncer):
    from personal_agent.sql_store import _SCHEMA_READY
    from personal_agent.tenancy import Tenant
    from personal_agent.usage_controls import UsageLedger

    url, schema = bouncer
    _SCHEMA_READY.clear()
    errors, barrier = [], threading.Barrier(12)

    def open_all(n):
        try:
            barrier.wait(15)
            store = _store(url, schema, Tenant.from_claims("https://accounts.google.com", f"bnc-{n}"))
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
        assert conn.execute("SELECT count(*) FROM pa_facts").fetchone()[0] == 12
    assert _advisory_locks_held() == 0  # transaction-scoped: nothing outlives its transaction, even through PgBouncer


def test_a_transaction_scoped_lock_serialises_through_the_pooler_and_rollback_releases_it(bouncer):
    url, schema = bouncer
    database = db.Database.postgres(url, schema=schema)
    ready, waited = threading.Event(), []

    def holder():
        with closing(database.connect()) as conn:
            conn.begin_write("bouncer-key")
            ready.set()
            time.sleep(0.6)
            conn.rollback()

    def waiter():
        ready.wait(5)
        started = time.perf_counter()
        with closing(database.connect()) as conn:
            conn.begin_write("bouncer-key")
            waited.append(time.perf_counter() - started)
            conn.commit()

    threads = [threading.Thread(target=holder), threading.Thread(target=waiter)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(15)
    assert waited and 0.4 < waited[0] < 5
    assert _advisory_locks_held() == 0


def test_client_connections_stay_within_the_pool_bound_under_load(bouncer, monkeypatch):
    url, schema = bouncer
    monkeypatch.setenv("PA_DB_POOL_MAX_SIZE", "3")
    stores = {t: _store(url, schema, t) for t in (ALICE, BOB)}
    peak, errors, stop = [0], [], threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], _app_clients())
            time.sleep(0.02)

    def work(n):
        try:
            tenant = (ALICE, BOB)[n % 2]
            for i in range(8):
                stores[tenant].add_todo(f"t{n}-{i}")
        except Exception as exc:  # pragma: no cover
            errors.append(repr(exc))

    watcher = threading.Thread(target=watch)
    watcher.start()
    threads = [threading.Thread(target=work, args=(n,)) for n in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    stop.set()
    watcher.join(5)
    assert errors == [] and 1 <= peak[0] <= 3  # never more than the pool's maximum, at the pooler too
    assert len(stores[ALICE].list_todos()) == 40 and len(stores[BOB].list_todos()) == 40
    assert pg_pool.COUNTERS.snapshot()["connections_opened"] <= 3


def test_a_failed_transaction_is_rolled_back_through_the_pooler(bouncer):
    url, schema = bouncer
    store = _store(url, schema, ALICE)
    database = db.Database.postgres(url, schema=schema)
    with pytest.raises(ZeroDivisionError):
        with closing(database.connect()) as conn:
            conn.begin_write("bouncer-rollback")
            conn.execute("INSERT INTO pa_meta (key, value) VALUES (?, ?)", ("half-done", "x"))
            1 / 0
    with closing(database.connect()) as conn:
        assert conn.execute("SELECT count(*) FROM pa_meta WHERE key = ?", ("half-done",)).fetchone()[0] == 0
    store.add_todo("after")
    assert [t.title for t in store.list_todos()] == ["after"] and _advisory_locks_held() == 0


def test_alice_and_bob_stay_apart_through_the_pooler(bouncer):
    url, schema = bouncer
    alice, bob = _store(url, schema, ALICE), _store(url, schema, BOB)
    alice.add_fact("my locker code is 4471")
    alice.add_todo("renew passport")
    bob.add_todo("fix the bike")
    assert [t.title for t in bob.list_todos()] == ["fix the bike"] and bob.list_facts() == []
    assert [f.content for f in alice.list_facts()] == ["my locker code is 4471"]


def test_shutdown_closes_every_client_connection_at_the_pooler(bouncer):
    url, schema = bouncer
    store = _store(url, schema, ALICE)
    store.add_todo("x")
    assert _app_clients() >= 1
    pg_pool.close_all()
    deadline = time.monotonic() + 5
    while _app_clients() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _app_clients() == 0 and pg_pool.stats() == []
