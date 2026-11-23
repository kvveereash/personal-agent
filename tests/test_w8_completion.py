"""W8 completion (docs/w8-shared-infrastructure-plan.md §15), offline: on a SQLite file and, when PA_TEST_DATABASE_URL
is set, a fresh schema of the local test PostgreSQL.

- The G2 task store on the shared database takes its time from the database's clock: approval expiry and the hosted
  deadline agree on every worker, however their own clocks drift (shared_state.DatabaseClock).
- pa_usage_totals' cost and neurons are kept in full precision too, by an additive, idempotent migration that keeps
  every existing record and what older code reads.
- The contention benchmark (scripts/w8_contention_benchmark.py) runs and reports, with nothing refused or failed."""

from __future__ import annotations

import datetime
import importlib.util
import time as real_time
from contextlib import closing
from pathlib import Path

import pytest
from pgtest import fresh_schema, requires_postgres

from personal_agent import db, shared_state
from personal_agent.task_store import StepSpec, TaskLimits, TaskStore
from personal_agent.usage_controls import (Estimate, Price, ProviderLimits, UsageLedger, UsagePolicy, UserLimits)

BACKENDS = ["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])]
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=BACKENDS)
def database(request, tmp_path):
    if request.param == "sqlite":
        yield db.Database.sqlite(tmp_path / "shared.db")
        return
    with fresh_schema() as (url, schema):
        yield db.Database.postgres(url, schema=schema)


@pytest.fixture
def pg():
    if not __import__("os").environ.get("PA_TEST_DATABASE_URL"):
        pytest.skip("set PA_TEST_DATABASE_URL to a local test PostgreSQL database to run these")
    with fresh_schema() as (url, schema):
        yield db.Database.postgres(url, schema=schema)


class SkewedTime:
    """This process's clock, `skew` seconds off (the database's is not), as seen by shared_state."""

    def __init__(self, skew: float):
        self.skew = skew

    def time(self) -> float:
        return real_time.time() + self.skew

    def monotonic(self) -> float:
        return real_time.monotonic()


def db_now(database) -> float:
    with closing(database.connect()) as conn:
        return shared_state.database_now(conn)


def at(iso: str) -> float:
    return datetime.datetime.fromisoformat(iso).timestamp()


# --- the database clock ---

@pytest.mark.postgres
@requires_postgres
def test_the_database_clock_ignores_this_processs_clock(pg, monkeypatch):
    for skew in (600.0, -600.0):
        monkeypatch.setattr(shared_state, "time", SkewedTime(skew))
        clock = shared_state.DatabaseClock(pg)
        assert abs(clock().timestamp() - db_now(pg)) < 2.0


def test_on_sqlite_the_database_clock_is_this_machines_and_reads_nothing(tmp_path, monkeypatch):
    database = db.Database.sqlite(tmp_path / "shared.db")
    monkeypatch.setattr(database, "connect", lambda: (_ for _ in ()).throw(AssertionError("no query on SQLite")))
    clock = shared_state.DatabaseClock(database)
    assert abs(clock().timestamp() - real_time.time()) < 1.0 and clock.offset() == 0.0


@pytest.mark.postgres
@requires_postgres
def test_the_offset_is_measured_at_most_every_refresh_and_kept_through_a_failure(pg, monkeypatch):
    clock = shared_state.DatabaseClock(pg, refresh_s=3600)
    reads = []
    real_connect = pg.connect
    monkeypatch.setattr(pg, "connect", lambda: reads.append(1) or real_connect())
    for _ in range(20):
        clock()
    assert len(reads) == 1  # one read for twenty timestamps
    clock.refresh_s = 0
    monkeypatch.setattr(pg, "connect", lambda: (_ for _ in ()).throw(OSError("unreachable")))
    assert abs(clock().timestamp() - real_time.time()) < 5  # the last offset is kept
    fresh = shared_state.DatabaseClock(pg)
    with pytest.raises(OSError):
        fresh()  # no offset yet: refused, never a guess


@pytest.mark.postgres
@requires_postgres
def test_approval_expiry_and_the_deadline_agree_across_skewed_workers(pg, monkeypatch):
    """Worker A's clock runs 90 s fast, worker B's 90 s slow. A creates and approves; B decides expiry."""
    owner = "tenant-skew"
    monkeypatch.setattr(shared_state, "time", SkewedTime(90))
    a = TaskStore(owner=owner, database=pg, runner="a", clock=shared_state.DatabaseClock(pg))
    specs = [StepSpec("add a to-do", "tool.add_todo", {"title": "buy stamps"}, confirm="task")]  # needs approval
    task = a.submit(a.create_task("add a to-do", specs, TaskLimits(time_limit_s=600)).id)
    assert task.status == "awaiting_confirmation"
    now = db_now(pg)
    assert abs(at(task.deadline_at) - (now + 600)) < 3  # the deadline: 10 minutes by the database's clock
    task = a.approve(task.id, None, "person_ui", ttl_s=900)
    assert abs(at(task.approval_expires_at) - (now + 900)) < 3
    monkeypatch.setattr(shared_state, "time", SkewedTime(-90))
    b = TaskStore(owner=owner, database=pg, runner="b", clock=shared_state.DatabaseClock(pg))
    assert abs(at(b._now()) - db_now(pg)) < 2
    assert b.get_task(task.id).status == "ready"  # not lapsed early on the slow worker


def test_the_task_store_on_the_shared_database_uses_the_database_clock(database, tmp_path):
    assert isinstance(TaskStore(owner="o", database=database, runner="r")._clock, shared_state.DatabaseClock)
    private = TaskStore(db_path=tmp_path / "private-tasks.db", owner="o")  # the private app (no runner): as before
    assert not isinstance(private._clock, shared_state.DatabaseClock)


# --- cost and neurons precision ---

OLD_TOTALS = ("CREATE TABLE IF NOT EXISTS pa_usage_totals (day TEXT NOT NULL, scope TEXT NOT NULL, key TEXT NOT NULL, "
              "requests INTEGER NOT NULL DEFAULT 0, input_tokens INTEGER NOT NULL DEFAULT 0, "
              "output_tokens INTEGER NOT NULL DEFAULT 0, cost_usd REAL NOT NULL DEFAULT 0, neurons REAL NOT NULL "
              "DEFAULT 0, PRIMARY KEY (day, scope, key))")


def policy() -> UsagePolicy:
    return UsagePolicy(user=UserLimits(daily_requests=2_000, daily_input_tokens=2_000_000, daily_output_tokens=500_000,
                                       daily_cost_usd=10.0, max_concurrent=1, max_output_tokens=600),
                       providers={"groq": ProviderLimits(daily_requests=1_000, daily_tokens=200_000, max_concurrent=4)},
                       prices={("groq", "qwen/qwen3.8-27b"): Price(1.0, 2.0)}, daily_cost_usd=50.0, user_share=0.25)


def columns(database) -> set[str]:
    with closing(database.connect()) as conn:
        if database.dialect == "sqlite":
            return {r[1] for r in conn.execute("PRAGMA table_info(pa_usage_totals)").fetchall()}
        return {r[0] for r in conn.execute("SELECT column_name FROM information_schema.columns WHERE table_name = "
                                           "'pa_usage_totals' AND table_schema = ?", (database.schema,)).fetchall()}


def test_the_precision_migration_keeps_every_record_and_is_idempotent(database):
    day = "2026-11-23"
    with closing(database.connect()) as conn:  # a database as G3.4 left it, with a day's totals in it
        conn.begin_write()
        conn.execute(OLD_TOTALS)
        conn.execute("INSERT INTO pa_usage_totals (day, scope, key, requests, input_tokens, output_tokens, cost_usd, "
                     "neurons) VALUES (?, 'user', 'alice', 3, 900, 300, 0.125, 512)", (day,))
        conn.commit()
    ledger = UsageLedger(database, clock=lambda: datetime.datetime(2026, 11, 23, 9, tzinfo=datetime.timezone.utc)
                         .timestamp())
    with ledger._tx() as conn:
        assert ledger._totals(conn, day, "user", "alice").cost_usd == pytest.approx(0.125)
    assert {"cost_usd_dp", "neurons_dp"} <= columns(database)
    UsageLedger(database)._ensure_schema()  # a second process: nothing changes, nothing fails
    with ledger._tx() as conn:
        ledger._add(conn, day, "user", "alice", 1, Estimate(100, 50, 0.0001, 8))
    with closing(database.connect()) as conn:
        row = conn.execute("SELECT requests, cost_usd, neurons, cost_usd_dp, neurons_dp FROM pa_usage_totals "
                           "WHERE key = 'alice'").fetchone()
    assert row[0] == 4
    assert row[3] == pytest.approx(0.1251, abs=1e-12) and row[4] == pytest.approx(520, abs=1e-9)  # carried over
    assert row[1] == pytest.approx(0.1251, rel=1e-6) and row[2] == pytest.approx(520)  # older code reads these


def test_small_costs_add_up_exactly(database):
    ledger = UsageLedger(database, clock=lambda: datetime.datetime(2026, 11, 23, 9, tzinfo=datetime.timezone.utc)
                         .timestamp())
    day = "2026-11-23"
    with ledger._tx() as conn:
        ledger._add(conn, day, "app", "app", 0, Estimate(0, 0, 3.0, 40_000.0))  # a busy day so far
    for _ in range(400):
        with ledger._tx() as conn:
            ledger._add(conn, day, "app", "app", 1, Estimate(10, 5, 0.0000123, 0.37))
    with ledger._tx() as conn:
        totals = ledger._totals(conn, day, "app", "app")
    assert totals.cost_usd == pytest.approx(3.0 + 400 * 0.0000123, abs=1e-9)
    assert totals.neurons == pytest.approx(40_000 + 400 * 0.37, abs=1e-6)
    if database.dialect == "postgres":  # what the 4-byte column alone would have said
        with closing(database.connect()) as conn:
            old_cost, old_neurons = conn.execute("SELECT cost_usd, neurons FROM pa_usage_totals WHERE scope = 'app'"
                                                 ).fetchone()
        assert abs(old_cost - (3.0 + 400 * 0.0000123)) > 1e-6  # drifted
        assert abs(old_neurons - (40_000 + 400 * 0.37)) > 1e-3


def test_a_refused_or_released_call_still_never_goes_below_zero(database):
    ledger = UsageLedger(database, clock=lambda: datetime.datetime(2026, 11, 23, 9, tzinfo=datetime.timezone.utc)
                         .timestamp())
    with ledger._tx() as conn:
        ledger._add(conn, "2026-11-23", "user", "bob", 1, Estimate(10, 5, 0.001, 1.0))
        ledger._add(conn, "2026-11-23", "user", "bob", 1, Estimate(10, 5, 0.002, 2.0), sign=-1)
        totals = ledger._totals(conn, "2026-11-23", "user", "bob")
    assert totals.cost_usd == 0 and totals.neurons == 0 and totals.requests == 0


# --- contention ---

def _benchmark():
    spec = importlib.util.spec_from_file_location("w8_contention_benchmark",
                                                  ROOT / "scripts" / "w8_contention_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_contention_benchmark_runs_and_reports(database):
    result = _benchmark().measure(database, threads=12)
    assert result["errors"] == [] and result["refused"] == []
    steps = result["steps"]
    assert steps["total"]["n"] == 12 and all(steps[s]["n"] == 12 for s in ("usage_admit", "window_reserve"))
    assert all(steps[s]["p50"] <= steps[s]["p95"] <= steps[s]["max"] for s in steps)
    assert steps["total"]["p95"] < 30_000  # a sanity bound only; the numbers themselves go in the report


def test_percentiles():
    p = _benchmark().percentile
    assert p([1, 2, 3, 4], 0.5) == 2.5 and p([5], 0.95) == 5 and p([], 0.5) == 0.0
    assert p(list(range(1, 101)), 0.95) == pytest.approx(95.05)

