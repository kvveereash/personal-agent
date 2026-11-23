"""W8a: the shared limits in the database (shared_state.py; docs/w8-shared-infrastructure-plan.md §3.3-3.5).

On a SQLite file and, when PA_TEST_DATABASE_URL is set, on a fresh schema of the local test PostgreSQL (dropped
afterwards). Everything synthetic; no Neon, no Groq, no network beyond the local test database.

Checked:
- the daily message budget is exact under concurrent threads and separate processes;
- the token window is never over its limit at any instant, is shared by every worker (a 429 on one blocks all), keeps
  each model apart, makes the same decisions as the file version, and replaces a damaged row;
- concurrency slots never exceed the cap across threads and processes, lapse when not renewed, and are renewed while
  held;
- every one of them refuses when the database can't be used (fail closed);
- the database's clock decides the day and the window;
- the settings refuse unsafe combinations;
- the API and the Streamlit app both use them when told to, and on one database they share one daily budget:
  neither can get around the other's count."""

from __future__ import annotations

import datetime
import multiprocessing
import threading
import time
from pathlib import Path

import pytest
from pgtest import fresh_schema, requires_postgres

from personal_agent import budget
from personal_agent import db as pa_db
from personal_agent.budget import BudgetExhausted, TokenBudget
from personal_agent.demo.config import DemoConfigError, StorageConfig, load_shared_state
from personal_agent.demo.limits import LimitUnavailable
from personal_agent.shared_state import (DbTokenBudget, SharedConcurrency, SharedDailyLedger, database_now,
                                         transaction)

MODEL = "groq/test-model"
BACKENDS = ["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])]


@pytest.fixture(params=BACKENDS)
def shared(request, tmp_path):
    """(database, spec): a fresh shared database, and how a spawned process opens the same one."""
    if request.param == "sqlite":
        path = tmp_path / "shared.db"
        yield pa_db.Database.sqlite(path), {"kind": "sqlite", "path": str(path)}
        return
    with fresh_schema() as (url, schema):
        yield pa_db.Database.postgres(url, schema=schema), {"kind": "postgres", "url": url, "schema": schema}


class Clock:
    def __init__(self, at: float = 1_800_000_000.0):
        self.at = at

    def __call__(self) -> float:
        return self.at


def broken_database(tmp_path, kind: str) -> pa_db.Database:
    """A database that can't be used: a SQLite 'file' that is a folder, or a PostgreSQL port nothing listens on."""
    if kind == "sqlite":
        folder = tmp_path / "not-a-database"
        folder.mkdir()
        return pa_db.Database.sqlite(folder)
    return pa_db.Database.postgres("postgresql://pa_test@127.0.0.1:1/pa_test", schema="pa_test_nowhere")


def run_threads(n: int, target) -> None:
    threads = [threading.Thread(target=target) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)


# --- the daily message budget ---

def test_the_daily_budget_is_exact_under_concurrent_threads(shared):
    database, _spec = shared
    ledgers = [SharedDailyLedger(database, 137) for _ in range(4)]  # four "workers" in one process
    accepted = []

    def worker(i=iter(range(10_000))):
        ledger = ledgers[next(i) % 4]
        accepted.extend(1 for _ in range(50) if ledger.reserve())

    run_threads(8, worker)  # 400 attempts for 137 places
    assert len(accepted) == 137
    assert all(ledger.remaining() == 0 for ledger in ledgers)
    assert not ledgers[0].reserve()


def test_the_daily_budget_starts_again_on_the_next_utc_day(shared):
    database, _spec = shared
    clock = Clock(datetime.datetime(2026, 11, 20, 23, 59, 30, tzinfo=datetime.timezone.utc).timestamp())
    ledger = SharedDailyLedger(database, 2, clock=clock)
    assert ledger.reserve() and ledger.reserve() and not ledger.reserve()
    clock.at += 60  # past midnight UTC
    assert ledger.remaining() == 2 and ledger.reserve()


def test_the_day_comes_from_the_database_clock(shared):
    database, _spec = shared
    with transaction(database) as conn:
        now = database_now(conn)
    assert abs(now - time.time()) < 300  # the local test server's clock, not some other value
    ledger = SharedDailyLedger(database, 5)
    assert ledger.reserve()
    with transaction(database) as conn:
        day = conn.execute("SELECT day FROM pa_usage_totals WHERE scope = 'app_messages'").fetchone()[0]
    assert day == datetime.datetime.fromtimestamp(now, datetime.timezone.utc).date().isoformat()


@pytest.mark.parametrize("kind", ["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])])
def test_every_shared_limit_refuses_when_the_database_cant_be_used(tmp_path, kind):
    database = broken_database(tmp_path, kind)
    with pytest.raises(LimitUnavailable):
        SharedDailyLedger(database, 10).reserve()
    assert SharedDailyLedger(database, 10).remaining() is None
    with pytest.raises(LimitUnavailable):
        SharedConcurrency(database, 3).acquire()
    with pytest.raises(BudgetExhausted) as refused:
        DbTokenBudget(database, 5800, primary_model=MODEL).reserve(100)
    assert refused.value.reason == "unavailable" and "could not check" in str(refused.value)


# --- concurrency slots ---

def test_slots_never_exceed_the_cap_and_are_shared_by_every_worker(shared):
    database, _spec = shared
    workers = [SharedConcurrency(database, 5, holder=f"worker-{i}") for i in range(3)]
    got, peak, lock = [], [0], threading.Lock()
    go, done = threading.Barrier(32), threading.Event()

    def try_one(i=iter(range(1000))):
        slots = workers[next(i) % 3]
        go.wait(10)
        if slots.acquire():
            with lock:
                got.append(1)
                peak[0] = max(peak[0], workers[0].taken())
            done.wait(10)
            slots.release()

    threads = [threading.Thread(target=try_one) for _ in range(32)]
    for t in threads:
        t.start()
    time.sleep(1.0)
    assert len(got) == 5 and peak[0] <= 5 and workers[1].taken() == 5
    done.set()
    for t in threads:
        t.join(30)
    assert workers[2].taken() == 0 and workers[2].acquire()
    workers[2].release()


def test_a_slot_nobody_renews_lapses_after_its_lease(shared):
    database, _spec = shared
    clock = Clock()
    stopped = SharedConcurrency(database, 1, holder="dead-worker", lease_s=90, renew_s=3600, clock=clock)
    alive = SharedConcurrency(database, 1, holder="live-worker", lease_s=90, clock=clock)
    assert stopped.acquire()  # its process "dies": nothing renews it
    assert not alive.acquire()
    clock.at += 91
    assert alive.acquire()  # the dead worker's slot lapsed
    alive.release()


def test_a_held_slot_is_renewed_by_its_process(shared):
    database, _spec = shared
    holder = SharedConcurrency(database, 1, holder="busy-worker", lease_s=1.0, renew_s=0.2)
    other = SharedConcurrency(database, 1, holder="other-worker", lease_s=1.0, renew_s=0.2)
    assert holder.acquire()
    time.sleep(2.0)  # twice the lease: only the renewals keep it
    assert not other.acquire()
    holder.release()
    assert other.acquire()
    other.release()


# --- the per-minute token window ---

def test_the_window_is_never_over_its_limit_under_concurrent_workers(shared):
    database, _spec = shared
    windows = [DbTokenBudget(database, 5800, primary_model=MODEL) for _ in range(4)]
    accepted = []

    def worker(i=iter(range(1000))):
        window = windows[next(i) % 4]
        for _ in range(5):
            try:
                window.reserve(500)
                accepted.append(500)
            except BudgetExhausted:
                pass

    run_threads(8, worker)  # 40 attempts of 500 tokens for 5,800
    assert sum(accepted) == 5500 and windows[0].used() == 5500
    with pytest.raises(BudgetExhausted) as refused:
        windows[3].reserve(500)
    assert refused.value.wait_s is not None and refused.value.wait_s > 0


def test_a_429_on_one_worker_blocks_every_worker(shared):
    database, _spec = shared
    a, b = DbTokenBudget(database, 5800, primary_model=MODEL), DbTokenBudget(database, 5800, primary_model=MODEL)
    a.rate_limited(30)
    with pytest.raises(BudgetExhausted) as refused:
        b.reserve(10)
    assert 25 < refused.value.wait_s <= 31


def test_each_model_has_its_own_window(shared):
    database, _spec = shared
    window = DbTokenBudget(database, 1000, primary_model=MODEL)
    window.reserve(1000)
    other = window.for_model("groq/other-model")
    assert other is not window and other.reserve(1000)  # a separate window, as Groq counts each model apart
    assert window.for_model(MODEL) is window


def scenario(window: TokenBudget, clock: Clock) -> list:
    """A run of G0.3 operations; returns what each decided (accepted, or the wait it was refused with)."""
    out = []

    def attempt(tokens, **kw):
        try:
            out.append(("ok", window.admit(tokens, **kw)[0].tokens))
            return window
        except BudgetExhausted as exc:
            out.append(("refused", None if exc.wait_s is None else round(exc.wait_s, 3)))

    first, hold = window.admit(2000, hold=1500)
    out.append(("run", first.tokens, hold.tokens))
    attempt(2500)
    window.settle(first, 1200)
    clock.at += 20
    attempt(2500)
    window.release(hold)
    attempt(2500)
    window.groq_remaining(800, 30)
    attempt(900)
    clock.at += 61
    attempt(5800)
    attempt(6000)  # never fits
    window.rate_limited(None)
    attempt(10)
    clock.at += 61
    attempt(10)
    return out


def test_the_database_window_decides_exactly_as_the_file_did(shared, tmp_path):
    database, _spec = shared
    file_clock, db_clock = Clock(), Clock()
    from_file = scenario(TokenBudget(tmp_path / "tokens.json", 5800, now=file_clock, primary_model=MODEL,
                                     admission=True), file_clock)
    from_db = scenario(DbTokenBudget(database, 5800, now=db_clock, primary_model=MODEL, admission=True), db_clock)
    assert from_db == from_file
    assert ("refused", None) in from_db and any(r[0] == "ok" for r in from_db)


def test_a_damaged_window_refuses_for_one_window_then_is_replaced(shared):
    database, _spec = shared
    clock = Clock()
    window = DbTokenBudget(database, 5800, now=clock, primary_model=MODEL)
    window.reserve(10)
    with transaction(database) as conn:
        conn.execute("UPDATE pa_token_state SET state = ? WHERE model = ?", ("{not json", MODEL))
    with pytest.raises(BudgetExhausted):
        window.reserve(10)
    clock.at += 61  # the replacement (an empty window) was saved with the refusal, so it doesn't block for good
    assert window.reserve(10).tokens == 10


# --- separate processes (spawned: nothing shared but the database) ---

def test_separate_processes_share_one_daily_budget(shared):
    _database, spec = shared
    from w8_workers import reserve_messages

    manager = multiprocessing.get_context("spawn").Manager()
    try:
        start = manager.Event()
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(3) as pool:
            pending = [pool.apply_async(reserve_messages, (spec, 100, 60, start)) for _ in range(3)]
            time.sleep(1.5)
            start.set()
            counts = [p.get(120) for p in pending]
    finally:
        manager.shutdown()
    assert sum(counts) == 100  # 180 attempts in three processes, exactly the budget


def test_separate_processes_share_one_token_window(shared):
    _database, spec = shared
    from w8_workers import reserve_tokens

    manager = multiprocessing.get_context("spawn").Manager()
    try:
        start = manager.Event()
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(3) as pool:
            pending = [pool.apply_async(reserve_tokens, (spec, 5800, 500, 10, start)) for _ in range(3)]
            time.sleep(1.5)
            start.set()
            counts = [p.get(120) for p in pending]
    finally:
        manager.shutdown()
    assert sum(counts) == 11  # 11 × 500 = 5,500 of 5,800, whichever process asked


def test_separate_processes_share_one_concurrency_cap(shared):
    _database, spec = shared
    from w8_workers import hold_slots

    manager = multiprocessing.get_context("spawn").Manager()
    try:
        start, release = manager.Event(), manager.Event()
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(3) as pool:
            pending = [pool.apply_async(hold_slots, (spec, 4, 6, start, release)) for _ in range(3)]
            time.sleep(1.5)
            start.set()
            time.sleep(3.0)  # every process has tried every slot it wants
            release.set()
            counts = [p.get(120) for p in pending]
    finally:
        manager.shutdown()
    assert sum(counts) == 4  # 18 tries in three processes: never more than the cap at once


# --- the settings ---

DB = StorageConfig("database", path=Path("shared.db"))


def test_the_settings_refuse_unsafe_combinations():
    assert load_shared_state(StorageConfig(), False, env={}) == "local"
    assert load_shared_state(DB, True, env={"PA_SHARED_STATE": "database"}) == "database"
    assert load_shared_state(DB, True, "database", env={}) == "database"
    for storage, usage, env, words in (
            (StorageConfig(), True, {"PA_SHARED_STATE": "database"}, "database storage"),
            (DB, False, {"PA_SHARED_STATE": "database"}, "usage limits on"),  # decision D2
            (DB, True, {"WEB_CONCURRENCY": "2"}, "can't share limits kept in one process"),
            (DB, True, {"PA_SHARED_STATE": "redis"}, "must be one of"),
            (DB, True, {"WEB_CONCURRENCY": "two"}, "whole number")):
        with pytest.raises(DemoConfigError, match=words):
            load_shared_state(storage, usage, env=env)
    assert load_shared_state(DB, True, env={"WEB_CONCURRENCY": "3", "PA_SHARED_STATE": "database"}) == "database"


def test_the_api_shares_limits_through_postgresql_by_default(tmp_path):
    from test_api_w2 import env_for

    from personal_agent.api.config import ApiConfigError, load_config

    pg = {"PA_DATABASE_URL": "postgresql://pa_test@127.0.0.1/pa_test", "PA_DATABASE_PATH": None}
    assert load_config(env_for(tmp_path, **pg)).shared_state == "database"
    assert load_config(env_for(tmp_path)).shared_state == "local"  # one SQLite file: one machine
    with pytest.raises(ApiConfigError, match="usage limits on"):
        load_config(env_for(tmp_path, **pg, PA_USAGE_CONTROLS=None))
    with pytest.raises(ApiConfigError, match="can't share limits"):
        load_config(env_for(tmp_path, WEB_CONCURRENCY="2"))


# --- both apps, one database ---

@pytest.fixture()
def api_world(tmp_path, monkeypatch):
    """Two API "workers" (two app instances, each with its own chat hub and process-like state) on one database, with
    the shared limits in it and a daily budget of one message."""
    from fastapi.testclient import TestClient
    from test_api_w2 import FakeIdentity, claims, env_for
    from test_api_w4 import Model, build  # noqa: F401

    from personal_agent.api import create_app

    import litellm

    fake = Model()
    monkeypatch.setattr(litellm, "completion", fake)
    cfg, identity, first = build(tmp_path, monkeypatch, PA_SHARED_STATE="database", PA_DEMO_DAILY_BUDGET="1")
    second = TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)
    yield cfg, identity, first, second, fake, claims
    for client in (first, second):
        client.app.state.chat_hub.close()
    budget.disable()


def test_two_api_workers_share_one_daily_budget_and_window(api_world):
    from test_api_w4 import done, groq_stream, send

    cfg, identity, first, second, model, claims = api_world
    assert cfg.shared_state == "database"
    identity.current = claims("alice")
    model.script.append(groq_stream(["A short joke."]))
    assert done(send(first, "tell me a short joke"))["kind"] == "answer"
    assert isinstance(budget.active(), DbTokenBudget)
    identity.current = claims("bob")
    reply = done(send(second, "tell me another joke"))  # the other worker: the day's one message is used
    assert "daily" in reply["text"].lower() or "today" in reply["text"].lower()
    assert len(model.sent) == 1
    hub_a, hub_b = first.app.state.chat_hub, second.app.state.chat_hub
    assert isinstance(hub_a.ledger, SharedDailyLedger) and hub_a.ledger.remaining() == hub_b.ledger.remaining() == 0


def test_two_api_workers_share_one_concurrency_cap(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from test_api_w2 import claims
    from test_api_w4 import Model, build, done, send

    import litellm

    from personal_agent.api import create_app

    monkeypatch.setattr(litellm, "completion", Model())
    cfg, identity, first = build(tmp_path, monkeypatch, PA_SHARED_STATE="database", PA_DEMO_MAX_CONCURRENT="2")
    second = TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)
    try:
        hub_a = first.app.state.chat_hub
        assert hub_a.concurrency.acquire() and hub_a.concurrency.acquire()  # worker A is answering two messages
        identity.current = claims("bob")
        reply = done(send(second, "tell me a short joke"))
        assert reply["kind"] == "error" and "busy" in reply["text"]
        hub_a.concurrency.release()
        hub_a.concurrency.release()
    finally:
        first.app.state.chat_hub.close()
        second.app.state.chat_hub.close()
        budget.disable()


def test_streamlit_and_the_api_on_one_database_share_one_daily_budget(page, env, db, database_mode, usage_on,
                                                                      monkeypatch, tmp_path):
    """The Streamlit page uses the day's one message; the API, on the same database, can't send another."""
    from fastapi.testclient import TestClient
    from test_api_w2 import FakeIdentity, claims, env_for
    from test_api_w4 import done, send

    from personal_agent.api import create_app
    from personal_agent.api.config import load_config
    from personal_agent.demo.config import DEMO_KEY_ENV

    monkeypatch.setenv("PA_SHARED_STATE", "database")
    monkeypatch.setenv("PA_DEMO_DAILY_BUDGET", "1")
    alice = sign_in(database_mode, page, "alice-123")
    say(alice, "tell me a short joke")
    sent = len(env["sent"])
    assert sent >= 1 and isinstance(budget.active(), DbTokenBudget)
    with transaction(db_of(db)) as conn:
        assert conn.execute("SELECT requests FROM pa_usage_totals WHERE scope = 'app_messages'").fetchone()[0] == 1

    import os
    api_env = env_for(tmp_path, PA_DATABASE_PATH=str(db), PA_SHARED_STATE="database", PA_DEMO_DAILY_BUDGET="1",
                      PA_DEMO_ROOT=os.environ["PA_DEMO_ROOT"])
    monkeypatch.setenv(DEMO_KEY_ENV, api_env[DEMO_KEY_ENV])
    identity = FakeIdentity()
    client = TestClient(create_app(load_config(api_env), identity=identity), raise_server_exceptions=False)
    try:
        identity.current = claims("bob")
        reply = done(send(client, "tell me a short joke"))
        assert "daily" in reply["text"].lower() or "today" in reply["text"].lower()
        assert len(env["sent"]) == sent  # nothing more reached the model
    finally:
        client.app.state.chat_hub.close()
        budget.disable()


def db_of(path) -> pa_db.Database:
    return pa_db.Database.sqlite(Path(path))


# the Streamlit page's fixtures (test_g35_app's), imported for the last test
from test_demo import env, page  # noqa: E402,F401
from test_g35_app import database_mode, say, sign_in, usage_on  # noqa: E402,F401
from test_storage_integration import db  # noqa: E402,F401,F811
