"""G3.6: the multi-user hosted app on a real PostgreSQL server (docs/g3.6-staging-verification.md).

The same flows as the G3.5 acceptance tests, but with the app configured exactly as a staging deployment would be
(PA_STORAGE=database, PA_DATABASE_URL=postgresql://...), on a real PostgreSQL server. They run only with
PA_TEST_DATABASE_URL, which must be a LOCAL test database (tests/pgtest.py refuses anything else); each test gets a
fresh schema, dropped afterwards. Sign-in is faked at the verified-claims boundary only, one identity per tab, and the
model is a fake: nothing leaves this computer and nothing is paid.
"""

from __future__ import annotations

import io
import zipfile
from types import SimpleNamespace

import pytest
from pgtest import fresh_schema, requires_postgres
from test_auth import GOOGLE
from test_demo import env, page  # noqa: F401  (fixtures: the demo's key, root and fake Groq; the page runner)
from test_g35_app import CLAIMS_KEY, _metrics, open_view, say, shown, sign_in, sign_out
from test_storage_integration import ALICE, BOB, _wait

from personal_agent.demo.export import export_tenant
from personal_agent.sql_store import SqlStore, postgres_connector
from personal_agent.task_store import TaskNotFound

pytestmark = requires_postgres

USAGE_ON = {"PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3", "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6"}


class Crash(BaseException):
    """The app stopping mid-step."""


@pytest.fixture
def pg(monkeypatch, env):
    """The hosted app on a fresh schema of the local test PostgreSQL, configured through PA_DATABASE_URL only."""
    import psycopg
    import streamlit as st

    from personal_agent.ui import auth_gate

    schema = fresh_schema()
    url, name = schema.__enter__()
    try:
        app_url = f"{url}?options=-csearch_path%3D{name}"  # the URL alone says where: as a deployment's secret would
        monkeypatch.setenv("PA_STORAGE", "database")
        monkeypatch.setenv("PA_DATABASE_URL", app_url)
        monkeypatch.delenv("PA_DATABASE_PATH", raising=False)
        monkeypatch.setenv("PA_AUTH_MODE", "oidc")
        monkeypatch.setenv("PA_AUTH_ISSUERS", GOOGLE)
        monkeypatch.setattr(auth_gate, "readiness_problems", lambda secrets=None: [])
        monkeypatch.setattr(auth_gate, "read_claims",
                            lambda: dict(st.session_state.get(CLAIMS_KEY) or {"is_logged_in": False}))
        monkeypatch.setattr(auth_gate.st, "logout", lambda: st.session_state.pop(CLAIMS_KEY, None))

        def rows(sql, params=()):
            with psycopg.connect(url, autocommit=True, options=f"-c search_path={name}") as conn:
                return [tuple(r) for r in conn.execute(sql, params).fetchall()]

        yield SimpleNamespace(url=app_url, rows=rows, store=lambda tenant: SqlStore(postgres_connector(app_url), tenant))
    finally:
        schema.__exit__(None, None, None)


def test_two_people_sign_in_and_chat_at_once_on_postgres(page, env, pg):
    alice = sign_in(None, page, "alice-123")
    bob = sign_in(None, page, "bob-456")
    alice.chat_input[0].set_value("add a to-do called renew passport").run()
    bob.chat_input[0].set_value("add a to-do called fix the bike").run()
    _wait(alice)
    _wait(bob)
    assert sorted(pg.rows("SELECT tenant_id, title FROM pa_todos")) == sorted([(ALICE.id, "renew passport"),
                                                                               (BOB.id, "fix the bike")])
    assert not shown(alice, "fix the bike") and not shown(bob, "renew passport")
    assert pg.rows("SELECT count(*) FROM pa_turns WHERE tenant_id = %s", (BOB.id,))[0][0] > 0
    assert all("renew passport" not in c for (c,) in pg.rows("SELECT content FROM pa_turns WHERE tenant_id = %s",
                                                             (BOB.id,)))


def test_memories_and_notes_stay_separate_on_postgres(page, env, pg):
    alice = sign_in(None, page, "alice-123")
    bob = sign_in(None, page, "bob-456")
    say(alice, "remember that my locker code is 4471")
    say(bob, "remember that I take the 8:15 train")
    pg.store(ALICE).create_note("trip", "a lakeside cabin")
    open_view(alice, "memory")
    open_view(bob, "memory")
    assert shown(alice, "locker code") and not shown(alice, "8:15 train")
    assert shown(bob, "8:15 train") and not shown(bob, "locker code")
    assert pg.store(BOB).list_notes() == [] and pg.store(ALICE).list_notes() == ["trip"]
    archive = zipfile.ZipFile(io.BytesIO(export_tenant(pg.store(BOB))))
    everything = " ".join(archive.read(n).decode("utf-8") for n in archive.namelist())
    assert "8:15 train" in everything and "locker code" not in everything and "lakeside" not in everything


def test_a_task_runs_recovers_and_stays_its_owners_on_postgres(env, pg):
    """The G2 engine on PostgreSQL: a task cut off mid-step is recovered from the stores (nothing repeated) and
    finishes verified; the other person can't see, run, cancel or delete it."""
    from personal_agent.demo.config import DemoLimits
    from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
    from personal_agent.demo.session import DemoChatSession
    from personal_agent.task_service import TaskService, conditions_for, services_for
    from personal_agent.task_validation import ProposedStep, validate
    from personal_agent.tenant_storage import storage_for

    def session_of(tenant):  # the hosted chat session a signed-in person gets, on this PostgreSQL
        logs = env["root"] / "tenant-logs" / tenant.id
        logs.mkdir(parents=True, exist_ok=True)
        limits = DemoLimits()
        store = pg.store(tenant)
        s = DemoChatSession(logs, lambda q: False, lambda _t: None, limits, SessionQuota(20),
                            DailyLedger(env["root"] / "usage.json", 50), Concurrency(2), storage=storage_for(store))
        s.keep_warm = lambda provider: False
        return s, store

    def service(session, store):
        return TaskService(session.workspace, store.tenant.id, "hosted", conditions_for(session),
                           lambda: services_for(session), False, store=store.tasks())

    alice, alice_store = session_of(ALICE)
    svc = service(alice, alice_store)
    plan = validate([ProposedStep("a", "tool.add_todo", {"title": "buy stamps"}),
                     ProposedStep("b", "tool.add_todo", {"title": "post the letter"})],
                    svc.context("Add two things"))
    assert plan.ok, plan.errors
    task = svc.store.submit(svc.store.create_task("Add two things", plan.step_specs(), svc.limits).id)
    if task.status == "awaiting_confirmation":
        svc.approve(task.id, svc.view(task.id).preview.fingerprint)
    real_add, adds = alice.todos.add, []

    def crashing_add(title):
        todo = real_add(title)
        adds.append(title)
        if len(adds) == 2:
            raise Crash()  # the app stops after the second write, before the step is marked done
        return todo

    alice.todos.add = crashing_add
    with pytest.raises(Crash):
        svc.run(task.id)
    assert len(svc.store.running_steps()) == 1
    bob, bob_store = session_of(BOB)
    bob_svc = service(bob, bob_store)
    assert bob_svc.recover() == [] and bob_svc.store.running_steps() == []
    for action in (lambda: bob_svc.view(task.id), lambda: bob_svc.run(task.id), lambda: bob_svc.cancel(task.id),
                   lambda: bob_svc.delete(task.id)):
        with pytest.raises(TaskNotFound):
            action()
    restarted, restarted_store = session_of(ALICE)  # a restart: a new session and service, the same database
    again = service(restarted, restarted_store)
    assert [i.verdict for i in again.recover()] == ["applied"]  # found done from the store: not run twice
    again.run(task.id)
    final = again.store.get_task(task.id)
    assert (final.status, final.verification) == ("completed", "verified")
    assert sorted(t for (t,) in pg.rows("SELECT title FROM pa_todos WHERE tenant_id = %s", (ALICE.id,))) == [
        "buy stamps", "post the letter"]  # each once
    assert pg.rows("SELECT owner FROM tasks") == [(ALICE.id,)]


def test_usage_counters_and_limits_are_per_person_on_postgres(page, env, pg, monkeypatch):
    for name, value in USAGE_ON.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PA_USAGE_USER_DAILY_REQUESTS", "1")
    alice = sign_in(None, page, "alice-123")
    say(alice, "tell me a short joke")
    sent = len(env["sent"])
    say(alice, "tell me another joke")
    assert len(env["sent"]) == sent and any("daily limit" in e.value for e in alice.error)
    bob = sign_in(None, page, "bob-456")
    open_view(bob, "usage")
    assert _metrics(bob)["Model requests"] == "0"
    bob.button(key="usage_back").click().run()  # back to the chat
    say(bob, "tell me a short joke")
    assert len(env["sent"]) > sent
    open_view(alice, "usage")
    assert _metrics(alice)["Model requests"] == "1"
    assert {t for (t,) in pg.rows("SELECT key FROM pa_usage_totals WHERE scope = 'user'")} == {ALICE.id, BOB.id}


def test_sign_out_and_account_deletion_on_postgres(page, env, pg):
    alice = sign_in(None, page, "alice-123")
    bob = sign_in(None, page, "bob-456")
    say(alice, "remember that my locker code is 4471")
    say(bob, "remember that I take the 8:15 train")
    open_view(bob, "memory")
    sign_out(bob)
    assert not shown(bob, "8:15 train") and "tenant_store" not in bob.session_state
    open_view(alice, "account")
    alice.text_input(key="account_delete_word").set_value("DELETE").run()
    alice.button(key="account_delete").click().run()
    for table in ("pa_facts", "pa_turns", "pa_todos", "pa_notes", "pa_settings", "pa_usage"):
        assert pg.rows(f"SELECT count(*) FROM {table} WHERE tenant_id = %s", (ALICE.id,)) == [(0,)], table
    assert pg.rows("SELECT count(*) FROM tasks WHERE owner = %s", (ALICE.id,)) == [(0,)]
    assert pg.rows("SELECT count(*) FROM pa_facts WHERE tenant_id = %s", (BOB.id,)) == [(1,)]


def test_a_guessed_id_reaches_nothing_on_postgres(env, pg):
    alice, bob = pg.store(ALICE), pg.store(BOB)
    fact, _new = alice.add_fact("my dentist is Dr Kahale")
    todo = alice.add_todo("renew passport")
    from personal_agent.memory import MemoryStoreError
    with pytest.raises(MemoryStoreError):
        bob.get_fact(fact.id)
    with pytest.raises(Exception):
        bob.get_todo(todo.id)
    with pytest.raises(MemoryStoreError):
        bob.forget_fact(fact.id)
    assert alice.get_fact(fact.id).status == "active"
