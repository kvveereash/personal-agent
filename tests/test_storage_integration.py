"""G3.3 integration: signed-in people's chat, memory, notes, to-dos, settings and tasks through the real hosted chat
session and page, on the shared database (one SQLite file here; PostgreSQL goes through the same SqlStore). Two
synthetic people, Alice and Bob; every test tries to reach the other's data. Messages use the code routes (no model
call), and Groq is the demo tests' fake. The folder mode stays exactly as before (test_demo.py)."""

from __future__ import annotations

import datetime
import sqlite3

import pytest
from test_auth import GOOGLE, claims
from test_demo import env, page  # noqa: F401  (fixtures: the demo's key, root and fake Groq; the page runner)

from personal_agent import auth
from personal_agent.demo.config import DemoLimits, load_storage
from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
from personal_agent.demo.session import DemoChatSession
from personal_agent.sql_store import SqlStore, sqlite_connector
from personal_agent.task_service import TaskService, conditions_for, services_for
from personal_agent.task_store import TaskNotFound
from personal_agent.tenancy import Tenant
from personal_agent.tenant_storage import NO_FILE_BACKUPS, storage_for
from personal_agent.ui import auth_gate

ALICE, BOB = Tenant.from_claims(GOOGLE, "alice-123"), Tenant.from_claims(GOOGLE, "bob-456")


@pytest.fixture
def db(env):
    return env["root"] / "shared.db"


def session_for(env, db, tenant, answers=None):
    """The hosted chat session a signed-in person gets in database mode."""
    answers = answers if answers is not None else []
    logs = env["root"] / "tenant-logs" / tenant.id
    logs.mkdir(parents=True, exist_ok=True)
    limits = DemoLimits()
    s = DemoChatSession(logs, lambda q: (answers.pop(0) if answers else False), lambda _t: None, limits,
                        SessionQuota(limits.max_messages_per_session),
                        DailyLedger(env["root"] / "usage.json", limits.daily_budget), Concurrency(limits.max_concurrent),
                        storage=storage_for(SqlStore(sqlite_connector(db), tenant)))
    s.keep_warm = lambda provider: False
    s.tenant_tasks = SqlStore(sqlite_connector(db), tenant).tasks()  # what DemoProfile.tenant_tasks hands the view
    return s


def rows(db, sql, params=()):
    with sqlite3.connect(db) as conn:
        return conn.execute(sql, params).fetchall()


# --- the chat session on the shared database ---

def test_to_dos_are_stored_per_person_in_the_database(env, db):
    alice, bob = session_for(env, db, ALICE), session_for(env, db, BOB)
    assert alice.reply("add a to-do called renew passport").text.startswith("Added #1")
    assert bob.reply("add a to-do called fix the bike").text.startswith("Added #1")  # Bob's own numbering
    assert "renew passport" in alice.reply("show my to-dos").text
    shown = bob.reply("show my to-dos").text
    assert "fix the bike" in shown and "renew passport" not in shown
    owners = {t for (t,) in rows(db, "SELECT tenant_id FROM pa_todos")}
    assert owners == {ALICE.id, BOB.id}  # both in the shared database, nowhere else
    assert not (env["root"] / "tenant-logs" / ALICE.id / "todos.db").exists()


def test_memory_is_saved_retrieved_searched_and_forgotten_per_person(env, db):
    alice, bob = session_for(env, db, ALICE), session_for(env, db, BOB)
    assert alice.reply("remember that my dentist is Dr Kahale").text.startswith("Remembered #1")
    [saved] = alice.service.list()
    assert "dentist is Dr Kahale" in saved.content
    assert [f.content for f in alice.service.search("dentist")]  # found by Alice's own search
    assert bob.service.list() == [] and bob.service.search("dentist") == []  # never by Bob's
    assert bob.service.grounded_facts("who is my dentist") == []
    fact = alice.service.list()[0]
    alice.service.forget(fact.id)
    assert alice.service.list() == [] and alice.service.search("dentist") == []
    assert rows(db, "SELECT status FROM pa_facts WHERE tenant_id = ?", (ALICE.id,)) == [("deleted",)]


def test_notes_are_private(env, db):
    alice, bob = session_for(env, db, ALICE), session_for(env, db, BOB)
    alice.notes.create("trip ideas", "a lakeside cabin")
    assert "trip-ideas" in alice.reply("list my notes").text
    assert "lakeside cabin" in alice.reply("read note trip ideas").text
    assert "trip-ideas" not in bob.reply("list my notes").text
    assert "lakeside cabin" not in bob.reply("read note trip ideas").text


def test_chat_history_is_private(env, db):
    alice, bob = session_for(env, db, ALICE), session_for(env, db, BOB)
    alice.reply("add a to-do called call the bank")
    assert any("call the bank" in t.content for t in alice.service.recent_turns(10))
    assert bob.service.recent_turns(10) == []
    assert rows(db, "SELECT count(*) FROM pa_turns WHERE tenant_id = ?", (BOB.id,)) == [(0,)]


def test_settings_are_private(env, db):
    alice_store, bob_store = SqlStore(sqlite_connector(db), ALICE), SqlStore(sqlite_connector(db), BOB)
    alice_store.update_settings(model_preference="qwen/qwen3.8-27b")
    assert bob_store.get_settings() == {} and alice_store.get_settings()["model_preference"] == "qwen/qwen3.8-27b"


def test_file_backup_commands_say_the_database_keeps_backups(env, db):
    alice = session_for(env, db, ALICE)
    for command in ("memory backup", "memory backups"):
        assert alice.reply(command).text == NO_FILE_BACKUPS


def test_the_answer_checks_still_see_what_a_request_changed(env, db):
    alice = session_for(env, db, ALICE)
    before = alice.todos.changes
    alice.reply("add a to-do called water the plants")
    assert alice.todos.changes == before + 1  # what the unbacked-claim checks compare
    assert alice._data_state().notes == ()
    alice.notes.create("plan", "text")
    assert alice._data_state().notes == (("plan", 4),)


# --- tasks: the G2 engine on the person's tenant store ---

def _task_service(session, owner):
    return TaskService(session.workspace, owner, "hosted", conditions_for(session), lambda: services_for(session),
                       False, store=session.tenant_tasks)


def test_tasks_run_on_the_persons_store_and_nobody_elses(env, db):
    alice, bob = session_for(env, db, ALICE), session_for(env, db, BOB)
    a_svc, b_svc = _task_service(alice, ALICE.id), _task_service(bob, BOB.id)
    from personal_agent.task_validation import ProposedStep, validate
    plan = validate([ProposedStep("a", "tool.add_todo", {"title": "buy stamps"}),
                     ProposedStep("b", "tool.add_todo", {"title": "post the letter"})],
                    a_svc.context("Add two things"))
    assert plan.ok, plan.errors
    task = a_svc.store.submit(a_svc.store.create_task("Add two things", plan.step_specs(), a_svc.limits).id)
    if task.status == "awaiting_confirmation":
        a_svc.approve(task.id, a_svc.view(task.id).preview.fingerprint)
    a_svc.run(task.id)
    final = a_svc.store.get_task(task.id)
    assert (final.status, final.verification) == ("completed", "verified")
    assert [t.title for t in alice.todos.list()] == ["buy stamps", "post the letter"]  # in Alice's database rows
    assert bob.todos.list() == [] and b_svc.tasks() == []
    for action in (lambda: b_svc.view(task.id), lambda: b_svc.run(task.id), lambda: b_svc.cancel(task.id),
                   lambda: b_svc.delete(task.id)):
        with pytest.raises(TaskNotFound):
            action()
    assert rows(db, "SELECT owner FROM tasks") == [(ALICE.id,)]  # the task is in the shared database


# --- the hosted page in database mode, with sign-in ---

@pytest.fixture
def database_mode(monkeypatch, env, db):
    monkeypatch.setenv("PA_STORAGE", "database")
    monkeypatch.setenv("PA_DATABASE_PATH", str(db))
    monkeypatch.setenv("PA_AUTH_MODE", "oidc")
    monkeypatch.setenv("PA_AUTH_ISSUERS", GOOGLE)
    monkeypatch.setattr(auth_gate, "readiness_problems", lambda secrets=None: [])
    current = {"claims": {"is_logged_in": False}}
    monkeypatch.setattr(auth_gate, "read_claims", lambda: current["claims"])
    monkeypatch.setattr(auth_gate.st, "logout", lambda: None)
    fresh = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)
    current["sign_in"] = lambda sub: current.update(claims=claims(sub, issued=fresh))
    return current


def _wait(at):
    import threading
    worker = at.session_state["worker"]
    assert worker.ready.wait(30)
    done = threading.Event()
    while worker.busy and not done.wait(0.05):
        pass
    at.run()


def test_the_page_gives_each_person_their_database_store(page, env, db, database_mode):
    database_mode["sign_in"]("alice-123")
    alice = page()
    _wait(alice)
    alice.chat_input[0].set_value("add a to-do called renew passport").run()
    _wait(alice)
    database_mode["sign_in"]("bob-456")
    bob = page()
    _wait(bob)
    bob.chat_input[0].set_value("show my to-dos").run()
    _wait(bob)
    assert alice.session_state["tenant_store"].tenant == ALICE and bob.session_state["tenant_store"].tenant == BOB
    assert rows(db, "SELECT tenant_id, title FROM pa_todos") == [(ALICE.id, "renew passport")]
    assert not any("renew passport" in m.value for m in bob.markdown)
    log_folder = alice.session_state["sandbox"]
    assert log_folder.parent.name == "tenant-logs" and not (log_folder / "todos.db").exists()


def test_signing_out_drops_the_database_store_from_the_tab(page, env, db, database_mode):
    database_mode["sign_in"]("alice-123")
    at = page()
    assert "tenant_store" in at.session_state
    database_mode["claims"] = {"is_logged_in": False}
    at.run()
    assert "tenant_store" not in at.session_state and auth.TENANT_KEY not in at.session_state


def test_database_mode_needs_sign_in(page, env, db, monkeypatch):
    monkeypatch.setenv("PA_STORAGE", "database")
    monkeypatch.setenv("PA_DATABASE_PATH", str(db))
    monkeypatch.delenv("PA_AUTH_MODE", raising=False)
    at = page()
    assert any("needs sign-in" in e.value for e in at.error) and not at.chat_input
    assert not db.exists()  # nothing was opened


def test_an_unusable_database_stops_the_app_without_falling_back(page, env, database_mode, monkeypatch, tmp_path):
    bad = tmp_path / "not-a-db.sqlite"
    bad.write_text("this is not a database", encoding="utf-8")
    monkeypatch.setenv("PA_DATABASE_PATH", str(bad))
    database_mode["sign_in"]("alice-123")
    at = page()
    # W8f: the session check (in the same database) is the first thing that reads it, so it stops there
    assert any("can't be opened" in e.value or "can't be checked" in e.value for e in at.error) and not at.chat_input
    assert "sandbox" not in at.session_state  # no folder fallback


@pytest.mark.parametrize("env_vars,error", [
    ({"PA_STORAGE": "cloud"}, "PA_STORAGE"),
    ({"PA_STORAGE": "database", "PA_DATABASE_URL": "mysql://x"}, "postgresql://"),
])
def test_storage_settings_are_checked(env_vars, error, tmp_path):
    from personal_agent.demo.config import DemoConfigError
    with pytest.raises(DemoConfigError, match=error):
        load_storage(tmp_path, env_vars)


def test_a_database_url_is_never_shown(tmp_path):
    from personal_agent.demo.config import DemoConfigError
    with pytest.raises(DemoConfigError) as err:
        load_storage(tmp_path, {"PA_STORAGE": "database", "PA_DATABASE_URL": "mysql://u:s3cret-pw@h/db"})
    assert "s3cret" not in str(err.value)


def test_the_tasks_view_uses_the_signed_in_persons_tenant_tasks(page, env, db, database_mode):
    database_mode["sign_in"]("alice-123")
    at = page()
    _wait(at)
    from personal_agent.demo.app import DemoProfile
    service = DemoProfile().task_service(at.session_state)
    assert service is not None and service.store.owner == ALICE.id
    assert service.store.database.path == db  # the shared database, not a folder's tasks.db
