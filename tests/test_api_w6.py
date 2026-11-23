"""W6: the account through the API (api/account.py), offline.

Two synthetic people, Alice and Bob, on one shared database: SQLite, and a fresh schema in the local test PostgreSQL
when PA_TEST_DATABASE_URL is set (W5's `world`, dropped afterwards). The hosted engine's own account logic runs:
`export_tenant`, `clear_history`, `SqlStore.delete_account` (one transaction) and the usage ledger's `forget_user`.
Only the model is fake. The session tests sign in through W3's real OIDC flow (a fake Google), so the cookie, its
sign-out and its replay are the real ones.

Checked: sign-in on every account route; the summary and the export hold only the person's own data; the sessions
view says what the server can and can't do; the typed confirmation; chat-history deletion keeps everything else;
account deletion removes everything of that person and nothing of anyone else's; a failure mid-deletion rolls back
whole; work in progress blocks deletion; sign-out and deletion end the session (a copied cookie stops working);
repeated deletion; database and export failures say nothing internal and log no private content."""

from __future__ import annotations

import datetime
import io
import json
import logging
import threading
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_api_w2 import FAKE_KEY, PEOPLE, claims, seed, tenant
from test_api_w4 import as_, done, groq_stream, model, run_in_thread, send  # noqa: F401
from test_api_w5 import MODEL_PLAN, PLAN_TEXT, approve, create, store, wait_run, world  # noqa: F401

from personal_agent import sql_store
from personal_agent.api import account as api_account
from personal_agent.api.deps import usage_ledger

DELETE = {"confirm": "DELETE"}
ROUTES = [("GET", "/api/account", None), ("GET", "/api/account/export", None), ("GET", "/api/account/sessions", None),
          ("DELETE", "/api/account/chats", DELETE), ("DELETE", "/api/account", DELETE)]


def everything(cfg, who) -> dict:
    """Every kind of row kept under one person, counted through their own store."""
    s = store(cfg, who)
    today = datetime.datetime.now(datetime.timezone.utc).date()
    return {"todos": len(s.list_todos(include_done=True)), "notes": len(s.list_notes()), "facts": s.count_facts(),
            "turns": s.count_turns(), "settings": len(s.get_settings()), "usage": len(s.usage(today)),
            "tasks": len(s.tasks().list_tasks())}


@pytest.fixture()
def people(world):
    """Alice and Bob with data of every kind: to-dos, a note, facts, history, a setting, a task and a usage record."""
    cfg, _identity, client, model = world
    for who in PEOPLE:
        s = store(cfg, who)
        seed(s, who)
        s.update_settings(display_name=f"{who} at home")
        create(as_(world, who), f"plan my day: {who} reads for 1 hour")
        model.script.append(groq_stream([f"A joke for {who}."]))
        send(as_(world, who), "tell me a short joke")  # one model call each: a usage record and ledger totals
    return world


def delete_account(client, body=DELETE, **kw):
    return client.request("DELETE", "/api/account", json=body, **kw)


def delete_chats(client, body=DELETE, **kw):
    return client.request("DELETE", "/api/account/chats", json=body, **kw)


# --- sign-in and the requests themselves ---

@pytest.mark.parametrize("method,path,body", ROUTES)
def test_every_account_route_needs_a_signed_in_person(world, method, path, body):
    r = as_(world, None).request(method, path, json=body)
    assert r.status_code == 401 and r.json()["error"]["code"] == "not_signed_in"


def test_signing_out_always_succeeds(world):
    assert as_(world, None).post("/api/account/logout").status_code == 204  # not signed in: nothing to end
    assert as_(world, "alice").post("/api/account/logout").status_code == 204
    assert as_(world, "alice").post("/api/account/logout").status_code == 204  # twice is fine


def test_destructive_routes_need_the_typed_confirmation(people):
    cfg = people[0]
    client = as_(people, "alice")
    before = everything(cfg, "alice")
    for body in ({}, {"confirm": "delete"}, {"confirm": "yes"}, {"confirm": " DELETE"}, {"confirm": True},
                 {"confirm": "DELETE", "tenant_id": tenant("bob").id}, {"confirm": "DELETE", "user": "bob"}):
        for send_ in (delete_account, delete_chats):
            r = send_(client, body)
            assert r.status_code == 422, (body, r.text)
            assert r.json()["error"]["code"] in ("confirmation_required", "invalid_request")
    assert client.request("DELETE", "/api/account").status_code == 422  # no body at all
    assert everything(cfg, "alice") == before


# --- what the person sees ---

def test_the_summary_counts_only_the_persons_own_rows(people):
    body = as_(people, "alice").get("/api/account").json()
    assert body["display_name"] == "Alice Test" and body["email"] == "alice@example.test"
    assert body["storage"] == {"memory_facts": 2, "history_messages": 4, "todos_open": 1, "todos_done": 1,
                               "notes": 1, "tasks": 1, "tasks_open": 1}
    assert body["memory_facts"] == 2 and body["history_messages"] == 4  # W2's fields, unchanged
    text = json.dumps(body)
    assert "Bob" not in text and "bob" not in text and tenant("alice").id not in text


def test_the_export_holds_the_persons_own_data_only(people):
    r = as_(people, "alice").get("/api/account/export")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert r.headers["content-disposition"] == 'attachment; filename="personal-agent-my-data.zip"'
    assert r.headers["cache-control"] == "no-store"
    archive = zipfile.ZipFile(io.BytesIO(r.content))
    assert sorted(archive.namelist()) == ["README.txt", "history.json", "memory.json", "notes/alice-plans.md",
                                          "settings.json", "todos.json", "usage.json"]
    todos = json.loads(archive.read("todos.json"))
    assert [t["title"] for t in todos] == ["alice buys milk", "alice files taxes"]
    assert "alice's private plan" in archive.read("notes/alice-plans.md").decode()
    assert len(json.loads(archive.read("usage.json"))) == 1
    contents = b"".join(archive.read(n) for n in archive.namelist()).decode("utf-8")
    assert "bob" not in contents.lower() and tenant("alice").id not in contents and FAKE_KEY not in contents


def test_the_sessions_view_says_what_the_server_can_and_cannot_do(world):
    body = as_(world, "alice").get("/api/account/sessions").json()
    assert set(body) == {"current", "others_listed", "others_can_be_ended", "note"}
    assert body["others_listed"] is False and body["others_can_be_ended"] is False
    assert body["current"]["provider"] == "accounts.google.com" and body["current"]["expires_at"]
    assert "can't be listed or ended" in body["note"]


# --- deleting the chat history ---

def test_deleting_the_chat_history_keeps_everything_else(people):
    cfg = people[0]
    client = as_(people, "alice")
    before, bob_before = everything(cfg, "alice"), everything(cfg, "bob")
    assert client.get("/api/chat").json()["last"] is not None  # the reply kept for a disconnected client
    r = delete_chats(client)
    assert r.status_code == 200 and r.json() == {"deleted_messages": 4}
    assert everything(cfg, "alice") == {**before, "turns": 0}  # facts, notes, to-dos, tasks, usage all stay
    assert client.get("/api/chat/history").json()["chats"] == []
    assert client.get("/api/chat").json()["last"] is None
    assert everything(cfg, "bob") == bob_before
    assert delete_chats(client).json() == {"deleted_messages": 0}  # again: nothing left, nothing else touched


def test_history_is_not_deleted_while_a_reply_is_being_written(world):
    cfg, _identity, client, model = world
    store(cfg, "alice").add_exchange("s0", "an earlier question", "an earlier answer")
    model.gate = threading.Event()
    model.script.append(groq_stream(["Later."]))
    client = as_(world, "alice")
    thread, _box = run_in_thread(client, "tell me a short joke")
    end = time.monotonic() + 10
    while not model.sent and time.monotonic() < end:
        time.sleep(0.02)
    r = delete_chats(client)
    assert r.status_code == 409 and r.json()["error"]["code"] == "busy"
    model.gate.set()
    thread.join(30)
    assert store(cfg, "alice").count_turns() == 4  # nothing was deleted; the new exchange was saved whole


# --- deleting the account ---

def test_deleting_the_account_removes_everything_of_that_person_only(people):
    cfg = people[0]
    alice, bob = tenant("alice").id, tenant("bob").id
    logs = Path(cfg.root) / "tenant-logs"
    assert (logs / alice).is_dir() and (logs / bob).is_dir()
    ledger = usage_ledger(cfg)
    assert ledger.today(alice).requests == 1 and ledger.today(bob).requests == 1
    bob_before = everything(cfg, "bob")
    r = delete_account(as_(people, "alice"))
    assert r.status_code == 204 and r.content == b""
    assert everything(cfg, "alice") == {k: 0 for k in bob_before}
    assert everything(cfg, "bob") == bob_before  # not one row of anyone else's
    assert ledger.today(alice).requests == 0 and ledger.today(bob).requests == 1
    assert not (logs / alice).exists() and (logs / bob).is_dir()
    # the same Google account signing in again finds an empty account; deleting again changes nothing
    client = as_(people, "alice")
    assert client.get("/api/account").json()["storage"]["history_messages"] == 0
    assert client.get("/api/tasks").json()["tasks"] == []
    assert delete_account(client).status_code == 204
    assert everything(cfg, "bob") == bob_before


def test_the_account_is_not_deleted_while_its_task_runs(world):
    cfg, _identity, client, model = world
    client = as_(world, "alice")
    seed(store(cfg, "alice"), "alice")
    model.gate = threading.Event()
    model.script.append(groq_stream([PLAN_TEXT]))
    task = create(client, MODEL_PLAN)["task"]
    approve(client, task["id"])
    assert client.post(f"/api/tasks/{task['id']}/execute").status_code == 202
    end = time.monotonic() + 10
    while not model.sent and time.monotonic() < end:
        time.sleep(0.02)
    before = everything(cfg, "alice")
    r = delete_account(client)
    assert r.status_code == 409 and r.json()["error"]["code"] == "busy"
    assert everything(cfg, "alice") == before
    model.gate.set()
    assert wait_run(client, task["id"])["status"] == "completed"
    assert delete_account(client).status_code == 204  # once the run is over, the deletion goes through
    assert everything(cfg, "alice")["tasks"] == 0


def test_a_failure_mid_deletion_rolls_everything_back(people, monkeypatch, caplog):
    cfg = people[0]
    before = everything(cfg, "alice")
    # the last table of the deletion can't be deleted from: everything before it in the transaction is undone
    monkeypatch.setattr(sql_store, "TENANT_TABLES", sql_store.TENANT_TABLES + ("pa_no_such_table",))
    client = as_(people, "alice")
    with caplog.at_level(logging.INFO, logger="personal_agent.api"):
        r = delete_account(client)
    assert r.status_code == 503 and r.json()["error"] == {"code": "delete_failed",
                                                          "message": api_account.DELETE_FAILED}
    assert everything(cfg, "alice") == before  # not one row went
    assert client.get("/api/account").status_code == 200  # still signed in
    logged = caplog.text
    assert "account deletion failed" in logged
    for private in ("pa_no_such_table", "alice", "Alice", tenant("alice").id, "example.test"):
        assert private not in logged and private not in r.text


def test_database_and_export_failures_say_nothing_internal(people, monkeypatch, caplog):
    client = as_(people, "alice")

    def broken(*_a, **_k):
        raise RuntimeError("postgresql://pa:hunter2@db.internal/x SELECT content FROM pa_facts")

    monkeypatch.setattr("personal_agent.demo.export.export_tenant", broken)
    monkeypatch.setattr(sql_store.SqlStore, "clear_history", broken)
    with caplog.at_level(logging.INFO, logger="personal_agent.api"):
        export = client.get("/api/account/export")
        chats = delete_chats(client)
    assert export.status_code == 503 and export.json()["error"]["code"] == "export_failed"
    assert chats.status_code == 503 and chats.json()["error"]["code"] == "delete_failed"
    monkeypatch.setattr(sql_store, "SqlStore", broken)  # the database can't be opened at all
    for r in (client.get("/api/account"), client.get("/api/account/export"), delete_account(client)):
        assert r.status_code == 503 and r.json()["error"]["code"] == "data_unavailable"
    for leaked in ("hunter2", "postgresql", "SELECT", "RuntimeError"):
        assert leaked not in export.text and leaked not in chats.text
    assert "hunter2" not in caplog.text and "SELECT" not in caplog.text


# --- sessions: sign-out and deletion end the session (W3's real sign-in) ---

@pytest.fixture()
def signed(tmp_path, monkeypatch):
    from test_api_w3 import build as build_signed_in, no_outgoing_http  # noqa: F401

    from personal_agent.demo.config import DEMO_KEY_ENV

    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    world3 = build_signed_in(tmp_path)
    yield world3
    world3[2].app.state.chat_hub.close()


GOOD = {"X-PA-CSRF": "1", "Origin": "http://localhost:8000"}


def signed_in_as(world3, who="alice") -> str:
    from test_api_w3 import sign_in

    from personal_agent.api import session

    world3[2].cookies.clear()  # a fresh browser: no cookie left from a replay
    assert sign_in(world3, who).status_code == 303
    return world3[2].cookies.get(session.COOKIE)


def replay(client, cookie: str):
    """The same cookie, sent again after it was signed out (as a copy of it would be)."""
    from personal_agent.api import session

    client.cookies.clear()
    client.cookies.set(session.COOKIE, cookie)
    return client.get("/api/me")


@pytest.mark.parametrize("path", ["/api/account/logout", "/auth/logout"])
def test_signing_out_ends_the_session_not_just_the_cookie(signed, path):
    from test_api_w3 import cleared, set_cookies

    from personal_agent.api import session

    client = signed[2]
    cookie = signed_in_as(signed)
    assert client.get("/api/account/sessions").json()["current"]["ends_on_sign_out"] is True
    assert client.post(path).status_code == 403  # the CSRF check: a page elsewhere can't sign you out
    r = client.post(path, headers=GOOD)
    assert r.status_code == 204 and cleared(set_cookies(r)[session.COOKIE])
    assert replay(client, cookie).status_code == 401  # a copy of the cookie no longer works here
    other = signed_in_as(signed, "bob")  # other people's sessions are untouched
    assert client.get("/api/me").json()["display_name"] == "Bob Test"
    assert replay(client, other).status_code == 200


def test_deleting_the_account_ends_its_session(signed):
    from test_api_w3 import cleared, set_cookies

    from personal_agent.api import session

    cfg, _provider, client = signed
    cookie = signed_in_as(signed)
    assert delete_account(client).status_code == 403  # the CSRF check
    r = delete_account(client, headers=GOOD)
    assert r.status_code == 204 and cleared(set_cookies(r)[session.COOKIE])
    assert replay(client, cookie).status_code == 401
    r = client.request("DELETE", "/api/account", json=DELETE, headers=GOOD)  # the same request again
    assert r.status_code == 401
    bob = sql_store.SqlStore(sql_store.sqlite_connector(cfg.storage.path), tenant("bob"))
    assert bob.count_facts() == 2 and bob.count_turns() == 2  # Bob's data is all there
    alice = sql_store.SqlStore(sql_store.sqlite_connector(cfg.storage.path), tenant("alice"))
    assert alice.count_facts() == 0 and alice.list_todos(include_done=True) == []
    fresh = signed_in_as(signed)  # signing in again starts a new, empty account under the same tenant
    assert fresh != cookie and client.get("/api/account").json()["storage"]["memory_facts"] == 0


def test_an_ended_session_is_refused_only_until_it_would_have_expired(tmp_path):
    from contextlib import closing

    from personal_agent import db
    from personal_agent.api.session import Revocations

    now = [1000.0]
    database = db.Database.sqlite(tmp_path / "shared.db")  # W8b: the store is in the shared database
    ended = Revocations(database, clock=lambda: now[0])
    ended.end("sid-1", until=1100.0)
    assert ended.ended("sid-1") and not ended.ended("sid-2") and not ended.ended(None)
    now[0] = 1100.5
    assert not ended.ended("sid-1")  # past its own expiry the cookie is refused anyway
    ended.end("sid-3", until=1200.0)
    with closing(database.connect()) as conn:  # expired entries are dropped as new ones arrive
        assert [r[0] for r in conn.execute("SELECT expires_at FROM pa_session_revoked").fetchall()] == [1200.0]
