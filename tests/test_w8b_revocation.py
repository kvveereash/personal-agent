"""W8b: API session revocation in the shared database (api/session.Revocations; docs/w8-shared-infrastructure-plan.md
§3.6), offline.

Every test runs two or three independent app instances (as separate workers or hosts would: each its own app, its own
state, its own sign-in client) on ONE database: a SQLite file, and a fresh schema of the local test PostgreSQL when
PA_TEST_DATABASE_URL is set. People sign in through W3's real OIDC flow (a fake Google, tests/test_api_w3.py), so the
cookie, its sign-out and its replay are the real ones. A "restart" is a brand-new instance on the same database.

Checked: a session works on every instance; sign-out on one ends it on all, including copies of the cookie and after a
restart; account deletion ends every session of that person on every instance (not only the one that deleted), while a
new sign-in afterwards works; one person's sign-out or deletion never touches another's; expired records are dropped;
a database that can't be read refuses (503), never lets a session through; nothing raw (no session id, no cookie) is
stored or logged; the CSRF check still guards sign-out."""

from __future__ import annotations

import logging
import time
from contextlib import closing
from dataclasses import dataclass, replace

import pytest
from fastapi.testclient import TestClient
from pgtest import fresh_schema, requires_postgres
from test_api_w2 import tenant
from test_api_w3 import (APP, SESSION_SECRET, Provider, cleared, id_claims, no_outgoing_http,  # noqa: F401
                         oidc_env, set_cookies, start_login)

from personal_agent import db
from personal_agent.api import create_app, session
from personal_agent.api.config import load_config
from personal_agent.demo.config import StorageConfig

GOOD = {"X-PA-CSRF": "1", "Origin": APP}
BACKENDS = ["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])]


@dataclass
class Instance:
    app: object
    provider: Provider


@pytest.fixture(params=BACKENDS)
def cfg(request, tmp_path, monkeypatch):
    from personal_agent.demo.config import DEMO_KEY_ENV
    from test_api_w2 import FAKE_KEY

    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    base = load_config(oidc_env(tmp_path))
    if request.param == "sqlite":
        yield base
        return
    with fresh_schema() as (url, schema):
        yield replace(base, storage=StorageConfig("database", url=url), db_schema=schema)


@pytest.fixture()
def instances(cfg):
    """Three independent instances on one database: the factory makes more (a restart is a new one)."""
    made = []

    def instance() -> Instance:
        app = create_app(cfg)
        made.append(app)
        return Instance(app, Provider(app))

    yield instance
    for app in made:
        app.state.chat_hub.close()


def sign_in(inst: Instance, who: str) -> tuple[TestClient, str]:
    """A fresh browser signing in on this instance: (its client, its session cookie)."""
    browser = TestClient(inst.app, base_url=APP, raise_server_exceptions=False)
    params = start_login(browser)
    inst.provider.next_claims = id_claims(who, params["nonce"])
    r = browser.get("/auth/callback", params={"code": "test-code", "state": params["state"]}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    return browser, browser.cookies.get(session.COOKIE)


def as_cookie(inst: Instance, cookie: str) -> TestClient:
    """Another browser on this instance presenting a copy of the cookie."""
    browser = TestClient(inst.app, base_url=APP, raise_server_exceptions=False)
    browser.cookies.set(session.COOKIE, cookie)
    return browser


def me(inst: Instance, cookie: str) -> int:
    return as_cookie(inst, cookie).get("/api/me").status_code


def sid_of(cfg, cookie: str) -> str:
    return session.unseal(cookie, SESSION_SECRET, cfg.auth.max_session_s)["sid"]


def table(cfg, name: str) -> list:
    from personal_agent.api.deps import shared_database

    with closing(shared_database(cfg).connect()) as conn:
        return [tuple(r) for r in conn.execute(f"SELECT * FROM {name}").fetchall()]


# --- normal use ---

def test_a_session_works_on_every_instance(instances):
    a, b = instances(), instances()
    browser, cookie = sign_in(a, "alice")
    assert browser.get("/api/me").json()["display_name"] == "Alice Test"
    assert me(b, cookie) == 200  # the other worker accepts it: no session is kept in a process


# --- sign-out ---

@pytest.mark.parametrize("path", ["/api/account/logout", "/auth/logout"])
def test_signing_out_on_one_instance_ends_the_session_on_every_instance(cfg, instances, path):
    a, b = instances(), instances()
    browser, cookie = sign_in(a, "alice")
    assert me(b, cookie) == 200
    r = browser.post(path, headers=GOOD)
    assert r.status_code == 204 and cleared(set_cookies(r)[session.COOKIE])
    assert me(a, cookie) == 401  # a copy of the cookie, on the worker that signed out
    assert me(b, cookie) == 401  # and on another worker
    restarted = instances()  # a new process on the same database: it remembers
    assert me(restarted, cookie) == 401


def test_sign_out_still_needs_the_csrf_header_and_origin(instances):
    a, b = instances(), instances()
    _browser, cookie = sign_in(a, "alice")
    stranger = as_cookie(b, cookie)
    assert stranger.post("/api/account/logout").status_code == 403
    assert stranger.post("/api/account/logout", headers={"X-PA-CSRF": "1", "Origin": "https://evil.example"}
                         ).status_code == 403
    assert me(a, cookie) == 200  # nothing was ended


def test_one_persons_sign_out_never_affects_another(instances):
    a, b = instances(), instances()
    alice, alice_cookie = sign_in(a, "alice")
    _bob, bob_cookie = sign_in(b, "bob")
    assert alice.post("/api/account/logout", headers=GOOD).status_code == 204
    assert me(a, alice_cookie) == me(b, alice_cookie) == 401
    assert me(a, bob_cookie) == me(b, bob_cookie) == 200


# --- account deletion ---

def test_deleting_the_account_removes_only_that_persons_task_leases(cfg, instances):
    from personal_agent.api.deps import shared_database
    from personal_agent.shared_state import ensure_schema, transaction

    a = instances()
    alice, _cookie = sign_in(a, "alice")
    ensure_schema(shared_database(cfg))
    with transaction(shared_database(cfg)) as conn:
        for owner, task in ((tenant("alice").id, "a1"), (tenant("bob").id, "b1")):
            conn.execute("INSERT INTO pa_task_leases (task_id, owner, holder, fence, lease_expires_at) "
                         "VALUES (?, ?, 'w', 1, 0)", (task, owner))
    r = alice.request("DELETE", "/api/account", json={"confirm": "DELETE"}, headers=GOOD)
    assert r.status_code == 204
    assert [row[0] for row in table(cfg, "pa_task_leases")] == ["b1"]


def test_deleting_the_account_ends_every_session_of_that_person_on_every_instance(cfg, instances):
    a, b = instances(), instances()
    laptop, laptop_cookie = sign_in(a, "alice")
    _phone, phone_cookie = sign_in(b, "alice")  # the same person, another device, another worker
    _bob, bob_cookie = sign_in(b, "bob")
    r = laptop.request("DELETE", "/api/account", json={"confirm": "DELETE"}, headers=GOOD)
    assert r.status_code == 204 and cleared(set_cookies(r)[session.COOKIE])
    for inst in (a, b):
        assert me(inst, laptop_cookie) == 401  # the session that deleted
        assert me(inst, phone_cookie) == 401  # and the other device's, issued before the deletion
        assert me(inst, bob_cookie) == 200  # nobody else's
    restarted = instances()
    assert me(restarted, laptop_cookie) == me(restarted, phone_cookie) == 401
    # the same Google account signing in again afterwards starts a new, empty account, on any worker
    fresh, fresh_cookie = sign_in(b, "alice")
    assert fresh.get("/api/account").json()["storage"]["memory_facts"] == 0
    assert me(a, fresh_cookie) == 200
    floors = table(cfg, "pa_session_floor")
    assert [f[0] for f in floors] == [tenant("alice").id]


# --- expiry and clean-up ---

def test_expired_records_are_eligible_for_cleanup(tmp_path):
    now = [1_000_000.0]
    store = session.Revocations(db.Database.sqlite(tmp_path / "shared.db"), clock=lambda: now[0])
    store.end("sid-1", until=now[0] + 10)
    store.end_all(tenant("bob").id, max_age_s=10)
    assert store.refused("sid-1", None, 0) and store.refused("sid-x", tenant("bob").id, now[0] - 1)
    assert not store.refused("sid-x", tenant("bob").id, now[0] + 1)  # issued after the floor
    now[0] += 71  # past both expiries (the floor keeps the session cap plus a minute)
    assert not store.refused("sid-1", None, 0)  # expired: the cookie is refused by its own age anyway
    assert not store.refused("sid-x", tenant("bob").id, 0)
    store.prune()
    with closing(store.database.connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM pa_session_revoked").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM pa_session_floor").fetchone()[0] == 0


def test_an_expired_cookie_is_refused_whatever_the_store_says(cfg, instances):
    a = instances()
    stale = session.seal(id_claims("alice", "n", age_s=cfg.auth.max_session_s + 5), SESSION_SECRET)
    r = as_cookie(a, stale).get("/api/me")
    assert r.status_code == 401 and r.json()["error"]["code"] == "expired"


# --- the database failing ---

def broken(tmp_path, cfg) -> db.Database:
    if cfg.storage.url:
        return db.Database.postgres("postgresql://pa_test@127.0.0.1:1/pa_test", schema="pa_test_nowhere")
    folder = tmp_path / "not-a-database"
    folder.mkdir()
    return db.Database.sqlite(folder)


def test_a_store_that_cant_be_read_refuses_every_session(cfg, instances, tmp_path, caplog):
    a, b = instances(), instances()
    browser, cookie = sign_in(a, "alice")
    store = b.app.state.revocations
    working, store.database = store.database, broken(tmp_path, cfg)  # worker B loses the database
    try:
        r = as_cookie(b, cookie).get("/api/me")
        assert r.status_code == 503 and r.json()["error"]["code"] == "session_unverified"  # never let through
        r = as_cookie(b, cookie).post("/api/account/logout", headers=GOOD)
        assert r.status_code == 503 and r.json()["error"]["code"] == "signout_not_recorded"
        assert cleared(set_cookies(r)[session.COOKIE])  # signed out in that browser all the same
        assert "couldn't be recorded" in r.json()["error"]["message"]
    finally:
        store.database = working
    assert me(b, cookie) == 200  # nothing was recorded, so the copy still works: as the message said
    assert browser.post("/api/account/logout", headers=GOOD).status_code == 204
    assert me(b, cookie) == 401


# --- nothing raw stored or logged ---

def test_no_session_id_or_cookie_is_stored_or_logged(cfg, instances, caplog):
    a, b = instances(), instances()
    with caplog.at_level(logging.DEBUG):
        laptop, cookie = sign_in(a, "alice")
        other, other_cookie = sign_in(b, "alice")
        sid, other_sid = sid_of(cfg, cookie), sid_of(cfg, other_cookie)
        assert laptop.post("/api/account/logout", headers=GOOD).status_code == 204
        assert other.request("DELETE", "/api/account", json={"confirm": "DELETE"}, headers=GOOD).status_code == 204
    stored = repr(table(cfg, "pa_session_revoked") + table(cfg, "pa_session_floor"))
    for raw in (sid, other_sid, cookie, other_cookie, SESSION_SECRET, "alice@example.test"):
        assert raw not in stored
        assert raw not in caplog.text
    assert session.sid_hash(sid) in stored and session.sid_hash(other_sid) in stored
    assert len(session.sid_hash(sid)) == 64 and session.sid_hash(sid) != session.sid_hash(other_sid)


def test_a_cookie_issued_before_w8b_still_works_and_is_still_ended(cfg, instances):
    """A cookie sealed without "at" (issued before this change): accepted, and the deletion floor uses its iat."""
    import json

    a, b = instances(), instances()
    claims = {k: v for k, v in id_claims("bob", "n", age_s=30).items() if k in session.KEPT_CLAIMS}
    old = session.fernet(SESSION_SECRET).encrypt(json.dumps({**claims, "sid": "a" * 32}).encode()).decode()
    assert me(a, old) == 200
    deleter, _ = sign_in(b, "bob")
    time.sleep(0.01)
    assert deleter.request("DELETE", "/api/account", json={"confirm": "DELETE"}, headers=GOOD).status_code == 204
    assert me(a, old) == 401


# --- W8e: workers whose clocks differ ---

def test_a_cookie_from_a_worker_whose_clock_runs_ahead_is_accepted_within_the_sign_in_allowance(monkeypatch):

    from personal_agent.auth import CLOCK_SKEW_S

    real = time.time
    claims = {"iss": "https://accounts.google.com", "sub": "s"}
    for ahead, accepted in ((90, True), (CLOCK_SKEW_S - 10, True), (CLOCK_SKEW_S + 10, False)):
        monkeypatch.setattr(time, "time", lambda a=ahead: real() + a)  # the issuing worker's clock
        token = session.seal(claims, SESSION_SECRET)
        monkeypatch.setattr(time, "time", real)  # the worker reading it
        assert (session.unseal(token, SESSION_SECRET, 3600) is not None) is accepted, ahead
    token = session.seal(claims, SESSION_SECRET)
    monkeypatch.setattr(time, "time", lambda: real() + 3601)
    assert session.unseal(token, SESSION_SECRET, 3600) is None  # older than the cap: refused, as before
    monkeypatch.setattr(time, "time", real)
    assert session.unseal(token[:-2] + "AA", SESSION_SECRET, 3600) is None  # altered: refused


def test_a_session_is_stamped_with_the_databases_clock(tmp_path, monkeypatch):
    """The deletion cut-off and the session's issue time come from one clock, so a worker whose own clock runs fast
    can't issue a session that outlives an account deletion."""
    revocations = session.Revocations(db.Database.sqlite(tmp_path / "shared.db"), clock=lambda: 1_800_000_000.0)
    token = session.seal({"iss": "https://accounts.google.com", "sub": "s"}, SESSION_SECRET, revocations.now())
    data = session.unseal(token, SESSION_SECRET, 3600)
    assert session.issued_at(data) == 1_800_000_000.0
    revocations.end_all("t1", 3600)
    assert revocations.refused(data["sid"], "t1", session.issued_at(data)) is False  # issued at the cut-off itself
    later = session.Revocations(revocations.database, clock=lambda: 1_800_000_001.0)
    later.end_all("t1", 3600)
    assert later.refused(data["sid"], "t1", session.issued_at(data)) is True
