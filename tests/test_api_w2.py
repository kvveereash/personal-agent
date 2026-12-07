"""W2: the FastAPI backend's read-only foundation (personal_agent/api), offline. Two synthetic people, Alice and Bob,
in one shared SQLite database (and, when PA_TEST_DATABASE_URL names a local test server, PostgreSQL). Identity comes
from a fake source standing in for the W3 sign-in; it is the only place a test chooses who is signed in. Checked: the
contract of every route; that a person reads only their own rows; that a tenant id from the request is never used and
never returned; sign-in rules identical to auth.identify; the error envelope never carrying an exception's text;
security headers; configuration refused when unsafe."""

from __future__ import annotations

import datetime
import json

import pytest
from fastapi.testclient import TestClient
from pgtest import fresh_schema, requires_postgres

from personal_agent.api import create_app
from personal_agent.api import deps as api_deps
from personal_agent.api.config import ApiConfigError, load_config
from personal_agent.sql_store import SqlStore, sqlite_connector
from personal_agent.tenancy import Tenant

GOOGLE = "https://accounts.google.com"
FAKE_KEY = "gsk_test_not_a_real_key_000000000000000000000000000"
USAGE_ON = {"PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3", "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6"}
PEOPLE = {"alice": ("alice-sub-001", "Alice Test", "alice@example.test"),
          "bob": ("bob-sub-002", "Bob Test", "bob@example.test")}


def claims(who: str, *, age_s: int = 60, issuer: str = GOOGLE, **extra) -> dict:
    sub, name, email = PEOPLE[who]
    now = datetime.datetime.now(datetime.timezone.utc).timestamp()
    return {"is_logged_in": True, "iss": issuer, "sub": sub, "iat": now - age_s, "name": name, "email": email,
            "email_verified": True, **extra}


def tenant(who: str) -> Tenant:
    return Tenant.from_claims(GOOGLE, PEOPLE[who][0])


def env_for(tmp_path, **overrides) -> dict:
    env = {"GROQ_DEMO_API_KEY": FAKE_KEY, "PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": GOOGLE, "PA_STORAGE": "database",
           "PA_DATABASE_PATH": str(tmp_path / "shared.db"), "PA_DEMO_ROOT": str(tmp_path / "root"), **USAGE_ON}
    env.update(overrides)
    return {k: v for k, v in env.items() if v is not None}


class FakeIdentity:
    """Stands in for W3's verified session: test code decides who is signed in. Never part of the app."""

    def __init__(self):
        self.current: dict | None = None

    def __call__(self, request):
        return self.current


def seed(store: SqlStore, who: str) -> None:
    store.add_todo(f"{who} buys milk")
    store.add_todo(f"{who} files taxes")
    store.complete_todo(2)
    store.create_note(f"{who}-plans", f"{who}'s private plan")
    store.add_fact(f"{who} is allergic to nothing in this test")
    store.add_fact(f"{who} likes green tea")
    store.add_exchange("s1", f"hello from {who}", "hi")


@pytest.fixture()
def world(tmp_path):
    cfg = load_config(env_for(tmp_path))
    for who in PEOPLE:
        seed(SqlStore(sqlite_connector(cfg.storage.path), tenant(who)), who)
    identity = FakeIdentity()
    client = TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)
    return cfg, identity, client


def as_(world, who, **kw):
    _cfg, identity, client = world
    identity.current = claims(who, **kw) if who else None
    return client


# --- health and headers ---

def test_health_says_ok_and_nothing_else(world):
    client = as_(world, None)
    r = client.get("/healthz", headers={"X-Request-ID": "chosen-by-browser"})
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["Cache-Control"] == "no-store" and "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]
    assert r.headers["X-Request-ID"] != "chosen-by-browser" and len(r.headers["X-Request-ID"]) == 16


def test_the_interactive_docs_are_off(world):
    client = as_(world, "alice")
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


# --- signed out: nothing ---

ROUTES = ("/api/me", "/api/todos", "/api/notes", "/api/notes/alice-plans", "/api/memory", "/api/usage",
          "/api/account")


@pytest.mark.parametrize("path", ROUTES)
def test_every_route_needs_a_signed_in_person(world, path):
    r = as_(world, None).get(path)
    assert r.status_code == 401 and r.json()["error"]["code"] == "not_signed_in"
    assert "alice" not in r.text and "bob" not in r.text


def test_the_default_app_has_no_identity_source_so_nobody_is_signed_in(tmp_path):
    cfg = load_config(env_for(tmp_path))
    client = TestClient(create_app(cfg))  # what a deployment gets in W2: no sign-in yet
    r = client.get("/api/me", headers={"X-Test-Identity": "alice", "Authorization": "Bearer anything"})
    assert r.status_code == 401


@pytest.mark.parametrize("change,code", [
    (dict(age_s=13 * 3600), "expired"),  # past the 12-hour cap, as auth.identify enforces
    (dict(issuer="https://evil.example"), "issuer_not_allowed"),
    (dict(sub=""), "missing_claims"),
    (dict(iat=None), "no_issue_time"),
    (dict(is_logged_in=False), "not_signed_in"),
])
def test_sign_in_rules_are_auth_identify_s(world, change, code):
    r = as_(world, "alice", **change).get("/api/me")
    assert r.status_code == 401 and r.json()["error"]["code"] == code


def test_an_unverified_email_is_refused_when_required(tmp_path):
    cfg = load_config(env_for(tmp_path, PA_AUTH_REQUIRE_VERIFIED_EMAIL="true"))
    identity = FakeIdentity()
    identity.current = claims("alice", email_verified=False)
    r = TestClient(create_app(cfg, identity=identity)).get("/api/me")
    assert r.status_code == 401 and r.json()["error"]["code"] == "email_not_verified"


# --- the contract ---

def test_me_describes_the_person_without_any_tenant_id(world):
    r = as_(world, "alice").get("/api/me")
    body = r.json()
    assert r.status_code == 200 and set(body) == {"display_name", "email", "signed_in_at", "expires_at"}
    assert body["display_name"] == "Alice Test" and body["email"] == "alice@example.test"
    assert tenant("alice").id not in r.text and "tenant" not in r.text


def test_todos_open_and_all(world):
    client = as_(world, "alice")
    open_ = client.get("/api/todos").json()["todos"]
    assert [t["title"] for t in open_] == ["alice buys milk"] and open_[0]["done"] is False
    every = client.get("/api/todos", params={"include_done": "true"}).json()["todos"]
    assert [(t["title"], t["done"]) for t in every] == [("alice buys milk", False), ("alice files taxes", True)]
    assert set(every[0]) == {"id", "title", "done", "created_at", "completed_at"}


def test_notes_list_and_read(world):
    client = as_(world, "alice")
    assert client.get("/api/notes").json() == {"notes": ["alice-plans"]}
    assert client.get("/api/notes/alice-plans").json() == {"name": "alice-plans", "content": "alice's private plan"}
    missing = client.get("/api/notes/no-such-note")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"


def test_memory_lists_and_searches_the_person_s_facts(world):
    client = as_(world, "alice")
    body = client.get("/api/memory").json()
    assert body["total"] == 2 and [f["content"] for f in body["facts"]] == [
        "alice is allergic to nothing in this test", "alice likes green tea"]
    assert set(body["facts"][0]) == {"id", "content", "category", "source", "created_at", "updated_at"}
    found = client.get("/api/memory", params={"q": "green tea"}).json()["facts"]
    assert [f["content"] for f in found] == ["alice likes green tea"]


def test_a_too_long_search_is_refused_without_echoing_it(world):
    query = "x" * 201 + "SECRET-QUERY"
    r = as_(world, "alice").get("/api/memory", params={"q": query})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    assert "SECRET-QUERY" not in r.text and "q" in r.json()["error"]["message"]


def test_usage_shows_the_person_s_limits_and_zero_use(world):
    body = as_(world, "alice").get("/api/usage").json()
    assert body["limits"]["daily_requests"] == 150 and body["today"]["requests"] == 0
    assert body["unavailable"] is False and body["calls_today"] == 0 and "Groq" in body["provider"]


def test_usage_without_limits_has_no_limits(tmp_path):
    cfg = load_config(env_for(tmp_path, PA_USAGE_CONTROLS="off"))
    identity = FakeIdentity()
    identity.current = claims("alice")
    body = TestClient(create_app(cfg, identity=identity)).get("/api/usage").json()
    assert body["limits"] is None and body["today"] is None and body["unavailable"] is False


def test_account_counts_come_from_the_person_s_own_rows(world):
    body = as_(world, "alice").get("/api/account").json()
    assert body["memory_facts"] == 2 and body["history_messages"] == 2
    assert body["display_name"] == "Alice Test" and "database" in body["data_location"]


# --- isolation ---

def test_each_person_reads_only_their_own_rows(world):
    for who, other in (("alice", "bob"), ("bob", "alice")):
        client = as_(world, who)
        everything = json.dumps([client.get(p).json() for p in
                                 ("/api/todos?include_done=true", "/api/notes", "/api/memory", "/api/account")])
        assert who in everything and other not in everything


def test_another_person_s_note_looks_like_a_missing_one(world):
    client = as_(world, "alice")
    theirs, missing = client.get("/api/notes/bob-plans"), client.get("/api/notes/nobody-plans")
    assert theirs.status_code == missing.status_code == 404 and theirs.json() == missing.json()


def test_a_tenant_id_from_the_request_is_never_used(world):
    client = as_(world, "alice")
    bob = tenant("bob").id
    client.cookies.set("tenant", bob)
    try:
        forged = client.get("/api/todos", params={"include_done": "true", "tenant_id": bob, "owner": bob},
                            headers={"X-Tenant-ID": bob, "X-User-ID": bob})
    finally:
        client.cookies.clear()
    assert [t["title"] for t in forged.json()["todos"]] == ["alice buys milk", "alice files taxes"]


def test_the_tenant_is_auth_identify_s_derivation_so_existing_rows_are_found(world, tmp_path):
    cfg, identity, client = world
    SqlStore(sqlite_connector(cfg.storage.path), Tenant.from_claims(GOOGLE, "carol-sub-003")).add_todo("carol's row")
    identity.current = {**claims("alice"), "sub": "carol-sub-003", "email": "carol@example.test"}
    assert [t["title"] for t in client.get("/api/todos").json()["todos"]] == ["carol's row"]


def test_a_new_person_sees_empty_lists_not_someone_else_s(world):
    cfg, identity, client = world
    identity.current = {**claims("alice"), "sub": "dave-sub-004"}
    assert client.get("/api/todos").json() == {"todos": []}
    assert client.get("/api/notes").json() == {"notes": []}
    assert client.get("/api/memory").json() == {"facts": [], "total": 0}


# --- errors ---

def test_an_unexpected_error_shows_no_exception_text(world, monkeypatch):
    client = as_(world, "alice")

    def boom(self, include_done=False):
        raise RuntimeError("postgresql://user:hunter2@db.example/prod SELECT * FROM pa_todos")

    monkeypatch.setattr(SqlStore, "list_todos", boom)
    r = client.get("/api/todos")
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal"
    for leaked in ("hunter2", "postgresql", "SELECT", "RuntimeError"):
        assert leaked not in r.text
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers.get("X-Request-ID")


def test_an_unreachable_database_fails_closed(world, monkeypatch):
    client = as_(world, "alice")
    monkeypatch.setattr(api_deps, "_connector", lambda cfg: (_ for _ in ()).throw(OSError("db.example:5432 refused")))
    r = client.get("/api/todos")
    assert r.status_code == 503 and r.json()["error"]["code"] == "data_unavailable" and "5432" not in r.text


def test_unknown_routes_and_methods_use_the_envelope(world):
    client = as_(world, "alice")
    assert client.get("/api/nothing-here").json() == {"error": {"code": "not_found", "message": "Not found."}}
    r = client.post("/api/notes")
    assert r.status_code == 405 and r.json()["error"]["code"] == "method_not_allowed"


def all_routes(routes, prefix=""):
    """Every (path, methods) the app serves. FastAPI 0.165 wraps each included router, so walk into them."""
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            yield from all_routes(inner.routes, prefix + route.include_context.prefix)
        elif getattr(route, "methods", None):
            yield prefix + route.path, frozenset(route.methods)


def write_routes(app) -> list:
    return sorted((path, sorted(m)) for path, m in all_routes(app.routes) if m & {"POST", "PUT", "PATCH", "DELETE"})


CHAT_WRITES = [("/api/chat/confirm", ["POST"]), ("/api/chat/messages", ["POST"]), ("/api/chat/new", ["POST"])]
TASK_WRITES = [("/api/tasks", ["POST"]), ("/api/tasks/{task_id}", ["DELETE"]),
               ("/api/tasks/{task_id}/approve", ["POST"]), ("/api/tasks/{task_id}/cancel", ["POST"]),
               ("/api/tasks/{task_id}/execute", ["POST"]), ("/api/tasks/{task_id}/reject", ["POST"]),
               ("/api/tasks/{task_id}/steps/{step_id}/confirm", ["POST"]),
               ("/api/tasks/{task_id}/steps/{step_id}/give-up", ["POST"]),
               ("/api/tasks/{task_id}/steps/{step_id}/retry", ["POST"])]
ACCOUNT_WRITES = [("/api/account", ["DELETE"]), ("/api/account/chats", ["DELETE"]),
                  ("/api/account/logout", ["POST"])]
# the To-dos page's own three actions: the only writes among the data routes (tests/test_demo_product.py)
TODO_WRITES = [("/api/todos", ["POST"]), ("/api/todos/{todo_id}", ["DELETE"]), ("/api/todos/{todo_id}/complete", ["POST"])]


def test_the_w2_data_routes_only_read(world):
    """W2 added reads only. The only routes that write are W4's chat, W5's task and W6's account routes (and W3's
    sign-out when sign-in is on), and the To-dos page's add, done and delete."""
    app = create_app(world[0])
    served = dict(all_routes(app.routes))
    assert {"/healthz", "/api/me", "/api/todos", "/api/notes/{name}", "/api/account"} <= set(served)  # not vacuous
    assert write_routes(app) == sorted(CHAT_WRITES + TASK_WRITES + ACCOUNT_WRITES + TODO_WRITES)


# --- configuration ---

@pytest.mark.parametrize("change,needle", [
    (dict(GROQ_DEMO_API_KEY=None), "GROQ_DEMO_API_KEY is missing"),
    (dict(PA_AUTH_MODE=None), "signed-in people only"),
    (dict(PA_STORAGE=None), "shared database"),
    (dict(PA_AUTH_ISSUERS="http://not-https.example"), "Sign-in is not configured safely"),
    (dict(PA_DEMO_BACKUP_MODE="manual"), "not configured safely"),
    (dict(PA_USAGE_PRICE_INPUT_PER_M=None), "Usage limits are not configured safely"),
])
def test_unsafe_configuration_is_refused_without_showing_values(tmp_path, change, needle):
    with pytest.raises(ApiConfigError) as caught:
        load_config(env_for(tmp_path, **change))
    assert needle in str(caught.value) and FAKE_KEY not in str(caught.value)


# --- PostgreSQL (local test server only; skipped without PA_TEST_DATABASE_URL) ---

@pytest.mark.postgres
@requires_postgres
def test_two_people_on_postgres(tmp_path):
    from dataclasses import replace

    from personal_agent.demo.config import StorageConfig
    from personal_agent.sql_store import postgres_connector

    with fresh_schema() as (url, schema):
        cfg = replace(load_config(env_for(tmp_path)), storage=StorageConfig("database", url=url), db_schema=schema)
        for who in PEOPLE:
            seed(SqlStore(postgres_connector(url, schema=schema), tenant(who)), who)
        identity = FakeIdentity()
        client = TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)
        for who, other in (("alice", "bob"), ("bob", "alice")):
            identity.current = claims(who)
            body = json.dumps([client.get(p).json() for p in ("/api/todos?include_done=true", "/api/notes",
                                                              "/api/memory", "/api/usage", "/api/account")])
            assert who in body and other not in body
        identity.current = claims("alice")
        assert client.get("/api/notes/bob-plans").status_code == 404
