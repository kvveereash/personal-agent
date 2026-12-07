"""The guest demo mode (api/guests.py): one click, a temporary account with made-up data, without Google sign-in.
Offline; the model is a fake. Checked: the settings fail closed; a new server-made identity and its cookie; nothing from
the browser chooses a tenant; CSRF and Origin on starting a demo and on every write, with or without Google sign-in;
guests can't reach each other or a signed-in person; no account export or deletion; expiry; per-guest message, task,
task-run and model limits; creation caps; removal of expired guests that never touches anyone else or interrupts live
work; nothing about the session in the logs. PostgreSQL variants skip without PA_TEST_DATABASE_URL."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import closing
from dataclasses import replace

import litellm
import pytest
from fastapi.testclient import TestClient
from pgtest import fresh_schema, requires_postgres
from test_api_w2 import FAKE_KEY, env_for, seed, tenant
from test_api_w3 import APP, SESSION_SECRET, Provider, no_outgoing_http, oidc_env, set_cookies, sign_in  # noqa: F401
from test_api_w4 import groq_stream, model, parse  # noqa: F401

from personal_agent.api import create_app, session
from personal_agent.api import guests as guests_module
from personal_agent.api.app import remove_expired_guests
from personal_agent.api.config import ApiConfigError, load_config
from personal_agent.api.deps import _connector, shared_database
from personal_agent.api.guests import GRACE_S, GUEST_ISSUER, SETTINGS, Guests
from personal_agent.demo.config import DEMO_KEY_ENV, StorageConfig
from personal_agent.shared_state import transaction
from personal_agent.sql_store import SqlStore
from personal_agent.tenancy import Tenant
from personal_agent.tenant_storage import storage_for

OWN = {"Origin": APP, "X-PA-CSRF": "1"}  # what the app's own page sends on every write
PLAN = "plan my day: swim for 1 hour, tidy desk for 20 minutes"
GUEST = {"PA_GUEST_MODE": "on", "PA_SHARED_STATE": "database", "PA_GUEST_TTL_MINUTES": "60",
         "PA_GUEST_MAX_ACTIVE": "20", "PA_GUEST_CREATE_PER_HOUR": "50", "PA_GUEST_DAILY_MESSAGES": "3",
         "PA_GUEST_DAILY_REFUNDS": "10",
         "PA_GUEST_DAILY_TASKS": "2", "PA_GUEST_DAILY_TASK_RUNS": "2", "PA_GUEST_DAILY_MODEL_REQUESTS": "20",
         "PA_GUEST_DAILY_INPUT_TOKENS": "20000", "PA_GUEST_DAILY_OUTPUT_TOKENS": "3000",
         "PA_GUEST_TOTAL_DAILY_MESSAGES": "20", "PA_GUEST_CREATE_PER_VISITOR": "100",
         "PA_GUEST_VISITOR_WINDOW_MINUTES": "60", "PA_GUEST_TRUSTED_PROXIES": "none",
         "PA_GUEST_ATTEMPTS_PER_MINUTE": "600",
         "PA_GUEST_DAILY_SHARE_PERCENT": "50", "PA_GUEST_TOKENS_PER_MINUTE": "4800"}


def environment(tmp_path, google=True, **overrides) -> dict:
    values = {**GUEST, **overrides}
    if google:
        return oidc_env(tmp_path, public=values.pop("PA_API_PUBLIC_URL", APP), **values)
    return env_for(tmp_path, PA_API_PUBLIC_URL=APP, PA_SESSION_SECRET=SESSION_SECRET, **values)


@pytest.fixture()
def make(tmp_path, monkeypatch, model):  # noqa: F811
    """make(google=True, pg=None, **settings) -> (cfg, app, model). Every app is closed afterwards."""
    apps = []

    def build(google=True, pg=None, **overrides):
        env = environment(tmp_path, google=google, **overrides)
        monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
        monkeypatch.setenv("PA_DEMO_ROOT", env["PA_DEMO_ROOT"])
        for name in ("GROQ_API_KEY", "PA_DEMO_WEB_CONTACT"):
            monkeypatch.delenv(name, raising=False)
        cfg = load_config(env)
        if pg is not None:
            cfg = replace(cfg, storage=StorageConfig("database", url=pg[0]), db_schema=pg[1])
        app = create_app(cfg)
        apps.append(app)
        if cfg.guest is not None:
            app.state.guests.ensure_schema()
        return cfg, app, model

    def completion(**kwargs):  # a streamed call (the fast chat route) gets a streamed reply unless the test scripted one
        if kwargs.get("stream") and not model.script:
            model.script.append(groq_stream(["A short answer."]))
        return model(**kwargs)

    monkeypatch.setattr(litellm, "completion", completion)
    yield build
    for app in apps:
        app.state.chat_hub.close()
        app.state.task_hub.close()


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])])
def world(request, make):
    """(cfg, app, model) with Google sign-in and the demo, on SQLite or a fresh local PostgreSQL schema."""
    if request.param == "sqlite":
        yield make()
        return
    with fresh_schema() as pg:
        cfg, app, fake = make(pg=pg)
        yield cfg, app, fake
        app.state.chat_hub.close()
        app.state.task_hub.close()


def visitor(app) -> TestClient:
    return TestClient(app, base_url=APP, raise_server_exceptions=False)


def start(app) -> TestClient:
    client = visitor(app)
    r = client.post("/auth/guest", headers=OWN)
    assert r.status_code == 201, r.text
    return client


def google(app, cfg, who="alice") -> TestClient:
    client = visitor(app)
    assert sign_in((cfg, Provider(app), client), who).status_code == 303
    return client


def send(client, text) -> tuple[int, dict]:
    r = client.post("/api/chat/messages", json={"text": text}, headers=OWN)
    return r.status_code, (parse(r.text)[-1][1] if r.status_code == 200 else r.json()["error"])


def rows(cfg, sql, params=()) -> list[tuple]:
    with closing(shared_database(cfg).connect()) as conn:
        return [tuple(r) for r in conn.execute(sql, params).fetchall()]


def write(cfg, sql, params=()) -> None:
    with transaction(shared_database(cfg)) as conn:
        conn.execute(sql, params)


def guests_of(cfg) -> list[tuple[str, str]]:
    """(tenant_id, subject) of every guest, oldest first."""
    return rows(cfg, "SELECT tenant_id, subject FROM pa_guests ORDER BY created_at, tenant_id")


def expire(cfg, tenant_id, ago: float = GRACE_S + 60) -> None:
    write(cfg, "UPDATE pa_guests SET expires_at = ?, purge_until = 0 WHERE tenant_id = ?", (time.time() - ago, tenant_id))


def stored(cfg, tenant_id) -> dict:
    store = SqlStore(_connector(cfg), Tenant(tenant_id))
    return {"todos": len(store.list_todos(include_done=True)), "notes": len(store.list_notes()),
            "turns": store.count_turns(), "tasks": len(store.tasks().list_tasks())}


def finished(client, task_id) -> dict:
    deadline = time.monotonic() + 30
    while True:
        state = client.get(f"/api/tasks/{task_id}/status").json()
        if state["finished"] or time.monotonic() > deadline:
            return state
        time.sleep(0.05)


# --- settings fail closed --------------------------------------------------------------------------------------------

def test_off_by_default_and_the_routes_are_not_there(tmp_path, monkeypatch):
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    cfg = load_config(oidc_env(tmp_path, PA_SHARED_STATE="database"))
    assert cfg.guest is None
    app = create_app(cfg)
    try:
        client = visitor(app)
        assert client.get("/auth/options").status_code == 404
        assert client.post("/auth/guest", headers=OWN).status_code == 404
        # cleanup of expired guests runs either way (turning the demo off leaves nothing behind), but on a database
        # that never had one it creates nothing
        assert remove_expired_guests(app) == 0
        assert rows(cfg, "SELECT name FROM sqlite_master WHERE name LIKE 'pa_guest%'") == []
    finally:
        app.state.chat_hub.close()
        app.state.task_hub.close()


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_every_guest_limit_is_required(tmp_path, name):
    for value, needle in ((None, f"needs {name}"), ("", f"needs {name}"), ("0", name), ("-1", name), ("ten", name),
                          ("999999999", name)):
        with pytest.raises(ApiConfigError, match=needle):
            load_config(environment(tmp_path, **{name: value}))


@pytest.mark.parametrize("change,needle", [
    (dict(PA_GUEST_MODE="yes"), "PA_GUEST_MODE must be off or on"),
    (dict(PA_USAGE_CONTROLS="off"), "usage limits"),
    (dict(PA_SHARED_STATE="local"), "shared through the database"),
    (dict(PA_API_PUBLIC_URL=None), "over https"),
    (dict(PA_SESSION_SECRET="short"), "at least 32"),
    (dict(PA_GUEST_DAILY_OUTPUT_TOKENS="400"), "longest length"),
    (dict(PA_GUEST_TOTAL_DAILY_MESSAGES="26"), "daily message budget"),  # above half of the app's 50
    (dict(PA_GUEST_TOKENS_PER_MINUTE="5000"), "per-minute"),  # the app's window is 5,800: 1,000 must stay
    (dict(PA_GUEST_DAILY_SHARE_PERCENT="40"), "one answer at a time"),  # 40% of 2 at once is none
    (dict(PA_GUEST_TRUSTED_PROXIES=""), "needs PA_GUEST_TRUSTED_PROXIES"),
    (dict(PA_GUEST_TRUSTED_PROXIES="0.0.0.0/0"), "that broad"),
    (dict(PA_GUEST_TRUSTED_PROXIES="the-proxy"), "addresses/networks"),
    (dict(PA_GUEST_DAILY_INPUT_TOKENS="150000"), "guest limits"),  # above a quarter of the shared daily tokens
])
def test_unsafe_guest_settings_are_refused_without_values(tmp_path, change, needle):
    env = environment(tmp_path, google=False)
    env.update(change)
    env = {k: v for k, v in env.items() if v is not None}
    with pytest.raises(ApiConfigError) as caught:
        load_config(env)
    assert needle in str(caught.value) and SESSION_SECRET not in str(caught.value)


def test_guest_mode_on_postgresql_needs_the_database_guard(tmp_path):
    usage = load_config(environment(tmp_path)).usage
    with pytest.raises(guests_module.GuestError, match="PA_ENVIRONMENT = preview"):
        guests_module.load(GUEST, public_url=APP, session_secret=SESSION_SECRET, usage=usage, shared="database",
                           database_url="postgresql://u:SECRET@db.example.test/x", environment=None, daily_budget=100,
                           tokens_per_minute=5800, max_concurrent=2)
    config = guests_module.load(GUEST, public_url=APP, session_secret=SESSION_SECRET, usage=usage, shared="database",
                                database_url="postgresql://u:SECRET@db.example.test/x", environment="preview",
                                daily_budget=100, tokens_per_minute=5800, max_concurrent=2)
    assert config.ttl_s == 3600 and "SECRET" not in repr(config) and SESSION_SECRET not in repr(config)


def test_google_sign_in_stays_as_it_was_and_a_demo_can_stand_alone(tmp_path):
    both = load_config(environment(tmp_path))
    assert both.oidc is not None and both.guest is not None and both.sessions is both.oidc
    assert both.guest.public_url == both.oidc.public_url and both.guest.session_secret == both.oidc.session_secret
    alone = load_config(environment(tmp_path, google=False))
    assert alone.oidc is None and alone.sessions is alone.guest
    with pytest.raises(ApiConfigError, match="half configured"):
        load_config({**environment(tmp_path, google=False), "PA_OIDC_CLIENT_ID": "x"})


# --- starting a demo --------------------------------------------------------------------------------------------------

def test_a_demo_is_a_new_account_with_made_up_data_and_a_hardened_cookie(world):
    cfg, app, _model = world
    client = visitor(app)
    assert client.get("/auth/options").json() == {"google": True, "guest": True, "guest_minutes": 60}
    r = client.post("/auth/guest", headers=OWN)
    assert r.status_code == 201 and r.json()["guest"] is True
    cookie = set_cookies(r)[session.COOKIE].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "max-age=3600" in cookie and "path=/" in cookie
    assert ("secure" in cookie) is APP.startswith("https://")
    me = client.get("/api/me").json()
    assert me["guest"] is True and me["display_name"] == "Demo guest" and me["email"] == ""
    assert [t["title"] for t in client.get("/api/todos").json()["todos"]]
    assert client.get("/api/notes").json()["notes"] == ["book-club", "trip-ideas"]  # stored in their slug form
    [(tenant_id, subject)] = guests_of(cfg)
    assert Tenant.from_claims(GUEST_ISSUER, subject).id == tenant_id


def test_a_secure_cookie_over_https(make):
    _cfg, app, _model = make(PA_API_PUBLIC_URL="https://demo.example.test")
    client = TestClient(app, base_url="https://demo.example.test", raise_server_exceptions=False)
    r = client.post("/auth/guest", headers={"Origin": "https://demo.example.test", "X-PA-CSRF": "1"})
    assert r.status_code == 201 and "secure" in set_cookies(r)[session.COOKIE].lower()


def test_every_visitor_gets_their_own_identity_and_a_returning_one_keeps_it(world):
    cfg, app, _model = world
    first, second = start(app), start(app)
    assert first.cookies[session.COOKIE] != second.cookies[session.COOKIE]
    assert len({t for t, _ in guests_of(cfg)}) == len({s for _, s in guests_of(cfg)}) == 2
    again = first.post("/auth/guest", headers=OWN)
    assert again.status_code == 200 and again.json()["guest"] is True and len(guests_of(cfg)) == 2


def test_nothing_the_browser_sends_chooses_the_account(world):
    cfg, app, _model = world
    alice = tenant("alice")
    seed(SqlStore(_connector(cfg), alice), "alice")
    client = visitor(app)
    r = client.post(f"/auth/guest?tenant_id={alice.id}&sub=alice-sub-001", headers=OWN,
                    json={"tenant_id": alice.id, "sub": "alice-sub-001", "iss": "https://accounts.google.com"})
    assert r.status_code == 201
    [(tenant_id, subject)] = guests_of(cfg)
    assert tenant_id != alice.id and subject != "alice-sub-001"
    assert client.get("/api/me").json()["guest"] is True
    assert "alice" not in str(client.get("/api/todos").json()) and "alice" not in str(client.get("/api/notes").json())


def test_a_signed_in_person_is_not_turned_into_a_guest(world):
    cfg, app, _model = world
    alice = google(app, cfg)
    r = alice.post("/auth/guest", headers=OWN)
    assert r.status_code == 409 and r.json()["error"]["code"] == "already_signed_in" and guests_of(cfg) == []
    assert "guest" not in alice.get("/api/me").json()  # a Google sign-in's answer is exactly as before


# --- CSRF and Origin ---------------------------------------------------------------------------------------------------

BAD = [{}, {"X-PA-CSRF": "1"}, {"Origin": APP}, {"Origin": "https://evil.example", "X-PA-CSRF": "1"},
       {"Origin": APP + ".evil.example", "X-PA-CSRF": "1"},
       {"Origin": "null", "Referer": "https://evil.example/x", "X-PA-CSRF": "1"}, {"Origin": APP, "X-PA-CSRF": "0"}]


@pytest.mark.parametrize("with_google", [True, False], ids=["with-google", "demo-only"])
def test_starting_a_demo_and_every_write_need_the_header_and_the_apps_origin(make, with_google):
    cfg, app, fake = make(google=with_google)
    for headers in BAD:
        r = visitor(app).post("/auth/guest", headers=headers)
        assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden", headers
        assert session.COOKIE not in set_cookies(r)
    assert guests_of(cfg) == [] and fake.sent == []
    client = start(app)
    assert len(guests_of(cfg)) == 1
    for headers in BAD:
        for method, path, body in (("POST", "/api/chat/messages", {"text": "hi"}), ("POST", "/api/chat/new", None),
                                   ("POST", "/api/tasks", {"request": PLAN, "client_token": "abcdefgh12"}),
                                   ("DELETE", "/api/account", {"confirm": "DELETE"}),
                                   ("POST", "/api/account/logout", None)):
            r = client.request(method, path, json=body, headers=headers)
            assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden", (headers, path)
    assert client.get("/api/me").status_code == 200 and fake.sent == []


# --- one guest, one tenant ----------------------------------------------------------------------------------------------

def test_guests_cant_reach_each_other_or_a_signed_in_person(world):
    cfg, app, fake = world
    alice = google(app, cfg)
    a = start(app)
    [(a_id, _)] = guests_of(cfg)
    b = start(app)
    storage = storage_for(SqlStore(_connector(cfg), Tenant(a_id)))
    storage.todos.add("A-only todo")
    storage.notes.create("a-secret", "A-only note")
    assert send(a, "A-only message")[0] == 200
    task = a.post("/api/tasks", json={"request": PLAN, "client_token": "abcdefgh12"}, headers=OWN)
    assert task.status_code == 201
    task_id = task.json()["task"]["id"]
    fingerprint = a.get(f"/api/tasks/{task_id}/preview").json()["fingerprint"]
    for other in (b, alice):
        assert "A-only" not in str(other.get("/api/todos").json()) and "a-secret" not in str(other.get("/api/notes").json())
        assert other.get("/api/notes/a-secret").status_code == 404
        assert "A-only" not in str(other.get("/api/chat/history").json())
        assert "A-only" not in str(other.get("/api/chat").json())
        assert other.get("/api/tasks").json()["tasks"] == []
        for method, path, body in (("GET", "", None), ("GET", "/status", None), ("GET", "/preview", None),
                                   ("GET", "/results", None), ("POST", "/approve", {"fingerprint": fingerprint}),
                                   ("POST", "/execute", None), ("POST", "/cancel", None), ("DELETE", "", None)):
            r = other.request(method, f"/api/tasks/{task_id}{path}", json=body, headers=OWN)
            assert r.status_code == 404, (method, path, r.text)
    assert a.get(f"/api/tasks/{task_id}").json()["task"]["status"] == "awaiting_confirmation"


def test_a_demo_account_cant_export_or_delete_an_account(world):
    cfg, app, _model = world
    alice = google(app, cfg)
    guest = start(app)
    [(tenant_id, _)] = guests_of(cfg)
    before = stored(cfg, tenant_id)
    for method, path, body in (("GET", "/api/account/export", None), ("DELETE", "/api/account/chats", {"confirm": "DELETE"}),
                               ("DELETE", "/api/account", {"confirm": "DELETE"})):
        r = guest.request(method, path, json=body, headers=OWN)
        assert r.status_code == 403 and r.json()["error"]["code"] == "guest_not_allowed", path
    assert stored(cfg, tenant_id) == before
    account = guest.get("/api/account").json()
    assert account["guest"] is True and guest.get("/api/account/sessions").json()["current"]["provider"] == "the temporary demo"
    assert alice.get("/api/account/export").status_code == 200  # a signed-in person's operations are unchanged


# --- expiry and sign-out -------------------------------------------------------------------------------------------------

def test_an_ended_or_expired_demo_is_signed_out_and_a_new_one_can_start(world):
    cfg, app, _model = world
    guest = start(app)
    [(first, _)] = guests_of(cfg)
    expire(cfg, first, ago=1)
    for path in ("/api/me", "/api/todos", "/api/chat"):
        r = guest.get(path)
        assert r.status_code == 401 and r.json()["error"]["code"] == "expired", path
    assert send(guest, "still there?")[0] == 401
    assert guest.post("/auth/guest", headers=OWN).status_code == 201  # a new account, not the old one back
    assert len({t for t, _ in guests_of(cfg)}) == 2


def test_a_cookie_older_than_the_lifetime_or_for_no_account_is_refused(make):
    _cfg, app, _model = make()
    old = int(time.time()) - 3600 - 5
    for claims in ({"iss": GUEST_ISSUER, "sub": "0" * 32, "iat": old}, {"iss": GUEST_ISSUER, "sub": "1" * 32,
                                                                        "iat": int(time.time())}):
        client = visitor(app)
        client.cookies.set(session.COOKIE, session.seal(claims, SESSION_SECRET))
        r = client.get("/api/me")
        assert r.status_code == 401 and r.json()["error"]["code"] == "expired", claims


def test_signing_out_ends_the_demo_session_for_copies_of_its_cookie_too(world):
    _cfg, app, _model = world
    guest = start(app)
    copy = guest.cookies[session.COOKIE]
    assert guest.post("/api/account/logout", headers=OWN).status_code == 204
    thief = visitor(app)
    thief.cookies.set(session.COOKIE, copy)
    assert thief.get("/api/me").status_code == 401


def test_a_demo_cookie_means_nothing_once_the_demo_is_off(make, tmp_path):
    _cfg, app, _model = make()
    cookie = start(app).cookies[session.COOKIE]
    off = create_app(load_config(oidc_env(tmp_path, PA_SHARED_STATE="database")))
    try:
        client = visitor(off)
        client.cookies.set(session.COOKIE, cookie)
        r = client.get("/api/me")
        assert r.status_code == 401 and r.json()["error"]["code"] == "issuer_not_allowed"
    finally:
        off.state.chat_hub.close()
        off.state.task_hub.close()


def test_an_unreadable_registry_refuses_instead_of_guessing(make, monkeypatch):
    cfg, app, _model = make()
    guest = start(app)

    def broken(*_a, **_k):
        raise RuntimeError("database gone")

    monkeypatch.setattr(app.state.guests, "expires_at", broken)
    r = guest.get("/api/me")
    assert r.status_code == 503 and r.json()["error"]["code"] == "session_unverified"
    monkeypatch.setattr(app.state.guests, "create", broken)
    r = visitor(app).post("/auth/guest", headers=OWN)
    assert r.status_code == 503 and session.COOKIE not in set_cookies(r)


# --- creating is limited for everybody together --------------------------------------------------------------------------

def test_only_so_many_demos_at_once(make):
    cfg, app, _model = make(PA_GUEST_MAX_ACTIVE="2")
    later = [0.0]
    app.state.guests._clock = lambda: time.time() + later[0]
    start(app), start(app)
    r = visitor(app).post("/auth/guest", headers=OWN)
    assert r.status_code == 429 and r.json()["error"]["code"] == "demo_full" and session.COOKIE not in set_cookies(r)
    assert len(guests_of(cfg)) == 2 and 1 <= int(r.headers["retry-after"]) <= 5
    expire(cfg, guests_of(cfg)[0][0], ago=1)
    later[0] = 6.0  # a "full" answer is remembered for a few seconds
    start(app)  # an ended one makes room


# --- a guest's day -----------------------------------------------------------------------------------------------------

def test_a_guest_has_so_many_messages_a_day_and_a_signed_in_person_is_not_counted(world):
    cfg, app, fake = world
    guest, alice = start(app), google(app, cfg)
    for number in range(3):
        status, done = send(guest, f"say something {number}")
        assert status == 200 and done["kind"] == "answer", done
    status, error = send(guest, "and one more")
    assert status == 429 and error["code"] == "guest_limit" and len(fake.sent) == 3
    for number in range(4):
        assert send(alice, f"my message {number}")[0] == 200
    assert len(fake.sent) == 7


def test_all_guests_together_have_a_day_and_signed_in_people_keep_theirs(world):
    cfg, app, fake = world
    app.state.chat_hub.guest_ledger.total = 3  # lowered for the test
    first, second, alice = start(app), start(app), google(app, cfg)
    for guest, message in ((first, "one"), (first, "two"), (second, "three")):
        assert send(guest, message)[1]["kind"] == "answer"
    status, done = send(second, "four")
    assert status == 200 and "today's message limit" in done["text"] and len(fake.sent) == 3
    assert rows(cfg, "SELECT requests FROM pa_usage_totals WHERE scope = 'guest_messages'") == [(3,)]
    assert send(alice, "mine")[1]["kind"] == "answer"


def test_the_guest_model_budget_is_its_own_and_tighter(make):
    cfg, app, fake = make(PA_GUEST_DAILY_MODEL_REQUESTS="1")
    guest, alice = start(app), google(app, cfg)
    assert send(guest, "hello there")[1]["kind"] == "answer"
    status, done = send(guest, "hello again")
    assert status == 200 and done["kind"] == "error" and "daily limit" in done["text"] and len(fake.sent) == 1
    assert send(alice, "hello there")[1]["kind"] == "answer"
    assert guest.get("/api/usage").json()["limits"]["daily_requests"] == 1
    assert alice.get("/api/usage").json()["limits"]["daily_requests"] == cfg.usage.user.daily_requests > 1


def test_a_guests_chat_never_searches_the_web(make):
    cfg, app, _model = make()
    guest, alice = start(app), google(app, cfg)
    send(guest, "hello"), send(alice, "hello")
    [(tenant_id, _)] = guests_of(cfg)
    sessions = {t: c.worker.session for t, c in app.state.chat_hub._chats.items()}
    assert sessions[tenant_id].research is None
    assert sessions[tenant("alice").id].research is not None  # unchanged for a signed-in person


def test_tasks_and_task_runs_are_limited(world):
    cfg, app, fake = world
    guest = start(app)

    def create(token, request=PLAN):
        return guest.post("/api/tasks", json={"request": request, "client_token": token}, headers=OWN)

    assert create("token-not-a-task", "hello there").status_code == 422  # refused before a task: not counted
    ids = []
    for token in ("token-first-one", "token-second-one"):
        r = create(token, PLAN if not ids else "plan my day: read for 30 minutes, cook for 1 hour")
        assert r.status_code == 201, r.text
        ids.append(r.json()["task"]["id"])
    r = create("token-third-one", "plan my day: walk for 10 minutes, rest for 20 minutes")
    assert r.status_code == 429 and r.json()["error"]["code"] == "guest_limit"
    assert guest.post(f"/api/tasks/{ids[0]}/execute", headers=OWN).status_code == 409  # not approved: not counted
    for task_id in ids:
        fingerprint = guest.get(f"/api/tasks/{task_id}/preview").json()["fingerprint"]
        assert guest.post(f"/api/tasks/{task_id}/approve", json={"fingerprint": fingerprint}, headers=OWN).status_code == 200
        r = guest.post(f"/api/tasks/{task_id}/execute", headers=OWN)
        assert r.status_code == 202, r.text
        assert finished(guest, task_id)["finished"]
    r = guest.post(f"/api/tasks/{ids[0]}/execute", headers=OWN)
    assert r.status_code == 429 and r.json()["error"]["code"] == "guest_limit"
    assert rows(cfg, "SELECT tasks, task_runs FROM pa_guests") == [(2, 2)] and fake.sent == []


def test_the_days_counts_start_again_tomorrow(make):
    cfg, app, _model = make(PA_GUEST_DAILY_MESSAGES="1")
    guest = start(app)
    assert send(guest, "one")[0] == 200 and send(guest, "two")[0] == 429
    write(cfg, "UPDATE pa_guests SET day = '2000-01-01'")
    assert send(guest, "three")[0] == 200


# --- removing expired guests ----------------------------------------------------------------------------------------------

def test_only_expired_guests_are_removed_with_everything_of_theirs(world):
    cfg, app, _model = world
    alice = google(app, cfg)
    send(alice, "alice keeps this")
    storage_for(SqlStore(_connector(cfg), tenant("alice"))).notes.create("alice-note", "kept")
    gone = start(app)
    [(gone_id, _)] = guests_of(cfg)
    send(gone, "this goes")
    gone.post("/api/tasks", json={"request": PLAN, "client_token": "abcdefgh12"}, headers=OWN)
    stays = start(app)
    stays_id = next(t for t, _ in guests_of(cfg) if t != gone_id)
    alice_before, stays_before = stored(cfg, tenant("alice").id), stored(cfg, stays_id)
    assert stored(cfg, gone_id)["turns"] > 0 and stored(cfg, gone_id)["tasks"] == 1

    expire(cfg, gone_id, ago=10)  # just expired: still within the grace
    assert remove_expired_guests(app) == 0 and stored(cfg, gone_id)["notes"] > 0
    expire(cfg, gone_id)
    assert remove_expired_guests(app) == 1
    assert stored(cfg, gone_id) == {"todos": 0, "notes": 0, "turns": 0, "tasks": 0}
    assert [t for t, _ in guests_of(cfg)] == [stays_id]
    assert rows(cfg, "SELECT COUNT(*) FROM pa_usage_totals WHERE scope = 'user' AND key = ?", (gone_id,)) == [(0,)]
    assert rows(cfg, "SELECT COUNT(*) FROM pa_chat_runs WHERE tenant_id = ?", (gone_id,)) == [(0,)]
    assert stored(cfg, tenant("alice").id) == alice_before and stored(cfg, stays_id) == stays_before
    assert alice.get("/api/notes/alice-note").status_code == 200 and stays.get("/api/me").status_code == 200
    assert remove_expired_guests(app) == 0


@pytest.mark.parametrize("work", ["task", "reply"])
def test_a_guest_with_live_work_is_left_until_it_ends(world, work):
    cfg, app, _model = world
    start(app)
    [(tenant_id, _)] = guests_of(cfg)
    app.state.guests.ensure_schema()
    later = time.time() + 120
    if work == "task":
        write(cfg, "INSERT INTO pa_task_leases (task_id, owner, holder, fence, lease_expires_at) VALUES (?, ?, ?, 1, ?)",
              ("live-task", tenant_id, "another-worker", later))
    else:
        write(cfg, "INSERT INTO pa_chat_runs (tenant_id, run_id, holder, lease_expires_at, status, updated_at) "
                   "VALUES (?, 'r', 'another-worker', ?, 'running', ?)", (tenant_id, later, time.time()))
    expire(cfg, tenant_id)
    assert remove_expired_guests(app) == 0 and stored(cfg, tenant_id)["notes"] == 2
    write(cfg, "UPDATE pa_task_leases SET lease_expires_at = 0")
    write(cfg, "UPDATE pa_chat_runs SET lease_expires_at = 0")
    write(cfg, "UPDATE pa_guests SET purge_until = 0")  # the busy retry delay has passed
    assert remove_expired_guests(app) == 1 and stored(cfg, tenant_id)["notes"] == 0


def test_a_registry_row_that_isnt_a_guest_is_never_deleted(world, caplog):
    cfg, app, _model = world
    start(app)
    alice = tenant("alice")
    seed(SqlStore(_connector(cfg), alice), "alice")
    write(cfg, "INSERT INTO pa_guests (tenant_id, subject, created_at, expires_at) VALUES (?, ?, 0, 0)",
          (alice.id, "f" * 32))
    before = stored(cfg, alice.id)
    caplog.set_level(logging.ERROR)
    assert remove_expired_guests(app) == 0 and stored(cfg, alice.id) == before
    assert "doesn't match a guest identity" in caplog.text and alice.id not in caplog.text


def test_several_workers_removing_at_once_remove_each_guest_once(world):
    cfg, app, _model = world
    for _ in range(6):
        start(app)
    for tenant_id, _ in guests_of(cfg):
        expire(cfg, tenant_id)
    erased: list[str] = []

    def erase(tenant_id):
        erased.append(tenant_id)
        time.sleep(0.02)

    def worker():
        Guests(shared_database(cfg), cfg.guest).purge(erase)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert sorted(erased) == sorted(set(erased)) and len(erased) == 6 and guests_of(cfg) == []


def test_a_failed_removal_is_kept_and_tried_again(make, caplog):
    cfg, app, _model = make()
    start(app)
    [(tenant_id, _)] = guests_of(cfg)
    expire(cfg, tenant_id)

    def broken(_tenant_id):
        raise RuntimeError("DETAIL: Key (name)=(trip ideas) already exists")

    caplog.set_level(logging.WARNING)
    assert app.state.guests.purge(broken) == 0 and len(guests_of(cfg)) == 1
    assert "RuntimeError" in caplog.text and "trip ideas" not in caplog.text
    write(cfg, "UPDATE pa_guests SET purge_until = 0")  # the claim has lapsed
    assert remove_expired_guests(app) == 1


def test_the_apps_sweeper_removes_expired_guests(make):
    cfg, app, _model = make()
    start(app)
    [(tenant_id, _)] = guests_of(cfg)
    expire(cfg, tenant_id)
    app.state.task_hub.SWEEP_S = 0.05
    app.state.task_hub.start()
    deadline = time.monotonic() + 20
    while guests_of(cfg) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert guests_of(cfg) == []


# --- logs ----------------------------------------------------------------------------------------------------------------

def test_nothing_about_a_demo_session_reaches_the_logs(make, caplog):
    cfg, app, _model = make()
    caplog.set_level(logging.DEBUG, logger="personal_agent")
    guest = start(app)
    send(guest, "hello")
    cookie = guest.cookies[session.COOKIE]
    claims = session.unseal(cookie, SESSION_SECRET, 3600)
    guest.get("/api/me")
    guest.post("/api/account/logout", headers=OWN)
    expire(cfg, guests_of(cfg)[0][0])
    remove_expired_guests(app)
    [subject, sid] = claims["sub"], claims["sid"]
    tenant_id = Tenant.from_claims(GUEST_ISSUER, subject).id
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "demo account started" in text
    for secret in (cookie, cookie[:40], subject, sid, tenant_id, SESSION_SECRET):
        assert secret not in text
