"""W8f: the Streamlit app on the shared state (docs/w8-shared-infrastructure-plan.md §14), offline.

The hosted Streamlit page (AppTest, with the fake Groq of test_demo) and the API (TestClient, with W3's stand-in for
Google and real session cookies) on ONE shared SQLite database, as the two apps would share the hosted database.

Checked:
- the default: on PostgreSQL with usage limits on, the Streamlit app now shares the limits through the database;
  otherwise it keeps them local, as before; an explicit setting still wins and is still checked;
- deleting the account in the API ends that person's Streamlit session (and nobody else's), and deleting it in
  Streamlit ends their API sessions; signing in again afterwards works in both;
- a session that can't be checked stops the page (fail closed), with nothing of the person kept in the tab;
- deleting the account in Streamlit removes the person's task leases, and nobody else's;
- one person's daily request limit counts what they did in either app."""

from __future__ import annotations

import datetime
import os

import pytest
from fastapi.testclient import TestClient
from test_api_w2 import FAKE_KEY, PEOPLE
from test_api_w3 import APP, Provider, id_claims, no_outgoing_http, oidc_env, start_login  # noqa: F401
from test_auth import claims
from test_demo import env, page  # noqa: F401  (fixtures: the demo's key, root and fake Groq; the page runner)
from test_g35_app import CLAIMS_KEY, database_mode, open_view, say, shown, usage_on  # noqa: F401
from test_storage_integration import _wait, db, rows  # noqa: F401

from personal_agent import budget
from personal_agent.api import create_app, session
from personal_agent.api.config import load_config
from personal_agent.demo.config import DEMO_KEY_ENV, StorageConfig, default_shared_state, load_shared_state
from personal_agent.shared_state import SessionFloor, ensure_schema, transaction
from personal_agent.tenancy import Tenant
from personal_agent.ui import auth_gate

GOOGLE = "https://accounts.google.com"
GOOD = {"X-PA-CSRF": "1", "Origin": APP}


def sub_of(who: str) -> str:
    return PEOPLE[who][0]  # the same Google account in both apps: one tenant


def tenant_of(who: str) -> Tenant:
    return Tenant.from_claims(GOOGLE, sub_of(who))


def page_sign_in(page, who: str, issued: datetime.datetime | None = None):  # noqa: F811
    """The Streamlit page, signed in as this person (Google's issue time: a minute ago unless given)."""
    at = page()
    when = issued or datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)
    at.session_state[CLAIMS_KEY] = claims(sub_of(who), issued=when)
    at.run()
    _wait(at)
    return at


@pytest.fixture
def one_request_a_day(monkeypatch):
    monkeypatch.setenv("PA_USAGE_USER_DAILY_REQUESTS", "1")


@pytest.fixture
def api(env, db, tmp_path, monkeypatch):  # noqa: F811
    """The API on the page's database, with real sign-in cookies."""
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    limits = {k: v for k, v in os.environ.items() if k.startswith("PA_USAGE_USER_")}  # the test's own, as the page's
    cfg = load_config(oidc_env(tmp_path, PA_DATABASE_PATH=str(db), PA_DEMO_ROOT=os.environ["PA_DEMO_ROOT"], **limits))
    app = create_app(cfg)
    provider = Provider(app)

    def sign_in(who: str) -> TestClient:
        browser = TestClient(app, base_url=APP, raise_server_exceptions=False)
        params = start_login(browser)
        provider.next_claims = id_claims(who, params["nonce"])
        r = browser.get("/auth/callback", params={"code": "c", "state": params["state"]}, follow_redirects=False)
        assert r.status_code == 303 and browser.cookies.get(session.COOKIE)
        return browser

    yield sign_in
    app.state.chat_hub.close()
    budget.disable()


# --- the default ---

def test_streamlit_shares_the_limits_by_default_on_postgresql_with_usage_limits_on():
    pg = StorageConfig("database", url="postgresql://pa_test@127.0.0.1:5432/pa_test")
    file = StorageConfig("database", path="C:/somewhere/shared.db")
    assert default_shared_state(pg, True) == "database"
    assert default_shared_state(pg, False) == "local"  # not stopped by the new default; as before W8
    assert default_shared_state(file, True) == "local"  # one machine's file
    assert default_shared_state(StorageConfig(), False) == "local"  # folders: the anonymous demo
    assert load_shared_state(pg, True, default_shared_state(pg, True), {}) == "database"
    assert load_shared_state(pg, True, default_shared_state(pg, True), {"PA_SHARED_STATE": "local"}) == "local"
    from personal_agent.demo.config import DemoConfigError

    with pytest.raises(DemoConfigError):  # an explicit "database" without usage limits is still refused (D2)
        load_shared_state(pg, False, default_shared_state(pg, False), {"PA_SHARED_STATE": "database"})


# --- sessions across the two apps ---

def test_deleting_the_account_in_the_api_ends_the_streamlit_session(page, env, db, database_mode, api):  # noqa: F811
    alice_page, bob_page = page_sign_in(page, "alice"), page_sign_in(page, "bob")
    assert "tenant_store" in alice_page.session_state
    alice_api = api("alice")
    assert alice_api.request("DELETE", "/api/account", json={"confirm": "DELETE"}, headers=GOOD).status_code == 204
    alice_page.run()
    assert shown(alice_page, "ended when the account was deleted") or any(
        auth_gate.ENDED in i.value for i in alice_page.info)
    assert "tenant_store" not in alice_page.session_state and "worker" not in alice_page.session_state
    bob_page.run()  # nobody else's session ends
    assert "tenant_store" in bob_page.session_state
    # signing in again afterwards (Google's new issue time is after the deletion) works in both apps
    again = page_sign_in(page, "alice", datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=2))
    assert "tenant_store" in again.session_state
    assert api("alice").get("/api/me").status_code == 200


def test_deleting_the_account_in_streamlit_ends_the_api_sessions(page, env, db, database_mode, api):  # noqa: F811
    laptop, phone, bob = api("alice"), api("alice"), api("bob")
    alice_page = page_sign_in(page, "alice")
    open_view(alice_page, "account")
    alice_page.text_input(key="account_delete_word").set_value("DELETE").run()
    alice_page.button(key="account_delete").click().run()
    assert rows(db, "SELECT count(*) FROM pa_session_floor WHERE tenant_id = ?", (tenant_of("alice").id,)) == [(1,)]
    assert [laptop.get("/api/me").status_code, phone.get("/api/me").status_code] == [401, 401]
    assert bob.get("/api/me").status_code == 200
    assert api("alice").get("/api/me").status_code == 200  # a new sign-in works


def test_a_session_that_cant_be_checked_stops_the_page(page, env, db, database_mode, monkeypatch):  # noqa: F811
    def unreadable(self, tenant_id, issued):
        raise OSError("the database is unreachable")

    monkeypatch.setattr(SessionFloor, "ended", unreadable)
    at = page()
    at.session_state[CLAIMS_KEY] = claims(sub_of("alice"), issued=datetime.datetime.now(datetime.timezone.utc)
                                          - datetime.timedelta(minutes=1))
    at.run()
    assert any(auth_gate.UNCHECKED in e.value for e in at.error)
    assert "tenant_store" not in at.session_state and "worker" not in at.session_state


def test_a_session_issued_after_the_cut_off_is_not_ended(tmp_path):
    from personal_agent import db as pa_db

    clock = [1_800_000_000.0]
    floor = SessionFloor(pa_db.Database.sqlite(tmp_path / "shared.db"), clock=lambda: clock[0])
    assert floor.ended("t1", 1_799_999_000.0) is False  # no deletion: nothing ended
    floor.end_all("t1", 3600)
    assert floor.ended("t1", 1_799_999_999.0) is True
    assert floor.ended("t1", 1_800_000_001.0) is False
    assert floor.ended("t2", 1_799_999_999.0) is False  # another person
    clock[0] += 3600 + 61  # past the longest session: the row is no longer needed
    assert floor.ended("t1", 1_799_999_999.0) is False


# --- task leases ---

def test_deleting_the_account_in_streamlit_removes_only_that_persons_task_leases(page, env, db,  # noqa: F811
                                                                                 database_mode):
    from personal_agent import db as pa_db

    database = pa_db.Database.sqlite(db)
    ensure_schema(database)
    with transaction(database) as conn:
        for owner, task in ((tenant_of("alice").id, "a1"), (tenant_of("bob").id, "b1")):
            conn.execute("INSERT INTO pa_task_leases (task_id, owner, holder, fence, lease_expires_at) "
                         "VALUES (?, ?, 'w', 1, 0)", (task, owner))
    alice_page = page_sign_in(page, "alice")
    open_view(alice_page, "account")
    alice_page.text_input(key="account_delete_word").set_value("DELETE").run()
    alice_page.button(key="account_delete").click().run()
    assert rows(db, "SELECT task_id FROM pa_task_leases") == [("b1",)]


# --- limits across the two apps ---

def test_one_persons_daily_requests_count_in_both_apps(page, env, db, database_mode, usage_on,  # noqa: F811
                                                      one_request_a_day, api):
    from test_api_w4 import done, send

    alice_page = page_sign_in(page, "alice")
    say(alice_page, "tell me a short joke")  # the day's one model request, in Streamlit
    sent = len(env["sent"])
    assert sent >= 1
    reply = done(send(api("alice"), "tell me another joke", headers=GOOD))  # refused before the model
    assert reply["kind"] != "answer"
    assert len(env["sent"]) == sent
    assert rows(db, "SELECT requests FROM pa_usage_totals WHERE scope = 'user' AND key = ?",
                (tenant_of("alice").id,)) == [(1,)]
