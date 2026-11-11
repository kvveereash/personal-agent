"""G3.1: sign-in (personal_agent/auth.py, ui/auth_gate.py, the hosted app), offline. Identities are synthetic claims
handed to the page in place of Streamlit's st.user; no identity provider, Authlib or network is involved. Checked:
valid, missing, forged and expired identities; the tenant mapping; logout; several people at once; a tab switching
person; nothing protected shown or created before sign-in; the app unchanged with sign-in off."""
import datetime
import hashlib
import threading

import pytest
from test_demo import env, page  # noqa: F401  (fixtures: the demo's key, root and fake Groq; the page runner)

from personal_agent import auth
from personal_agent.auth import AuthError, AuthSettings, bind_session, identify, load_auth_settings
from personal_agent.tenancy import Tenant
from personal_agent.ui import auth_gate

GOOGLE = "https://accounts.google.com"
NOW = datetime.datetime(2026, 11, 11, 12, 0, tzinfo=datetime.timezone.utc)
ON = AuthSettings("oidc", frozenset({GOOGLE}), 12 * 3600)


def claims(sub="alice-123", iss=GOOGLE, issued=NOW - datetime.timedelta(minutes=5), **extra):
    return {"is_logged_in": True, "iss": iss, "sub": sub, "iat": int(issued.timestamp()), "name": "Alice Example",
            "email": "alice@example.com", "email_verified": True, **extra}


# --- identity checks ---

def test_a_valid_identity_maps_to_its_tenant():
    user = identify(claims(), ON, NOW)
    assert user.tenant == Tenant.from_claims(GOOGLE, "alice-123")
    assert user.tenant.id == hashlib.sha256(f"{GOOGLE}|alice-123".encode()).hexdigest()
    assert user.display_name == "Alice Example" and user.email == "alice@example.com"
    assert user.expires_at == user.signed_in_at + datetime.timedelta(hours=12)


def test_display_details_never_change_the_tenant():
    a = identify(claims(), ON, NOW)
    b = identify(claims(name="Someone Else", email="mallory@example.com",
                        tenant_id="0" * 64, tenant="local", user_id="bob"), ON, NOW)  # extra keys are ignored
    assert a.tenant == b.tenant


@pytest.mark.parametrize("bad,code", [
    (None, "not_signed_in"), ({}, "not_signed_in"), ({"is_logged_in": False}, "not_signed_in"),
    ({"is_logged_in": "true", "iss": GOOGLE, "sub": "x", "iat": 1}, "not_signed_in"),  # a string is not True
    (claims(sub=""), "missing_claims"), (claims(sub=None), "missing_claims"), (claims(iss=None), "missing_claims"),
    (claims(sub=123), "missing_claims"),
])
def test_missing_identities_are_refused(bad, code):
    with pytest.raises(AuthError) as err:
        identify(bad, ON, NOW)
    assert err.value.code == code


@pytest.mark.parametrize("bad,code", [
    (claims(iss="https://evil.example"), "issuer_not_allowed"),
    (claims(iss="https://accounts.google.com.evil.example"), "issuer_not_allowed"),
    (claims(iss="http://accounts.google.com"), "issuer_not_allowed"),
    (claims(issued=NOW + datetime.timedelta(hours=1)), "issued_in_future"),
    ({**claims(), "iat": "yesterday"}, "no_issue_time"),
    ({k: v for k, v in claims().items() if k != "iat"}, "no_issue_time"),
])
def test_forged_identities_are_refused(bad, code):
    with pytest.raises(AuthError) as err:
        identify(bad, ON, NOW)
    assert err.value.code == code


def test_an_expired_session_is_refused():
    with pytest.raises(AuthError) as err:
        identify(claims(issued=NOW - datetime.timedelta(hours=12, seconds=1)), ON, NOW)
    assert err.value.code == "expired"
    assert identify(claims(issued=NOW - datetime.timedelta(hours=11, minutes=59)), ON, NOW)  # just inside


def test_a_small_clock_skew_is_accepted():
    assert identify(claims(issued=NOW + datetime.timedelta(minutes=4)), ON, NOW)


def test_an_unverified_email_is_refused_when_required():
    strict = AuthSettings("oidc", frozenset({GOOGLE}), 3600, require_verified_email=True)
    with pytest.raises(AuthError) as err:
        identify(claims(email_verified=False), strict, NOW)
    assert err.value.code == "email_not_verified"
    assert identify(claims(email_verified=False), ON, NOW)  # not required by default


def test_sign_in_off_identifies_nobody():
    with pytest.raises(AuthError) as err:
        identify(claims(), AuthSettings(), NOW)
    assert err.value.code == "disabled"


# --- configuration ---

def test_sign_in_is_off_unless_turned_on():
    assert load_auth_settings({}) == AuthSettings()
    settings = load_auth_settings({"PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": f"{GOOGLE}, https://login.example"})
    assert settings.enabled and settings.issuers == {GOOGLE, "https://login.example"}
    assert settings.max_session_s == 12 * 3600


@pytest.mark.parametrize("env_vars", [
    {"PA_AUTH_MODE": "maybe"},
    {"PA_AUTH_MODE": "oidc"},  # no trusted issuer
    {"PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": "http://accounts.google.com"},
    {"PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": GOOGLE, "PA_AUTH_MAX_SESSION_HOURS": "0"},
    {"PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": GOOGLE, "PA_AUTH_MAX_SESSION_HOURS": "1000"},
    {"PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": GOOGLE, "PA_AUTH_MAX_SESSION_HOURS": "soon"},
])
def test_unsafe_configuration_stops_rather_than_weakens(env_vars):
    with pytest.raises(AuthError) as err:
        load_auth_settings(env_vars)
    assert err.value.code == "config"


def test_readiness_names_what_is_missing_without_values():
    problems = auth_gate.readiness_problems({})
    assert any("[auth] secrets section is missing" in p for p in problems)
    secrets = {"auth": {"redirect_uri": "https://app.example/oauth2callback", "cookie_secret": "s3cr3t-value",
                        "google": {"client_id": "id", "client_secret": "client-s3cr3t",
                                   "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration"}}}
    problems = auth_gate.readiness_problems(secrets)
    assert all("s3cr3t" not in p for p in problems)
    assert [p for p in problems if not p.startswith("Authlib")] == []  # only Authlib may be missing here


# --- the session binding ---

class Worker:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


def test_a_tab_keeps_its_state_for_the_same_person():
    state, alice = {}, identify(claims(), ON, NOW)
    bind_session(state, alice)
    state["messages"] = ["hello"]
    assert bind_session(state, alice) is False and state["messages"] == ["hello"]


def test_logout_drops_everything_of_that_person():
    state, alice = {}, identify(claims(), ON, NOW)
    bind_session(state, alice)
    worker = Worker()
    state.update(worker=worker, sandbox="/x/alice", messages=["private"], task_service=object(), chats={1: []})
    assert bind_session(state, None) is True
    assert worker.stopped and not any(k in state for k in ("worker", "sandbox", "messages", "task_service", "chats"))
    assert auth.TENANT_KEY not in state


def test_a_different_person_in_the_same_tab_never_sees_the_previous_one():
    state = {}
    bind_session(state, identify(claims("alice-123"), ON, NOW))
    state.update(worker=Worker(), sandbox="/x/alice", messages=["alice's secret"])
    assert bind_session(state, identify(claims("bob-456"), ON, NOW)) is True
    assert "messages" not in state and "sandbox" not in state
    assert state[auth.TENANT_KEY] == Tenant.from_claims(GOOGLE, "bob-456").id


def test_simultaneous_people_have_separate_sessions():
    states = {name: {} for name in ("alice", "bob", "carol", "dave")}
    errors = []

    def work(name):
        try:
            for _ in range(50):
                user = identify(claims(f"{name}-id"), ON, NOW)
                bind_session(states[name], user)
                states[name].setdefault("messages", []).append(name)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in states]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for name, state in states.items():
        assert set(state["messages"]) == {name} and len(state["messages"]) == 50
    assert len({s[auth.TENANT_KEY] for s in states.values()}) == 4


# --- the hosted page with sign-in on (AppTest; claims stand in for st.user) ---

@pytest.fixture
def signed(monkeypatch, env):
    """Sign-in on, configured, and a claims source the test controls."""
    monkeypatch.setenv("PA_AUTH_MODE", "oidc")
    monkeypatch.setenv("PA_AUTH_ISSUERS", GOOGLE)
    monkeypatch.setattr(auth_gate, "readiness_problems", lambda secrets=None: [])
    current = {"claims": {"is_logged_in": False}}
    monkeypatch.setattr(auth_gate, "read_claims", lambda: current["claims"])
    logouts = []
    monkeypatch.setattr(auth_gate.st, "logout", lambda: logouts.append(1))
    fresh = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)
    current["sign_in"] = lambda sub: current.update(claims=claims(sub, issued=fresh))
    current["sign_out"] = lambda: current.update(claims={"is_logged_in": False})
    current["logouts"] = logouts
    return current


def test_nothing_protected_is_shown_or_created_before_sign_in(page, env, signed):
    at = page()
    assert any(b.label == "Sign in" for b in at.button)
    assert "worker" not in at.session_state and "sandbox" not in at.session_state
    assert not at.chat_input  # no chat at all
    assert not (env["root"] / "tenants").exists() and not list(env["root"].glob("visitor-*"))


def test_a_signed_in_person_gets_their_own_space(page, env, signed):
    signed["sign_in"]("alice-123")
    at = page()
    alice = Tenant.from_claims(GOOGLE, "alice-123")
    assert at.session_state[auth.TENANT_KEY] == alice.id
    box = at.session_state["sandbox"]
    assert box.parent == (env["root"] / "tenants").resolve() and box.name == alice.id
    assert not list(env["root"].glob("visitor-*"))  # no anonymous folder for a signed-in person


def test_two_people_at_once_never_share_storage(page, env, signed):
    signed["sign_in"]("alice-123")
    alice = page()
    signed["sign_in"]("bob-456")
    bob = page()
    assert alice.session_state["sandbox"] != bob.session_state["sandbox"]
    assert alice.session_state[auth.TENANT_KEY] != bob.session_state[auth.TENANT_KEY]


def test_sign_out_ends_access_to_protected_views(page, env, signed):
    signed["sign_in"]("alice-123")
    at = page()
    assert "worker" in at.session_state and at.chat_input  # signed in: the chat is there
    signed["sign_out"]()
    at.run()
    assert any(b.label == "Sign in" for b in at.button) and not at.chat_input
    for key in ("worker", "sandbox", "messages", auth.TENANT_KEY):
        assert key not in at.session_state, key


def test_a_new_person_in_the_same_tab_starts_clean(page, env, signed):
    signed["sign_in"]("alice-123")
    at = page()
    alice_box = at.session_state["sandbox"]
    signed["sign_in"]("bob-456")
    at.run()
    assert at.session_state["sandbox"] != alice_box
    assert at.session_state[auth.TENANT_KEY] == Tenant.from_claims(GOOGLE, "bob-456").id


def test_an_expired_session_is_signed_out(page, env, signed):
    signed["claims"] = claims("alice-123", issued=datetime.datetime.now(datetime.timezone.utc)
                              - datetime.timedelta(hours=13))
    at = page()
    assert signed["logouts"] and any("expired" in i.value for i in at.info)
    assert "sandbox" not in at.session_state and not at.chat_input


def test_a_refused_issuer_sees_no_protected_view(page, env, signed):
    signed["claims"] = claims("x", iss="https://evil.example",
                              issued=datetime.datetime.now(datetime.timezone.utc))
    at = page()
    assert any("not accepted" in i.value for i in at.info) and not at.chat_input
    assert "sandbox" not in at.session_state


def test_sign_in_on_but_not_configured_stops_the_app(page, env, monkeypatch):
    monkeypatch.setenv("PA_AUTH_MODE", "oidc")
    monkeypatch.setenv("PA_AUTH_ISSUERS", GOOGLE)
    monkeypatch.setattr(auth_gate, "readiness_problems", lambda secrets=None: ["the [auth] secrets section is missing"])
    at = page()
    assert any("not configured" in e.value for e in at.error) and not at.chat_input
    assert "sandbox" not in at.session_state


def test_with_sign_in_off_the_demo_is_unchanged(page, env, monkeypatch):
    monkeypatch.delenv("PA_AUTH_MODE", raising=False)
    at = page()
    assert not any(b.label == "Sign in" for b in at.button)
    assert at.session_state["sandbox"].name.startswith("visitor-") and auth.TENANT_KEY not in at.session_state
