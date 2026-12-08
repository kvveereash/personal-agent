"""G3.1: sign-in (personal_agent/auth.py), offline. Identities are synthetic claims; no identity provider, Authlib or
network is involved. Checked: valid, missing, forged and expired identities; the tenant mapping; the configuration;
logout; several people at once; a session switching person."""
import datetime
import hashlib
import threading

import pytest

from personal_agent import auth
from personal_agent.auth import AuthError, AuthSettings, bind_session, identify, load_auth_settings
from personal_agent.tenancy import Tenant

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
