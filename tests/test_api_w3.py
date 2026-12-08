"""W3: real sign-in for the API (api/oidc.py, api/session.py, the CSRF check in api/security.py), offline.

No call reaches Google. The provider is played by this file: an RSA key made per test run signs the ID token, the
provider's metadata (with that key's public half) is placed in Authlib's client so it never fetches it, and the token
exchange is replaced by a function returning the signed token. Any other outgoing HTTP request fails the test.
Everything Authlib really checks still runs: state, nonce, PKCE, the token's signature, issuer, audience and expiry.
Then the app's own rules (auth.identify, the allowlist hook) and the session cookie.

Checked: the sign-in round trip; the tenant id derived from the verified claims (Tenant.from_claims) for the same account;
each failure lands on a short code and never shows the provider's text; cookie flags; a tampered, foreign or expired
cookie is refused; sign-out and the CSRF/Origin check; configuration refused when half done or unsafe."""

from __future__ import annotations

import datetime
import json
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient
from joserfc import jwt
from joserfc.jwk import RSAKey
from test_api_w2 import FAKE_KEY, GOOGLE, PEOPLE, all_routes, env_for, seed, tenant, write_routes

from personal_agent.api import create_app, session
from personal_agent.api.config import ApiConfigError, load_config
from personal_agent.auth import identify
from personal_agent.sql_store import SqlStore, sqlite_connector
from personal_agent.tenancy import Tenant

APP = "http://localhost:8000"
CLIENT_ID = "w3-test-client.apps.example.test"
CLIENT_SECRET = "w3-test-client-secret-not-real-0000"
SESSION_SECRET = "w3-test-session-secret-not-real-0123456789"
METADATA_URL = GOOGLE + "/.well-known/openid-configuration"
KEY = RSAKey.generate_key(2048, parameters={"kid": "w3-test-key"})
OTHER_KEY = RSAKey.generate_key(2048, parameters={"kid": "w3-test-key"})  # same kid, different key: a forgery


def oidc_env(tmp_path, public=APP, **overrides) -> dict:
    return env_for(tmp_path, PA_API_PUBLIC_URL=public, PA_OIDC_CLIENT_ID=CLIENT_ID,
                   PA_OIDC_CLIENT_SECRET=CLIENT_SECRET, PA_OIDC_METADATA_URL=METADATA_URL,
                   PA_SESSION_SECRET=SESSION_SECRET, **overrides)


def metadata(issuer: str = GOOGLE) -> dict:
    return {"issuer": issuer, "authorization_endpoint": issuer + "/o/oauth2/v2/auth",
            "token_endpoint": "https://oauth2.example.test/token", "jwks": {"keys": [KEY.as_dict(private=False)]},
            "id_token_signing_alg_values_supported": ["RS256"], "_loaded_at": time.time()}


class Provider:
    """Plays Google for one app: issues the ID token the next code exchange returns, and records the exchange."""

    def __init__(self, app):
        self.client = app.state.oauth.create_client("oidc")
        self.client.server_metadata = metadata()
        self.exchanges: list[dict] = []
        self.next_claims: dict = {}
        self.sign_with = KEY
        self.client.fetch_access_token = self._exchange

    async def _exchange(self, **params):
        self.exchanges.append(params)
        token = jwt.encode({"alg": "RS256", "kid": "w3-test-key"}, self.next_claims, self.sign_with)
        return {"access_token": "test-access-token", "token_type": "Bearer", "expires_in": 3600, "id_token": token}


def id_claims(who: str, nonce: str, *, age_s: int = 5, **changes) -> dict:
    sub, name, email = PEOPLE[who]
    now = int(time.time())
    out = {"iss": GOOGLE, "aud": CLIENT_ID, "sub": sub, "iat": now - age_s, "exp": now + 3600, "nonce": nonce,
           "email": email, "email_verified": True, "name": name}
    out.update(changes)
    return {k: v for k, v in out.items() if v is not None}


@pytest.fixture(autouse=True)
def no_outgoing_http(monkeypatch):
    """Authlib talks to the provider through httpx.AsyncClient; the test client uses the sync one in-process."""
    async def refuse(self, request, *a, **kw):
        raise AssertionError(f"unexpected outgoing request to {request.url.host}")
    monkeypatch.setattr(httpx.AsyncClient, "send", refuse)


def build(tmp_path, public=APP, **overrides):
    cfg = load_config(oidc_env(tmp_path, public=public, **overrides))
    for who in PEOPLE:
        seed(SqlStore(sqlite_connector(cfg.storage.path), tenant(who)), who)
    app = create_app(cfg)
    return cfg, Provider(app), TestClient(app, base_url=public, raise_server_exceptions=False)


@pytest.fixture()
def world(tmp_path):
    return build(tmp_path)


def start_login(client) -> dict:
    r = client.get("/auth/login", follow_redirects=False)
    assert r.status_code in (302, 307)
    query = parse_qs(urlsplit(r.headers["location"]).query)
    return {k: v[0] for k, v in query.items()}


def sign_in(world, who="alice", **changes):
    _cfg, provider, client = world
    params = start_login(client)
    provider.next_claims = id_claims(who, params["nonce"], **changes)
    return client.get("/auth/callback", params={"code": "test-code", "state": params["state"]}, follow_redirects=False)


def set_cookies(response) -> dict[str, str]:
    return {c.split("=", 1)[0]: c for c in response.headers.get_list("set-cookie")}


def cleared(cookie: str) -> bool:
    cookie = cookie.lower()
    return "max-age=0" in cookie or "expires=thu, 01 jan 1970" in cookie


# --- the round trip ---

def test_login_sends_the_browser_to_the_provider_with_state_nonce_and_pkce(world):
    _cfg, _provider, client = world
    r = client.get("/auth/login", follow_redirects=False)
    location = urlsplit(r.headers["location"])
    q = {k: v[0] for k, v in parse_qs(location.query).items()}
    assert f"{location.scheme}://{location.netloc}{location.path}" == GOOGLE + "/o/oauth2/v2/auth"
    assert q["client_id"] == CLIENT_ID and q["redirect_uri"] == APP + "/auth/callback"
    assert q["response_type"] == "code" and set(q["scope"].split()) == {"openid", "email", "profile"}
    assert q["code_challenge_method"] == "S256" and len(q["code_challenge"]) >= 43
    assert len(q["state"]) >= 20 and len(q["nonce"]) >= 20 and q["prompt"] == "select_account"
    assert CLIENT_SECRET not in r.headers["location"]
    handshake = set_cookies(r)[session.OAUTH_COOKIE].lower()
    assert "httponly" in handshake and "samesite=lax" in handshake and "max-age=600" in handshake


def test_sign_in_round_trip_gives_the_person_their_own_data(world):
    cfg, provider, client = world
    r = sign_in(world, "alice")
    assert r.status_code == 303 and r.headers["location"] == "/"
    exchange = provider.exchanges[0]
    assert exchange["code"] == "test-code" and exchange["redirect_uri"] == APP + "/auth/callback"
    assert len(exchange["code_verifier"]) >= 43  # PKCE: the verifier only this server knew
    me = client.get("/api/me").json()
    assert me["email"] == "alice@example.test" and me["display_name"] == "Alice Test" and "tenant" not in me
    titles = [t["title"] for t in client.get("/api/todos", params={"include_done": "true"}).json()["todos"]]
    assert titles and all(t.startswith("alice ") for t in titles)


def test_the_tenant_is_the_one_derived_from_the_accounts_verified_claims(world):
    cfg, _provider, client = world
    r = sign_in(world, "bob")
    token = client.cookies.get(session.COOKIE)
    kept = session.unseal(token, SESSION_SECRET, cfg.auth.max_session_s)
    user = identify({**kept, "is_logged_in": True}, cfg.auth)
    assert user.tenant == Tenant.from_claims(GOOGLE, PEOPLE["bob"][0]) == tenant("bob")
    assert r.status_code == 303 and client.get("/api/notes").json()["notes"] == ["bob-plans"]


def test_session_cookie_flags_and_contents(world):
    cfg, _provider, client = world
    r = sign_in(world, "alice")
    cookie = set_cookies(r)[session.COOKIE]
    lowered = cookie.lower()
    assert "httponly" in lowered and "samesite=lax" in lowered and "path=/" in lowered
    assert "secure" not in lowered  # plain http only on localhost; see the https test below
    max_age = int(lowered.split("max-age=")[1].split(";")[0])
    assert cfg.auth.max_session_s - 60 <= max_age <= cfg.auth.max_session_s
    value = client.cookies.get(session.COOKIE)
    for plain in ("alice", PEOPLE["alice"][0], tenant("alice").id):
        assert plain not in value  # encrypted: nothing readable, and no tenant id at all
    kept = session.unseal(value, SESSION_SECRET, cfg.auth.max_session_s)
    # W8b adds "at": when this server issued the session (account deletion ends those issued before it)
    assert set(kept) == set(session.KEPT_CLAIMS) | {"sid", "at"} and "nonce" not in kept and "aud" not in kept
    assert abs(kept["at"] - time.time()) < 60
    assert cleared(set_cookies(r)[session.OAUTH_COOKIE])  # the handshake is over


def test_each_sign_in_is_a_new_session(world):
    first = (sign_in(world, "alice"), world[2].cookies.get(session.COOKIE))[1]
    second = (sign_in(world, "alice"), world[2].cookies.get(session.COOKIE))[1]
    sid = [session.unseal(c, SESSION_SECRET, 3600)["sid"] for c in (first, second)]
    assert sid[0] != sid[1]


def test_https_deployments_get_secure_cookies(tmp_path):
    cfg, _provider, client = build(tmp_path, public="https://app.example.test")
    assert cfg.oidc.secure
    r = sign_in((cfg, _provider, client), "alice")
    assert r.status_code == 303
    assert "secure" in set_cookies(r)[session.COOKIE].lower()
    assert client.get("/api/me").status_code == 200


# --- failures: a short code, never the provider's words, never a session ---

def assert_failed(r, location="/?signin=failed"):
    assert r.status_code == 303 and r.headers["location"] == location
    cookie = set_cookies(r).get(session.COOKIE, "")
    assert "max-age=0" in cookie.lower() or not cookie  # cleared, never set


@pytest.mark.parametrize("change", [
    dict(nonce="not-the-nonce-we-sent"),
    dict(aud="someone-elses-client"),
    dict(iss="https://accounts.evil.example"),
    dict(exp=int(time.time()) - 600, iat=int(time.time()) - 4000, age_s=None),
    dict(sub=None),
])
def test_an_invalid_id_token_is_refused(world, change):
    _cfg, provider, client = world
    params = start_login(client)
    age = change.pop("age_s", 5)
    claims = id_claims("alice", params["nonce"], age_s=age or 5)
    claims.update(change)
    provider.next_claims = {k: v for k, v in claims.items() if v is not None}
    r = client.get("/auth/callback", params={"code": "c", "state": params["state"]}, follow_redirects=False)
    assert_failed(r)
    assert client.get("/api/me").status_code == 401


def test_a_token_signed_by_another_key_is_refused(world):
    _cfg, provider, client = world
    provider.sign_with = OTHER_KEY
    assert_failed(sign_in(world, "alice"))
    assert client.get("/api/me").status_code == 401


def test_a_wrong_or_replayed_state_is_refused(world):
    _cfg, provider, client = world
    params = start_login(client)
    provider.next_claims = id_claims("alice", params["nonce"])
    assert_failed(client.get("/auth/callback", params={"code": "c", "state": "forged-state"}, follow_redirects=False))
    assert provider.exchanges == []  # never exchanged a code for a forged state
    params = start_login(client)
    provider.next_claims = id_claims("alice", params["nonce"])
    ok = client.get("/auth/callback", params={"code": "c", "state": params["state"]}, follow_redirects=False)
    assert ok.headers["location"] == "/"
    client.cookies.delete(session.COOKIE)
    assert_failed(client.get("/auth/callback", params={"code": "c", "state": params["state"]}, follow_redirects=False))


def test_a_callback_without_a_handshake_is_refused(tmp_path):
    cfg, provider, client = build(tmp_path)
    r = client.get("/auth/callback", params={"code": "c", "state": "anything"}, follow_redirects=False)
    assert_failed(r)
    assert provider.exchanges == []


def test_the_providers_error_text_is_never_shown_or_logged(world, caplog):
    _cfg, _provider, client = world
    start_login(client)
    secret_words = "internal-detail-from-provider-7f3a"
    r = client.get("/auth/callback", params={"error": "access_denied", "error_description": secret_words},
                   follow_redirects=False)
    assert_failed(r)
    assert secret_words not in r.text and secret_words not in r.headers["location"]
    assert secret_words not in caplog.text


def test_an_issuer_the_app_does_not_trust_is_refused_by_the_apps_own_rule(world):
    _cfg, provider, client = world
    provider.client.server_metadata = metadata(issuer="https://accounts.other.example")
    r = sign_in(world, "alice", iss="https://accounts.other.example")
    assert_failed(r, "/?signin=refused&reason=issuer_not_allowed")


def test_an_unverified_email_is_refused_when_the_app_requires_it(tmp_path):
    world = build(tmp_path, PA_AUTH_REQUIRE_VERIFIED_EMAIL="true")
    assert_failed(sign_in(world, "alice", email_verified=False), "/?signin=refused&reason=email_not_verified")
    assert sign_in(world, "alice").headers["location"] == "/"


def test_the_allowlist_hook(tmp_path):
    cfg, provider, client = world = build(tmp_path, PA_API_ALLOWED_EMAILS="alice@example.test, @team.example.test")
    assert_failed(sign_in(world, "bob"), "/?signin=refused&reason=not_allowed")
    assert_failed(sign_in(world, "alice", email_verified=False), "/?signin=refused&reason=not_allowed")
    assert sign_in(world, "alice").headers["location"] == "/"
    assert client.get("/api/me").status_code == 200
    # a session made before bob was removed from the list stops working on the next request
    client.cookies.set(session.COOKIE, session.seal(id_claims("bob", "n"), SESSION_SECRET))
    r = client.get("/api/me")
    assert r.status_code == 403 and r.json()["error"]["code"] == "not_allowed"
    assert cfg.allows({"email": "Someone@Team.Example.Test", "email_verified": True})
    assert not cfg.allows({"email": "someone@evil.team.example.test.evil", "email_verified": True})


# --- the cookie itself ---

def test_a_tampered_foreign_or_stale_cookie_is_refused(world):
    cfg, _provider, client = world
    sign_in(world, "alice")
    good = client.get("/api/me")
    assert good.status_code == 200
    value = client.cookies.get(session.COOKIE)
    forged = [value[:-6] + ("AAAAAA" if not value.endswith("AAAAAA") else "BBBBBB"),
              session.seal(id_claims("alice", "n"), "another-servers-secret-0123456789-abcdef"),
              "not-a-token", ""]
    for bad in forged:
        client.cookies.clear()
        client.cookies.set(session.COOKIE, bad)
        r = client.get("/api/me")
        assert r.status_code == 401 and r.json()["error"]["code"] == "not_signed_in"
    # older than the session cap: refused by the cookie's own timestamp and by identify's iat rule
    stale = session.fernet(SESSION_SECRET).encrypt_at_time(
        json.dumps({**id_claims("alice", "n"), "sid": "x"}).encode(), int(time.time()) - cfg.auth.max_session_s - 5)
    assert session.unseal(stale.decode(), SESSION_SECRET, cfg.auth.max_session_s) is None
    old_iat = session.seal(id_claims("alice", "n", age_s=cfg.auth.max_session_s + 5), SESSION_SECRET)
    client.cookies.clear()
    client.cookies.set(session.COOKIE, old_iat)
    r = client.get("/api/me")
    assert r.status_code == 401 and r.json()["error"]["code"] == "expired"


def test_a_tenant_id_in_the_cookie_or_request_is_never_used(world):
    cfg, _provider, client = world
    claims = {**id_claims("alice", "n"), "tenant": tenant("bob").id, "tenant_id": tenant("bob").id}
    client.cookies.set(session.COOKIE, session.seal(claims, SESSION_SECRET))
    r = client.get("/api/notes", headers={"X-Tenant-ID": tenant("bob").id}, params={"tenant": tenant("bob").id})
    assert r.json()["notes"] == ["alice-plans"]


# --- sign-out and CSRF ---

def test_sign_out_needs_the_csrf_header_and_the_apps_origin(world):
    _cfg, _provider, client = world
    sign_in(world, "alice")
    refused = [
        {},
        {"Origin": APP},
        {"X-PA-CSRF": "1"},
        {"X-PA-CSRF": "1", "Origin": "https://evil.example"},
        {"X-PA-CSRF": "1", "Origin": "null"},
        {"X-PA-CSRF": "1", "Referer": "https://evil.example/page"},
        {"X-PA-CSRF": "1", "Origin": "http://localhost:8001"},
        {"X-PA-CSRF": "yes", "Origin": APP},
    ]
    for headers in refused:
        r = client.post("/auth/logout", headers=headers)
        assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden", headers
        assert client.get("/api/me").status_code == 200  # still signed in
    r = client.post("/auth/logout", headers={"X-PA-CSRF": "1", "Origin": APP})
    assert r.status_code == 204
    gone = set_cookies(r)
    assert cleared(gone[session.COOKIE]) and cleared(gone[session.OAUTH_COOKIE])
    assert client.get("/api/me").status_code == 401


def test_a_same_origin_referer_is_accepted_when_origin_is_absent(world):
    _cfg, _provider, client = world
    sign_in(world, "alice")
    assert client.post("/auth/logout", headers={"X-PA-CSRF": "1", "Referer": APP + "/account"}).status_code == 204


def test_every_state_changing_method_gets_the_csrf_check(world):
    _cfg, _provider, client = world
    sign_in(world, "alice")
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        r = client.request(method, "/api/notes")
        assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"
        r = client.request(method, "/api/notes", headers={"X-PA-CSRF": "1", "Origin": APP})
        assert r.status_code == 405  # past the check: notes have no write route
    for method, path in (("POST", "/api/todos"), ("POST", "/api/todos/1/complete"), ("DELETE", "/api/todos/1")):
        assert client.request(method, path).status_code == 403, path  # the to-do actions need the header too
    assert client.get("/api/todos").status_code == 200  # reads need no header


def test_the_write_routes_are_sign_out_chat_tasks_and_account(world):
    from test_api_w2 import ACCOUNT_WRITES, CHAT_WRITES, TASK_WRITES, TODO_WRITES

    app = world[2].app
    assert {"/auth/login", "/auth/callback", "/api/me"} <= {path for path, _ in all_routes(app.routes)}
    expected = CHAT_WRITES + TASK_WRITES + ACCOUNT_WRITES + TODO_WRITES + [("/auth/logout", ["POST"])]
    assert write_routes(app) == sorted(expected)


def test_without_sign_in_configured_there_are_no_auth_routes(tmp_path):
    client = TestClient(create_app(load_config(env_for(tmp_path))), raise_server_exceptions=False)
    assert client.get("/auth/login", follow_redirects=False).status_code == 404
    assert client.get("/api/me").status_code == 401


# --- configuration ---

@pytest.mark.parametrize("change,needle", [
    (dict(PA_OIDC_CLIENT_SECRET=None), "half configured"),
    (dict(PA_SESSION_SECRET=None, PA_OIDC_CLIENT_ID=None), "PA_OIDC_CLIENT_ID, PA_SESSION_SECRET"),
    (dict(PA_API_PUBLIC_URL="http://app.example.test"), "over https"),
    (dict(PA_API_PUBLIC_URL="https://app.example.test/app"), "no path"),
    (dict(PA_API_PUBLIC_URL="https://user@app.example.test"), "no path"),
    (dict(PA_OIDC_METADATA_URL="https://evil.example/.well-known/openid-configuration"), "trusted issuer"),
    (dict(PA_OIDC_METADATA_URL="https://accounts.google.com.evil.example/x"), "trusted issuer"),
    (dict(PA_SESSION_SECRET="short"), "at least 32"),
    (dict(PA_API_ALLOWED_EMAILS="alice"), "PA_API_ALLOWED_EMAILS"),
])
def test_unsafe_sign_in_configuration_is_refused_without_values(tmp_path, change, needle):
    env = oidc_env(tmp_path)
    env.update(change)
    with pytest.raises(ApiConfigError) as caught:
        load_config({k: v for k, v in env.items() if v is not None})
    text = str(caught.value)
    assert needle in text
    for secret in (CLIENT_SECRET, SESSION_SECRET, FAKE_KEY):
        assert secret not in text


def test_secrets_never_appear_in_the_config_repr(tmp_path):
    cfg = load_config(oidc_env(tmp_path))
    for text in (repr(cfg), repr(cfg.oidc), str(cfg)):
        assert CLIENT_SECRET not in text and SESSION_SECRET not in text
    assert cfg.oidc.public_url == APP and cfg.oidc.redirect_uri == APP + "/auth/callback"


def test_the_public_url_trailing_slash_is_normalised(tmp_path):
    cfg = load_config(oidc_env(tmp_path, public="http://127.0.0.1:8000/"))
    assert cfg.oidc.public_url == "http://127.0.0.1:8000"


def test_cookie_keys_are_separate_per_purpose():
    assert session.oauth_state_secret(SESSION_SECRET) != SESSION_SECRET
    sealed = session.seal(id_claims("alice", "n"), SESSION_SECRET)
    assert session.unseal(sealed, session.oauth_state_secret(SESSION_SECRET), 3600) is None


def test_today_is_used_for_freshness_not_the_cookie_age(world):
    """identify still applies the iat rule to a cookie whose Fernet timestamp is fresh."""
    cfg, _provider, _client = world
    now = datetime.datetime.now(datetime.timezone.utc)
    kept = session.unseal(session.seal(id_claims("alice", "n", age_s=60), SESSION_SECRET), SESSION_SECRET, 3600)
    assert identify({**kept, "is_logged_in": True}, cfg.auth, now=now).tenant == tenant("alice")
