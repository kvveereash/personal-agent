"""G3.6: the staging configuration checker (scripts/staging_check.py), offline. It must find each unsafe setting, never
print a secret value, and contact nothing unless --connect is given."""

from __future__ import annotations

import importlib.util
import sys
import tomllib

import pytest

from personal_agent.config import PROJECT_ROOT

SECRET_VALUES = ("gsk_test_key_never_shown", "cookie-secret-0123456789abcdefghijklmnopqrstuv",
                 "client-secret-never-shown", "dbpassword-never-shown")


def _module():
    spec = importlib.util.spec_from_file_location("staging_check", PROJECT_ROOT / "scripts" / "staging_check.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["staging_check"] = module  # its dataclass looks its module up while the file runs
    spec.loader.exec_module(module)
    return module


staging = _module()


def good(**changes):
    secrets = {
        "GROQ_DEMO_API_KEY": SECRET_VALUES[0], "PA_DEMO_BACKUP_MODE": "off",
        "PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": "https://accounts.google.com",
        "PA_STORAGE": "database",
        "PA_DATABASE_URL": f"postgresql://app:{SECRET_VALUES[3]}@db.example-host.net/agent?sslmode=require",
        "PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3", "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6",
        "auth": {"redirect_uri": "https://agent-staging.streamlit.app/oauth2callback",
                 "cookie_secret": SECRET_VALUES[1], "client_id": "1234.apps.googleusercontent.com",
                 "client_secret": SECRET_VALUES[2],
                 "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration"},
    }
    for key, value in changes.items():
        if key.startswith("auth_"):
            secrets["auth"] = {**secrets["auth"], key[5:]: value}
        elif value is None:
            secrets.pop(key, None)
        else:
            secrets[key] = value
    return secrets


def run(secrets, env=None, installed=("authlib", "psycopg", "psycopg_pool")):
    return staging.check(secrets, env or {}, has_module=lambda name: name in installed)


def fails(checks):
    return [c.text for c in checks if c.level == "fail"]


def test_a_complete_staging_configuration_passes(tmp_path):
    checks = run(good())
    assert fails(checks) == []
    assert {c.area for c in checks if c.level == "ok"} == {"sign-in", "storage", "usage", "model"}


@pytest.mark.parametrize("changes,problem", [
    (dict(PA_AUTH_MODE="off"), "needs sign-in"),
    (dict(auth_redirect_uri="http://agent-staging.streamlit.app/oauth2callback"), "https address"),
    (dict(auth_redirect_uri="https://localhost:8501/oauth2callback"), "https address"),
    (dict(auth_redirect_uri="https://agent-staging.streamlit.app/callback"), "/oauth2callback"),
    (dict(auth_cookie_secret="short"), "cookie_secret"),
    (dict(auth_client_secret=""), "client_id, client_secret"),
    (dict(PA_AUTH_ISSUERS="https://login.example.com"), "not under any trusted issuer"),
    (dict(PA_STORAGE="folders"), "PA_STORAGE"),
    (dict(PA_DATABASE_URL=None), "isn't durable"),
    (dict(PA_DATABASE_URL="postgresql://app:pw@db.example-host.net/agent"), "sslmode=require"),
    (dict(PA_DATABASE_URL="postgresql://app:pw@127.0.0.1/agent?sslmode=require"), "points at this machine"),
    (dict(PA_USAGE_PRICE_INPUT_PER_M=None), "PRICE_INPUT_PER_M"),
    (dict(PA_USAGE_USER_DAILY_REQUESTS="500"), "at most 0.25"),
    (dict(GROQ_DEMO_API_KEY=None), "GROQ_DEMO_API_KEY is missing"),
    (dict(PA_DEMO_BACKUP_MODE="manual"), "no automatic fallback"),
])
def test_each_unsafe_setting_is_found(changes, problem):
    assert any(problem in text for text in fails(run(good(**changes)))), fails(run(good(**changes)))


def test_missing_packages_are_reported():
    texts = fails(run(good(), installed=()))
    assert any("Authlib is not installed" in t for t in texts) and any("psycopg" in t for t in texts)


def test_usage_limits_off_is_a_warning_not_a_failure():
    checks = run(good(PA_USAGE_CONTROLS="off"))
    assert fails(checks) == [] and any(c.level == "warn" and c.area == "usage" for c in checks)


def test_the_environment_wins_over_the_secrets_file_as_on_the_page():
    checks = run(good(PA_STORAGE="folders"), env={"PA_STORAGE": "database"})
    assert fails(checks) == []


def test_no_secret_value_is_ever_printed(tmp_path):
    secrets_file = tmp_path / "secrets.toml"
    lines = []
    for key, value in good().items():
        if key != "auth":
            lines.append(f'{key} = "{value}"')
    lines.append("[auth]")
    lines += [f'{k} = "{v}"' for k, v in good()["auth"].items()]
    secrets_file.write_text("\n".join(lines), encoding="utf-8")
    printed = []
    code = staging.main(["--secrets", str(secrets_file)], env={}, out=printed.append,
                        has_module=lambda name: True)
    text = "\n".join(printed)
    assert code == 0 and "Ready for staging (offline checks)" in text
    assert not any(secret in text for secret in SECRET_VALUES)


def test_without_connect_nothing_is_contacted(tmp_path, monkeypatch):
    from personal_agent import db
    monkeypatch.setattr(db.Database, "connect", lambda self: pytest.fail("must not connect without --connect"))
    staging.main(["--secrets", str(tmp_path / "none.toml")], env={}, out=lambda _t: None)


def test_connect_reports_an_unreachable_database_without_its_password(monkeypatch):
    from personal_agent import db

    def refuse(self):
        raise db.DatabaseError(f"can't connect to {self.redacted()}: OperationalError")
    monkeypatch.setattr(db.Database, "connect", refuse)
    checks = staging.connect_check(f"postgresql://app:{SECRET_VALUES[3]}@db.example-host.net/agent?sslmode=require")
    assert checks[0].level == "fail" and SECRET_VALUES[3] not in checks[0].text


def test_the_secrets_template_has_every_setting_and_no_real_value():
    template = tomllib.loads((PROJECT_ROOT / "docs" / "g3.6-staging-secrets.example.toml").read_text(encoding="utf-8"))
    for key in ("GROQ_DEMO_API_KEY", "PA_AUTH_MODE", "PA_AUTH_ISSUERS", "PA_STORAGE", "PA_DATABASE_URL",
                "PA_USAGE_CONTROLS", "PA_USAGE_PRICE_INPUT_PER_M", "PA_USAGE_PRICE_OUTPUT_PER_M"):
        assert key in template
    for key in ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url"):
        assert key in template["auth"]
    values = [v for v in template.values() if isinstance(v, str)] + list(template["auth"].values())
    secret_like = ("GROQ_DEMO_API_KEY", "PA_DATABASE_URL")
    assert all("REPLACE" in str(template[k]) for k in secret_like)
    assert all("REPLACE" in str(template["auth"][k]) for k in ("cookie_secret", "client_id", "client_secret"))
    assert not any(v.startswith("gsk_") for v in values)


def test_the_checker_passes_against_the_local_test_database_when_available(monkeypatch):
    """--connect against the local test PostgreSQL (only with PA_TEST_DATABASE_URL): read-only, one connection.
    A local server without TLS is reported as not encrypted, as it must be."""
    import os
    url = os.environ.get("PA_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set PA_TEST_DATABASE_URL to a local test PostgreSQL database to run this")
    from pgtest import test_url
    checks = staging.connect_check(test_url())
    assert checks[0].level == "ok" and "PostgreSQL" in checks[0].text
    assert checks[1].text in ("this connection is encrypted (TLS)", "this connection is NOT encrypted")
    assert "pa_test" not in checks[0].text  # neither the user nor the address is shown


def test_a_local_trial_needs_a_localhost_callback_and_still_a_managed_database():
    local = dict(auth_redirect_uri="http://localhost:8501/oauth2callback")
    assert fails(staging.check(good(**local), {}, has_module=lambda n: True, local=True)) == []
    assert any("staging app's https address" in t for t in fails(run(good(**local))))  # not for staging
    remote = staging.check(good(), {}, has_module=lambda n: True, local=True)
    assert any("http://localhost" in t for t in fails(remote))
    tunnel = staging.check(good(auth_redirect_uri="http://example.com/oauth2callback"), {},
                           has_module=lambda n: True, local=True)
    assert fails(tunnel)
    no_tls = staging.check(good(PA_DATABASE_URL="postgresql://a:b@db.example-host.net/x", **local), {},
                           has_module=lambda n: True, local=True)
    assert any("sslmode=require" in t for t in fails(no_tls))


def test_values_left_from_the_template_are_named_never_shown():
    template = tomllib.loads((PROJECT_ROOT / "docs" / "g3.6-staging-secrets.example.toml").read_text(encoding="utf-8"))
    texts = fails(staging.check(template, {}, has_module=lambda n: True))
    for name in ("GROQ_DEMO_API_KEY", "PA_DATABASE_URL", "PA_USAGE_PRICE_INPUT_PER_M", "[auth] client_secret",
                 "[auth] cookie_secret", "[auth] client_id", "[auth] redirect_uri"):
        assert any(t == f"{name} still holds the template's placeholder" for t in texts), name
    assert fails(run(good())) == []  # real-looking values are never flagged


class _FakeRaw:
    def __init__(self, tls):
        self.pgconn = type("P", (), {"ssl_in_use": tls})()


class _FakeConn:
    def __init__(self, tls, server_sees_tls):
        self.raw, self.server = _FakeRaw(tls), server_sees_tls

    def execute(self, sql, params=()):
        row = ("18.6",) if "server_version" in sql else (self.server,)
        return type("C", (), {"fetchone": lambda _self: row})()

    def close(self):
        pass


@pytest.mark.parametrize("tls,server,expected", [
    (True, False, "ok"),  # a provider's proxy: ours is encrypted, the server sees an internal hop (Neon)
    (True, True, "ok"),
    (False, False, "fail"),
])
def test_encryption_is_judged_on_our_side_of_a_proxy(monkeypatch, tls, server, expected):
    from personal_agent import db
    monkeypatch.setattr(db.Database, "connect", lambda self: _FakeConn(tls, server))
    checks = staging.connect_check(f"postgresql://app:{SECRET_VALUES[3]}@db.example-host.net/agent?sslmode=require")
    assert checks[1].level == expected
    assert all(SECRET_VALUES[3] not in c.text and "example-host" not in c.text for c in checks)


@pytest.mark.parametrize("host", ["ep-quiet-sky-123456-pooler.us-east-2.aws.neon.tech", "db.example-host.net:6432"])
def test_a_pooled_endpoint_is_refused_because_session_locks_leak_through_it(host):
    texts = fails(run(good(PA_DATABASE_URL=f"postgresql://app:pw@{host}/agent?sslmode=require")))
    assert any("pooled endpoint" in t and "direct" in t for t in texts)
    direct = "ep-quiet-sky-123456.us-east-2.aws.neon.tech"
    assert fails(run(good(PA_DATABASE_URL=f"postgresql://app:pw@{direct}/agent?sslmode=require"))) == []


def test_the_connection_pool_settings_are_checked():
    assert any("connection pool on: 1-5" in c.text for c in run(good()) if c.level == "ok")
    assert any("connection pool: " in t for t in fails(run(good(PA_DB_POOL_MAX_SIZE="500"))))
    assert any(c.level == "warn" and "pool off" in c.text for c in run(good(PA_DB_POOL="off")))
    assert any("psycopg-pool is missing" in t for t in fails(run(good(), installed=("authlib", "psycopg"))))
