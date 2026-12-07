"""W9 stage 3: the preview database guard (api/database_guard.py, wired in api/config.load_config), offline.

PA_ENVIRONMENT=preview requires PA_PREVIEW_DATABASE_HOST (the one host allowed) and PA_MAIN_DATABASE_HOSTS (never), and the
API refuses to start unless PA_DATABASE_URL's host is the first and not the second. Checked here:
- hosts are compared as identities: case, a trailing dot, and the Neon pooled and direct names of one endpoint are the
  same database, in whichever form either setting is written; nothing looser (localhost is not 127.0.0.1);
- wrong endpoint, the main endpoint (direct and pooled), correct endpoint, missing settings, malformed settings: each
  refuses or passes as stated, and a refusal names SETTINGS, never a host, a password or a URL (also not in any log);
- every way libpq could connect somewhere other than the URL's host (a host=, hostaddr= or service= parameter, a list,
  an encoded or bracketed host, a second @) is refused rather than trusted;
- local and test databases (a file, a loopback PostgreSQL, PA_ENVIRONMENT unset or local) are never blocked, and preview
  settings without PA_ENVIRONMENT=preview are refused so that a forgotten setting can't switch the guard off;
- a worker process under a multi-process supervisor refuses limits kept in files and memory."""

from __future__ import annotations

import logging
import multiprocessing

import pytest
from test_api_w2 import FAKE_KEY
from test_api_w3 import oidc_env

from personal_agent.api import database_guard as guard
from personal_agent.api.config import ApiConfigError, load_config, refuse_local_state_in_worker_process
from personal_agent.demo.config import DEMO_KEY_ENV

PREVIEW = "ep-cool-preview-123456"
MAIN = "ep-main-endpoint-654321"
OTHER = "ep-some-other-777777"
PASSWORD = "SECRETPASS-xyz-0451"
TAIL = "c-9.us-east-2.aws.neon.tech"


def url(host: str, query: str = "sslmode=require&channel_binding=require", port: str = "") -> str:
    return f"postgresql://neondb_owner:{PASSWORD}@{host}{port}/neondb?{query}"


def neon(endpoint: str, pooled: bool = False) -> str:
    return f"{endpoint}{'-pooler' if pooled else ''}.{TAIL}"


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """settings(**overrides) -> the API's environment for a PostgreSQL preview that is correct unless overridden;
    pass None to remove a setting."""
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))

    def make(**overrides) -> dict:
        base = {"PA_DATABASE_PATH": None, "PA_DATABASE_URL": url(neon(PREVIEW)), "PA_ENVIRONMENT": "preview",
                "PA_PREVIEW_DATABASE_HOST": neon(PREVIEW), "PA_MAIN_DATABASE_HOSTS": neon(MAIN),
                "PA_API_ALLOWED_EMAILS": "@example.test"}
        base.update(overrides)
        return oidc_env(tmp_path, **base)

    return make


def refused(env) -> str:
    with pytest.raises(ApiConfigError) as caught:
        load_config(env)
    message = str(caught.value)
    for secret in (PASSWORD, PREVIEW, MAIN, OTHER, "postgresql://", "neondb_owner", "neon.tech", "us-east-2"):
        assert secret not in message, f"a refusal must name settings, never values ({secret!r} is in: {message})"
    return message


# --- identities ---

SAME_AS_PREVIEW = [neon(PREVIEW), neon(PREVIEW, pooled=True), neon(PREVIEW).upper(), neon(PREVIEW) + ".", PREVIEW,
                   PREVIEW + "-pooler", f"  {PREVIEW}  ", f"{PREVIEW}.us-east-2.aws.neon.tech"]


@pytest.mark.parametrize("raw", SAME_AS_PREVIEW)
def test_the_pooled_and_direct_names_and_any_written_form_of_an_endpoint_are_one_identity(raw):
    assert guard.host_identity(raw) == "neon:" + PREVIEW


def test_other_endpoints_and_other_hosts_are_other_identities():
    assert guard.host_identity(neon(MAIN)) != guard.host_identity(neon(PREVIEW))
    assert guard.host_identity("DB.Example.com.") == guard.host_identity("db.example.com") == "host:db.example.com"
    assert guard.host_identity("127.0.0.1") == "host:127.0.0.1" != guard.host_identity("localhost")
    assert guard.host_identity("ep-1.example.com") == "host:ep-1.example.com"  # not a Neon host: no endpoint magic
    assert guard.host_identity(f"{PREVIEW}-pooler.example.com") == f"host:{PREVIEW}-pooler.example.com"


@pytest.mark.parametrize("raw", [None, "", "   ", "https://db.example.com", "user@db.example.com", "db.example.com:5432",
                                 "db.example.com/path", "a,b", "bad_host", "-lead.example", "trail-.example", "a..b",
                                 "x" * 64 + ".example", "é.example", "ep-.neon.tech", "ep-x y.neon.tech", "[::1]", "::1",
                                 "host name", "db.example.com?x=1", "a" * 260])
def test_a_host_that_is_not_a_plain_name_is_malformed(raw):
    assert guard.host_identity(raw) is None


@pytest.mark.parametrize("database_url,expected", [
    (url(neon(PREVIEW)), "neon:" + PREVIEW),
    (url(neon(PREVIEW, pooled=True)), "neon:" + PREVIEW),
    (url(neon(PREVIEW), port=":5432"), "neon:" + PREVIEW),
    (url(neon(PREVIEW)).replace("postgresql://", "postgres://"), "neon:" + PREVIEW),
    ("postgresql://u:p%40ss%2Fw@127.0.0.1:55439/pa_test", "host:127.0.0.1"),
    (url(neon(PREVIEW), "options=-csearch_path%3Dsomething&sslmode=require"), "neon:" + PREVIEW),
])
def test_the_connection_host_comes_from_the_url(database_url, expected):
    assert guard.connection_identity(database_url) == expected


@pytest.mark.parametrize("database_url", [
    None, "", "not a url", "mysql://u:p@db.example.com/x", "postgresql:///neondb", "postgresql://u@/neondb?host=/var/run/pg",
    url(neon(PREVIEW), "host=" + neon(MAIN)), url(neon(PREVIEW), "HOST=" + neon(MAIN)),
    url(neon(PREVIEW), "hostaddr=10.0.0.9"), url(neon(PREVIEW), "service=prod"),
    f"postgresql://u:p@{neon(PREVIEW)},{neon(MAIN)}/neondb",  # several hosts: libpq tries them in turn
    f"postgresql://u:p@ep-%6dain-endpoint-654321.{TAIL}/neondb",  # libpq decodes this to the main endpoint
    "postgresql://u:p@[::1]:5432/neondb", f"postgresql://{neon(MAIN)}@{neon(PREVIEW)}@{neon(MAIN)}/neondb",
    f"postgresql://u\\@{neon(MAIN)}@{neon(PREVIEW)}/neondb", f"postgresql://u:p@{neon(PREVIEW)} {neon(MAIN)}/neondb",
])
def test_a_url_whose_host_is_not_certain_has_no_identity(database_url):
    assert guard.connection_identity(database_url) is None


# --- the configuration: correct, wrong, main, missing, malformed ---

def test_the_configured_preview_endpoint_is_accepted_in_every_written_form(settings):
    assert load_config(settings()).environment == "preview"
    assert load_config(settings(PA_DATABASE_URL=url(neon(PREVIEW, pooled=True)))).environment == "preview"
    assert load_config(settings(PA_PREVIEW_DATABASE_HOST=PREVIEW)).environment == "preview"  # a bare endpoint id
    assert load_config(settings(PA_PREVIEW_DATABASE_HOST=neon(PREVIEW, pooled=True).upper())).environment == "preview"
    assert load_config(settings(PA_MAIN_DATABASE_HOSTS=f"{neon(MAIN)}, {OTHER}")).environment == "preview"
    assert load_config(settings(PA_ENVIRONMENT="  Preview ")).environment == "preview"


@pytest.mark.parametrize("pooled", [False, True])
def test_the_main_endpoint_is_refused_direct_or_pooled_and_by_either_written_form(settings, pooled):
    for main_setting in (neon(MAIN), MAIN, neon(MAIN, pooled=True)):
        message = refused(settings(PA_DATABASE_URL=url(neon(MAIN, pooled)), PA_MAIN_DATABASE_HOSTS=main_setting))
        assert "PA_MAIN_DATABASE_HOSTS" in message


def test_the_main_endpoint_stays_refused_if_the_preview_setting_was_copied_from_it(settings):
    message = refused(settings(PA_DATABASE_URL=url(neon(MAIN)), PA_PREVIEW_DATABASE_HOST=neon(MAIN)))
    assert "PA_PREVIEW_DATABASE_HOST" in message and "PA_MAIN_DATABASE_HOSTS" in message  # the contradiction is named


def test_another_endpoint_is_not_the_preview_and_is_refused(settings):
    message = refused(settings(PA_DATABASE_URL=url(neon(OTHER))))
    assert "PA_PREVIEW_DATABASE_HOST" in message


def test_the_preview_may_be_listed_among_none_of_the_main_hosts(settings):
    message = refused(settings(PA_MAIN_DATABASE_HOSTS=f"{neon(MAIN)},{neon(PREVIEW, pooled=True)}"))
    assert "same endpoint" in message


@pytest.mark.parametrize("missing,names", [("PA_PREVIEW_DATABASE_HOST", ["PA_PREVIEW_DATABASE_HOST"]),
                                           ("PA_MAIN_DATABASE_HOSTS", ["PA_MAIN_DATABASE_HOSTS"])])
def test_a_preview_without_its_required_settings_refuses_to_start(settings, missing, names):
    for blank in (None, "", "   "):
        message = refused(settings(**{missing: blank}))
        assert all(name in message for name in names) and "required" in message


@pytest.mark.parametrize("value", ["https://" + neon(PREVIEW), "user@" + neon(PREVIEW), neon(PREVIEW) + ":5432",
                                   neon(PREVIEW) + "/db", "bad_host", "a..b", "x y", "é.example", "[::1]"])
def test_a_malformed_preview_host_is_refused(settings, value):
    assert "PA_PREVIEW_DATABASE_HOST" in refused(settings(PA_PREVIEW_DATABASE_HOST=value))


@pytest.mark.parametrize("value", [f"{neon(MAIN)},,{OTHER}", f"{neon(MAIN)},", ",", "http://" + neon(MAIN),
                                   f"{neon(MAIN)},bad host", f"{neon(MAIN)};{OTHER}"])
def test_a_malformed_main_host_list_is_refused(settings, value):
    assert "PA_MAIN_DATABASE_HOSTS" in refused(settings(PA_MAIN_DATABASE_HOSTS=value))


def test_the_preview_host_is_exactly_one_host(settings):
    assert "exactly one" in refused(settings(PA_PREVIEW_DATABASE_HOST=f"{neon(PREVIEW)},{OTHER}"))


def test_a_preview_on_a_file_or_folders_is_refused(settings, tmp_path):
    assert "PostgreSQL" in refused(settings(PA_DATABASE_URL=None, PA_DATABASE_PATH=str(tmp_path / "preview.db"),
                                            PA_SHARED_STATE="local"))


@pytest.mark.parametrize("database_url", [
    url(neon(PREVIEW), "host=" + neon(MAIN)), url(neon(PREVIEW), "hostaddr=10.0.0.9"), url(neon(PREVIEW), "service=prod"),
    f"postgresql://u:p@{neon(PREVIEW)},{neon(MAIN)}/neondb", f"postgresql://u:p@ep-%6dain-endpoint-654321.{TAIL}/neondb",
    "postgresql://u:p@[::1]:5432/neondb"])
def test_a_url_that_could_connect_somewhere_else_is_refused_even_when_its_visible_host_is_the_preview(settings, database_url):
    assert "exactly one database host" in refused(settings(PA_DATABASE_URL=database_url))


@pytest.mark.parametrize("value", ["prod", "production", "staging", "Preview!", "preview staging", "main"])
def test_an_unknown_environment_refuses_to_start(settings, value):
    assert "PA_ENVIRONMENT" in refused(settings(PA_ENVIRONMENT=value))


@pytest.mark.parametrize("environment", [None, "", "local", "LOCAL"])
def test_preview_settings_without_the_preview_environment_are_refused(settings, environment):
    message = refused(settings(PA_ENVIRONMENT=environment))
    assert "PA_ENVIRONMENT = preview" in message  # a forgotten PA_ENVIRONMENT must not switch the guard off


# --- a preview admits named people only (PA_API_ALLOWED_EMAILS) ---

def person(email: str, verified: bool = True) -> dict:
    return {"email": email, "email_verified": verified}


@pytest.mark.parametrize("value", [None, "", "   ", ",", " , , "])
def test_a_preview_without_an_allowlist_is_refused(settings, value):
    message = refused(settings(PA_API_ALLOWED_EMAILS=value))
    assert "PA_API_ALLOWED_EMAILS" in message and "missing or empty" in message


@pytest.mark.parametrize("value", ["alice", "alice@", "alice@localhost", "a@@example.test", "@com", "al ice@example.test",
                                   "owner@example.test, everyone", "*", "owner@example.test;bob@example.test"])
def test_a_preview_with_an_invalid_allowlist_entry_is_refused_without_showing_it(settings, value):
    message = refused(settings(PA_API_ALLOWED_EMAILS=value))
    assert "PA_API_ALLOWED_EMAILS" in message
    for part in value.replace(";", ",").split(","):
        assert len(part.strip()) < 4 or part.strip() not in message, "a refusal names the setting, never an address"


@pytest.mark.parametrize("value,admitted,refused_people", [
    ("owner@example.test", ["owner@example.test", "OWNER@Example.Test"], ["bob@example.test", "owner@example.org"]),
    (" owner@example.test , a@example.test,", ["a@example.test"], ["b@example.test"]),
    ("@example.test", ["anyone@example.test"], ["anyone@sub.example.test", "anyone@example.test.org"]),
])
def test_a_preview_with_a_valid_allowlist_starts_and_admits_only_those_people(settings, value, admitted, refused_people):
    config = load_config(settings(PA_API_ALLOWED_EMAILS=value))
    assert config.environment == "preview" and config.allowed_emails
    assert all(config.allows(person(email)) for email in admitted)
    assert not any(config.allows(person(email)) for email in refused_people)
    assert not any(config.allows(person(email, verified=False)) for email in admitted), "an unverified address never"


@pytest.mark.parametrize("environment", [None, "local"])
def test_local_runs_still_start_without_an_allowlist_and_admit_any_signed_in_person(tmp_path, monkeypatch, environment):
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    for value in (None, "", " , "):
        env = oidc_env(tmp_path, PA_ENVIRONMENT=environment, PA_API_ALLOWED_EMAILS=value)
        config = load_config(env)
        assert config.allowed_emails == frozenset() and config.allows(person("anyone@example.org"))


# --- local and test databases are never blocked ---

def test_local_and_test_databases_are_never_blocked(tmp_path, monkeypatch):
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    assert load_config(oidc_env(tmp_path)).environment is None  # a SQLite file, nothing set
    assert load_config(oidc_env(tmp_path, PA_ENVIRONMENT="local")).environment == "local"
    local_pg = oidc_env(tmp_path, PA_DATABASE_PATH=None, PA_DATABASE_URL="postgresql://pa_test@127.0.0.1:55439/pa_test")
    assert load_config(local_pg).environment is None  # the test suite's own PostgreSQL
    remote = oidc_env(tmp_path, PA_DATABASE_PATH=None, PA_DATABASE_URL=url(neon(MAIN)), PA_ENVIRONMENT="local")
    assert load_config(remote).environment == "local"  # a developer's explicit choice: no guard


def test_a_loopback_host_is_allowed_in_preview_only_when_it_is_the_configured_preview_host(settings):
    local = "postgresql://pa_test@127.0.0.1:55439/pa_test"
    assert load_config(settings(PA_DATABASE_URL=local, PA_PREVIEW_DATABASE_HOST="127.0.0.1")).environment == "preview"
    assert "PA_PREVIEW_DATABASE_HOST" in refused(settings(PA_DATABASE_URL=local))  # a preview isn't on loopback by default
    assert "PA_PREVIEW_DATABASE_HOST" in refused(settings(PA_DATABASE_URL=local.replace("127.0.0.1", "localhost"),
                                                           PA_PREVIEW_DATABASE_HOST="127.0.0.1"))  # no aliases guessed


def test_nothing_in_a_refusal_or_the_logs_holds_a_host_or_a_password(settings, caplog):
    caplog.set_level(logging.DEBUG)
    bad = [settings(PA_DATABASE_URL=url(neon(MAIN))), settings(PA_DATABASE_URL=url(neon(OTHER))),
           settings(PA_PREVIEW_DATABASE_HOST="bad_host"), settings(PA_MAIN_DATABASE_HOSTS=None)]
    for env in bad:
        refused(env)
    load_config(settings())  # and a pass
    text = "\n".join(r.getMessage() for r in caplog.records)
    for secret in (PASSWORD, PREVIEW, MAIN, OTHER):
        assert secret not in text


# --- one process, or the shared database ---

def test_local_limits_are_refused_in_a_worker_process_of_a_multi_process_supervisor(settings, monkeypatch, tmp_path):
    local = load_config(settings(PA_DATABASE_URL=None, PA_DATABASE_PATH=str(tmp_path / "x.db"), PA_ENVIRONMENT=None,
                                 PA_PREVIEW_DATABASE_HOST=None, PA_MAIN_DATABASE_HOSTS=None))
    shared = load_config(settings())
    assert local.shared_state == "local" and shared.shared_state == "database"
    refuse_local_state_in_worker_process(local)  # the main process (a single uvicorn, a test): fine
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())  # uvicorn --workers N: a child process
    with pytest.raises(ApiConfigError) as caught:
        refuse_local_state_in_worker_process(local)
    assert "PA_SHARED_STATE" in str(caught.value) and "worker processes" in str(caught.value)
    refuse_local_state_in_worker_process(shared)  # the shared database is made for several processes
