"""W9 stage 2: the structured request log (api/access_log.py), offline.

One JSON line per request: pid, worker, method, query-free path, status, duration, request id. Checked here:
- the line's fields and their own values (the request id is the one the client receives);
- what is never in it: an OAuth callback's code and state, cookies and Authorization, the query string, a note's name,
  an email address, a message's text, a person's name or tenant id, in a minimal app and in a real signed-in flow;
- the path is the ROUTE TEMPLATE for a matched route, a constant for a page route, one of the app's own prefixes,
  "[unmatched-file]" or "[other]" for the rest: never a segment the caller made up, so nothing a caller sends can forge
  a line or flood the log; the method is one of the standard ones or "OTHER"; every line is one valid JSON object;
- a streamed reply is timed to its last byte; an escaped exception is logged as 500 and raised again; a log failure
  never breaks a request;
- PA_ACCESS_LOG switches it off, and a wrong value refuses to start; where the lines go (stdout only when nothing else
  configured logging)."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
import time

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from test_api_w2 import FAKE_KEY, claims, tenant
from test_api_w3 import APP, no_outgoing_http, oidc_env  # noqa: F401
from test_api_w4 import as_, groq_stream, model, send  # noqa: F401
from test_api_w5 import world  # noqa: F401
from test_w9_serving import INDEX, dist, make_app  # noqa: F401

from personal_agent.api import access_log
from personal_agent.api.access_log import PAGE, WORKER, AccessLog, emit, ensure_handler, logged_path
from personal_agent.api.config import ApiConfigError, load_config
from personal_agent.demo.config import DEMO_KEY_ENV
from personal_agent.shared_state import WORKER_ID

FIELDS = {"t", "pid", "worker", "method", "path", "status", "ms", "request_id"}


def lines(caplog) -> list[dict]:
    out = []
    for record in caplog.records:
        if record.name == "personal_agent.access":
            assert "\n" not in record.getMessage(), "a log line must be one line"
            out.append(json.loads(record.getMessage()))
    return out


def everything(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records)


@pytest.fixture(autouse=True)
def capture(caplog):
    caplog.set_level(logging.INFO, logger="personal_agent.access")


@pytest.fixture()
def app(tmp_path, monkeypatch, dist):
    application = make_app(tmp_path, monkeypatch, PA_WEB_DIR=str(dist))
    yield application
    application.state.chat_hub.close()
    application.state.task_hub.close()


@pytest.fixture()
def client(app):
    return TestClient(app, base_url=APP, raise_server_exceptions=False)


# --- the line ---

def test_a_line_has_the_fields_and_the_requests_own_values(client, caplog):
    r = client.get("/healthz")
    [line] = lines(caplog)
    assert set(line) == FIELDS
    assert line["pid"] == os.getpid() and line["worker"] == WORKER == WORKER_ID.rsplit(":", 1)[-1]
    assert line["method"] == "GET" and line["path"] == "/healthz" and line["status"] == 200
    assert isinstance(line["ms"], float) and line["ms"] >= 0
    assert line["request_id"] == r.headers["X-Request-ID"] and re.fullmatch(r"[0-9a-f]{16}", line["request_id"])
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", line["t"])
    host = WORKER_ID.split(":")[0]
    if len(host) >= 6:  # a short name could be a substring of something else in the line
        assert host not in json.dumps(line), "the host name in WORKER_ID must not be logged"


def test_every_request_gets_one_line_with_its_own_status_and_method(client, caplog):
    client.get("/api/me")
    client.post("/api/chat/new")
    client.get("/nope.js")
    assert [(x["method"], x["path"], x["status"]) for x in lines(caplog)] == [
        ("GET", "/api/me", 401), ("POST", "/api/*", 403), ("GET", "[unmatched-file]", 404)]  # 403: refused before routing


# --- what is never in it ---

SECRETS = ["SECRETCODE123", "SECRETSTATE456", "SECRETCOOKIE789", "SECRETOAUTH000", "SECRETTOKEN111", "SECRETREF222",
           "ana@example.com", "trip-ideas", "PRIVATE-MESSAGE-TEXT"]


def test_the_oauth_callback_code_and_state_cookies_and_headers_never_appear(client, caplog):
    client.get("/auth/callback?code=SECRETCODE123&state=SECRETSTATE456&email=ana@example.com",
               headers={"Cookie": "pa_session=SECRETCOOKIE789; pa_oauth=SECRETOAUTH000",
                        "Authorization": "Bearer SECRETTOKEN111", "Referer": "https://x.example/?code=SECRETREF222"},
               follow_redirects=False)  # the redirect back to the page is a second request, with its own line
    [line] = lines(caplog)
    assert line["path"] == "/auth/callback"
    text = everything(caplog)
    for secret in SECRETS[:5] + ["ana@example.com", "email", "code=", "state="]:
        assert secret not in text, secret
    assert "?" not in line["path"] and "=" not in json.dumps(line["path"])


def test_the_route_template_is_logged_not_a_notes_name_or_the_query(client, caplog):
    client.get("/api/notes/trip-ideas?email=ana@example.com&x=1")
    client.get("/api/tasks/3f9a/steps/ab12/confirm")  # a template with two parameters, wrong method on a real route
    client.get("/api/memory/42")  # no GET route: nothing matched, so only the app's own prefix is logged
    text = everything(caplog)
    assert [x["path"] for x in lines(caplog)] == ["/api/notes/{name}", "/api/tasks/{task_id}/steps/{step_id}/confirm",
                                                  "/api/*"]
    for secret in ("trip-ideas", "ana", "@", "email", "x=1", "?", "3f9a", "ab12", "/42"):
        assert secret not in text, secret


def test_a_page_route_logs_a_constant_not_its_path(client, caplog):
    client.get("/notes/my%20private%20note")
    client.get("/chat/history/0")
    client.get("/")
    client.get("/assets/index-AbCd1234.js")
    paths = [x["path"] for x in lines(caplog)]
    assert paths == [PAGE, PAGE, "/", "/assets/*"]  # a mounted folder: nothing matched, its own prefix only
    assert "private" not in everything(caplog)


@pytest.mark.parametrize("path", ["/api/%0d%0a%7B%22forged%22%3A1%7D", "/api/" + "a" * 300, "/api/%C3%A9", "/api/<script>",
                                  "/api/a b", "/auth/%00", "/x" * 80 + "/z"])
def test_a_made_up_path_cant_forge_a_line_or_flood_the_log(client, caplog, path):
    client.get(path)
    [line] = lines(caplog)  # one request, one line, and it parsed as JSON in lines()
    assert set(line) == FIELDS
    assert line["path"] in (access_log.OTHER, access_log.UNMATCHED_FILE, PAGE) or re.fullmatch(r"/(api|auth|assets|healthz)(/\*)?", line["path"])
    assert "forged" not in everything(caplog) and len(everything(caplog)) < 400


# Paths that match no route, carrying words a person's own data could be made of. Every one used to be logged with its
# first segment (a single file-like segment: whole).
FILE = "[unmatched-file]"  # written out, so the test states what the log must say
UNMATCHED = [
    ("GET", "/name.txt", 404, FILE),
    ("GET", "/hiv-test-results-ana.txt", 404, FILE),  # looks like a file, so it isn't served as a page
    ("HEAD", "/hiv-test-results-ana.txt", 404, FILE),
    ("GET", "/ana.diagnosis.pdf?token=SECRETQUERY", 404, FILE),
    ("GET", "/sk-live-0451.env", 404, FILE),
    ("GET", "/priya-allergies/export.csv", 404, FILE),
    ("GET", "/priya@example.com.vcf", 404, FILE),  # a person's identifier as a file name
    ("GET", "/user-ZZTENANT/ZZMESSAGE-see-you-at-the-clinic.json?note=ZZNOTE&q=SECRETQUERY", 404, FILE),
    ("POST", "/ZZNOTE-my-clinic-visit.md", None, FILE),
    ("POST", "/trip-ideas", None, access_log.OTHER),  # not a GET: never a page
    ("DELETE", "/priya-medical/records", None, access_log.OTHER),
    ("GET", "//api/priya-medical.txt", 404, FILE),  # not the API's prefix: it doesn't start the path
    ("GET", "/apiary-priya/x.txt", 404, FILE),
    ("GET", "/api/priya-allergies.txt", 404, "/api/*"),
    ("GET", "/auth/ana-diagnosis", 404, "/auth/*"),
    ("GET", "/assets/priya-medical.js", 404, "/assets/*"),
    ("GET", "/healthz/ana-diagnosis", 404, "/healthz/*"),
    ("GET", "/ana-diagnosis", 200, PAGE),  # a client-side route
]
MADE_UP = ["hiv", "ana", "priya", "diagnosis", "medical", "allergies", "trip-ideas", "apiary", "sk-live", "ZZ", "clinic",
           "name", "example", "vcf", "records", "export", "SECRETQUERY", ".txt", ".pdf",
           ".env"]  # none is hex: request ids are random hex


def test_no_segment_a_caller_made_up_is_ever_logged(client, caplog):
    for method, path, status, _shown in UNMATCHED:
        r = client.request(method, APP.rstrip("/") + path)  # a whole URL: "//api/..." alone would read as a host
        assert status is None or r.status_code == status, (method, path, r.status_code)
    got = lines(caplog)
    assert [(x["method"], x["path"]) for x in got] == [(m, shown) for m, _p, _s, shown in UNMATCHED]
    text = everything(caplog)
    for value in MADE_UP:
        assert value not in text, value


def test_a_made_up_method_is_never_logged(client, caplog):
    for method in ("ZZMETHOD", "PRIYA", "ANA"):  # a method is the caller's own word too
        client.request(method, "/api/me")
    client.options("/api/me")
    assert [x["method"] for x in lines(caplog)] == ["OTHER", "OTHER", "OTHER", "OPTIONS"]
    assert not any(word in everything(caplog) for word in ("ZZ", "PRIYA", "ANA"))


def test_an_unmatched_files_line_still_says_what_happened(client, caplog):
    r = client.get("/ZZNOTE-visit.txt?user=priya@example.com")
    [line] = lines(caplog)
    assert set(line) == FIELDS and line["path"] == "[unmatched-file]"
    assert (line["method"], line["status"], line["worker"]) == ("GET", 404, WORKER)
    assert line["request_id"] == r.headers["X-Request-ID"] and isinstance(line["ms"], float) and line["ms"] >= 0
    assert not any(word in everything(caplog) for word in ("ZZNOTE", "visit", "priya", "example", "user"))


def test_the_builds_own_files_are_still_named(client, caplog):
    """Plain Starlette routes record no match, so the page and the build's top-level files say their names themselves."""
    assert client.get("/favicon.svg").status_code == 200
    client.head("/favicon.svg")
    client.get("/")
    client.get("/healthz")
    assert [x["path"] for x in lines(caplog)] == ["/favicon.svg", "/favicon.svg", "/", "/healthz"]


def test_a_signed_in_flow_logs_no_message_text_name_email_tenant_or_note(world, caplog, tmp_path):
    cfg, identity, _client, model_ = world
    alice = as_(world, "alice")
    model_.script.append(groq_stream(["A short answer."]))
    send(alice, "PRIVATE-MESSAGE-TEXT about my trip")
    alice.post("/api/tasks", json={"request": "plan my day: swim for 1 hour", "client_token": "abcdefgh12"})
    alice.get("/api/todos")
    alice.get("/api/account")
    alice.get("/api/notes/trip-ideas")
    text = everything(caplog)
    who = claims("alice")
    forbidden = ["PRIVATE-MESSAGE-TEXT", "my trip", "A short answer", "swim for 1 hour", "trip-ideas", who["email"],
                 who["name"], who["sub"], tenant("alice").id, "alice", "abcdefgh12"]
    for secret in forbidden:
        assert secret not in text, secret
    assert any(x["path"] == "/api/chat/messages" and x["status"] == 200 for x in lines(caplog))
    assert all(set(x) == FIELDS for x in lines(caplog))


# --- timing, exceptions, robustness ---

def mini(*, sleep_s=0.0) -> FastAPI:
    application = FastAPI()
    application.add_middleware(AccessLog)

    @application.get("/stream")
    def stream():
        def chunks():
            for _ in range(3):
                time.sleep(sleep_s)
                yield b"x"
        return StreamingResponse(chunks(), media_type="text/plain")

    @application.get("/boom")
    def explode():
        raise RuntimeError("secret detail that must not be logged: SECRETINERROR")

    return application


def test_a_streamed_reply_is_timed_to_its_last_byte(caplog):
    r = TestClient(mini(sleep_s=0.06)).get("/stream")
    assert r.status_code == 200 and r.content == b"xxx"
    [line] = lines(caplog)
    assert line["status"] == 200 and line["path"] == "/stream" and line["ms"] >= 150  # three chunks of 60 ms, not the first byte


def test_an_escaped_exception_is_logged_as_500_without_its_text_and_still_raised(caplog):
    with pytest.raises(RuntimeError):
        TestClient(mini(), raise_server_exceptions=True).get("/boom")
    [line] = lines(caplog)
    assert line["status"] == 500 and line["path"] == "/boom"
    assert "SECRETINERROR" not in everything(caplog)


def test_emit_sanitises_a_method_and_a_request_id_and_never_raises(caplog, monkeypatch):
    emit({"method": "GET\r\nX: y", "path": "/x"}, "/x", 200, 1.0, "not-a-request-id")
    emit({"method": "get", "path": "/x"}, "/x", 200, 1.0, "0123456789abcdef")
    first, second = lines(caplog)
    assert first["method"] == "OTHER" and first["request_id"] is None
    assert second["method"] == "OTHER"  # lower case is not an HTTP method token this server logs
    monkeypatch.setattr(access_log.json, "dumps", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    emit({"method": "GET", "path": "/x"}, "/x", 200, 1.0, None)  # swallowed
    assert len(lines(caplog)) == 2


def test_a_log_failure_never_breaks_a_request(client, caplog, monkeypatch):
    monkeypatch.setattr(access_log.json, "dumps", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    assert client.get("/healthz").status_code == 200


def test_logged_path_rules():
    class R:
        path = "/api/notes/{name}"
    assert logged_path({"route": R, "path": "/api/notes/secret"}) == "/api/notes/{name}"
    assert logged_path({"pa_log_path": PAGE, "path": "/notes/secret"}) == PAGE
    for made_up in ("/nope", "/has space", "/%C3%A9/x", "/" + "a" * 41 + "/x", "//api/x", "api/x", "/API/x", "",
                    "/name.txt/more", "/dir.d/"):
        assert logged_path({"path": made_up}) == access_log.OTHER, made_up
    for file_like in ("/plain/path-1.js", "/nope.js", "/name.txt", "/.env", "/a b/ZZ.pdf", "//api/x.txt", "/API/x.js"):
        assert logged_path({"path": file_like}) == access_log.UNMATCHED_FILE, file_like
    assert logged_path({"path": "/"}) == "/"
    assert logged_path({"path": "/api"}) == "/api" and logged_path({"path": "/api/"}) == "/api/*"
    assert logged_path({"path": "/assets/priya.js"}) == "/assets/*" and logged_path({"path": "/auth/x/y"}) == "/auth/*"
    class Odd:
        path = "/api/{name:path} <odd>"  # a template that isn't plain characters falls back to the rules above
    assert logged_path({"route": Odd, "path": "/api/secret"}) == "/api/*"


# --- the pool's totals on the shutdown line (runbook check 10) ---

def test_the_shutdown_line_reports_the_pools_waits_on_postgresql_only(monkeypatch, caplog):
    from types import SimpleNamespace

    from personal_agent import pg_pool
    from personal_agent.api.app import _pool_totals

    for name, value in (("leases", 41), ("connections_opened", 5), ("wait_s_max", 1.2344), ("wait_s_total", 3.5)):
        monkeypatch.setattr(pg_pool.COUNTERS, name, value)
    cfg = SimpleNamespace(storage=SimpleNamespace(url="postgresql://u:SECRETPASSWORD@db.example.test/x"))
    access_log.lifecycle("shutdown", sweeper_stopped=True, **_pool_totals(cfg))
    [line] = lines(caplog)
    assert (line["pool_leases"], line["pool_connections_opened"]) == ("41", "5")
    assert (line["pool_wait_max_ms"], line["pool_wait_total_ms"]) == ("1234", "3500")
    assert "SECRETPASSWORD" not in everything(caplog) and "example" not in everything(caplog)
    assert _pool_totals(SimpleNamespace(storage=SimpleNamespace(url=None))) == {}


# --- the switch and where the lines go ---

def test_the_switch_and_a_wrong_value(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    assert load_config(oidc_env(tmp_path)).access_log is True
    assert load_config(oidc_env(tmp_path, PA_ACCESS_LOG="ON ")).access_log is True
    with pytest.raises(ApiConfigError, match="PA_ACCESS_LOG"):
        load_config(oidc_env(tmp_path, PA_ACCESS_LOG="verbose"))
    off = make_app(tmp_path, monkeypatch, PA_ACCESS_LOG="off")
    try:
        c = TestClient(off, base_url=APP, raise_server_exceptions=False)
        assert c.get("/healthz").status_code == 200 and lines(caplog) == []
    finally:
        off.state.chat_hub.close()
        off.state.task_hub.close()


def test_lines_go_to_stdout_only_when_nothing_else_configured_logging():
    out = io.StringIO()
    bare_root = logging.Logger("bare-root")
    mine = logging.Logger("mine")
    real = sys.stdout
    sys.stdout = out
    try:
        ensure_handler(mine, bare_root)
        ensure_handler(mine, bare_root)  # twice: still one handler
    finally:
        sys.stdout = real
    assert len(mine.handlers) == 1 and mine.propagate is False and mine.level == logging.INFO
    mine.info('{"x":1}')
    assert out.getvalue() == '{"x":1}\n'  # the message alone: no level, no logger name
    configured_root = logging.Logger("configured-root")
    configured_root.addHandler(logging.NullHandler())
    other = logging.Logger("other")
    ensure_handler(other, configured_root)
    assert other.handlers == [] and other.propagate is True  # someone configured logging: theirs is left alone
