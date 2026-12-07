"""W9: what a failure writes to the server's log (api/error_log.py), offline except where marked.

Every failure here carries values that must never be logged: in the path, the query, cookies, headers, the message and
the exception's own text. Checked:
- the path in an error line is a route template, the page constant or one of the app's own prefixes, never a segment the
  caller made up;
- a request's unhandled error (both handlers) logs the class, method, template, request id and the code's file and line,
  and none of the values;
- an error after a streamed reply has started goes no further than the app (the server would print its text), and the
  same through a real uvicorn server, whose own error logger gets no exception;
- background threads, warnings and the event loop log what and where only, and are put back when the app stops;
- a PostgreSQL error, which quotes row values, leaves none of them in the log."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import socket
import threading
import time
import warnings

import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pgtest import fresh_schema, requires_postgres
from test_api_w3 import APP, no_outgoing_http  # noqa: F401
from test_w9_serving import dist, make_app  # noqa: F401

from personal_agent.api import error_log
from personal_agent.api.access_log import OTHER, PAGE, UNMATCHED_FILE, logged_path

# values a log must never hold, as a request could carry them
NAME = "hiv-test-results-ana"
SENSITIVE = [NAME, "my-diagnosis", "ana@example.com", "ana%40example.com", "hunter2", "SECRETCOOKIE", "SECRETHEADER",
             "SECRETQUERY", "PRIVATE-MESSAGE", "gsk_live", "postgresql://"]
NOISY = {"Cookie": "pa_session=SECRETCOOKIE; other=SECRETCOOKIE", "Authorization": "Bearer SECRETHEADER",
         "Referer": "https://app.example/?token=SECRETHEADER", "User-Agent": "SECRETHEADER"}
EXCEPTION_TEXT = ("could not read hiv-test-results-ana for ana@example.com: password=hunter2 PRIVATE-MESSAGE "
                  "gsk_live_x postgresql://u:hunter2@db/x")


def messages(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records if r.name != "personal_agent.access")


def nothing_sensitive(text: str) -> None:
    for value in SENSITIVE:
        assert value not in text, value


@pytest.fixture(autouse=True)
def errors_are_recorded(caplog):
    """The Streamlit and command-line entry points call logging.disable(ERROR), and their tests (test_about.py first)
    leave it on; the API server never calls it. set_level lifts it for this test and puts it back."""
    caplog.set_level(logging.WARNING)


class Quoting(RuntimeError):
    pass


def explode(*_args, **_kwargs):
    raise Quoting(EXCEPTION_TEXT)


@pytest.fixture()
def app(tmp_path, monkeypatch, dist):  # noqa: F811
    application = make_app(tmp_path, monkeypatch, PA_WEB_DIR=str(dist))

    @application.get("/api/test-boom/{name}")
    def boom(name: str):
        explode()

    @application.get("/api/test-stream/{name}")
    def stream(name: str):
        def chunks():
            yield b"first part"
            explode()
        return StreamingResponse(chunks(), media_type="text/plain")

    yield application
    application.state.chat_hub.close()
    application.state.task_hub.close()


@pytest.fixture()
def client(app):
    return TestClient(app, base_url=APP, raise_server_exceptions=True)  # anything that escapes the app fails the test


# --- the path ---

class Route:
    path = "/api/notes/{name}"


@pytest.mark.parametrize("scope,shown", [
    ({"route": Route, "path": f"/api/notes/{NAME}"}, "/api/notes/{name}"),
    ({"pa_log_path": PAGE, "path": f"/notes/{NAME}"}, PAGE),
    ({"path": f"/api/{NAME}"}, "/api/*"),
    ({"path": f"/api/notes/{NAME}"}, "/api/*"),  # nothing matched: not even the second segment
    ({"path": f"/auth/{NAME}"}, "/auth/*"),
    ({"path": f"/{NAME}"}, OTHER),
    ({"path": f"/{NAME}.txt"}, UNMATCHED_FILE),
    ({"path": f"/{NAME}/x"}, OTHER),
    ({"path": "/ana%40example.com"}, UNMATCHED_FILE),  # a dot in the last part: file-like
    ({"path": ""}, OTHER),
])
def test_an_error_line_never_shows_a_segment_the_caller_made_up(scope, shown):
    assert logged_path(scope) == shown  # the one rule for both logs (access_log.py)


# --- a request's unhandled error ---

def test_an_unhandled_error_says_what_and_where_and_nothing_it_was_given(client, caplog):
    r = client.get(f"/api/test-boom/{NAME}?q=SECRETQUERY&email=ana@example.com", headers=NOISY)
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal"
    assert EXCEPTION_TEXT not in r.text and NAME not in r.text
    [line] = [x.getMessage() for x in caplog.records if x.levelno >= logging.ERROR]
    assert re.fullmatch(r"unhandled Quoting on GET /api/test-boom/\{name\} \(request [0-9a-f]{16}\) at .+", line)
    assert f"(request {r.headers['X-Request-ID']})" in line  # the id the person was given
    assert re.search(r"test_w9_error_log\.py:\d+ explode$", line), line  # where it was raised, the innermost last
    assert "\n" not in line and not any(x.exc_info for x in caplog.records)
    nothing_sensitive(messages(caplog))


def test_a_real_routes_error_keeps_the_template_not_the_notes_name(app, client, caplog, monkeypatch):
    from personal_agent.api import routes
    from personal_agent.api.deps import tenant_store

    class Store:
        def read_note(self, name):
            raise Quoting(f"could not read note {name}: {EXCEPTION_TEXT}")

    app.dependency_overrides[tenant_store] = lambda: Store()
    assert routes.note.__name__ == "note"
    r = client.get(f"/api/notes/{NAME}?q=SECRETQUERY", headers=NOISY)
    assert r.status_code == 500
    line = messages(caplog)
    assert "unhandled Quoting on GET /api/notes/{name} (request " in line
    assert re.search(r"personal_agent/api/routes\.py:\d+ note", line), line  # the app's own frame is named
    nothing_sensitive(line)


def test_the_apps_last_handler_logs_the_same_way(app, caplog):
    """errors.py's handler for anything security.py didn't catch: called as Starlette would call it."""
    from starlette.requests import Request

    handler = app.exception_handlers[Exception]
    scope = {"type": "http", "method": "GET", "path": f"/{NAME}", "query_string": b"q=SECRETQUERY",
             "headers": [(b"cookie", b"pa_session=SECRETCOOKIE")], "state": {}}
    try:
        explode()
    except Quoting as exc:
        response = asyncio.run(handler(Request(scope), exc))
    assert response.status_code == 500
    line = messages(caplog)
    assert "unhandled Quoting on GET [other] (request ?) at " in line and "explode" in line
    nothing_sensitive(line)


def test_an_error_raised_from_another_names_both_and_where_the_first_was_raised(caplog):
    def first():
        raise KeyError(EXCEPTION_TEXT)

    try:
        try:
            first()
        except KeyError as exc:
            raise Quoting(EXCEPTION_TEXT) from exc
    except Quoting as exc:
        error_log.unhandled(exc, {"method": "get\r\nforged", "path": "/api/x"}, "not-an-id")
    line = messages(caplog)
    assert line.startswith("unhandled Quoting from KeyError on OTHER /api/* (request ?) at ")
    assert "; first raised at " in line and line.endswith(" first") and "\n" not in line
    nothing_sensitive(line)


# --- after a reply has started ---

def test_a_failure_in_a_streamed_reply_is_logged_here_and_goes_no_further(client, caplog):
    r = client.get(f"/api/test-stream/{NAME}?q=SECRETQUERY", headers=NOISY)  # raises here if the error escapes
    assert r.status_code == 200 and r.content == b"first part"  # what had been sent; the rest never comes
    line = messages(caplog)
    assert "unhandled Quoting on GET /api/test-stream/{name} (request " in line and "explode" in line
    nothing_sensitive(line)


def test_an_error_before_the_reply_starts_outside_the_handlers_is_still_the_usual_500(caplog):
    async def broken(scope, receive, send):
        explode()

    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request"}

    scope = {"type": "http", "method": "POST", "path": f"/{NAME}", "headers": [], "query_string": b""}
    asyncio.run(error_log.ErrorGuard(broken)(scope, receive, send))
    assert sent[0]["status"] == 500 and (b"cache-control", b"no-store") in sent[0]["headers"]
    assert EXCEPTION_TEXT.encode() not in b"".join(m.get("body", b"") for m in sent)
    nothing_sensitive(messages(caplog))


def test_a_browser_that_went_away_is_not_an_error(caplog):
    from starlette.requests import ClientDisconnect

    async def gone(scope, receive, send):
        raise ClientDisconnect()

    asyncio.run(error_log.ErrorGuard(gone)({"type": "http", "method": "GET", "path": "/api/x"}, None, None))
    assert messages(caplog) == ""


@pytest.mark.loopback
def test_through_a_real_server_its_own_error_logger_never_gets_the_exception(app, caplog):
    """The production leak: uvicorn logs "Exception in ASGI application" with the traceback and the exception's text
    for anything that escapes the app."""
    import httpx
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, log_config=None,
                                           loop="asyncio"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            assert time.monotonic() < deadline and thread.is_alive(), "the server did not start"
            time.sleep(0.05)
        caplog.clear()
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20) as c:
            r = c.get(f"/api/test-stream/{NAME}?q=SECRETQUERY", headers=NOISY)
            assert r.status_code == 200 and r.content == b"first part"  # what had been sent, as before
            assert c.get("/healthz").status_code == 200
    finally:
        server.should_exit = True
        thread.join(20)
    assert not [r for r in caplog.records if r.exc_info], [r.getMessage()[:80] for r in caplog.records]
    text = messages(caplog)
    assert "unhandled Quoting on GET /api/test-stream/{name}" in text
    assert "Exception in ASGI application" not in text
    nothing_sensitive(text)


# --- threads, warnings and the event loop, while the app runs ---

def test_threads_warnings_and_the_loop_say_what_and_where_while_the_app_runs(app, caplog):
    before = (threading.excepthook, warnings.showwarning)
    with TestClient(app, base_url=APP):
        assert threading.excepthook is not before[0] and warnings.showwarning is not before[1]
        thread = threading.Thread(target=explode, name="pa-chat-run")
        thread.start()
        thread.join(10)
        odd = threading.Thread(target=explode, name=f"worker {NAME}")  # a name that could hold a value
        odd.start()
        odd.join(10)
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn(f"input_value='{EXCEPTION_TEXT}'", UserWarning, stacklevel=1)  # as pydantic quotes one
    assert (threading.excepthook, warnings.showwarning) == before  # put back when the app stopped
    text = messages(caplog)
    assert re.search(r"uncaught Quoting in pa-chat-run at .*test_w9_error_log\.py:\d+ explode", text)
    assert "uncaught Quoting in a thread at " in text
    assert re.search(r"UserWarning at .*test_w9_error_log\.py:\d+ \(its text is not logged\)", text)
    nothing_sensitive(text)


def test_the_hooks_are_put_back_and_the_loops_handler_too():
    async def scenario():
        loop = asyncio.get_running_loop()
        before = (threading.excepthook, warnings.showwarning, loop.get_exception_handler())
        undo = error_log.install()
        assert loop.get_exception_handler() is not before[2]
        undo()
        assert (threading.excepthook, warnings.showwarning, loop.get_exception_handler()) == before

    asyncio.run(scenario())


def test_an_event_loop_error_is_logged_without_its_context(caplog):
    async def scenario():
        undo = error_log.install()
        try:
            try:
                explode()
            except Quoting as exc:
                asyncio.get_running_loop().call_exception_handler({"message": EXCEPTION_TEXT, "exception": exc})
        finally:
            undo()

    asyncio.run(scenario())
    text = messages(caplog)
    assert "event loop error: Quoting at " in text and "explode" in text
    nothing_sensitive(text)


# --- libraries' own log records ---

def test_a_librarys_error_record_keeps_where_it_came_from_and_never_its_text(app, caplog):
    """CrewAI's model class (the app's LLM) logs `logging.error(f"Error in streaming response: {e!s}")`: the
    provider's text, which can quote the prompt."""
    own = io.StringIO()
    library = logging.getLogger("LiteLLM-test")  # a library with a handler of its own, as LiteLLM has
    handler = logging.StreamHandler(own)
    library.addHandler(handler)
    before = logging.getLogRecordFactory()
    try:
        with TestClient(app, base_url=APP):
            logging.error(f"Error in streaming response: {EXCEPTION_TEXT}")
            logging.getLogger("crewai.llm").warning("Returning partial response despite error: %s", EXCEPTION_TEXT)
            library.error("failed: %s", EXCEPTION_TEXT, stack_info=True)
            try:
                explode()
            except Quoting:
                logging.getLogger("crewai.agents").exception("Tool failed for %s", EXCEPTION_TEXT)
            logging.getLogger("uvicorn.error").warning("Invalid HTTP request received.")
            try:
                explode()
            except Quoting:
                logging.getLogger("uvicorn.error").error("Exception in ASGI application\n", exc_info=True)
            logging.getLogger("personal_agent.api").warning("sign-in failed: %s", "MismatchingStateError")
    finally:
        library.removeHandler(handler)
    assert logging.getLogRecordFactory() is before  # put back when the app stopped
    text = messages(caplog) + own.getvalue()
    assert re.search(r"ERROR from root at .*test_w9_error_log\.py:\d+ \(its text is not logged\)", text), text
    assert "WARNING from crewai.llm at " in text and "ERROR from LiteLLM-test at " in own.getvalue()
    assert re.search(r"ERROR from crewai\.agents at \S+ \(its text is not logged\); Quoting at .*explode", text)
    assert "Invalid HTTP request received." in text and "sign-in failed: MismatchingStateError" in text
    assert "the server reported an error; Quoting at " in text and "Exception in ASGI application" not in text
    assert not any(r.exc_info or r.stack_info for r in caplog.records)
    nothing_sensitive(text)


def test_cleaning_twice_keeps_the_exception_and_info_lines_are_left_alone():
    def record(level, name="crewai.llm", exc=None):
        return logging.LogRecord(name, level, "x.py", 3, EXCEPTION_TEXT, (), (type(exc), exc, None) if exc else None)

    once = error_log.clean_record(record(logging.ERROR, exc=Quoting(EXCEPTION_TEXT)))
    assert error_log.clean_record(once).getMessage() == once.getMessage() and "Quoting" in once.getMessage()
    assert error_log.clean_record(record(logging.INFO)).getMessage() == EXCEPTION_TEXT  # not emitted in production
    assert error_log.clean_record(record(logging.ERROR, name="personal_agent.api")).getMessage() == EXCEPTION_TEXT


# --- PostgreSQL, whose errors quote the row's values ---

@requires_postgres
@pytest.mark.postgres
def test_a_postgresql_error_leaves_none_of_its_row_values_in_the_log(app, client, caplog):
    import psycopg

    with fresh_schema() as (url, schema):
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute(f"CREATE TABLE {schema}.notes (name text PRIMARY KEY)")
            conn.execute(f"INSERT INTO {schema}.notes VALUES (%s)", (NAME,))

        @app.get("/api/test-duplicate")
        def duplicate():
            with psycopg.connect(url, autocommit=True) as conn:
                conn.execute(f"INSERT INTO {schema}.notes VALUES (%s)", (NAME,))

        with pytest.raises(psycopg.errors.UniqueViolation) as raised, psycopg.connect(url, autocommit=True) as conn:
            conn.execute(f"INSERT INTO {schema}.notes VALUES (%s)", (NAME,))
        assert NAME in str(raised.value), "the database really does quote the value"
        caplog.clear()
        assert client.get("/api/test-duplicate").status_code == 500
    text = messages(caplog)
    assert "unhandled UniqueViolation on GET /api/test-duplicate (request " in text
    assert "already exists" not in text and "DETAIL" not in text
    nothing_sensitive(text)
