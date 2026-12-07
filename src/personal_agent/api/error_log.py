"""W9: what a failure writes to the server's log: WHAT failed and WHERE in the code, never what was in it.

An exception's text can quote the request: a note's name, a message or reply, an email address, a database error's row
values ("Key (name)=(...) already exists"). So no line from here holds an exception's message, a source line, a variable,
a query string, a header, a cookie or a path the caller made up. The path follows the request log's rules
(access_log.logged_path).

    unhandled RuntimeError on GET /api/notes/{name} (request 69296a15f8f1598a) at ... >
    personal_agent/api/routes.py:59 note > personal_agent/sql_store.py:443 read_note        (one line)

- the exception's class, and the classes it was raised from;
- the method, and the path as the request log shows it: the ROUTE TEMPLATE, "[page]" for a page route, "/api/*" and
  the like for an unmatched path under one of the app's own prefixes, "[unmatched-file]" or "[other]" otherwise;
- the request id the client received, to match a person's report to its line;
- where: file:line and function, the innermost last.

The places an error can be written from, all through here:
1. a request's unhandled error (security.py and errors.py);
2. an error that escapes the app, such as one after a streamed reply has started: the server's own error logger would
   print its text, so ErrorGuard (the outermost layer) logs it here and raises it no further;
3. a background thread that dies, a Python warning (its text can quote a value) and an error the event loop reports;
4. a library's warning or error record: CrewAI and LiteLLM put the exception's text, and so possibly the provider's
   quote of a prompt, into the message itself. Only its library, level, place and exception class are kept. The app's
   own records (personal_agent.*) are clean as written; the server's own fixed sentences are kept, without tracebacks.
3 and 4 are install()'s, for as long as the app runs (app.py's lifespan)."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path

from starlette.requests import ClientDisconnect

from personal_agent.api.access_log import METHOD, REQUEST_ID, logged_path

log = logging.getLogger("personal_agent.api")

MAX_FRAMES = 12
MAX_CAUSES = 4
THREAD_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{0,39}")


def kinds(exc: BaseException | None) -> str:
    """Class names only: the error's own, then what it was raised from or while handling."""
    names, seen = [], set()
    while exc is not None and id(exc) not in seen and len(names) < MAX_CAUSES:
        seen.add(id(exc))
        name = type(exc).__name__
        inner = getattr(exc, "exceptions", None)  # an ExceptionGroup (a task group's): say what it holds
        if isinstance(inner, (tuple, list)) and inner:
            name += "[" + ",".join(sorted({type(e).__name__ for e in inner})) + "]"
        names.append(name)
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return " from ".join(names) or "an error"


def _short(filename: str) -> str:
    """A code file without the folders above it (they can name the account the server runs under)."""
    parts = Path(filename).parts
    if "personal_agent" in parts:
        parts = parts[len(parts) - 1 - parts[::-1].index("personal_agent"):]
    else:
        parts = parts[-2:]
    return "/".join(parts)


def where(tb) -> str:
    """file:line function, innermost last: the app's own frames and the last two (where it was raised, even inside a
    library); "..." for frames left out. Source lines and variables are never read."""
    frames = traceback.extract_tb(tb) if tb is not None else []
    if not frames:
        return "an unknown place"
    keep = {i for i, f in enumerate(frames) if "personal_agent" in Path(f.filename).parts}
    keep.update(range(max(0, len(frames) - 2), len(frames)))
    parts, previous = [], None
    for i in sorted(keep)[-MAX_FRAMES:]:
        if i > (0 if previous is None else previous + 1):
            parts.append("...")
        parts.append(f"{_short(frames[i].filename)}:{frames[i].lineno} {frames[i].name}")
        previous = i
    return " > ".join(parts)


def _where_of(exc: BaseException) -> str:
    """Where an error was raised; for one raised from another, also where the first of them was."""
    inner = getattr(exc, "exceptions", None)
    if isinstance(inner, (tuple, list)) and inner:  # the group's own frames say little: follow its first error
        return _where_of(inner[0])
    root, seen = exc, {id(exc)}
    while (earlier := root.__cause__ or (None if root.__suppress_context__ else root.__context__)) is not None \
            and id(earlier) not in seen:
        root = earlier
        seen.add(id(root))
    if root is exc or root.__traceback__ is None:
        return where(exc.__traceback__)
    return f"{where(exc.__traceback__)}; first raised at {where(root.__traceback__)}"


def unhandled(exc: BaseException, scope, request_id: str | None) -> None:
    """The one line for a request that failed with an error nothing else handled."""
    try:
        method = scope.get("method") or ""
        log.error("unhandled %s on %s %s (request %s) at %s", kinds(exc),
                  method if METHOD.fullmatch(method) else "OTHER", logged_path(scope),
                  request_id if request_id and REQUEST_ID.fullmatch(request_id) else "?", _where_of(exc))
    except Exception:  # a log line never breaks a request
        pass


class ErrorGuard:
    """Pure ASGI, outermost. Whatever the app raises ends here, so the server never prints an exception's text. A reply
    not yet started becomes the usual 500; one already started stays as it is (the client has what was sent), as
    before: only what is logged changes."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def watching(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, watching)
        except ClientDisconnect:  # the person's browser went away: nothing failed
            return
        except Exception as exc:
            request_id = (scope.get("state") or {}).get("request_id")
            unhandled(exc, scope, request_id)
            if not started:
                await _failure(request_id)(scope, receive, send)


def _failure(request_id: str | None):
    from fastapi.responses import JSONResponse

    from personal_agent.api.security import SECURITY_HEADERS

    headers = dict(SECURITY_HEADERS)
    if request_id:
        headers["X-Request-ID"] = request_id
    return JSONResponse({"error": {"code": "internal", "message": "Something went wrong on our side. Nothing was "
                                   "changed; please try again."}}, status_code=500, headers=headers)


def clean_record(record: logging.LogRecord) -> logging.LogRecord:
    """A warning or error record from a library, without its text (rule 4 above). Info and debug lines are left as
    they are: nothing sets a library to log them here."""
    if record.levelno < logging.WARNING or record.name == "personal_agent" or record.name.startswith("personal_agent.") \
            or getattr(record, "pa_cleaned", False):
        return record
    exc = record.exc_info[1] if isinstance(record.exc_info, tuple) and record.exc_info[1] is not None else None
    raised = f"; {kinds(exc)} at {_where_of(exc)}" if exc is not None else ""
    if record.name == "uvicorn" or record.name.startswith("uvicorn."):
        if exc is None and not record.exc_info:
            return record  # the server's own sentences ("Invalid HTTP request received.") hold no request values
        record.msg, record.args = "the server reported an error" + raised.replace("%", "%%"), ()
    else:
        record.msg, record.args = "%s from %s at %s:%s (its text is not logged)%s", (
            record.levelname, record.name, _short(record.pathname), record.lineno, raised)
    record.exc_info = record.exc_text = record.stack_info = None
    record.pa_cleaned = True
    return record


def install() -> Callable[[], None]:
    """Threads, warnings, the event loop and libraries' log records say what and where, never their text. Returns the
    undo."""
    previous_thread_hook, previous_show = threading.excepthook, warnings.showwarning
    previous_factory = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = previous_factory(*args, **kwargs)
        try:
            return clean_record(record)
        except Exception:  # never let logging fail; but never keep a text that couldn't be checked
            record.msg, record.args, record.exc_info, record.exc_text = "a log record could not be cleaned", (), None, None
            return record

    def on_thread(args) -> None:
        if args.exc_type is SystemExit:
            return
        name = getattr(args.thread, "name", "") or ""
        log.error("uncaught %s in %s at %s", kinds(args.exc_value) if args.exc_value else args.exc_type.__name__,
                  name if THREAD_NAME.fullmatch(name) else "a thread", where(args.exc_traceback))

    def on_warning(message, category, filename, lineno, file=None, line=None) -> None:
        log.warning("%s at %s:%s (its text is not logged)", category.__name__, _short(filename), lineno)

    def on_loop_error(_loop, context) -> None:  # the context's own text can hold values: only the error and where
        exc = context.get("exception")
        log.error("event loop error: %s at %s", kinds(exc), _where_of(exc) if exc else "an unknown place")

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    previous_loop_handler = loop.get_exception_handler() if loop else None
    threading.excepthook, warnings.showwarning = on_thread, on_warning
    logging.setLogRecordFactory(factory)
    if loop:
        loop.set_exception_handler(on_loop_error)

    def undo() -> None:
        if logging.getLogRecordFactory() is factory:
            logging.setLogRecordFactory(previous_factory)
        if threading.excepthook is on_thread:
            threading.excepthook = previous_thread_hook
        if warnings.showwarning is on_warning:
            warnings.showwarning = previous_show
        if loop and not loop.is_closed():
            loop.set_exception_handler(previous_loop_handler)

    return undo


__all__ = ["ErrorGuard", "clean_record", "install", "kinds", "unhandled", "where"]
