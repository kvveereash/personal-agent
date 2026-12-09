"""W9: one structured line per request, made to be read when something goes wrong on a host with several workers.

    {"t":"2026-11-24T06:04:08.412Z","pid":214,"worker":"9f3a1c7e","method":"GET","path":"/api/notes/{name}",
     "status":200,"ms":3.8,"request_id":"5e0c1d2a9b7f4c3e"}

- pid and worker say which process answered (several uvicorn workers share one host and one database; `worker` is the
  random part of shared_state.WORKER_ID, so a line can be matched to a lease holder in pa_task_leases or a chat run);
- status and ms are the request's own, and method is one of the standard ones or "OTHER" (a caller can send any word as
  a method); ms runs until the last byte is sent, so a streamed reply is timed in full;
- request_id is the server-made X-Request-ID the client also receives, to match a user's report to its line.

What is NEVER logged, by construction: this module reads only the method, the route and path, the status, the clock and
the response's X-Request-ID. Not the query string (an OAuth callback's code and state travel there), no header (cookies,
Authorization, Origin, Referer), no body (a person's messages and notes), no client address, no identity (email, name,
tenant id). The path is the ROUTE TEMPLATE when a route matched (`/api/notes/{name}`, not the note's name); for a page
route the browser handles (`/notes/trip-ideas`), the constant "[page]"; for the page's own files, their names; for a
request nothing matched, only one of the app's own prefixes (`/api/*`, `/auth/*`, `/assets/*`, `/healthz/*`), else
"[unmatched-file]" when its last segment looks like a file (`/name.txt`), else "[other]". No segment a caller made up
is ever logged, so nothing a caller sends can carry their words into the log, forge a line or flood it. The error lines
(error_log.py) use the same rules.

Off with PA_ACCESS_LOG=off (config.load_access_log). Where the lines go: to stdout when nothing else configured logging in
this process (a container: the host collects stdout); under a test runner or a host that set logging up, to that. The
other API messages (warnings and errors, by exception type and request id) are unchanged."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone

from personal_agent.shared_state import WORKER_ID

log = logging.getLogger("personal_agent.access")
WORKER = WORKER_ID.rsplit(":", 1)[-1]  # the random part only: never the host name in WORKER_ID
METHOD = re.compile(r"GET|HEAD|POST|PUT|PATCH|DELETE|OPTIONS")  # used with fullmatch: anything else is "OTHER"
PLAIN_PATH = re.compile(r"[A-Za-z0-9/_.\-]{1,120}")  # a route template, braces removed
KNOWN_PREFIXES = frozenset({"api", "auth", "assets", "healthz"})  # the app's own first segments: never a caller's word
REQUEST_ID = re.compile(r"[0-9a-f]{16}")
PAGE = "[page]"  # set by api/web.py in scope["pa_log_path"] when it serves the app for a client-side route
OTHER = "[other]"
UNMATCHED_FILE = "[unmatched-file]"  # nothing matched, and it looked like a file


def logged_path(scope) -> str:
    """The path as it may be logged (see the module docstring)."""
    marked = scope.get("pa_log_path")
    if marked:
        return marked
    route = scope.get("route")
    template = getattr(route, "path", None)
    if isinstance(template, str) and PLAIN_PATH.fullmatch(template.replace("{", "").replace("}", "")):
        return template
    segments = (scope.get("path") or "").split("/")  # nothing matched: only what the app itself named
    if segments == ["", ""]:
        return "/"
    if len(segments) < 2 or segments[0] or segments[1] not in KNOWN_PREFIXES:
        return UNMATCHED_FILE if "." in segments[-1] else OTHER  # the same test web.py uses for "not a page"
    return f"/{segments[1]}" if len(segments) == 2 else f"/{segments[1]}/*"


class AccessLog:
    """Pure ASGI, outermost: it sees the whole response, a stream included, and the exception of a request that
    escaped everything else (logged as 500, then raised again)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        original = scope.get("path") or ""  # taken before routing can change the scope
        state = {"status": 0, "request_id": None}

        async def sending(message):
            if message["type"] == "http.response.start":
                state["status"] = int(message["status"])
                for name, value in message.get("headers") or ():
                    if name == b"x-request-id":
                        state["request_id"] = value.decode("ascii", "replace")
            await send(message)

        try:
            await self.app(scope, receive, sending)
        except BaseException:
            state["status"] = state["status"] or 500
            raise
        finally:
            emit(scope, original, state["status"], (time.perf_counter() - started) * 1000, state["request_id"])


def emit(scope, original_path: str, status: int, ms: float, request_id: str | None) -> None:
    try:
        method = scope.get("method") or ""
        path = logged_path({**scope, "path": original_path})
        now = datetime.now(timezone.utc)
        line = {"t": now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z", "pid": os.getpid(), "worker": WORKER,
                "method": method if METHOD.fullmatch(method) else "OTHER", "path": path, "status": status,
                "ms": round(ms, 1), "request_id": request_id if request_id and REQUEST_ID.fullmatch(request_id) else None}
        log.info(json.dumps(line, separators=(",", ":")))
    except Exception:  # a log line never breaks a request
        pass


LIFECYCLE_FIELDS = frozenset({"shared_state", "environment", "database_guard", "sweeper", "sweeper_stopped", "web",
                              "pool_leases", "pool_connections_opened", "pool_wait_max_ms", "pool_wait_total_ms",
                              "warmup_s", "rss_mb", "peak_mb"})


def lifecycle(event: str, **fields) -> None:
    """A worker's own start and stop, in the same stream as its requests (same pid and worker id):
    {"t","pid","worker","event":"startup"|"shutdown", ...}. Only the named fields, only short strings and booleans: no
    setting's value, no host, no URL. Written by the app's lifespan (api/app.py)."""
    try:
        now = datetime.now(timezone.utc)
        line = {"t": now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z", "pid": os.getpid(),
                "worker": WORKER, "event": event if re.fullmatch(r"[a-z_]{1,20}", event) else "other"}
        for name in sorted(LIFECYCLE_FIELDS & set(fields)):
            value = fields[name]
            if isinstance(value, bool) or (isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.\-]{1,30}", value)):
                line[name] = value
        log.info(json.dumps(line, separators=(",", ":")))
    except Exception:  # a log line never breaks the app
        pass


def ensure_handler(logger: logging.Logger = log, root: logging.Logger | None = None) -> None:
    """Send the lines to stdout when nothing configured logging in this process (a container); otherwise leave the
    logging setup alone (a test runner, a host that set it up). Level INFO for this logger either way."""
    root = root or logging.getLogger()
    logger.setLevel(logging.INFO)
    if logger.handlers or root.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.propagate = False


__all__ = ["AccessLog", "UNMATCHED_FILE", "WORKER", "emit", "ensure_handler", "lifecycle", "logged_path"]
