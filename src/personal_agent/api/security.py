"""Response hardening for every reply: a server-made request id, no caching of personal data, and headers that keep
the API's JSON out of frames, sniffing and referrers. The web page and its assets (api/web.py, W9) are the one
exception to the policy and cache defaults below: the page sets its own, and every other header is still applied.

W3 adds the CSRF check. When sign-in or the guest demo is configured, every state-changing request (POST, PUT, PATCH,
DELETE), signed in or not (starting a demo included), must carry `X-PA-CSRF: 1` and come from the app's own origin
(`Origin`, or the origin of `Referer` when a browser leaves `Origin` out). A cross-site form can't set the header, and a
cross-site script can't send it without a CORS preflight, which this API never grants. The session cookie is also
SameSite=Lax.

Two checks come before anything is read (RequestGuard). The `Host` header must be the app's own public address, or this
computer's (localhost, 127.0.0.1), so a name someone else points at the server (DNS rebinding) gets nothing. And a request
body may not be larger than MAX_REQUEST_BYTES, whether its length is declared or it arrives in chunks."""

from __future__ import annotations

import secrets
from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

CSRF_HEADER = "X-PA-CSRF"
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cache-Control": "no-store",
}


# Set by a handler, they stay: the web page's policy and cache rule (api/web.py), and a streamed reply's no-store. The
# other headers are always this module's.
HANDLER_MAY_SET = frozenset({"Content-Security-Policy", "Cache-Control"})


def _origin_of(url: str | None) -> str | None:
    if not url:
        return None
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}" if parts.scheme and parts.netloc else None


def csrf_ok(request: Request) -> bool:
    """True for safe methods, and for unsafe ones carrying the header from the app's own origin."""
    if request.method not in UNSAFE_METHODS:
        return True
    sessions = getattr(request.app.state.config, "sessions", None)
    if sessions is None:  # no sign-in and no demo, so no session a forged request could ride on
        return True
    if request.headers.get(CSRF_HEADER) != "1":
        return False
    origin = request.headers.get("origin")
    origin = _origin_of(origin) if origin and origin != "null" else _origin_of(request.headers.get("referer"))
    return origin == sessions.public_url


LOCAL_NAMES = frozenset({"localhost", "127.0.0.1"})  # this computer: the operator, and health checks
ANY_HOST_PATHS = frozenset({"/healthz"})  # says only that the process is up; hosts' checks name it however they like
# Far above the largest request the app's pages send (a chat message is at most 20,000 characters).
MAX_REQUEST_BYTES = 256 * 1024


def host_allowed(header: str, public_url: str) -> bool:
    """Whether a Host header (its port aside) names this app: the public address, or this computer."""
    name = header.strip().lower()
    if name.count(":") == 1:
        name = name.split(":", 1)[0]
    return bool(name) and (name in LOCAL_NAMES or name == (urlsplit(public_url).hostname or "").lower())


class RequestGuard:
    """The Host allow-list and the body limit (module docstring). public_url None (no sign-in and no demo configured, a
    developer's own run) leaves the Host unchecked, as before; the body limit always applies."""

    def __init__(self, app, public_url: str | None = None, max_bytes: int = MAX_REQUEST_BYTES):
        self.app, self.public_url, self.max_bytes = app, public_url, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {name: value for name, value in scope.get("headers") or ()}

        async def refuse(status: int, code: str, message: str) -> None:
            from personal_agent.api.errors import envelope

            await envelope(status, code, message, Request(scope))(scope, receive, send)

        if self.public_url is not None and scope.get("path") not in ANY_HOST_PATHS \
                and not host_allowed(headers.get(b"host", b"").decode("latin-1"), self.public_url):
            await refuse(400, "bad_host", "This address isn't one the app answers to.")
            return
        too_large = (413, "too_large", "That request is too large.")
        declared = headers.get(b"content-length")
        if declared is not None:
            if not declared.isdigit():
                await refuse(400, "bad_request", "The request failed.")
            elif int(declared) > self.max_bytes:
                await refuse(*too_large)
            else:  # the server reads no more than the declared length
                await self.app(scope, receive, send)
            return
        if b"transfer-encoding" not in headers:  # no body
            await self.app(scope, receive, send)
            return
        body, more = bytearray(), True  # in chunks: counted as they arrive, then handed on
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self.max_bytes:
                await refuse(*too_large)
                return
        handed_on = False

        async def replay():
            nonlocal handed_on
            if not handed_on:
                handed_on = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()  # afterwards: a client that goes away is still noticed

        await self.app(scope, replay, send)


class SecurityHeaders(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request.state.request_id = secrets.token_hex(8)  # never taken from the request
        try:
            if not csrf_ok(request):
                from personal_agent.api.errors import envelope
                response = envelope(403, "forbidden", "This request wasn't sent by the app, so it was refused.",
                                    request)
            else:
                response = await call_next(request)
        except Exception as exc:  # an unhandled error still gets the envelope and these headers
            from personal_agent.api import error_log
            from personal_agent.api.errors import envelope
            error_log.unhandled(exc, request.scope, request.state.request_id)  # never the raw path or the text
            response = envelope(500, "internal",
                                "Something went wrong on our side. Nothing was changed; please try again.", request)
        for name, value in SECURITY_HEADERS.items():
            if name in HANDLER_MAY_SET and name in response.headers:
                continue  # W9: the page (api/web.py) sets its own policy and cache rule; nothing else does
            response.headers[name] = value
        response.headers["X-Request-ID"] = request.state.request_id
        return response
