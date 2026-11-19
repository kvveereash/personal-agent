"""Response hardening for every reply: a server-made request id, no caching of personal data, and headers that keep
the API's JSON out of frames, sniffing and referrers.

W3 adds the CSRF check. When sign-in is configured, every state-changing request (POST, PUT, PATCH, DELETE) must
carry `X-PA-CSRF: 1` and come from the app's own origin (`Origin`, or the origin of `Referer` when a browser leaves
`Origin` out). A cross-site form can't set the header, and a cross-site script can't send it without a CORS preflight,
which this API never grants. The session cookie is also SameSite=Lax."""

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


def _origin_of(url: str | None) -> str | None:
    if not url:
        return None
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}" if parts.scheme and parts.netloc else None


def csrf_ok(request: Request) -> bool:
    """True for safe methods, and for unsafe ones carrying the header from the app's own origin."""
    if request.method not in UNSAFE_METHODS:
        return True
    oidc = getattr(request.app.state.config, "oidc", None)
    if oidc is None:  # no sign-in, so no session a forged request could ride on
        return True
    if request.headers.get(CSRF_HEADER) != "1":
        return False
    origin = request.headers.get("origin")
    origin = _origin_of(origin) if origin and origin != "null" else _origin_of(request.headers.get("referer"))
    return origin == oidc.public_url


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
            from personal_agent.api.errors import envelope, log
            log.error("unhandled %s on %s %s (request %s)", type(exc).__name__, request.method, request.url.path,
                      request.state.request_id)
            response = envelope(500, "internal",
                                "Something went wrong on our side. Nothing was changed; please try again.", request)
        for name, value in SECURITY_HEADERS.items():
            response.headers[name] = value
        response.headers["X-Request-ID"] = request.state.request_id
        return response
