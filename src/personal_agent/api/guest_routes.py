"""Guest demo mode's two public routes (api/guests.py), present only when the demo is on.

    GET  /auth/options -> which ways in this server offers: {"google": bool, "guest": bool, "guest_minutes": n}
    POST /auth/guest   -> a new temporary account and its session cookie. State-changing: the CSRF header and Origin
                          check apply (security.py), as to every write.

No body is read: the identity, the tenant and the lifetime are all decided here. Only the fact that a guest account was
made is logged, with the request id: never the cookie, the session id, the subject or the tenant."""

from __future__ import annotations

import logging
from collections.abc import Mapping

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from personal_agent.api import session
from personal_agent.api.config import ApiConfig
from personal_agent.api.deps import _connector, config, current_user
from personal_agent.api.errors import ApiError
from personal_agent.api.guests import (GUEST_ISSUER, GUEST_NAME, GuestRefused, ends_at, is_guest, seed,
                                       visitor_id)
from personal_agent.api.routes import where_answered

log = logging.getLogger("personal_agent.api")

UNAVAILABLE = "The demo can't be started right now. Please try again shortly."
SIGNED_IN = "You're already signed in. Sign out first to try the demo."

router = APIRouter(prefix="/auth")


@router.get("/options")
def options(cfg: ApiConfig = Depends(config)) -> dict:
    return {"google": cfg.oidc is not None, "guest": True, "guest_minutes": cfg.guest.ttl_s // 60,
            **where_answered(cfg)}


@router.post("/guest", status_code=201)
def start_demo(request: Request, cfg: ApiConfig = Depends(config)):
    existing = _signed_in(request, cfg)
    if existing is not None:
        if not is_guest(existing):
            raise ApiError(409, "already_signed_in", SIGNED_IN)
        return JSONResponse({"guest": True, "expires_at": ends_at(existing.expires_at.timestamp())})
    guests = request.app.state.guests
    visitor = visitor_id(request.scope, cfg.guest)  # a keyed hash, for the rate limits only; the address is not kept
    try:
        subject, tenant, _created, expires = guests.create(visitor)
        issued = request.app.state.revocations.now()  # the clock a sign-out is decided on (session.py)
    except GuestRefused as exc:
        raise ApiError(429, exc.code, str(exc), exc.retry_after_s) from None
    except Exception as exc:  # the database can't be read or written: no account is made
        log.warning("starting the demo failed: %s (request %s)", type(exc).__name__, request.state.request_id)
        raise ApiError(503, "demo_unavailable", UNAVAILABLE) from None
    try:
        from personal_agent.sql_store import SqlStore
        from personal_agent.tenant_storage import storage_for

        seed(storage_for(SqlStore(_connector(cfg), tenant)))
    except Exception as exc:
        log.warning("preparing a demo account failed: %s (request %s)", type(exc).__name__, request.state.request_id)
        try:
            guests.end(tenant.id)  # the purge removes whatever was written
        except Exception:
            pass
        raise ApiError(503, "demo_unavailable", UNAVAILABLE) from None
    claims = {"iss": GUEST_ISSUER, "sub": subject, "iat": int(issued), "name": GUEST_NAME, "email": None,
              "email_verified": False}
    response = JSONResponse({"guest": True, "expires_at": ends_at(expires)}, status_code=201)
    session.set_cookie(response, session.seal(claims, cfg.guest.session_secret, issued), secure=cfg.guest.secure,
                       max_age_s=cfg.guest.ttl_s)
    log.info("demo account started (request %s)", request.state.request_id)
    return response


def _signed_in(request: Request, cfg: ApiConfig):
    """The person this request's cookie already signs in, if any (a demo is not started over a live session)."""
    source = request.app.state.identity
    claims = source(request) if source is not None else None
    if not isinstance(claims, Mapping):
        return None
    try:
        return current_user(request, cfg)
    except ApiError as exc:
        if exc.status >= 500:
            raise
        return None  # ended, expired or no longer allowed: a new demo may be started


__all__ = ["router"]
