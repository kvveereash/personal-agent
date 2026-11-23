"""W3: sign-in with an OpenID Connect provider (Google), through Authlib's Starlette client.

    GET  /auth/login     -> the provider (state, nonce, PKCE S256, account chooser)
    GET  /auth/callback  -> Authlib checks state, exchanges the code, verifies the ID token (signature from the
                            provider's keys, issuer, audience, expiry, nonce); then auth.identify applies the app's own
                            rules; then the encrypted session cookie is set
    POST /auth/logout    -> clears the session (state-changing: the CSRF check applies)

Failures send the browser back to the app with a short code only (`/?signin=failed` or `/?signin=refused&reason=...`);
the provider's own error text is never shown or logged."""

from __future__ import annotations

import datetime
import logging

from authlib.integrations.starlette_client import OAuth
from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse, Response

from personal_agent.api import session
from personal_agent.api.config import ApiConfig
from personal_agent.api.errors import ApiError, envelope
from personal_agent.auth import AuthError, identify

log = logging.getLogger("personal_agent.api")
PROVIDER = "oidc"


def oauth_for(cfg: ApiConfig) -> OAuth | None:
    if cfg.oidc is None:
        return None
    oauth = OAuth()
    oauth.register(PROVIDER, client_id=cfg.oidc.client_id, client_secret=cfg.oidc.client_secret,
                   server_metadata_url=cfg.oidc.metadata_url,
                   client_kwargs={"scope": "openid email profile", "code_challenge_method": "S256"})
    return oauth


def _client(request: Request):
    oauth = request.app.state.oauth
    if oauth is None:
        raise ApiError(503, "sign_in_unavailable", "Sign-in isn't set up on this server yet.")
    return oauth.create_client(PROVIDER)


router = APIRouter(prefix="/auth")


@router.get("/login")
async def login(request: Request):
    client = _client(request)
    cfg: ApiConfig = request.app.state.config
    request.session.clear()  # one handshake at a time
    return await client.authorize_redirect(request, cfg.oidc.redirect_uri, prompt="select_account")


@router.get("/callback")
async def callback(request: Request):
    client = _client(request)
    cfg: ApiConfig = request.app.state.config
    try:
        token = await client.authorize_access_token(request)
    except Exception as exc:  # bad state, a denied consent, a failed exchange, an invalid ID token
        log.warning("sign-in failed: %s", type(exc).__name__)
        response = RedirectResponse("/?signin=failed", status_code=303)
        session.clear_cookies(response, secure=cfg.oidc.secure)
        return response
    finally:
        request.session.clear()
    verified = token.get("userinfo") or {}  # the ID token's claims, verified by Authlib
    claims = {name: verified.get(name) for name in session.KEPT_CLAIMS}
    try:
        user = identify({**claims, "is_logged_in": True}, cfg.auth)
    except AuthError as exc:
        return _refused(exc.code, cfg)
    if not cfg.allows(claims):
        return _refused("not_allowed", cfg)
    try:  # W8e: issued on the shared database's clock (the one an account deletion's cut-off is taken on)
        issued = request.app.state.revocations.now()
    except session.RevocationUnavailable:
        log.warning("sign-in failed: the session store can't be read")
        response = RedirectResponse("/?signin=failed", status_code=303)
        session.clear_cookies(response, secure=cfg.oidc.secure)
        return response
    remaining = int((user.expires_at - datetime.datetime.now(datetime.timezone.utc)).total_seconds())
    response = RedirectResponse("/", status_code=303)
    session.set_cookie(response, session.seal(claims, cfg.oidc.session_secret, issued), secure=cfg.oidc.secure,
                       max_age_s=max(remaining, 1))
    return response


def _refused(code: str, cfg: ApiConfig) -> RedirectResponse:
    response = RedirectResponse(f"/?signin=refused&reason={code}", status_code=303)
    session.clear_cookies(response, secure=cfg.oidc.secure)
    return response


@router.post("/logout", status_code=204)
async def logout(request: Request):
    cfg: ApiConfig = request.app.state.config
    request.session.clear()
    response = Response(status_code=204)
    # W6/W8b: the session is ended in the shared database too (a copy of its cookie stops working on every worker),
    # as at /api/account/logout. Not recorded: the cookie is still cleared, and the reply says so (503).
    if not session.end_session(request, response, secret=cfg.oidc.session_secret,
                               max_age_s=cfg.auth.max_session_s, secure=cfg.oidc.secure,
                               revocations=request.app.state.revocations):
        refused = envelope(503, "signout_not_recorded", session.NOT_RECORDED, request)
        session.clear_cookies(refused, secure=cfg.oidc.secure)
        return refused
    return response
