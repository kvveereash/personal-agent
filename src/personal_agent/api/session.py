"""W3: the API's sign-in session. After Google's ID token is verified (api/oidc.py), only the verified claims the app
needs are kept, encrypted (Fernet: AES-128-CBC + HMAC-SHA256) in one HttpOnly cookie. Every request decrypts it and
passes the claims to `auth.identify`, which applies the same rules as the Streamlit app (trusted issuer, a fresh `iat`
within the session cap, a verified email when required) and derives the tenant with `Tenant.from_claims`.

The browser can't read, change or forge the cookie, and nothing in it is a tenant id."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from collections.abc import Mapping

from cryptography.fernet import Fernet, InvalidToken
from starlette.requests import Request
from starlette.responses import Response

COOKIE = "pa_session"
OAUTH_COOKIE = "pa_oauth"  # Authlib's state, nonce and PKCE verifier while a sign-in is under way
OAUTH_MAX_AGE_S = 600
KEPT_CLAIMS = ("iss", "sub", "iat", "email", "email_verified", "name")


def _key(secret: str, purpose: str) -> bytes:
    return hashlib.sha256(f"personal-agent|{purpose}|v1|{secret}".encode("utf-8")).digest()


def fernet(secret: str) -> Fernet:
    return Fernet(base64.urlsafe_b64encode(_key(secret, "session")))


def oauth_state_secret(secret: str) -> str:
    """A different key for the short-lived sign-in handshake cookie."""
    return _key(secret, "oauth-state").hex()


def seal(claims: Mapping, secret: str) -> str:
    kept = {name: claims.get(name) for name in KEPT_CLAIMS}
    kept["sid"] = secrets.token_hex(16)  # a new session on every sign-in (no fixation)
    return fernet(secret).encrypt(json.dumps(kept, separators=(",", ":")).encode("utf-8")).decode("ascii")


def unseal(token: str | None, secret: str, max_age_s: int) -> dict | None:
    """The kept claims, or None when the cookie is missing, altered, from another key, or older than the cap."""
    if not token:
        return None
    try:
        data = json.loads(fernet(secret).decrypt(token.encode("ascii"), ttl=max_age_s))
    except (InvalidToken, ValueError, UnicodeError):
        return None
    return data if isinstance(data, dict) else None


def set_cookie(response: Response, token: str, *, secure: bool, max_age_s: int) -> None:
    response.set_cookie(COOKIE, token, max_age=max_age_s, path="/", secure=secure, httponly=True, samesite="lax")


def clear_cookies(response: Response, *, secure: bool) -> None:
    for name in (COOKIE, OAUTH_COOKIE):
        response.delete_cookie(name, path="/", secure=secure, httponly=True, samesite="lax")


def identity_source(secret: str, max_age_s: int):
    """The API's IdentitySource: the verified claims from this request's session cookie, or None."""
    def claims(request: Request) -> dict | None:
        data = unseal(request.cookies.get(COOKIE), secret, max_age_s)
        if data is None:
            return None
        return {**{k: data.get(k) for k in KEPT_CLAIMS}, "is_logged_in": True}
    return claims
