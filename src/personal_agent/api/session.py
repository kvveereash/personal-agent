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
import time
from collections.abc import Mapping
from contextlib import closing

from cryptography.fernet import Fernet, InvalidToken
from starlette.requests import Request
from starlette.responses import Response

from personal_agent.auth import CLOCK_SKEW_S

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


def seal(claims: Mapping, secret: str, issued: float | None = None) -> str:
    kept = {name: claims.get(name) for name in KEPT_CLAIMS}
    kept["sid"] = secrets.token_hex(16)  # a new session on every sign-in (no fixation)
    # W8b: when THIS server issued the session (not Google's iat, which can be earlier): an account deletion ends the
    # sessions issued before it, and a sign-in just after the deletion must not count as one of them. W8e: `issued`
    # is the shared database's clock (Revocations.now()), the clock the deletion's cut-off is taken on, so a worker
    # whose own clock runs fast can't issue a session that outlives a deletion.
    kept["at"] = round(time.time() if issued is None else float(issued), 3)
    return fernet(secret).encrypt(json.dumps(kept, separators=(",", ":")).encode("utf-8")).decode("ascii")


def issued_at(data: Mapping) -> float:
    """When the session was issued: our own time (`at`), or Google's iat for a cookie issued before W8b."""
    for name in ("at", "iat"):
        value = data.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


def unseal(token: str | None, secret: str, max_age_s: int) -> dict | None:
    """The kept claims, or None when the cookie is missing, altered, from another key, or older than the cap."""
    if not token:
        return None
    try:
        raw, f = token.encode("ascii"), fernet(secret)
        data = json.loads(f.decrypt(raw))  # authentic and unaltered; its age is checked below
        made = f.extract_timestamp(raw)
    except (InvalidToken, ValueError, UnicodeError):
        return None
    # W8e: the age by this worker's clock, allowing the sign-in's own CLOCK_SKEW_S for a cookie issued by a worker whose
    # clock runs ahead (Fernet's built-in check allows only 60 s, so such a cookie failed on the other workers)
    now = time.time()
    if made > now + CLOCK_SKEW_S or now - made > max_age_s:
        return None
    return data if isinstance(data, dict) else None


def set_cookie(response: Response, token: str, *, secure: bool, max_age_s: int) -> None:
    response.set_cookie(COOKIE, token, max_age=max_age_s, path="/", secure=secure, httponly=True, samesite="lax")


def clear_cookies(response: Response, *, secure: bool) -> None:
    for name in (COOKIE, OAUTH_COOKIE):
        response.delete_cookie(name, path="/", secure=secure, httponly=True, samesite="lax")


class RevocationUnavailable(Exception):
    """The revocation store couldn't be read or written: a session that can't be checked isn't trusted."""


UNVERIFIED = "Your sign-in can't be checked right now, so the request was stopped. Please try again shortly."
NOT_RECORDED = ("You're signed out in this browser, but the sign-out couldn't be recorded on the server, so a copy of "
                "this session could still work until it expires. Please sign out again shortly.")


def sid_hash(sid: str) -> str:
    """What the database keeps of a session id: a salted SHA-256 (the id itself is never stored or logged)."""
    return hashlib.sha256(f"personal-agent|sid|v1|{sid}".encode("utf-8")).hexdigest()


class Revocations:
    """W8b: ended API sessions in the shared database (shared_state.py), so a sign-out or an account deletion on one
    worker is seen by every worker and instance on the database, and survives restarts.

    - end(sid, until): one session (sign-out), by sid_hash, until it would have expired anyway;
    - end_all(tenant, max_age_s): every session of one person issued before now (account deletion);
    - refused(sid, tenant, issued): whether a cookie's session was ended. RevocationUnavailable when that can't be
      read: fail closed.
    Rows past their expiry are deleted whenever a revocation is written (and by prune()), so the tables stay small.
    The cookie itself is unchanged: still the encrypted HttpOnly cookie, and nothing about it is stored here."""

    def __init__(self, database, clock=None):
        self.database, self._clock = database, clock

    def _now(self, conn) -> float:
        from personal_agent.shared_state import database_now

        return self._clock() if self._clock else database_now(conn)

    def _floor(self):
        from personal_agent.shared_state import SessionFloor

        return SessionFloor(self.database, self._clock)

    @staticmethod
    def _prune(conn, now: float) -> None:
        from personal_agent.shared_state import SessionFloor

        SessionFloor.prune(conn, now)

    def now(self) -> float:
        """The shared database's clock (what revocations are decided on); RevocationUnavailable when unreadable."""
        try:
            with closing(self.database.connect()) as conn:
                return self._now(conn)
        except Exception as exc:
            raise RevocationUnavailable(type(exc).__name__) from exc

    def end(self, sid: str, until: float) -> None:
        from personal_agent.shared_state import transaction

        try:
            with transaction(self.database) as conn:
                self._prune(conn, self._now(conn))
                conn.execute("INSERT INTO pa_session_revoked (sid_hash, expires_at) VALUES (?, ?) "
                             "ON CONFLICT (sid_hash) DO UPDATE SET expires_at = excluded.expires_at",
                             (sid_hash(sid), float(until)))
        except Exception as exc:
            raise RevocationUnavailable(type(exc).__name__) from exc

    def end_all(self, tenant_id: str, max_age_s: float) -> None:
        try:
            self._floor().end_all(tenant_id, max_age_s)
        except Exception as exc:
            raise RevocationUnavailable(type(exc).__name__) from exc

    def refused(self, sid: str, tenant_id: str | None, issued: float | None) -> bool:
        from contextlib import closing

        from personal_agent.shared_state import ensure_schema

        try:
            ensure_schema(self.database)
            with closing(self.database.connect()) as conn:
                now = self._now(conn)
                if conn.execute("SELECT 1 FROM pa_session_revoked WHERE sid_hash = ? AND expires_at >= ?",
                                (sid_hash(sid), now)).fetchone():
                    return True
                if tenant_id is not None:
                    floor = self._floor().read(conn, tenant_id, now)
                    if floor is not None:
                        return float(issued or 0.0) < floor
                return False
        except Exception as exc:
            raise RevocationUnavailable(type(exc).__name__) from exc

    def ended(self, sid: object) -> bool:
        return isinstance(sid, str) and self.refused(sid, None, None)

    def prune(self) -> None:
        from personal_agent.shared_state import transaction

        with transaction(self.database) as conn:
            self._prune(conn, self._now(conn))


def _tenant_of(data: dict) -> str | None:
    from personal_agent.tenancy import Tenant, TenantError

    try:
        return Tenant.from_claims(str(data.get("iss") or ""), str(data.get("sub") or "")).id
    except (TenantError, ValueError):
        return None  # auth.identify refuses these claims anyway


def identity_source(secret: str, max_age_s: int, revocations: Revocations | None = None):
    """The API's IdentitySource: the verified claims from this request's session cookie, or None (also for a session
    ended by signing out, or by deleting the account, on any worker). W8b: when the revocation store can't be read,
    the request is refused with 503 (ApiError): a session that can't be checked isn't trusted."""
    def claims(request: Request) -> dict | None:
        data = unseal(request.cookies.get(COOKIE), secret, max_age_s)
        if data is None or not isinstance(data.get("sid"), str):
            return None
        if revocations is not None:
            try:
                if revocations.refused(data["sid"], _tenant_of(data), issued_at(data)):
                    return None
            except RevocationUnavailable:
                from personal_agent.api.errors import ApiError

                raise ApiError(503, "session_unverified", UNVERIFIED) from None
        return {**{k: data.get(k) for k in KEPT_CLAIMS}, "sid": data.get("sid"), "is_logged_in": True}
    return claims


def end_session(request: Request, response: Response, *, secret: str, max_age_s: int, secure: bool,
                revocations: Revocations) -> bool:
    """Sign out: this request's session is ended in the shared database (so a copy of its cookie stops working on
    every worker) and its cookies are cleared in the browser. Returns False when the cookie was cleared but the
    revocation couldn't be recorded (the caller says so); True otherwise, including when there was no session."""
    clear_cookies(response, secure=secure)
    data = unseal(request.cookies.get(COOKIE), secret, max_age_s)
    if data is None or not isinstance(data.get("sid"), str):
        return True
    issued = data.get("iat")
    until = (float(issued) if isinstance(issued, (int, float)) else time.time()) + max_age_s + 60
    try:
        revocations.end(data["sid"], until)
    except RevocationUnavailable:
        return False
    return True
