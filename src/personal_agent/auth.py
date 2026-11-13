"""G3.1: from a verified sign-in to a Tenant (docs/g3-authentication.md). Provider-independent and Streamlit-free.

The identity provider (any OIDC provider through Streamlit's `st.login`) verifies the person; Streamlit then exposes
the ID token's claims as `st.user`. This module decides, on the server and on every page run, whether those claims
are acceptable and which Tenant they belong to:

- the person is signed in (`is_logged_in`), and the claims include a non-empty `iss` and `sub`;
- `iss` is one of the issuers this deployment trusts (an explicit allow-list: there is no default);
- the sign-in is fresh: `iat` (when the provider issued the token) is no older than the maximum session age and not in
  the future. Streamlit keeps its identity cookie for 30 days and checks no expiry itself, so this is our own expiry;
  a session past it is signed out;
- optionally, the provider says the email is verified.

The tenant is `Tenant.from_claims(iss, sub)`: never a value from the browser, a query string, a form or
`st.session_state`. Names and emails are for display only and never decide anything.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Mapping
from dataclasses import dataclass

from personal_agent.tenancy import Tenant, TenantError

AUTH_MODES = ("off", "oidc")
MODE_ENV, ISSUERS_ENV, MAX_HOURS_ENV, VERIFIED_ENV = (
    "PA_AUTH_MODE", "PA_AUTH_ISSUERS", "PA_AUTH_MAX_SESSION_HOURS", "PA_AUTH_REQUIRE_VERIFIED_EMAIL")
DEFAULT_MAX_SESSION_HOURS = 12
MAX_SESSION_HOURS_CEILING = 72
CLOCK_SKEW_S = 300  # a token issued up to 5 minutes "in the future" is clock skew, not forgery
MAX_DISPLAY_CHARS = 120


class AuthError(Exception):
    """The sign-in can't be accepted. `code` is safe to log; the message is safe to show."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AuthSettings:
    mode: str = "off"
    issuers: frozenset[str] = frozenset()
    max_session_s: int = DEFAULT_MAX_SESSION_HOURS * 3600
    require_verified_email: bool = False

    @property
    def enabled(self) -> bool:
        return self.mode == "oidc"


def load_auth_settings(env: Mapping[str, str] | None = None) -> AuthSettings:
    """From the environment (the hosted app copies its secrets there). Off unless explicitly turned on; turned on, it
    needs at least one trusted issuer. A bad value stops the app rather than weakening the check."""
    env = os.environ if env is None else env
    mode = (env.get(MODE_ENV) or "off").strip().lower()
    if mode not in AUTH_MODES:
        raise AuthError("config", f"{MODE_ENV} must be one of {AUTH_MODES}")
    issuers = frozenset(i.strip() for i in (env.get(ISSUERS_ENV) or "").split(",") if i.strip())
    if mode == "oidc" and not issuers:
        raise AuthError("config", f"{ISSUERS_ENV} must name the identity provider(s) to trust, e.g. "
                                  "https://accounts.google.com")
    if any(not i.startswith("https://") for i in issuers):
        raise AuthError("config", f"every issuer in {ISSUERS_ENV} must be an https URL")
    raw_hours = (env.get(MAX_HOURS_ENV) or str(DEFAULT_MAX_SESSION_HOURS)).strip()
    try:
        hours = int(raw_hours)
    except ValueError:
        raise AuthError("config", f"{MAX_HOURS_ENV} must be a whole number of hours") from None
    if not 1 <= hours <= MAX_SESSION_HOURS_CEILING:
        raise AuthError("config", f"{MAX_HOURS_ENV} must be 1-{MAX_SESSION_HOURS_CEILING}")
    verified = (env.get(VERIFIED_ENV) or "").strip().lower() in {"1", "true", "yes"}
    return AuthSettings(mode, issuers, hours * 3600, verified)


@dataclass(frozen=True)
class AuthUser:
    """A signed-in person, as this app knows them. Only `tenant` decides access; the rest is for display."""
    tenant: Tenant
    issuer: str
    display_name: str
    email: str
    signed_in_at: datetime.datetime
    expires_at: datetime.datetime


def _text(value: object, limit: int = MAX_DISPLAY_CHARS) -> str:
    if not isinstance(value, str):
        return ""
    value = " ".join(value.split())
    return value[:limit]


def _timestamp(value: object) -> datetime.datetime | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return datetime.datetime.fromtimestamp(float(value), datetime.timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def identify(claims: Mapping | None, settings: AuthSettings, now: datetime.datetime | None = None) -> AuthUser:
    """The AuthUser for these verified claims, or AuthError. `claims` must come from the identity provider through
    Streamlit (st.user), never from the browser."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if not settings.enabled:
        raise AuthError("disabled", "Sign-in is not turned on for this app.")
    if not isinstance(claims, Mapping) or claims.get("is_logged_in") is not True:
        raise AuthError("not_signed_in", "Please sign in to continue.")
    issuer, subject = claims.get("iss"), claims.get("sub")
    if not isinstance(issuer, str) or not issuer.strip() or not isinstance(subject, str) or not subject.strip():
        raise AuthError("missing_claims", "Your sign-in is missing your account details. Please sign in again.")
    if issuer.strip() not in settings.issuers:
        raise AuthError("issuer_not_allowed", "This sign-in provider is not accepted here.")
    issued = _timestamp(claims.get("iat"))
    if issued is None:
        raise AuthError("no_issue_time", "Your sign-in can't be checked for freshness. Please sign in again.")
    if issued > now + datetime.timedelta(seconds=CLOCK_SKEW_S):
        raise AuthError("issued_in_future", "Your sign-in looks invalid. Please sign in again.")
    expires = issued + datetime.timedelta(seconds=settings.max_session_s)
    if now >= expires:
        raise AuthError("expired", "Your session has expired. Please sign in again.")
    if settings.require_verified_email and claims.get("email_verified") is not True:
        raise AuthError("email_not_verified", "Please verify your email address with your sign-in provider first.")
    try:
        tenant = Tenant.from_claims(issuer, subject)
    except TenantError:
        raise AuthError("missing_claims", "Your sign-in is missing your account details. Please sign in again.") \
            from None
    return AuthUser(tenant, issuer.strip(), _text(claims.get("name")) or _text(claims.get("email")) or "Signed in",
                    _text(claims.get("email")), issued, expires)


# --- the session binding (Streamlit-free: works on any dict-like session state) ---

TENANT_KEY = "auth_tenant_id"
# Everything in a tab's session state that belongs to one person. When the signed-in person changes (sign-out, a new
# sign-in in the same tab), these are dropped before anything is shown, so nothing of the previous person survives.
USER_STATE_KEYS = ("worker", "sandbox", "messages", "chats", "chat_id", "quota", "task_service", "tenant_store",
                   "health", "health_at", "pending", "usage",
                   # G3.5: what the views remember (the open view and task, searches, confirmations)
                   "view", "task_service_for", "task_open", "task_pending", "task_error", "task_request",
                   "memory_confirm", "memory_notice", "memory_search", "account_clear_confirm", "account_notice",
                   "account_delete_word", "chats_filter", "chats_searching", "composer")


def bind_session(state, user: AuthUser | None) -> bool:
    """Tie this tab's state to `user` (None: signed out). Returns True when the state was reset because the person
    changed. Called on every page run, before the page reads any per-user state."""
    current = user.tenant.id if user is not None else None
    previous = state.get(TENANT_KEY)
    if previous == current:
        return False
    worker = state.get("worker")
    if worker is not None and hasattr(worker, "stop"):
        worker.stop()
    for key in USER_STATE_KEYS:
        state.pop(key, None)
    if current is None:
        state.pop(TENANT_KEY, None)
    else:
        state[TENANT_KEY] = current
    return previous is not None
