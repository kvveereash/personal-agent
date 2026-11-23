"""The API's configuration, from the same environment names the hosted Streamlit app uses (demo/config.py, auth.py),
checked the same way `DemoProfile.setup` checks them. The API serves signed-in people from the shared database only,
so it refuses to start without sign-in and database storage. Messages name settings, never values."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from personal_agent.auth import AuthError, AuthSettings, load_auth_settings
from personal_agent.demo.config import (DEMO_KEY_ENV, DEMO_MODEL_NAME, DemoConfigError, DemoLimits, StorageConfig,
                                        load_backup_mode, load_limits, load_shared_state, load_storage, load_usage)
from personal_agent.demo.sandbox import demo_root
from personal_agent.usage_controls import UsagePolicy


class ApiConfigError(Exception):
    """The API can't start safely; the message says why (never a secret)."""


# W3: the API's own sign-in (OIDC), separate from the Streamlit app's [auth] secrets
PUBLIC_URL_ENV = "PA_API_PUBLIC_URL"  # the app's origin, e.g. https://app.example (http only for localhost)
CLIENT_ID_ENV, CLIENT_SECRET_ENV = "PA_OIDC_CLIENT_ID", "PA_OIDC_CLIENT_SECRET"
METADATA_URL_ENV = "PA_OIDC_METADATA_URL"  # e.g. https://accounts.google.com/.well-known/openid-configuration
SESSION_SECRET_ENV = "PA_SESSION_SECRET"  # at least 32 characters; used only for this API's cookies
OIDC_ENVS = (PUBLIC_URL_ENV, CLIENT_ID_ENV, CLIENT_SECRET_ENV, METADATA_URL_ENV, SESSION_SECRET_ENV)
MIN_SESSION_SECRET = 32
# Optional allowlist hook: who may use the API at all, as verified emails ("ana@example.com") or whole domains
# ("@example.com"), comma-separated. Empty: anyone the trusted issuers vouch for, as on the Streamlit app today.
ALLOWED_EMAILS_ENV = "PA_API_ALLOWED_EMAILS"
LOCAL_HOSTS = {"localhost", "127.0.0.1"}


@dataclass(frozen=True)
class OidcConfig:
    public_url: str  # scheme://host[:port], no path
    client_id: str
    client_secret: str
    metadata_url: str
    session_secret: str

    @property
    def redirect_uri(self) -> str:
        return self.public_url + "/auth/callback"

    @property
    def secure(self) -> bool:
        """Cookies are Secure everywhere except a plain-http trial on this computer."""
        return self.public_url.startswith("https://")

    def __repr__(self) -> str:  # never show the secrets, even in a traceback
        return f"OidcConfig(public_url={self.public_url!r}, metadata_url={self.metadata_url!r})"


@dataclass(frozen=True)
class ApiConfig:
    auth: AuthSettings
    storage: StorageConfig
    limits: DemoLimits
    usage: UsagePolicy | None
    root: Path
    model_name: str = DEMO_MODEL_NAME
    provider_name: str = "Groq"
    db_schema: str | None = None  # tests only: one schema of the local test database (tests/pgtest.py)
    oidc: OidcConfig | None = None  # None: no sign-in configured, so every protected route answers 401
    allowed_emails: frozenset[str] = frozenset()  # empty: no allowlist
    # W8a: "database" (the shared limits in the database: any number of workers) or "local" (files and memory: one)
    shared_state: str = "local"

    def allows(self, claims) -> bool:
        """The allowlist hook: True when there is no list, or the verified email (or its domain) is on it."""
        if not self.allowed_emails:
            return True
        email = claims.get("email") if hasattr(claims, "get") else None
        if claims.get("email_verified") is not True or not isinstance(email, str) or email.count("@") != 1:
            return False
        email = email.strip().lower()
        return email in self.allowed_emails or "@" + email.split("@")[1] in self.allowed_emails


def load_config(env: Mapping[str, str] | None = None) -> ApiConfig:
    env = os.environ if env is None else env
    try:
        limits = load_limits(env)
        load_backup_mode(env)  # only "off" exists, as on the hosted app
        root = demo_root(env)
    except DemoConfigError as exc:
        raise ApiConfigError(f"The API is not configured safely: {exc}") from None
    if not env.get(DEMO_KEY_ENV):
        raise ApiConfigError(f"The API is not configured: {DEMO_KEY_ENV} is missing.")
    try:
        auth = load_auth_settings(env)
    except AuthError as exc:
        raise ApiConfigError(f"Sign-in is not configured safely: {exc}") from None
    if not auth.enabled:
        raise ApiConfigError("The API serves signed-in people only: set PA_AUTH_MODE = \"oidc\" and the trusted "
                             "issuers.")
    try:
        storage = load_storage(root, env)
    except DemoConfigError as exc:
        raise ApiConfigError(f"Storage is not configured safely: {exc}") from None
    if not storage.database:
        raise ApiConfigError("The API keeps each person's data in the shared database: set PA_STORAGE = "
                             "\"database\".")
    try:
        usage = load_usage(env, max_concurrent=limits.max_concurrent)
    except DemoConfigError as exc:
        raise ApiConfigError(f"Usage limits are not configured safely: {exc}") from None
    try:  # W8a: on PostgreSQL the limits are shared through it by default; a SQLite file is one machine's
        shared_state = load_shared_state(storage, usage is not None, "database" if storage.url else "local", env)
    except DemoConfigError as exc:
        raise ApiConfigError(f"Shared limits are not configured safely: {exc}") from None
    return ApiConfig(auth, storage, limits, usage, root, oidc=load_oidc(env, auth),
                     allowed_emails=load_allowlist(env), shared_state=shared_state)


def load_allowlist(env: Mapping[str, str]) -> frozenset[str]:
    entries = frozenset(e.strip().lower() for e in (env.get(ALLOWED_EMAILS_ENV) or "").split(",") if e.strip())
    for entry in entries:
        local, _, domain = entry.partition("@")
        if entry.count("@") != 1 or not domain or "." not in domain or any(c.isspace() for c in entry):
            raise ApiConfigError(f"Every entry in {ALLOWED_EMAILS_ENV} must be an email address or @domain.")
    return entries


def load_oidc(env: Mapping[str, str], auth: AuthSettings) -> OidcConfig | None:
    """All five settings, or none (no sign-in yet). Half a configuration stops the API."""
    values = {name: (env.get(name) or "").strip() for name in OIDC_ENVS}
    if not any(values.values()):
        return None
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ApiConfigError("Sign-in is half configured; also set: " + ", ".join(missing) + ".")
    public = urlsplit(values[PUBLIC_URL_ENV])
    local = public.scheme == "http" and (public.hostname or "") in LOCAL_HOSTS
    if not (public.scheme == "https" or local) or not public.hostname or public.path not in ("", "/") \
            or public.query or public.fragment or public.username:
        raise ApiConfigError(f"{PUBLIC_URL_ENV} must be the app's origin over https (http only for localhost), "
                             "with no path.")
    metadata = values[METADATA_URL_ENV]
    if not metadata.startswith("https://") or not any(metadata.startswith(i.rstrip("/") + "/") for i in auth.issuers):
        raise ApiConfigError(f"{METADATA_URL_ENV} must be an https URL under a trusted issuer (PA_AUTH_ISSUERS).")
    if len(values[SESSION_SECRET_ENV]) < MIN_SESSION_SECRET:
        raise ApiConfigError(f"{SESSION_SECRET_ENV} must be at least {MIN_SESSION_SECRET} characters.")
    origin = f"{public.scheme}://{public.netloc}"
    return OidcConfig(origin, values[CLIENT_ID_ENV], values[CLIENT_SECRET_ENV], metadata,
                      values[SESSION_SECRET_ENV])
