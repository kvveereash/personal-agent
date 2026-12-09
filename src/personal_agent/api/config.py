"""The API's configuration, from the same environment names the hosted Streamlit app uses (demo/config.py, auth.py),
checked the same way `DemoProfile.setup` checks them. The API serves signed-in people from the shared database only,
so it refuses to start without sign-in and database storage. Messages name settings, never values."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from personal_agent.api import database_guard, guests
from personal_agent.auth import AuthError, AuthSettings, load_auth_settings
from personal_agent.config import OLLAMA_API_KIND, ProviderConfig
from personal_agent.demo.config import (DEMO_KEY_ENV, DEMO_MODEL_NAME, DemoConfigError, DemoLimits, StorageConfig,
                                        demo_provider, load_backup_mode, load_limits, load_shared_state,
                                        load_storage, load_usage)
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
GOOGLE_ENVS = (CLIENT_ID_ENV, CLIENT_SECRET_ENV, METADATA_URL_ENV)  # what only Google sign-in needs
MIN_SESSION_SECRET = 32
# Optional allowlist hook: who may use the API at all, as verified emails ("ana@example.com") or whole domains
# ("@example.com"), comma-separated. Empty: anyone the trusted issuers vouch for, as on the Streamlit app today.
ALLOWED_EMAILS_ENV = "PA_API_ALLOWED_EMAILS"
LOCAL_HOSTS = {"localhost", "127.0.0.1"}
# W9: the folder of the built React app (web/dist). Unset: the API serves /api, /auth and /healthz only, as before.
# Set: it must be that folder (index.html and assets/), or the API refuses to start: a container with the wrong path
# should stop, not serve 404s.
WEB_DIR_ENV = "PA_WEB_DIR"
# W9: one structured log line per request (api/access_log.py): "on" (default) or "off"
ACCESS_LOG_ENV = "PA_ACCESS_LOG"
# How often the task sweep (and with it the removal of expired guests) runs, in seconds. Unset: every minute. A database
# that sleeps when nobody asks it anything (Neon Free) needs a longer period, or the sweep alone keeps it awake.
SWEEP_ENV = "PA_SWEEP_SECONDS"
SWEEP_RANGE = (60, 3600)
# "on": load the AI libraries on a background thread when the server starts (api/warmup.py). Default off.
WARMUP_ENV = "PA_WARMUP"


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
    provider: ProviderConfig | None = None  # the demo's one model (demo/config.demo_provider)
    db_schema: str | None = None  # tests only: one schema of the local test database (tests/pgtest.py)
    oidc: OidcConfig | None = None  # None: no sign-in configured, so every protected route answers 401
    allowed_emails: frozenset[str] = frozenset()  # empty: no allowlist
    # W8a: "database" (the shared limits in the database: any number of workers) or "local" (files and memory: one)
    shared_state: str = "local"
    web_dir: Path | None = None  # W9: the built web app to serve from the same origin, or None
    access_log: bool = True  # W9: one structured line per request (no query, no headers, no bodies, no identity)
    environment: str | None = None  # W9 stage 3: "preview" (the database guard passed), "local", or None (unspecified)
    guest: guests.GuestConfig | None = None  # the guest demo mode (api/guests.py), or None: off
    sweep_s: float | None = None  # PA_SWEEP_SECONDS, or None: the task sweep's own period
    warmup: bool = False  # PA_WARMUP = on: import the AI libraries in the background after start

    @property
    def local_model(self) -> bool:
        """Answers come from a model on Ollama on the demo's own machine (PA_MODEL_PROVIDER = ollama)."""
        return self.provider is not None and self.provider.kind == OLLAMA_API_KIND

    @property
    def sessions(self):
        """Whose session cookie this API issues and checks: Google sign-in's settings, else the demo's (both use the
        same origin and secret), or None when neither is on. Has public_url, session_secret and secure. The CSRF and
        Origin check, sign-out and revocation apply whenever this is set."""
        return self.oidc or self.guest

    @property
    def session_max_age_s(self) -> int:
        """The longest any session this API issues can live (a signed-in person's or a guest's)."""
        return max(self.auth.max_session_s, self.guest.ttl_s if self.guest is not None else 0)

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
        provider = demo_provider(env)
        load_backup_mode(env)  # only "off" exists, as on the hosted app
        root = demo_root(env)
    except DemoConfigError as exc:
        raise ApiConfigError(f"The API is not configured safely: {exc}") from None
    if provider.kind == "groq" and not env.get(DEMO_KEY_ENV):  # a local Ollama model needs no key and no paid API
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
    try:  # W9 stage 3: a preview never runs on the main database (api/database_guard.py)
        environment = database_guard.check(env, storage)
    except database_guard.GuardError as exc:
        raise ApiConfigError(str(exc)) from None
    allowed = load_allowlist(env)
    try:
        guest_mode = guests.load_mode(env)
    except guests.GuestError as exc:
        raise ApiConfigError(str(exc)) from None
    # A guest-only demo has no Google sign-in for a list to limit; in every other preview the list stays required
    guest_only = guest_mode and not any((env.get(name) or "").strip() for name in GOOGLE_ENVS)
    if environment == "preview" and not allowed and not guest_only:
        # Without a list every Google account that can sign in would be let in (see ApiConfig.allows). A preview is for
        # named people only, so a missing or empty list stops it instead (local runs are unchanged).
        raise ApiConfigError(f"A preview admits only the people named in {ALLOWED_EMAILS_ENV} (email addresses or "
                             "@domains, separated by commas): it is missing or empty.")
    oidc = None if guest_only else load_oidc(env, auth)
    guest = None
    if guest_mode:
        public_url, secret = load_session_origin(env)
        try:
            guest = guests.load(env, public_url=public_url, session_secret=secret, usage=usage, shared=shared_state,
                                database_url=storage.url, environment=environment, daily_budget=limits.daily_budget,
                                tokens_per_minute=limits.tokens_per_minute, max_concurrent=limits.max_concurrent,
                                owner_reserve=guests.LOCAL_OWNER_TOKENS_PER_MINUTE if provider.kind == OLLAMA_API_KIND
                                else guests.OWNER_TOKENS_PER_MINUTE)
        except guests.GuestError as exc:
            raise ApiConfigError(str(exc)) from None
    local = provider.kind == OLLAMA_API_KIND
    return ApiConfig(auth, storage, limits, usage, root, oidc=oidc, environment=environment,
                     allowed_emails=allowed, shared_state=shared_state, web_dir=load_web_dir(env),
                     access_log=load_access_log(env), guest=guest, provider=provider,
                     model_name=provider.model if local else DEMO_MODEL_NAME,
                     provider_name="Ollama" if local else "Groq", sweep_s=load_sweep(env),
                     warmup=load_warmup(env))


def refuse_local_state_in_worker_process(cfg: ApiConfig) -> None:
    """W9 stage 3: limits kept in files and memory (shared_state "local") belong to ONE process. uvicorn's `--workers N`
    is a command-line flag, which WEB_CONCURRENCY (checked in demo.config.load_shared_state) can't see; but every such
    worker is a `multiprocessing` child of its supervisor, so a worker can tell. The refusal makes the worker fail its
    startup, and uvicorn then stops the whole supervisor (exit code 3): nothing is served on limits that would be
    counted per process. (`uvicorn --reload` also runs the app in a child: local state needs no reload, or a single
    process.)"""
    import multiprocessing

    if cfg.shared_state == "local" and multiprocessing.parent_process() is not None:
        raise ApiConfigError("Limits kept in files and memory (PA_SHARED_STATE = local, the default on a SQLite file) "
                             "can't be shared by several worker processes: run a single process, or use the shared "
                             "PostgreSQL database with PA_SHARED_STATE = database.")


def load_access_log(env: Mapping[str, str]) -> bool:
    value = (env.get(ACCESS_LOG_ENV) or "on").strip().lower()
    if value not in ("on", "off"):
        raise ApiConfigError(f"{ACCESS_LOG_ENV} must be on or off.")
    return value == "on"


def load_warmup(env: Mapping[str, str]) -> bool:
    value = (env.get(WARMUP_ENV) or "off").strip().lower()
    if value not in ("on", "off"):
        raise ApiConfigError(f"{WARMUP_ENV} must be on or off.")
    return value == "on"


def load_sweep(env: Mapping[str, str]) -> float | None:
    raw = (env.get(SWEEP_ENV) or "").strip()
    if not raw:
        return None
    low, high = SWEEP_RANGE
    if not (raw.isascii() and raw.isdigit()) or not low <= int(raw) <= high:
        raise ApiConfigError(f"{SWEEP_ENV} must be a whole number of seconds from {low} to {high}.")
    return float(raw)


def load_web_dir(env: Mapping[str, str]) -> Path | None:
    raw = (env.get(WEB_DIR_ENV) or "").strip()
    if not raw:
        return None
    folder = Path(raw).expanduser().resolve()
    if not (folder / "index.html").is_file() or not (folder / "assets").is_dir():
        raise ApiConfigError(f"{WEB_DIR_ENV} must be the folder of the built web app (it holds index.html and an "
                             "assets folder).")
    return folder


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
    origin = _origin(values[PUBLIC_URL_ENV])
    metadata = values[METADATA_URL_ENV]
    if not metadata.startswith("https://") or not any(metadata.startswith(i.rstrip("/") + "/") for i in auth.issuers):
        raise ApiConfigError(f"{METADATA_URL_ENV} must be an https URL under a trusted issuer (PA_AUTH_ISSUERS).")
    return OidcConfig(origin, values[CLIENT_ID_ENV], values[CLIENT_SECRET_ENV], metadata,
                      _session_secret(values[SESSION_SECRET_ENV]))


def load_session_origin(env: Mapping[str, str]) -> tuple[str, str]:
    """The app's origin and session secret, checked as for Google sign-in (the guest demo needs them without it)."""
    return (_origin((env.get(PUBLIC_URL_ENV) or "").strip()),
            _session_secret((env.get(SESSION_SECRET_ENV) or "").strip()))


def _origin(value: str) -> str:
    public = urlsplit(value)
    local = public.scheme == "http" and (public.hostname or "") in LOCAL_HOSTS
    if not (public.scheme == "https" or local) or not public.hostname or public.path not in ("", "/") \
            or public.query or public.fragment or public.username:
        raise ApiConfigError(f"{PUBLIC_URL_ENV} must be the app's origin over https (http only for localhost), "
                             "with no path.")
    return f"{public.scheme}://{public.netloc}"


def _session_secret(value: str) -> str:
    if len(value) < MIN_SESSION_SECRET:
        raise ApiConfigError(f"{SESSION_SECRET_ENV} must be at least {MIN_SESSION_SECRET} characters.")
    return value
