"""G3.6: check a staging configuration of the hosted app before it is turned on (docs/g3.6-staging-verification.md).

Reads the Streamlit secrets file and the environment exactly as the hosted page does (a secret is used only when the
environment doesn't already set it), and checks sign-in, storage, usage limits and the model key. Offline by default:
nothing is contacted. Names and problems are printed, never a value: no key, secret, password or full URL.

    python scripts/staging_check.py                              # .streamlit/secrets.toml and the environment
    python scripts/staging_check.py --secrets path/to/secrets.toml
    python scripts/staging_check.py --connect                    # also open ONE connection to the database (read-only)
    python scripts/staging_check.py --local                      # a trial of the hosted app on this computer:
                                                                 # the sign-in callback is http://localhost:<port>
    python scripts/staging_check.py --preview --secrets FILE     # the W9 preview run locally on port 8502 (see
                                                                 # scripts/preview_streamlit.py): the preview database
                                                                 # only, shared limits, usage limits on

--connect contacts the configured database (only `SELECT` statements: server version and whether the connection is
encrypted). Use it only once connecting to that database has been approved.
Exit codes: 0 ready (warnings allowed); 1 a check failed; 2 bad option or unreadable secrets file.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
SECURE_SSLMODES = {"require", "verify-ca", "verify-full"}
MIN_COOKIE_SECRET = 32  # characters; Streamlit signs the identity cookie with it
PLACEHOLDER = "REPLACE"  # the template's placeholders (docs/g3.6-staging-secrets.example.toml)
PREVIEW_PORT = 8502  # the W9 preview's Streamlit app runs on this computer, beside the hosted API
PREVIEW_REDIRECT = f"http://localhost:{PREVIEW_PORT}/oauth2callback"


@dataclass(frozen=True)
class Check:
    level: str  # "ok", "warn" or "fail"
    area: str
    text: str


def _settings(secrets: Mapping, env: Mapping[str, str]) -> dict[str, str]:
    """What the hosted page would see: root-level secrets copied in only where the environment has no value."""
    merged = {k: str(v) for k, v in secrets.items() if isinstance(v, (str, int, float)) and str(v)}
    merged.update({k: v for k, v in env.items() if v})
    return merged


def _providers(auth: Mapping) -> list[Mapping]:
    return [auth] + [v for v in auth.values() if isinstance(v, Mapping)]


def preview_checks(secrets: Mapping, settings: Mapping[str, str]) -> list[Check]:
    """The W9 preview's own rules, on top of the others: the preview database and no other (the API's own guard,
    api/database_guard.py), the limits shared with the API through that database, usage limits on, and the exact
    sign-in callback of the local app."""
    from personal_agent.api import database_guard
    from personal_agent.demo.config import (DemoConfigError, default_shared_state, load_shared_state, load_storage,
                                            load_usage)

    out: list[Check] = []
    section = secrets.get("auth") if isinstance(secrets.get("auth"), Mapping) else {}
    out.append(Check("ok", "preview", f"redirect_uri is {PREVIEW_REDIRECT}")
               if section.get("redirect_uri") == PREVIEW_REDIRECT else
               Check("fail", "preview", f"[auth] redirect_uri must be {PREVIEW_REDIRECT}"))
    if str(settings.get(database_guard.ENVIRONMENT_ENV) or "").strip().lower() != "preview":
        out.append(Check("fail", "preview", f"{database_guard.ENVIRONMENT_ENV} must be \"preview\""))
        return out
    try:
        storage = load_storage(Path(tempfile.gettempdir()) / "pa-staging-check", settings)
        database_guard.check(settings, storage)
    except (DemoConfigError, database_guard.GuardError) as exc:
        out.append(Check("fail", "preview", str(exc)))
        return out
    out.append(Check("ok", "preview", "database guard passed: the preview database, not a main one"))
    try:
        usage = load_usage(settings)
        shared = load_shared_state(storage, usage is not None, default_shared_state(storage, usage is not None), settings)
    except DemoConfigError as exc:
        out.append(Check("fail", "preview", str(exc)))
        return out
    out.append(Check("ok", "preview", "limits are shared with the API through the database")
               if shared == "database" else
               Check("fail", "preview", "the limits must be shared (PA_USAGE_CONTROLS = \"on\" and PA_SHARED_STATE "
                                        "unset or \"database\")"))
    return out


def check(secrets: Mapping, env: Mapping[str, str], *, has_module: Callable[[str], bool] | None = None,
          root: Path | None = None, local: bool = False, preview: bool = False) -> list[Check]:
    """local: a trial run on this computer (streamlit run demo/streamlit_app.py), where the sign-in callback is
    http://localhost:<port>/oauth2callback. preview: that, plus preview_checks. Everything else is checked as for
    staging."""
    local = local or preview
    from personal_agent.auth import AuthError, load_auth_settings
    from personal_agent.demo.config import (DEMO_KEY_ENV, DemoConfigError, demo_provider, load_limits, load_storage,
                                            load_usage)

    has_module = has_module or (lambda name: importlib.util.find_spec(name) is not None)
    settings = _settings(secrets, env)
    out: list[Check] = []

    def add(level, area, text):
        out.append(Check(level, area, text))

    # --- values still copied from the template ---
    placeholders = sorted(name for name, value in settings.items() if PLACEHOLDER in str(value).upper())
    section_values = secrets.get("auth") if isinstance(secrets.get("auth"), Mapping) else {}
    placeholders += sorted(f"[auth] {name}" for provider in _providers(section_values)
                           for name, value in provider.items()
                           if not isinstance(value, Mapping) and PLACEHOLDER in str(value).upper())
    for name in placeholders:
        add("fail", "secrets", f"{name} still holds the template's placeholder")

    # --- sign-in ---
    try:
        auth = load_auth_settings(settings)
    except AuthError as exc:
        add("fail", "sign-in", str(exc))
        auth = None
    if auth is not None and not auth.enabled:
        add("fail", "sign-in", "PA_AUTH_MODE is not \"oidc\": a multi-user staging app needs sign-in")
    elif auth is not None:
        add("ok", "sign-in", f"on; trusted issuers: {', '.join(sorted(auth.issuers))}; sessions end after "
                             f"{auth.max_session_s // 3600} h")
    add("ok" if has_module("authlib") else "fail", "sign-in",
        "Authlib is installed" if has_module("authlib") else
        "Authlib is not installed (pip install \"streamlit[auth]\"; needs approval)")
    section = secrets.get("auth") if isinstance(secrets.get("auth"), Mapping) else None
    if section is None:
        add("fail", "sign-in", "the [auth] section is missing from the secrets")
    else:
        redirect = str(section.get("redirect_uri") or "")
        parts = urlsplit(redirect)
        if not redirect:
            add("fail", "sign-in", "[auth] redirect_uri is missing")
        elif local and not (parts.scheme == "http" and (parts.hostname or "") in LOOPBACK):
            add("fail", "sign-in", "--local: [auth] redirect_uri must be http://localhost:<port>/oauth2callback")
        elif not local and (parts.scheme != "https" or (parts.hostname or "") in LOOPBACK):
            add("fail", "sign-in", "[auth] redirect_uri must be the staging app's https address")
        elif not parts.path.endswith("/oauth2callback"):
            add("fail", "sign-in", "[auth] redirect_uri must end with /oauth2callback (Streamlit's callback)")
        else:
            add("ok", "sign-in", f"redirect_uri is {parts.scheme} on {parts.hostname} and ends with /oauth2callback"
                                   + (" (a local trial)" if local else ""))
        cookie = str(section.get("cookie_secret") or "")
        if len(cookie) < MIN_COOKIE_SECRET:
            add("fail", "sign-in", f"[auth] cookie_secret must be a random value of at least {MIN_COOKIE_SECRET} "
                                   "characters (it signs the identity cookie)")
        else:
            add("ok", "sign-in", "cookie_secret is set and long enough")
        complete = [p for p in _providers(section)
                    if all(p.get(k) for k in ("client_id", "client_secret", "server_metadata_url"))]
        if not complete:
            add("fail", "sign-in", "no provider in [auth] has client_id, client_secret and server_metadata_url")
        elif auth is not None and auth.enabled:
            unmatched = [p for p in complete
                         if not any(str(p["server_metadata_url"]).startswith(i.rstrip("/") + "/")
                                    for i in auth.issuers)]
            if unmatched:
                add("fail", "sign-in", "a provider's server_metadata_url is not under any trusted issuer in "
                                       "PA_AUTH_ISSUERS: its sign-ins would all be refused")
            else:
                add("ok", "sign-in", "every provider's metadata URL is under a trusted issuer")

    # --- storage ---
    try:
        # the root only names a default SQLite path (never created here), outside the project as the app requires
        storage = load_storage(root or Path(tempfile.gettempdir()) / "pa-staging-check", settings)
    except DemoConfigError as exc:
        add("fail", "storage", str(exc))
        storage = None
    if storage is not None:
        if not storage.database:
            add("fail", "storage", "PA_STORAGE is not \"database\": signed-in people's data must be in the database")
        elif not storage.url:
            add("fail", "storage", "PA_DATABASE_URL is not set: a SQLite file on the app's host isn't durable on "
                                   "Streamlit Community Cloud")
        else:
            parts = urlsplit(storage.url)
            sslmode = (parse_qs(parts.query).get("sslmode") or [""])[0]
            if (parts.hostname or "") in LOOPBACK:
                add("fail", "storage", "PA_DATABASE_URL points at this machine, not the managed database")
            elif sslmode not in SECURE_SSLMODES:
                add("fail", "storage", "PA_DATABASE_URL needs sslmode=require (or verify-full): the data must be "
                                       "encrypted on its way to the database")
            else:
                domain = ".".join((parts.hostname or "").split(".")[-2:])  # the provider, not the endpoint id
                add("ok", "storage", f"PostgreSQL at *.{domain}, sslmode={sslmode}")
            if "-pooler" in (parts.hostname or "") or parts.port == 6432:
                add("fail", "storage", "PA_DATABASE_URL is a pooled endpoint (PgBouncer in transaction mode). The app's "
                                       "schema setup holds a session-level lock, which a transaction pooler can "
                                       "leave held forever, so the page hangs (found on Neon, 2026-11-12). Use the "
                                       "direct (non-pooled) connection string.")
            if not parts.password:
                add("warn", "storage", "PA_DATABASE_URL has no password (fine only if the provider uses another "
                                       "way to sign in)")
            add("ok" if has_module("psycopg") else "fail", "storage",
                "the psycopg driver is installed" if has_module("psycopg") else
                "the psycopg driver is missing (pip install -e \".[postgres]\")")
            add("ok" if has_module("psycopg_pool") else "fail", "storage",
                "the psycopg-pool package is installed" if has_module("psycopg_pool") else
                "psycopg-pool is missing (pip install -e \".[postgres]\")")
            from personal_agent.pg_pool import settings_from_env
            try:
                pool = settings_from_env(settings)
            except ValueError as exc:
                add("fail", "storage", f"connection pool: {exc}")
            else:
                add("ok" if pool.enabled else "warn", "storage",
                    f"connection pool on: {pool.min_size}-{pool.max_size} connections, {pool.timeout_s:g} s wait, "
                    f"idle ones closed after {pool.max_idle_s:g} s" if pool.enabled else
                    "connection pool off (PA_DB_POOL=off): every database operation opens its own connection")

    # --- usage limits ---
    try:
        limits = load_limits(settings)
        policy = load_usage(settings, max_concurrent=limits.max_concurrent)
    except DemoConfigError as exc:
        add("fail", "usage", str(exc))
    else:
        if policy is None:
            add("warn", "usage", "PA_USAGE_CONTROLS is off: no per-person limits (the session and daily message "
                                 "limits and the G0.3 window still apply)")
        else:
            provider = next(iter(policy.providers))
            price = next(iter(policy.prices.values()))
            add("ok", "usage", f"on: {policy.user.daily_requests} requests and ${policy.user.daily_cost_usd:g} a day "
                               f"per person; {provider}: {policy.providers[provider].daily_requests} requests a day "
                               f"shared; app budget ${policy.daily_cost_usd:g} a day; price "
                               f"${price.input_per_m:g}/${price.output_per_m:g} per million tokens")

    # --- the model ---
    if settings.get(DEMO_KEY_ENV):
        add("ok", "model", f"{DEMO_KEY_ENV} is set; model {demo_provider().model} on Groq; no fallback model")
    else:
        add("fail", "model", f"{DEMO_KEY_ENV} is missing")
    if settings.get("PA_DEMO_BACKUP_MODE", "off").strip().lower() != "off":
        add("fail", "model", "PA_DEMO_BACKUP_MODE must be off (no automatic fallback)")
    if preview:
        out.extend(preview_checks(secrets, settings))
    return out


def connect_check(url: str) -> list[Check]:
    """ONE connection, read-only statements only: the server's version, and whether OUR connection is encrypted.

    Encryption is read on this side (libpq's PQsslInUse): that is the hop that crosses the internet. The server's own
    view (pg_stat_ssl) is only a note: behind a provider's proxy or pooler (Neon, Supabase) the database sees the
    proxy's internal connection, which may be unencrypted even though ours is (found on Neon, 2026-11-12)."""
    from personal_agent import db

    database = db.Database.postgres(url)
    try:
        conn = database.connect()
    except db.DatabaseError as exc:
        return [Check("fail", "database", str(exc))]  # the message never holds the password
    try:
        ours = bool(conn.raw.pgconn.ssl_in_use)
        version = conn.execute("SHOW server_version").fetchone()[0]
        seen = conn.execute("SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid()").fetchone()
    finally:
        conn.close()
    checks = [Check("ok", "database", f"connected: PostgreSQL {version}")]
    checks.append(Check("ok" if ours else "fail", "database",
                        "this connection is encrypted (TLS)" if ours else "this connection is NOT encrypted"))
    if ours and not (seen and seen[0]):
        checks.append(Check("ok", "database", "the server sees an unencrypted internal hop (a provider proxy or "
                                              "pooler in between); our connection to it is encrypted"))
    return checks


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None, *, out=print,
         has_module: Callable[[str], bool] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a staging configuration; offline unless --connect.")
    parser.add_argument("--secrets", type=Path, default=ROOT / ".streamlit" / "secrets.toml")
    parser.add_argument("--connect", action="store_true", help="also open one read-only database connection")
    parser.add_argument("--local", action="store_true", help="a trial on this computer: localhost callback")
    parser.add_argument("--preview", action="store_true", help="the W9 preview run locally on port 8502")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    env = os.environ if env is None else env
    secrets: dict = {}
    if args.secrets.exists():
        try:
            secrets = tomllib.loads(args.secrets.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            out(f"FAIL  secrets   can't read the secrets file ({type(exc).__name__})")
            return 2
    else:
        out("WARN  secrets   no secrets file; using the environment only")
    checks = check(secrets, env, has_module=has_module, local=args.local, preview=args.preview)
    if args.connect:
        url = _settings(secrets, env).get("PA_DATABASE_URL")
        checks += connect_check(url) if url else [Check("fail", "database", "PA_DATABASE_URL is not set")]
    for c in checks:
        out(f"{c.level.upper():5} {c.area:9} {c.text}")
    failed = [c for c in checks if c.level == "fail"]
    ready = ("Ready for the local preview" if args.preview else "Ready for a local trial" if args.local
             else "Ready for staging")
    out(f"{len(failed)} problem(s)." if failed else f"{ready} ({'with' if args.connect else 'offline'} checks).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
