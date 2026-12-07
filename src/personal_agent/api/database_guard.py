"""W9 stage 3: the preview must never run on the main database (architecture risk table; docs/w9-staging-runbook.md).

Three settings, read with the rest of the API's configuration (config.load_config):

    PA_ENVIRONMENT            unset or "local": no guard (a developer's own database, the tests'). "preview": the guard.
                              Anything else refuses to start.
    PA_PREVIEW_DATABASE_HOST  preview only, required: the ONE database host this deployment may use.
    PA_MAIN_DATABASE_HOSTS    preview only, required: the hosts it must NEVER use (the main Neon branch's endpoints),
                              comma-separated. Both lists are required because each catches the other's mistake: a
                              preview host copied from the main settings is still on the deny list.

In preview the API refuses to start unless ALL of these hold; the message names settings, never a host or a URL:
- the storage is the PostgreSQL URL (not a file or folders);
- both settings are present and valid (a plain host name each, or bare Neon endpoint ids; no scheme, user, port, path);
- the preview host is not on the deny list (a contradiction);
- PA_DATABASE_URL names exactly one host, directly: no list, no `host=`, `hostaddr=` or `service=` query parameter (libpq
  would use them in place of the URL's host), no percent-encoded or bracketed host, no second `@`;
- that host is not on the deny list, and is the preview host.

Hosts are compared as IDENTITIES, not strings: lower case, no trailing dot, and for Neon the compute endpoint id alone
(`ep-name-123456`), so the pooled name (`ep-name-123456-pooler.c-9...`) and the direct one are the same database, in
whichever form either setting is written (a full host name, or the bare endpoint id). Nothing else is guessed: `localhost`
and `127.0.0.1` are different hosts to this check. A host that doesn't parse as a plain DNS name or IPv4 address is
"malformed" and refused, never compared loosely.

Outside preview (unset or "local") nothing is checked, so local and test databases (a file, or a loopback PostgreSQL) are
never blocked. Setting the preview host or deny list WITHOUT PA_ENVIRONMENT = preview is refused: a forgotten
PA_ENVIRONMENT must not switch the guard off silently."""

from __future__ import annotations

import re
from collections.abc import Mapping
from urllib.parse import parse_qsl, urlsplit

ENVIRONMENT_ENV = "PA_ENVIRONMENT"
PREVIEW_HOST_ENV = "PA_PREVIEW_DATABASE_HOST"
MAIN_HOSTS_ENV = "PA_MAIN_DATABASE_HOSTS"
ENVIRONMENTS = ("local", "preview")
LABEL = re.compile(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?")
NEON_ENDPOINT = re.compile(r"ep-[a-z0-9]+(-[a-z0-9]+)*")
HOST_OVERRIDES = frozenset({"host", "hostaddr", "service"})  # libpq query parameters that replace the URL's host


class GuardError(Exception):
    """The database configuration is not safe for this environment; the message names settings, never values."""


def host_identity(raw: str | None) -> str | None:
    """The comparable identity of a host name, or None when it isn't a plain host name (malformed)."""
    if raw is None:
        return None
    host = raw.strip().lower()
    if host.endswith("."):
        host = host[:-1]
    if not host or len(host) > 253:
        return None
    labels = host.split(".")
    if not all(LABEL.fullmatch(label) for label in labels):
        return None
    first = labels[0]
    if first.startswith("ep-"):
        endpoint = first[: -len("-pooler")] if first.endswith("-pooler") else first
        if NEON_ENDPOINT.fullmatch(endpoint) and (len(labels) == 1 or host.endswith(".neon.tech")):
            return "neon:" + endpoint
    return "host:" + host


def connection_identity(url: str | None) -> str | None:
    """The identity of the one host a PostgreSQL URL connects to, or None when that isn't certain (no URL, a list of
    hosts, a host given by query parameter, a socket path, an odd netloc, an encoded or bracketed host)."""
    if not url:
        return None
    try:
        parts = urlsplit(url)
        netloc = parts.netloc
        if parts.scheme not in ("postgresql", "postgres") or "," in netloc or "\\" in netloc or netloc.count("@") > 1:
            return None
        if any(char.isspace() for char in netloc):
            return None
        if any(key.lower() in HOST_OVERRIDES for key, _ in parse_qsl(parts.query, keep_blank_values=True)):
            return None
        return host_identity(parts.hostname)
    except ValueError:
        return None


def _entries(raw: str, setting: str) -> list[str]:
    identities = []
    for part in raw.split(","):
        identity = host_identity(part)
        if identity is None:
            raise GuardError(f"{setting} must be plain database host names (or Neon endpoint ids), separated by commas: "
                             "no scheme, user, port, path or empty entry.")
        identities.append(identity)
    return identities


def check(env: Mapping[str, str], storage) -> str | None:
    """The environment the API runs in ("preview", "local" or None), or GuardError. `storage` is demo.config.StorageConfig."""
    environment = (env.get(ENVIRONMENT_ENV) or "").strip().lower()
    preview_raw = (env.get(PREVIEW_HOST_ENV) or "").strip()
    main_raw = (env.get(MAIN_HOSTS_ENV) or "").strip()
    if environment and environment not in ENVIRONMENTS:
        raise GuardError(f"{ENVIRONMENT_ENV} must be local or preview.")
    if environment != "preview":
        if preview_raw or main_raw:
            raise GuardError(f"{PREVIEW_HOST_ENV} and {MAIN_HOSTS_ENV} belong to {ENVIRONMENT_ENV} = preview: set it, or "
                             "remove them.")
        return environment or None
    if getattr(storage, "url", None) is None:
        raise GuardError("A preview runs on the shared PostgreSQL database (PA_STORAGE = database and PA_DATABASE_URL), "
                         "not on a file or folders.")
    if not preview_raw:
        raise GuardError(f"{PREVIEW_HOST_ENV} is required in preview: the one database host this deployment may use.")
    if not main_raw:
        raise GuardError(f"{MAIN_HOSTS_ENV} is required in preview: the database hosts it must never use.")
    preview_hosts = _entries(preview_raw, PREVIEW_HOST_ENV)
    if len(preview_hosts) != 1:
        raise GuardError(f"{PREVIEW_HOST_ENV} must be exactly one database host.")
    main_hosts = set(_entries(main_raw, MAIN_HOSTS_ENV))
    preview = preview_hosts[0]
    if preview in main_hosts:
        raise GuardError(f"{PREVIEW_HOST_ENV} is the same endpoint as one of {MAIN_HOSTS_ENV}: a preview never uses main.")
    actual = connection_identity(storage.url)
    if actual is None:
        raise GuardError("PA_DATABASE_URL must name exactly one database host directly: no list, no host=, hostaddr= or "
                         "service= parameter, no encoded or bracketed host.")
    if actual in main_hosts:
        raise GuardError(f"The database is on a main endpoint (one of {MAIN_HOSTS_ENV}): a preview never runs on it.")
    if actual != preview:
        raise GuardError(f"The database host is not the configured preview host ({PREVIEW_HOST_ENV}).")
    return "preview"


__all__ = ["ENVIRONMENTS", "ENVIRONMENT_ENV", "GuardError", "MAIN_HOSTS_ENV", "PREVIEW_HOST_ENV", "check",
           "connection_identity", "host_identity"]
