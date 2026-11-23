"""FastAPI dependencies: who is signed in, and that person's store.

The person comes only from the injected identity source (`IdentitySource`: in W3 the verified OIDC session; in W2
tests a fake), through `auth.identify`, which derives the tenant with `Tenant.from_claims(iss, sub)`. No route takes a
tenant id, user id or owner from the request, and none returns one."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping

from fastapi import Depends, Request

from personal_agent.api.config import ApiConfig
from personal_agent.api.errors import ApiError
from personal_agent.auth import AuthError, AuthUser, identify

# The verified ID-token claims of the person making this request, or None. Must never read the browser's own claims.
IdentitySource = Callable[[Request], Mapping | None]

NOT_ALLOWED = "This account isn't on the list of people who can use this app."

_LEDGERS: dict[str, object] = {}  # one usage ledger per database, per process (as the hosted app keeps them)
_LEDGERS_LOCK = threading.Lock()


def config(request: Request) -> ApiConfig:
    return request.app.state.config


def current_user(request: Request, cfg: ApiConfig = Depends(config)) -> AuthUser:
    source: IdentitySource | None = request.app.state.identity
    claims = source(request) if source is not None else None
    try:
        user = identify(claims, cfg.auth)
    except AuthError as exc:
        # AuthError's text is written for people (auth.py); its code is safe to return
        raise ApiError(401, exc.code if exc.code != "disabled" else "not_signed_in", str(exc)) from None
    if not cfg.allows(claims):
        raise ApiError(403, "not_allowed", NOT_ALLOWED)
    return user


def _connector(cfg: ApiConfig):
    from personal_agent.sql_store import postgres_connector, sqlite_connector

    storage = cfg.storage
    return postgres_connector(storage.url, schema=cfg.db_schema) if storage.url else sqlite_connector(storage.path)


def tenant_store(user: AuthUser = Depends(current_user), cfg: ApiConfig = Depends(config)) -> Iterator[object]:
    """The signed-in person's store in the shared database. Fails closed: no other store is ever used instead."""
    from personal_agent.sql_store import SqlStore

    try:
        store = SqlStore(_connector(cfg), user.tenant)
    except Exception:  # unreachable, misconfigured or no driver: nothing about it is shown
        raise ApiError(503, "data_unavailable", "Your data can't be opened right now. Nothing was changed.") from None
    yield store


_DATABASES: dict[str, object] = {}  # one db.Database per database and schema, per process (it holds no data)


def shared_database(cfg: ApiConfig):
    """The shared database as a db.Database (for the usage ledger and W8's shared limits): PostgreSQL through the
    process's pool, or the SQLite file."""
    from personal_agent import db

    key = f"{cfg.storage.url or cfg.storage.path}|{cfg.db_schema}"
    with _LEDGERS_LOCK:
        if key not in _DATABASES:
            _DATABASES[key] = (db.Database.postgres(cfg.storage.url, schema=cfg.db_schema) if cfg.storage.url
                               else db.Database.sqlite(cfg.storage.path))
        return _DATABASES[key]


def usage_ledger(cfg: ApiConfig):
    """The shared usage ledger for this database (G3.4), or None when usage limits are off."""
    if cfg.usage is None:
        return None
    from personal_agent.usage_controls import UsageLedger

    database = shared_database(cfg)
    key = f"{cfg.storage.url or cfg.storage.path}|{cfg.db_schema}"
    with _LEDGERS_LOCK:
        if key not in _LEDGERS:
            _LEDGERS[key] = UsageLedger(database)
        return _LEDGERS[key]
