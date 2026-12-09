"""The FastAPI application factory.

    create_app(config, identity=None)

`identity` is where verified claims come from. When it is None and sign-in is configured (`config.oidc`, W3), the
encrypted session cookie set by /auth/callback is the source; with neither, every protected route answers 401. Tests
may pass a fake source. The interactive docs (/docs, /redoc, /openapi.json) are off: the API is for this app's own
client, not a public surface."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.sessions import SessionMiddleware

from personal_agent.api import (access_log, account, chat, error_log, errors, guest_routes, oidc, session, tasks, warmup,
                                web)
from personal_agent.api import config as config_module
from personal_agent.api.config import ApiConfig, ApiConfigError, load_config
from personal_agent.api.deps import IdentitySource, _connector, shared_database
from personal_agent.api.guests import Guests
from personal_agent.api.routes import api, health
from personal_agent.api.security import RequestGuard, SecurityHeaders


# uvicorn's own exit code for "the app could not start" (uvicorn.main.STARTUP_FAILURE). A worker that exits with it makes
# uvicorn's supervisor stop; any other failure (an uncaught exception, exit 1) makes it start the worker again, for ever.
STARTUP_FAILURE = 3


@asynccontextmanager
async def _lifespan(app: FastAPI):
    # W9: the sweep starts with the app, so a restart recovers the tasks a stopped worker left (once at once, then
    # every minute) without anyone opening a task page. Safe on every worker at once: see TaskHub.
    cfg = app.state.config
    undo_error_log = error_log.install()  # W9: threads, warnings and the event loop never print an error's text
    app.state.task_hub.start()
    if cfg.access_log:  # this worker's own start, in the same stream as its requests (pid, worker): which settings, no values
        access_log.lifecycle("startup", shared_state=cfg.shared_state, environment=cfg.environment or "unspecified",
                             database_guard="passed" if cfg.environment == "preview" else "not_applicable",
                             sweeper=app.state.task_hub.sweeping, web=cfg.web_dir is not None)
    if cfg.warmup:  # the AI libraries load while the page is already being served (api/warmup.py)
        warmup.start(logging_on=cfg.access_log)
    try:
        yield
    finally:
        app.state.task_hub.close()  # the sweep stops and is waited for; a task still running keeps its lease until it lapses
        app.state.chat_hub.close()  # every open chat's thread stops; replies already finished are saved
        if cfg.access_log:
            access_log.lifecycle("shutdown", sweeper_stopped=not app.state.task_hub.sweeping, **_pool_totals(cfg),
                                 **warmup.memory_mb())  # this process's memory now and at its peak (Linux only)
        undo_error_log()


def remove_expired_guests(app: FastAPI) -> int:
    """Remove expired demo accounts' data (api/guests.purge): this process's open chat and task service for one first,
    then everything stored under it, as account deletion does. A guest still working here is left for later."""
    from personal_agent.api.chat_runs import ChatRuns
    from personal_agent.sql_store import SqlStore
    from personal_agent.tenancy import Tenant
    from personal_agent.usage_controls import UsageLedger

    cfg = app.state.config

    def erase(tenant_id: str) -> None:
        app.state.task_hub.drop(tenant_id)  # raises while a task of theirs runs here: tried again later
        app.state.chat_hub.drop(tenant_id)
        account.remove_account_data(cfg, app.state.chat_hub, tenant_id, SqlStore(_connector(cfg), Tenant(tenant_id)))
        # the guest's usage and chat run, also when this server runs without usage limits or shared runs
        UsageLedger(shared_database(cfg)).forget_user(tenant_id)
        ChatRuns(shared_database(cfg)).delete(tenant_id)

    return app.state.guests.purge(erase)


def _pool_totals(cfg: ApiConfig) -> dict[str, str]:
    """W9, for the shutdown line (runbook check 10): this process's PostgreSQL pool since it started. Waiting for a free
    connection happens inside the process, where the database can't see it. Numbers only."""
    if cfg.storage.url is None:
        return {}
    from personal_agent import pg_pool

    totals = pg_pool.COUNTERS.snapshot()
    return {"pool_leases": str(totals["leases"]), "pool_connections_opened": str(totals["connections_opened"]),
            "pool_wait_max_ms": str(round(totals["wait_s_max"] * 1000)),
            "pool_wait_total_ms": str(round(totals["wait_s_total"] * 1000))}


def create_app(config: ApiConfig | None = None, identity: IdentitySource | None = None) -> FastAPI:
    app = FastAPI(title="Personal Agent API", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)
    try:
        cfg = app.state.config = config or load_config()
        config_module.refuse_local_state_in_worker_process(cfg)  # W9 stage 3: before anything is built or opened
    except ApiConfigError as exc:
        if config is not None:
            raise  # a caller that built its own configuration handles its errors
        # Started by uvicorn from the environment (`--factory`): a refused configuration can never succeed on a retry. Say
        # why (the message names settings, never values), then exit with uvicorn's startup-failure code so that the
        # supervisor of several workers stops instead of restarting a worker that will refuse again, for ever.
        print(f"The API can't start: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(STARTUP_FAILURE) from None
    app.state.chat_hub = chat.ChatHub(cfg)  # W4: one chat per signed-in person, on the hosted engine
    app.state.task_hub = tasks.TaskHub(cfg, app.state.chat_hub)  # W5: their tasks, run on that chat's session
    # W6/W8b: sessions ended by sign-out or account deletion, in the shared database (every worker and instance)
    app.state.revocations = session.Revocations(shared_database(cfg))
    if identity is None and cfg.sessions is not None:
        identity = session.identity_source(cfg.sessions.session_secret, cfg.session_max_age_s, app.state.revocations)
    app.state.identity = identity
    app.state.oauth = oidc.oauth_for(cfg)
    # the guest demo's registry. Expired guests are removed after each task sweep whether or not the demo is on, so
    # turning it off leaves nothing behind (on a database that never had a guest this only looks).
    app.state.guests = Guests(shared_database(cfg), cfg.guest)
    app.state.task_hub.housekeeping = lambda: remove_expired_guests(app)
    errors.install(app)
    if cfg.oidc is not None:
        # Authlib keeps the sign-in handshake (state, nonce, PKCE verifier) here for up to ten minutes
        app.add_middleware(SessionMiddleware, secret_key=session.oauth_state_secret(cfg.oidc.session_secret),
                           session_cookie=session.OAUTH_COOKIE, max_age=session.OAUTH_MAX_AGE_S, path="/",
                           same_site="lax", https_only=cfg.oidc.secure)
        app.include_router(oidc.router)
    # inside SecurityHeaders, so its refusals carry the same headers: the Host allow-list and the body size limit
    app.add_middleware(RequestGuard, public_url=cfg.sessions.public_url if cfg.sessions is not None else None)
    app.add_middleware(SecurityHeaders)  # every reply gets the headers and the CSRF check
    if cfg.access_log:  # W9: one line per request, with its pid, route, status and timing
        access_log.ensure_handler()
        app.add_middleware(access_log.AccessLog)
    app.add_middleware(error_log.ErrorGuard)  # W9: outermost of all: no error reaches the server's own logger
    app.include_router(health)
    app.include_router(api)
    if cfg.guest is not None:  # /auth/options and /auth/guest; off, the app's routes are exactly as before
        app.include_router(guest_routes.router)
    app.include_router(chat.router)
    app.include_router(tasks.router)
    app.include_router(account.router)
    if cfg.web_dir is not None:  # W9: the built React app, same origin (api/web.py)
        web.install(app, cfg.web_dir)
    return app
