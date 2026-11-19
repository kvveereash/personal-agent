"""The FastAPI application factory.

    create_app(config, identity=None)

`identity` is where verified claims come from. When it is None and sign-in is configured (`config.oidc`, W3), the
encrypted session cookie set by /auth/callback is the source; with neither, every protected route answers 401. Tests
may pass a fake source. The interactive docs (/docs, /redoc, /openapi.json) are off: the API is for this app's own
client, not a public surface."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.sessions import SessionMiddleware

from personal_agent.api import chat, errors, oidc, session
from personal_agent.api.config import ApiConfig, load_config
from personal_agent.api.deps import IdentitySource
from personal_agent.api.routes import api, health
from personal_agent.api.security import SecurityHeaders


@asynccontextmanager
async def _lifespan(app: FastAPI):
    yield
    app.state.chat_hub.close()  # every open chat's thread stops; replies already finished are saved


def create_app(config: ApiConfig | None = None, identity: IdentitySource | None = None) -> FastAPI:
    app = FastAPI(title="Personal Agent API", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)
    cfg = app.state.config = config or load_config()
    app.state.chat_hub = chat.ChatHub(cfg)  # W4: one chat per signed-in person, on the hosted engine
    if identity is None and cfg.oidc is not None:
        identity = session.identity_source(cfg.oidc.session_secret, cfg.auth.max_session_s)
    app.state.identity = identity
    app.state.oauth = oidc.oauth_for(cfg)
    errors.install(app)
    if cfg.oidc is not None:
        # Authlib keeps the sign-in handshake (state, nonce, PKCE verifier) here for up to ten minutes
        app.add_middleware(SessionMiddleware, secret_key=session.oauth_state_secret(cfg.oidc.session_secret),
                           session_cookie=session.OAUTH_COOKIE, max_age=session.OAUTH_MAX_AGE_S, path="/",
                           same_site="lax", https_only=cfg.oidc.secure)
        app.include_router(oidc.router)
    app.add_middleware(SecurityHeaders)  # outermost: every reply gets the headers and the CSRF check
    app.include_router(health)
    app.include_router(api)
    app.include_router(chat.router)
    return app
