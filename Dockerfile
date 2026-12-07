# W9 preview image: the multi-worker API and the built React app, served from one origin (docs/w9-staging-runbook.md).
#
# Build it from this folder (the working tree). It holds no secret and no data: every key, the database URL and the
# host's settings come from the environment when it runs. .dockerignore is an allow-list, so only what is named there
# can reach the build at all.

# The base images are pinned by digest (the multi-platform index as pulled on 2026-11-25): a rebuild uses the same
# bytes. To update them, pull the tag again, take its new digest and rebuild.

# --- 1. the React build ---------------------------------------------------------------------------------------------
FROM node:22-bookworm-slim@sha256:be979e5523c76fa4d5ca4ebd3099078f220aa47ec39c48ad5b5df9314debd6eb AS web
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
# exactly the locked versions; no package's install script runs (the two that have one only print a hint)
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY web/index.html web/vite.config.ts web/tsconfig.json web/tsconfig.app.json web/tsconfig.node.json ./
COPY web/public ./public
COPY web/src ./src
RUN npm run build

# --- 2. the Python packages, in a virtual environment of their own ---------------------------------------------------
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS python-build
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY pyproject.toml constraints.txt LICENSE ./
COPY src ./src
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install -c constraints.txt ".[api,postgres]"

# --- 3. what runs ----------------------------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS runtime

# A user with no password and no shell. It owns its home and the data folder, and nothing else: the code, the web build
# and the packages stay root's, so the running app can't change them.
# CrewAI's first-run trace collection is answered in advance ("no") so a fresh container never starts collecting.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --home-dir /home/app --shell /usr/sbin/nologin app \
    && mkdir -p /var/lib/personal-agent /home/app/.crewai \
    && printf '{"first_execution_done": true, "trace_consent": false}\n' > /home/app/.crewai/.crewai_user.json \
    && chown -R app:app /var/lib/personal-agent /home/app \
    && chmod 0700 /var/lib/personal-agent /home/app/.crewai

COPY --from=python-build /opt/venv /opt/venv
COPY --from=web /build/web/dist /app/web
WORKDIR /app

# Settings that are the same on every host. Nothing secret belongs here.
# PA_ENVIRONMENT=preview turns the preview's rules on: the container refuses to start until PA_PREVIEW_DATABASE_HOST and
# PA_MAIN_DATABASE_HOSTS are set, PA_DATABASE_URL names the preview database (api/database_guard.py) and
# PA_API_ALLOWED_EMAILS names who may sign in.
ENV PATH=/opt/venv/bin:$PATH \
    HOME=/home/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    WEB_CONCURRENCY=2 \
    PA_ENVIRONMENT=preview \
    PA_ACCESS_LOG=on \
    PA_WEB_DIR=/app/web \
    PA_DEMO_ROOT=/var/lib/personal-agent \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    CREWAI_DISABLE_TELEMETRY=true \
    CREWAI_DISABLE_TRACKING=true \
    CREWAI_TRACING_ENABLED=false \
    OTEL_SDK_DISABLED=true \
    CREWAI_STORAGE_DIR=/home/app/.crewai

USER 10001:10001
# Fail the build, not the first visitor, if the installed package is incomplete or the user can't import it.
RUN python -c "from personal_agent.demo.sandbox import SEED_FILE; from personal_agent.api import create_app; assert SEED_FILE.is_file(), 'seed.json is not packaged'"

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4)"]

# The settings are checked once (a refusal exits 3), then this process becomes uvicorn.
ENTRYPOINT ["python", "-m", "personal_agent.api.preflight"]
# --loop asyncio: the event loop the app is tested with (on Linux uvicorn would otherwise switch to uvloop by itself).
# Give the host at least 20 seconds between its stop signal and a kill (the graceful shutdown may take 15).
# --no-proxy-headers: only the app reads X-Forwarded-For, and only from PA_GUEST_TRUSTED_PROXIES (api/guests.py).
CMD ["uvicorn", "personal_agent.api:create_app", "--factory", "--workers", "2", "--no-access-log", "--no-proxy-headers", \
     "--timeout-worker-healthcheck", "30", "--timeout-graceful-shutdown", "15", "--loop", "asyncio", \
     "--host", "0.0.0.0", "--port", "8080"]
