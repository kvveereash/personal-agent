"""Suite-wide guards: the offline tests may not open any network connection, and no test
may touch the user's real data.

Every socket connect raises, so no test can reach Ollama, Groq, OpenRouter or
anything else, even by accident. The one exception is socket.socketpair(),
which asyncio uses on Windows to wake its own event loop (an in-process pipe,
not a network request). Live tests (RUN_LIVE=1 for local Ollama,
RUN_LIVE_WEB=1 for the public web) are exempt from the network block only.

The real .env is never loaded, and the real workspace/, .env and providers.toml
are checked to be unchanged when the test session ends.
"""

import hashlib
import os
import socket
import sys
import threading

import dotenv
import pytest

import personal_agent.__main__ as entry
from personal_agent.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, WORKSPACE_DIR

# LiteLLM downloads its model price list from GitHub when first imported. The connection is
# blocked below, but the DNS lookup would still go out: use the copy bundled with LiteLLM.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"


def _mark_package_current() -> None:
    """The hosted app's entry point (demo/streamlit_app.py) drops personal_agent modules loaded from other code
    before it runs the page. This test process imported the current code itself, so stamp it as current: otherwise
    the first in-process page test (Streamlit's AppTest) would drop the very modules the tests hold."""
    import importlib.util

    import personal_agent

    spec = importlib.util.spec_from_file_location("pa_demo_entry", PROJECT_ROOT / "demo" / "streamlit_app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    personal_agent._source_stamp = module.source_stamp()


_mark_package_current()

_inside_socketpair = threading.local()


class NetworkBlocked(OSError):
    pass


def _real_data_state():
    """Size and modification time of every file of the user's real data (contents are not read)."""
    state = {f"{WORKSPACE_DIR} exists": WORKSPACE_DIR.exists()}
    for path in (WORKSPACE_DIR, PROJECT_ROOT / ".env", DEFAULT_CONFIG_PATH):
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        for f in files:
            state[str(f)] = (f.stat().st_size, f.stat().st_mtime_ns) if f.exists() else None
    state["providers.toml sha256"] = hashlib.sha256(DEFAULT_CONFIG_PATH.read_bytes()).hexdigest()
    return state


@pytest.fixture(autouse=True, scope="session")
def real_data_untouched():
    before = _real_data_state()
    yield
    after = _real_data_state()
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    assert not changed, f"the test session changed the user's real data: {changed}"


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
PAGE_ENV_PREFIXES = ("PA_", "GROQ_")  # what the hosted page copies from its secrets into the process environment


@pytest.fixture(autouse=True, scope="session")
def no_real_streamlit_secrets(tmp_path_factory):
    """G3.6 finding: Streamlit's AppTest reads the project's real .streamlit/secrets.toml when a test gives it no
    secrets, and the hosted page then copies them (sign-in, the staging database URL, keys) into this process. Every
    test sees an empty secrets file instead."""
    try:
        import streamlit as st
        from streamlit import config
    except ImportError:
        yield
        return
    empty = tmp_path_factory.mktemp("no-secrets") / "secrets.toml"
    empty.write_text("", encoding="utf-8")
    previous = config.get_option("secrets.files")
    config.set_option("secrets.files", [str(empty)])
    st.secrets._reset()
    yield
    config.set_option("secrets.files", previous)
    st.secrets._reset()


@pytest.fixture(autouse=True)
def page_env_restored():
    """The hosted page writes its settings into os.environ directly (not through monkeypatch): after each test, every
    PA_* and GROQ_* variable is put back exactly as it was."""
    before = {k: v for k, v in os.environ.items() if k.startswith(PAGE_ENV_PREFIXES)}
    yield
    for key in [k for k in os.environ if k.startswith(PAGE_ENV_PREFIXES) and k not in before]:
        del os.environ[key]
    os.environ.update(before)


@pytest.fixture(autouse=True)
def no_remote_database(monkeypatch):
    """The PostgreSQL driver connects through libpq (C), which the socket block below can't see: a connection to any
    host but this computer is refused here (G3.6: a test reached the staging database through the real secrets)."""
    try:
        import psycopg
        from psycopg.conninfo import conninfo_to_dict
    except ImportError:
        return
    real_connect = psycopg.Connection.connect.__func__

    def checked(cls, conninfo="", *args, **kwargs):
        params = conninfo_to_dict(conninfo, **{k: v for k, v in kwargs.items() if isinstance(v, (str, int))})
        hosts = {h for h in str(params.get("host") or "localhost").split(",") if h}
        if not hosts <= LOOPBACK_HOSTS:
            raise NetworkBlocked("offline tests may connect only to a database on this computer")
        return real_connect(cls, conninfo, *args, **kwargs)

    monkeypatch.setattr(psycopg.Connection, "connect", classmethod(checked))
    monkeypatch.setattr(psycopg, "connect", psycopg.Connection.connect)


@pytest.fixture(autouse=True)
def no_real_dotenv(monkeypatch):
    # main() and the web UI load PROJECT_ROOT/.env, which would put the user's real API keys into the
    # test process. The UI page imports load_dotenv itself, so the dotenv module is patched too.
    monkeypatch.setattr(entry, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)


@pytest.fixture(autouse=True)
def diagnostics_off():
    # The hosted page turns call recording and the shared token budget on for its process; a page test must not
    # leave them on for the tests after it.
    from personal_agent import budget, diagnostics

    diagnostics.disable()
    budget.disable()
    yield
    diagnostics.disable()
    budget.disable()


@pytest.fixture(autouse=True)
def task_sweepers_stopped(monkeypatch):
    """An API app's task hub starts a background sweeper (api/tasks.py), and many tests never close their app. Those
    threads lived on for the whole run, and one taking a database connection in a later test broke what that test
    counted (test_pg_pool). Every hub made during a test is closed when the test ends."""
    tasks = sys.modules.get("personal_agent.api.tasks")  # already imported by any test module that builds an app
    if tasks is None:
        yield
        return
    made, real = [], tasks.TaskHub.__init__

    def tracked(self, *args, **kwargs):
        real(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(tasks.TaskHub, "__init__", tracked)
    yield
    for hub in made:
        hub.close()  # safe twice, and when its sweeper never started
    assert not any(hub.sweeping for hub in made), "a task sweeper did not stop"


@pytest.fixture(autouse=True)
def no_network(monkeypatch, request):
    if os.environ.get("RUN_LIVE") == "1" or os.environ.get("RUN_LIVE_WEB") == "1":
        yield
        return
    # W8e: a test marked "loopback" talks to the API workers it spawned on this computer; every other address stays
    # blocked for it too.
    loopback = request.node.get_closest_marker("loopback") is not None

    # Offline tests must not depend on the user's own settings (e.g. a contact set with setx).
    monkeypatch.delenv("PERSONAL_AGENT_WEB_CONTACT", raising=False)

    real_connect = socket.socket.connect
    real_socketpair = socket.socketpair

    def socketpair(*args, **kwargs):
        _inside_socketpair.active = True
        try:
            return real_socketpair(*args, **kwargs)
        finally:
            _inside_socketpair.active = False

    real_create_connection = socket.create_connection

    def local(address) -> bool:
        return loopback and isinstance(address, tuple) and str(address[0]) in ("127.0.0.1", "::1", "localhost")

    def connect(self, address):
        if getattr(_inside_socketpair, "active", False) or local(address):
            return real_connect(self, address)
        raise NetworkBlocked(f"network access is blocked in the offline test suite (tried {address!r})")

    def refuse(*args, **kwargs):
        raise NetworkBlocked("network access is blocked in the offline test suite")

    def create_connection(address, *args, **kwargs):
        if local(address):
            return real_create_connection(address, *args, **kwargs)
        raise NetworkBlocked(f"network access is blocked in the offline test suite (tried {address!r})")

    monkeypatch.setattr(socket, "socketpair", socketpair)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    yield
