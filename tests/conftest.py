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
def no_network(monkeypatch):
    if os.environ.get("RUN_LIVE") == "1" or os.environ.get("RUN_LIVE_WEB") == "1":
        yield
        return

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

    def connect(self, address):
        if getattr(_inside_socketpair, "active", False):
            return real_connect(self, address)
        raise NetworkBlocked(f"network access is blocked in the offline test suite (tried {address!r})")

    def refuse(*args, **kwargs):
        raise NetworkBlocked("network access is blocked in the offline test suite")

    monkeypatch.setattr(socket, "socketpair", socketpair)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield
