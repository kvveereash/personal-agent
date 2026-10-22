"""Suite-wide guard: the offline tests may not open any network connection.

Every socket connect raises, so no test can reach Ollama, Groq, OpenRouter or
anything else, even by accident. The one exception is socket.socketpair(),
which asyncio uses on Windows to wake its own event loop (an in-process pipe,
not a network request). Live tests (RUN_LIVE=1) are exempt.
"""

import os
import socket
import threading

import pytest

_inside_socketpair = threading.local()


class NetworkBlocked(OSError):
    pass


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    if os.environ.get("RUN_LIVE") == "1":
        yield
        return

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
