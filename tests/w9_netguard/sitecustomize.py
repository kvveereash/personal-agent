"""Test-only (tests/test_w9_production.py). Python imports this at startup in every process whose PYTHONPATH reaches this
folder, so it is loaded into the supervisor and every worker the production-command tests start.

Any attempt to reach an address that isn't this computer (a connect, or a name lookup for anything but localhost) is
REFUSED, and recorded as one line in the file named by W9_NETGUARD_LOG, so a test can prove the app never tried the
network and can't reach it by accident (an OAuth metadata fetch, a model call). Loopback and Unix sockets are untouched.
(PostgreSQL connections made by libpq, in C, are not Python sockets; those tests only ever configure a loopback database,
or a host the app must refuse before it connects.)"""

import os
import socket

_LOG = os.environ.get("W9_NETGUARD_LOG")
_LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0", "::", ""}
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _note(kind: str, target) -> None:
    if _LOG:
        try:
            with open(_LOG, "a", encoding="utf-8") as handle:
                handle.write(f"{kind} {target}\n")
        except OSError:
            pass


def _host_of(address):
    if isinstance(address, tuple) and address:
        host = address[0]
        return host.decode("ascii", "replace") if isinstance(host, bytes) else str(host)
    return None  # a Unix socket path, or something odd: left alone


def _allowed(host) -> bool:
    return host is None or host.lower() in _LOOPBACK


def _connect(self, address):
    host = _host_of(address)
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _allowed(host):
        _note("connect", host)
        raise OSError(f"W9 netguard: a connection to {host} was refused")
    return _real_connect(self, address)


def _connect_ex(self, address):
    host = _host_of(address)
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _allowed(host):
        _note("connect", host)
        return 10051  # ENETUNREACH-like: connect_ex reports failure instead of raising
    return _real_connect_ex(self, address)


def _getaddrinfo(host, *args, **kwargs):
    name = host.decode("ascii", "replace") if isinstance(host, bytes) else host
    if name is not None and not _allowed(str(name)):
        _note("resolve", name)
        raise socket.gaierror(socket.EAI_NONAME, f"W9 netguard: looking up {name} was refused")
    return _real_getaddrinfo(host, *args, **kwargs)


socket.socket.connect = _connect
socket.socket.connect_ex = _connect_ex
socket.getaddrinfo = _getaddrinfo


# --- a debugging aid, only when W9_DUMP_DIR is set: dump every thread's stack of this process when a test asks ---
# A test that finds a worker not stopping creates <dir>/dump-<pid>; this thread writes <dir>/stacks-<pid>.txt.
_DUMP = os.environ.get("W9_DUMP_DIR")
if _DUMP:
    import faulthandler
    import threading
    import time

    def _watch():
        flag = os.path.join(_DUMP, f"dump-{os.getpid()}")
        while True:
            if os.path.exists(flag):
                try:
                    with open(os.path.join(_DUMP, f"stacks-{os.getpid()}.txt"), "w", encoding="utf-8") as out:
                        faulthandler.dump_traceback(out, all_threads=True)
                    os.remove(flag)
                except OSError:
                    pass
            time.sleep(0.3)

    threading.Thread(target=_watch, daemon=True, name="w9-stack-dump").start()
