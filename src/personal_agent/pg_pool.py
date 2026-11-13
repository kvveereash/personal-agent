"""A bounded, shared PostgreSQL connection pool (docs/g3-database.md §7).

Before this, every database operation opened a new connection and closed it: about 20 per chat message, each a TLS
handshake and a sign-in (about 1.45 s each from outside the database's region in the G3.6 trial). Now each database
(URL plus schema) has ONE pool for the whole process, shared by every Streamlit session and every store (SqlStore,
the G2 TaskStore, the usage ledger), and an operation borrows a connection and gives it back.

Rules:
- **Bounded.** At most `max_size` connections per database (default 5, never above MAX_SIZE_CEILING). A caller that
  can't get one within `timeout_s` gets PoolExhausted (a db.DatabaseError): nothing waits forever, and nothing opens
  an extra connection.
- **Exclusive.** A borrowed connection belongs to one operation until it is given back; two operations never share
  one at the same time (psycopg_pool hands each connection to one borrower).
- **Always given back.** Lease.release runs however the operation ended. A connection still inside a transaction is
  rolled back first; a closed or broken one is thrown away (the pool opens a replacement when needed).
- **Healthy.** Each connection is checked when lent (a dead one, e.g. after the provider suspended the database, is
  replaced, not handed out), closed after `max_idle_s` unused and after `max_lifetime_s` at most.
- **Pooler-safe.** Server-side prepared statements are off (prepare_threshold=None): a transaction-mode pooler
  (PgBouncer) may run each transaction on a different server connection, where a statement prepared on another one
  doesn't exist. Nothing here relies on session state: no SET, no session-level advisory lock (they were replaced by
  transaction-scoped ones, see db.Connection.begin_write).
- **No person's data in a connection.** Connections hold no tenant state; every statement carries its tenant id, as
  before. A connection given back is rolled back, so nothing of one operation is left for the next.
- **Closed on exit** (atexit), and by close_all() for tests and shutdown.

Off switch (for measuring, or a host where pooling misbehaves): PA_DB_POOL=off makes every operation open its own
connection again, exactly as before.
"""

from __future__ import annotations

import atexit
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

MAX_SIZE_CEILING = 20  # a typo in a setting can't open hundreds of connections
POOL_ENV = "PA_DB_POOL"  # "on" (default) or "off"
APPLICATION_NAME = "personal-agent"  # how the app's connections show in pg_stat_activity
ENV_PREFIX = "PA_DB_POOL_"


class PoolExhausted(Exception):
    """No connection became free within the pool's timeout (subclassed by db.DatabaseError users through db)."""


@dataclass(frozen=True)
class PoolSettings:
    enabled: bool = True
    min_size: int = 1  # kept open; 0 is allowed (nothing kept when idle)
    max_size: int = 5
    timeout_s: float = 10.0  # the longest an operation waits for a free connection
    max_idle_s: float = 120.0  # below Neon Free's 5-minute suspend, so idle connections are closed before it
    max_lifetime_s: float = 1800.0
    check: bool = True  # verify each connection when it is lent (one empty round trip)

    def __post_init__(self):
        if not 0 <= self.min_size <= self.max_size:
            raise ValueError("pool min_size must be from 0 to max_size")
        if not 1 <= self.max_size <= MAX_SIZE_CEILING:
            raise ValueError(f"pool max_size must be from 1 to {MAX_SIZE_CEILING}")
        for name in ("timeout_s", "max_idle_s", "max_lifetime_s"):
            if not 0 < getattr(self, name) <= 86_400:
                raise ValueError(f"pool {name} must be above 0 and at most a day")


_RANGES = {"MIN_SIZE": (int, 0, MAX_SIZE_CEILING), "MAX_SIZE": (int, 1, MAX_SIZE_CEILING),
           "TIMEOUT_S": (float, 0.5, 120.0), "MAX_IDLE_S": (float, 10.0, 3600.0),
           "MAX_LIFETIME_S": (float, 60.0, 86_400.0)}
SETTING_NAMES = (POOL_ENV, *(ENV_PREFIX + name for name in _RANGES), ENV_PREFIX + "CHECK")


def settings_from_env(env: Mapping[str, str] | None = None) -> PoolSettings:
    """PA_DB_POOL (on|off) and PA_DB_POOL_MIN_SIZE, _MAX_SIZE, _TIMEOUT_S, _MAX_IDLE_S, _MAX_LIFETIME_S, _CHECK.
    A value that isn't a number in range is refused (ValueError): a typo never lifts a bound."""
    env = os.environ if env is None else env
    mode = (env.get(POOL_ENV) or "on").strip().lower()
    if mode not in ("on", "off"):
        raise ValueError(f"{POOL_ENV} must be on or off")
    values: dict = {"enabled": mode == "on"}
    for name, (kind, low, high) in _RANGES.items():
        raw = env.get(ENV_PREFIX + name)
        if raw is None or not str(raw).strip():
            continue
        try:
            value = kind(str(raw).strip())
        except ValueError:
            raise ValueError(f"{ENV_PREFIX}{name} must be a number") from None
        if not low <= value <= high:
            raise ValueError(f"{ENV_PREFIX}{name} must be from {low:g} to {high:g}")
        values[name.lower()] = value
    check = (env.get(ENV_PREFIX + "CHECK") or "on").strip().lower()
    if check not in ("on", "off"):
        raise ValueError(f"{ENV_PREFIX}CHECK must be on or off")
    values["check"] = check == "on"
    return PoolSettings(**values)


@dataclass
class Counters:
    """What the pools did since the process started (or since reset_counters): for measurements and tests."""
    connections_opened: int = 0  # new server connections (direct ones included when pooling is off)
    leases: int = 0  # connections lent
    rollbacks_on_release: int = 0  # leases given back mid-transaction
    discarded: int = 0  # leases given back closed or broken
    wait_s_total: float = 0.0  # time spent waiting for a lease
    wait_s_max: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> dict:
        with self.lock:
            return {"connections_opened": self.connections_opened, "leases": self.leases,
                    "rollbacks_on_release": self.rollbacks_on_release, "discarded": self.discarded,
                    "wait_s_total": round(self.wait_s_total, 6), "wait_s_max": round(self.wait_s_max, 6)}


COUNTERS = Counters()
_FALLBACK: tuple[dict, threading.Lock] = ({}, threading.Lock())


def _registry() -> tuple[dict, threading.Lock]:
    """The process's pools, kept on the psycopg_pool module itself: the hosted app's entry point drops and re-imports
    personal_agent's modules after a code update (demo/streamlit_app.py), and a registry kept here would be lost with
    its open connections. psycopg_pool is never dropped, so the reloaded module finds the same pools."""
    try:
        import psycopg_pool
    except ImportError:
        return _FALLBACK
    holder = getattr(psycopg_pool, "_personal_agent_pools", None)
    if holder is None:
        holder = ({}, threading.Lock())
        psycopg_pool._personal_agent_pools = holder
    return holder


def reset_counters() -> None:
    with COUNTERS.lock:
        COUNTERS.connections_opened = COUNTERS.leases = COUNTERS.rollbacks_on_release = COUNTERS.discarded = 0
        COUNTERS.wait_s_total = COUNTERS.wait_s_max = 0.0


def count_direct_connection() -> None:
    """A connection opened without the pool (PA_DB_POOL=off): counted the same way."""
    with COUNTERS.lock:
        COUNTERS.connections_opened += 1


def _configure(conn) -> None:
    """Once per new server connection."""
    with COUNTERS.lock:
        COUNTERS.connections_opened += 1


def _key(url: str, schema: str | None) -> tuple:
    return (url, schema or "")


def pool_for(url: str, *, schema: str | None = None, connect_timeout: float = 10,
             settings: PoolSettings | None = None, row_factory=None):
    """The process's one pool for this database (created on first use)."""
    from psycopg_pool import ConnectionPool

    settings = settings or settings_from_env()
    key = _key(url, schema)
    pools, lock = _registry()
    with lock:
        pool = pools.get(key)
        if pool is not None and not pool.closed:
            return pool
        kwargs = {"autocommit": True, "prepare_threshold": None, "connect_timeout": max(1, int(connect_timeout)),
                  "application_name": APPLICATION_NAME}
        if row_factory is not None:
            kwargs["row_factory"] = row_factory
        if schema:
            kwargs["options"] = f"-c search_path={schema}"
        pool = ConnectionPool(
            url, kwargs=kwargs, min_size=settings.min_size, max_size=settings.max_size, timeout=settings.timeout_s,
            max_idle=settings.max_idle_s, max_lifetime=settings.max_lifetime_s, configure=_configure,
            check=ConnectionPool.check_connection if settings.check else None,
            name=f"personal-agent-{len(pools) + 1}", open=True)
        pools[key] = pool
        return pool


class Lease:
    """One borrowed connection, given back by release() (or close()): rolled back if mid-transaction, thrown away
    if broken. Every other attribute is the psycopg connection's own."""

    __slots__ = ("_conn", "_pool", "_released")

    def __init__(self, conn, pool):
        object.__setattr__(self, "_conn", conn)
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_released", False)

    def __getattr__(self, name):
        if object.__getattribute__(self, "_released"):
            raise RuntimeError("this database connection was already given back to the pool")
        return getattr(object.__getattribute__(self, "_conn"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_conn"), name, value)

    @property
    def raw_connection(self):
        return object.__getattribute__(self, "_conn")

    def release(self) -> None:
        if object.__getattribute__(self, "_released"):
            return
        object.__setattr__(self, "_released", True)
        conn, pool = object.__getattribute__(self, "_conn"), object.__getattribute__(self, "_pool")
        from psycopg import pq

        try:
            if conn.closed or conn.broken:
                with COUNTERS.lock:
                    COUNTERS.discarded += 1
            elif conn.info.transaction_status != pq.TransactionStatus.IDLE:
                with COUNTERS.lock:
                    COUNTERS.rollbacks_on_release += 1
                conn.rollback()  # nothing of this operation is left for the next borrower
            if not conn.closed and not conn.autocommit:
                conn.autocommit = True  # the pool's default; a borrower may have turned it off
        except Exception:
            try:
                conn.close()  # can't be made clean: the pool replaces it
            except Exception:
                pass
            with COUNTERS.lock:
                COUNTERS.discarded += 1
        finally:
            pool.putconn(conn)

    close = release  # so `with contextlib.closing(lease)` gives it back

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False


def lease(url: str, *, schema: str | None = None, connect_timeout: float = 10, redacted: str = "the database",
          settings: PoolSettings | None = None, autocommit: bool = True, row_factory=None) -> Lease:
    """Borrow a connection, or PoolExhausted after the pool's timeout. autocommit=False: psycopg's implicit
    transactions (the shared store's own transaction handling); the pool's default is restored on release."""
    from psycopg_pool import PoolTimeout

    pool = pool_for(url, schema=schema, connect_timeout=connect_timeout, settings=settings, row_factory=row_factory)
    started = time.perf_counter()
    try:
        conn = pool.getconn()
    except PoolTimeout:
        raise PoolExhausted(f"no free connection to {redacted} within {pool.timeout:g} s") from None
    waited = time.perf_counter() - started
    with COUNTERS.lock:
        COUNTERS.leases += 1
        COUNTERS.wait_s_total += waited
        COUNTERS.wait_s_max = max(COUNTERS.wait_s_max, waited)
    held = Lease(conn, pool)
    if not autocommit:
        conn.autocommit = False
    return held


def stats() -> list[dict]:
    """Each open pool's own figures (sizes, waiting requests); no address or credential."""
    registry, lock = _registry()
    with lock:
        pools = list(registry.values())
    out = []
    for pool in pools:
        if not pool.closed:
            figures = pool.get_stats()
            out.append({"name": pool.name, "min_size": pool.min_size, "max_size": pool.max_size,
                        "pool_size": figures.get("pool_size", 0), "pool_available": figures.get("pool_available", 0),
                        "requests_waiting": figures.get("requests_waiting", 0)})
    return out


def close_pool(url: str, schema: str | None = None) -> None:
    registry, lock = _registry()
    with lock:
        pool = registry.pop(_key(url, schema), None)
    if pool is not None:
        pool.close()


def close_all() -> None:
    """Close every pool and its connections (application exit, tests)."""
    registry, lock = _registry()
    with lock:
        pools = list(registry.values())
        registry.clear()
    for pool in pools:
        try:
            pool.close()
        except Exception:
            pass


atexit.register(close_all)

__all__ = ["COUNTERS", "Lease", "PoolExhausted", "PoolSettings", "SETTING_NAMES", "close_all", "close_pool", "lease",
           "pool_for", "reset_counters", "settings_from_env", "stats"]
