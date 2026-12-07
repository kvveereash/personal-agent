"""Guest demo mode: one click gives a temporary account with made-up data, without Google sign-in
(docs/react-fastapi-architecture.md, "Guest demo mode").

Off unless PA_GUEST_MODE = on; on, every setting in SETTINGS and PA_GUEST_TRUSTED_PROXIES must be given (fail closed:
nothing has a default).

A guest is an ordinary person to the rest of the app: the same encrypted session cookie (session.py), the same
auth.identify and Tenant.from_claims (so the same per-tenant storage and isolation), the same CSRF and Origin check,
revocation and sign-out. What differs:
- the identity is made by this server: issuer GUEST_ISSUER and a random subject. Nothing from the browser is used;
- the pa_guests row is the authority on whether the guest still exists: its expiry on the database's clock, the day's
  message, task and task-run counts, and the claim a worker takes to remove an expired guest's data;
- tighter per-person model limits, no web research, and no account export or deletion;
- all guests together are a pool with ceilings below every shared allowance (daily messages, model requests, tokens and
  cost, answers at once, the per-minute window, open chats), so signed-in people always keep the rest;
- creating guests is limited per visitor and for everybody together, over rolling windows, and the attempts
  themselves are limited (AttemptGate): once refused, further attempts are answered from memory.

Telling visitors apart (rate limiting only): the connection's own address, or, when it is a proxy listed in
PA_GUEST_TRUSTED_PROXIES, the last address that proxy wrote into X-Forwarded-For; anyone else's X-Forwarded-For is
ignored. IPv6 is grouped by /64. Only a keyed hash of it is stored, for as long as the windows need; no address is
ever logged. The server must run with --no-proxy-headers, so nothing else rewrites the address (preflight.py).

Removal (purge) runs whether or not the demo is on, touches only tenants recorded as guests AND derived again from the
guest issuer, so it can never reach a signed-in person's data; and never while a task or a reply of theirs holds a live
lease or slot. Every statement that counts or claims is one conditional UPDATE, or runs under one lock, so any number
of workers agree."""

from __future__ import annotations

import datetime
import hashlib
import hmac
import ipaddress
import json
import logging
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from personal_agent import db, shared_state
from personal_agent.auth import AuthSettings, AuthUser
from personal_agent.demo.limits import LimitUnavailable
from personal_agent.tenancy import Tenant
from personal_agent.usage_controls import STALE_SLOT_S, PoolLimits, UsageConfigError, UsagePolicy

log = logging.getLogger("personal_agent.api")

MODE_ENV = "PA_GUEST_MODE"  # "off" (default) or "on"
PROXIES_ENV = "PA_GUEST_TRUSTED_PROXIES"  # "none", or proxy addresses/networks whose X-Forwarded-For is believed
GUEST_ISSUER = "urn:personal-agent:demo-guest"  # not an https URL, so no sign-in provider can ever claim it
GUEST_NAME = "Demo guest"

# Required when guest mode is on: name -> (lowest, highest)
SETTINGS = {
    "PA_GUEST_TTL_MINUTES": (10, 1440),  # how long a guest account lives
    "PA_GUEST_MAX_ACTIVE": (1, 500),  # guest accounts alive at once, everybody together
    "PA_GUEST_CREATE_PER_HOUR": (1, 1000),  # new guest accounts in any 60 minutes, everybody together
    "PA_GUEST_CREATE_PER_VISITOR": (1, 100),  # new guest accounts one visitor may start in the window below
    "PA_GUEST_ATTEMPTS_PER_MINUTE": (1, 600),  # sign-up attempts looked at in any minute, everybody together
    "PA_GUEST_VISITOR_WINDOW_MINUTES": (1, 1440),
    "PA_GUEST_DAILY_MESSAGES": (1, 500),  # chat messages per guest per UTC day
    # messages given back per guest per UTC day when refused only because something was busy (GuestLedger.refund).
    # A guest can so send at most DAILY_MESSAGES + DAILY_REFUNDS messages a day.
    "PA_GUEST_DAILY_REFUNDS": (1, 500),
    "PA_GUEST_TOTAL_DAILY_MESSAGES": (1, 5000),  # all guests' messages and task model calls per UTC day
    "PA_GUEST_DAILY_TASKS": (1, 100),  # tasks a guest may create per UTC day
    "PA_GUEST_DAILY_TASK_RUNS": (1, 200),  # times a guest may start or resume a task per UTC day
    "PA_GUEST_DAILY_MODEL_REQUESTS": (1, 1000),  # model calls per guest per UTC day
    "PA_GUEST_DAILY_INPUT_TOKENS": (1000, 2_000_000),
    "PA_GUEST_DAILY_OUTPUT_TOKENS": (350, 500_000),
    "PA_GUEST_DAILY_SHARE_PERCENT": (1, 90),  # all guests: at most this share of the app's daily and at-once limits
    "PA_GUEST_TOKENS_PER_MINUTE": (500, 16000),  # all guests: their own calls' part of the per-minute token window
}
# Always left of the per-minute window for signed-in people. With Groq the window (at most 7,500) can't hold a guest
# agent turn and an owner agent turn together, so only one chat reply is guaranteed; with a local model it can, and
# the reserve covers a whole agent turn, the two-step one included (7,142 measured, 2026-11-27).
OWNER_TOKENS_PER_MINUTE = 1000
LOCAL_OWNER_TOKENS_PER_MINUTE = 7500

GRACE_S = 120.0  # after expiry before data is removed: a request accepted just before it may still be starting
CLAIM_S = 300.0  # how long one worker's claim to remove a guest lasts; a failed removal is tried again after it
ATTEMPT_WINDOW_S = 60.0
FULL_RECHECK_S = 5.0  # a "full" demo is looked at again after this: a guest may have ended in the meantime
WAIT_FOR_TURN_S = 5.0  # a worker looks at one sign-up at a time; one that waits longer is told to try again
REMEMBERED_VISITORS = 5000  # refused visitors a worker keeps in memory (oldest forgotten first)
BUSY_RETRY_S = 60.0  # a guest with work still running is looked at again after this
PURGE_BATCH = 20
LOCK = "personal_agent:guests"
SEED_FILE = Path(__file__).resolve().parents[1] / "demo" / "seed.json"  # the made-up to-dos and notes

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS pa_guests (tenant_id TEXT PRIMARY KEY, subject TEXT NOT NULL, "
    "created_at DOUBLE PRECISION NOT NULL, expires_at DOUBLE PRECISION NOT NULL, day TEXT NOT NULL DEFAULT '', "
    "messages INTEGER NOT NULL DEFAULT 0, tasks INTEGER NOT NULL DEFAULT 0, task_runs INTEGER NOT NULL DEFAULT 0, "
    "purge_holder TEXT, purge_until DOUBLE PRECISION NOT NULL DEFAULT 0, refunds INTEGER NOT NULL DEFAULT 0)",
    # one row per sign-up attempt looked at in the last minute: only when it was
    "CREATE TABLE IF NOT EXISTS pa_guest_attempts (at DOUBLE PRECISION NOT NULL)",
    # one row per account made, for the rolling creation limits: a keyed hash of the visitor and when
    "CREATE TABLE IF NOT EXISTS pa_guest_creations (visitor TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS pa_guest_creations_visitor ON pa_guest_creations (visitor, created_at)",
)
COUNTERS = {"message": "messages", "task": "tasks", "task_run": "task_runs"}  # kind -> column (never from a request)
ALL_GUESTS = "guest_messages"  # pa_usage_totals scope of every guest's messages together


class GuestError(Exception):
    """Guest mode can't start safely; the message names settings, never values."""


class GuestRefused(Exception):
    """A new guest account can't be made right now."""

    def __init__(self, code: str, message: str, retry_after_s: float | None = None, visitor_only: bool = False):
        super().__init__(message)
        self.code, self.retry_after_s, self.visitor_only = code, retry_after_s, visitor_only


FULL = "The demo has as many visitors as it can take right now. Please try again later."
TOO_MANY = "Too many demo accounts were started in the last hour. Please try again later."
TOO_MANY_HERE = "You've started several demo accounts recently. Please try again later."
TOO_MANY_NOW = "Too many people are starting the demo right now. Please try again in a minute."


@dataclass(frozen=True)
class GuestConfig:
    public_url: str  # the app's origin (PA_API_PUBLIC_URL), the same one Google sign-in uses
    session_secret: str  # PA_SESSION_SECRET, the same one: one cookie, one key
    ttl_s: int
    max_active: int
    create_per_hour: int
    create_per_visitor: int
    attempts_per_minute: int
    visitor_window_s: int
    trusted_proxies: tuple  # ipaddress networks
    daily_messages: int
    total_daily_messages: int
    daily_tasks: int
    daily_task_runs: int
    share_percent: int
    app_slots: int  # answers all guests may have running at once (the app's own limit is larger)
    policy: UsagePolicy  # the app's usage policy with a guest's per-person limits and the guests' pool
    daily_refunds: int = 0  # messages given back a day for a temporary refusal, per guest

    @property
    def secure(self) -> bool:
        return self.public_url.startswith("https://")

    @property
    def auth(self) -> AuthSettings:
        """The rules auth.identify applies to a guest's claims: this issuer only, no older than the lifetime."""
        return AuthSettings("oidc", frozenset({GUEST_ISSUER}), self.ttl_s, False)

    def limit(self, kind: str) -> int:
        return {"message": self.daily_messages, "task": self.daily_tasks, "task_run": self.daily_task_runs}[kind]

    def shared(self, whole: int) -> int:
        """The guests' share of something that is `whole` for the app (at least 1)."""
        return max(1, whole * self.share_percent // 100)

    def __repr__(self) -> str:  # never show the secret, even in a traceback
        return f"GuestConfig(public_url={self.public_url!r}, ttl_s={self.ttl_s}, max_active={self.max_active})"


def load_mode(env: Mapping[str, str]) -> bool:
    value = (env.get(MODE_ENV) or "off").strip().lower()
    if value not in ("off", "on"):
        raise GuestError(f"{MODE_ENV} must be off or on.")
    return value == "on"


def parse_proxies(raw: str) -> tuple:
    """PA_GUEST_TRUSTED_PROXIES: "none", or addresses/networks separated by commas. A network as broad as everybody
    is refused: anyone could then claim any address."""
    raw = raw.strip()
    if not raw:
        raise GuestError(f"{MODE_ENV} = on needs {PROXIES_ENV}: \"none\", or the proxy's address (behind Docker, the "
                         "container network's gateway).")
    if raw.lower() == "none":
        return ()
    networks = []
    for part in raw.split(","):
        try:
            network = ipaddress.ip_network(part.strip(), strict=False)
        except ValueError:
            raise GuestError(f"{PROXIES_ENV} must be \"none\" or addresses/networks separated by commas.") from None
        if network.prefixlen < (8 if network.version == 4 else 16):
            raise GuestError(f"{PROXIES_ENV} may not trust a network that broad.")
        networks.append(network)
    return tuple(networks)


def load(env: Mapping[str, str], *, public_url: str, session_secret: str, usage: UsagePolicy | None,
         shared: str, database_url: str | None, environment: str | None, daily_budget: int, tokens_per_minute: int,
         max_concurrent: int, owner_reserve: int = OWNER_TOKENS_PER_MINUTE) -> GuestConfig:
    """The guest settings (call only when load_mode says on). Refused, never guessed: a missing or out-of-range limit,
    usage limits off, limits kept per process, a PostgreSQL database the preview guard hasn't accepted, or guest
    ceilings that would leave signed-in people nothing."""
    if usage is None:
        raise GuestError(f"{MODE_ENV} = on needs per-person usage limits (PA_USAGE_CONTROLS = on).")
    if shared != "database":
        raise GuestError(f"{MODE_ENV} = on needs the limits shared through the database (PA_SHARED_STATE = database).")
    if database_url and environment != "preview":
        raise GuestError(f"{MODE_ENV} = on with PostgreSQL needs the database guard (PA_ENVIRONMENT = preview), so the "
                         "demo can never run on another database by mistake.")
    values = {}
    for name, (low, high) in SETTINGS.items():
        raw = (env.get(name) or "").strip()
        if not raw:
            raise GuestError(f"{MODE_ENV} = on needs {name}.")
        if not raw.isdigit() or not low <= int(raw) <= high:
            raise GuestError(f"{name} must be a whole number from {low} to {high}.")
        values[name] = int(raw)
    proxies = parse_proxies(env.get(PROXIES_ENV) or "")
    percent = values["PA_GUEST_DAILY_SHARE_PERCENT"]
    if values["PA_GUEST_TOTAL_DAILY_MESSAGES"] > daily_budget * percent // 100:
        raise GuestError("PA_GUEST_TOTAL_DAILY_MESSAGES is above the guests' share (PA_GUEST_DAILY_SHARE_PERCENT) of "
                         "the app's daily message budget (PA_DEMO_DAILY_BUDGET).")
    if values["PA_GUEST_TOKENS_PER_MINUTE"] > tokens_per_minute - owner_reserve:
        raise GuestError(f"PA_GUEST_TOKENS_PER_MINUTE must leave at least {owner_reserve} of the app's "
                         "per-minute tokens (PA_DEMO_TOKENS_PER_MINUTE) for signed-in people.")
    app_slots = max_concurrent * percent // 100
    provider_slots = min(p.max_concurrent for p in usage.providers.values()) * percent // 100
    if app_slots < 1 or provider_slots < 1:
        raise GuestError("The guests' share (PA_GUEST_DAILY_SHARE_PERCENT) of PA_DEMO_MAX_CONCURRENT is less than one "
                         "answer at a time: raise one of them.")
    if values["PA_GUEST_DAILY_OUTPUT_TOKENS"] < usage.user.max_output_tokens:
        raise GuestError("PA_GUEST_DAILY_OUTPUT_TOKENS is below one answer's longest length "
                         f"({usage.user.max_output_tokens}), so every long answer would be refused.")
    try:
        user = replace(usage.user, daily_requests=values["PA_GUEST_DAILY_MODEL_REQUESTS"],
                       daily_input_tokens=values["PA_GUEST_DAILY_INPUT_TOKENS"],
                       daily_output_tokens=values["PA_GUEST_DAILY_OUTPUT_TOKENS"], max_concurrent=1)
        pool = PoolLimits("guests", min(p.daily_requests for p in usage.providers.values()) * percent // 100,
                          min(p.daily_tokens for p in usage.providers.values()) * percent // 100,
                          usage.daily_cost_usd * percent / 100, provider_slots, values["PA_GUEST_TOKENS_PER_MINUTE"])
        policy = replace(usage, user=user, pool=pool)  # UsagePolicy checks every share again
    except UsageConfigError as exc:
        raise GuestError(f"guest limits: {exc}") from None
    return GuestConfig(public_url, session_secret, values["PA_GUEST_TTL_MINUTES"] * 60, values["PA_GUEST_MAX_ACTIVE"],
                       values["PA_GUEST_CREATE_PER_HOUR"], values["PA_GUEST_CREATE_PER_VISITOR"],
                       values["PA_GUEST_ATTEMPTS_PER_MINUTE"], values["PA_GUEST_VISITOR_WINDOW_MINUTES"] * 60, proxies,
                       values["PA_GUEST_DAILY_MESSAGES"],
                       values["PA_GUEST_TOTAL_DAILY_MESSAGES"], values["PA_GUEST_DAILY_TASKS"],
                       values["PA_GUEST_DAILY_TASK_RUNS"], percent, app_slots, policy,
                       values["PA_GUEST_DAILY_REFUNDS"])


def is_guest(user: AuthUser) -> bool:
    return user.issuer == GUEST_ISSUER


# --- telling visitors apart (rate limiting only) ---------------------------------------------------------------------

def _ip(text: str):
    try:
        address = ipaddress.ip_address(text.strip())
    except ValueError:
        return None
    return getattr(address, "ipv4_mapped", None) or address


def _within(text: str, networks: tuple) -> bool:
    address = _ip(text)
    return address is not None and any(address.version == n.version and address in n for n in networks)


def visitor_group(scope: Mapping, trusted: tuple) -> str:
    """What stands for one visitor: their address (IPv6: its /64), taken from X-Forwarded-For only when the connection
    itself comes from a trusted proxy, and then the last address that proxy added (earlier ones are the caller's
    word)."""
    client = scope.get("client")
    address = str(client[0]) if client else ""
    if _within(address, trusted):
        forwarded = ",".join(value.decode("latin-1") for name, value in scope.get("headers") or ()
                             if name == b"x-forwarded-for")
        for part in reversed(forwarded.split(",")):
            if _ip(part) is None:
                break  # missing or malformed: count it as the proxy itself (one shared bucket, never a free one)
            if not _within(part, trusted):
                address = part
                break
    parsed = _ip(address)
    if parsed is None:
        return "other:" + address[:64]
    if parsed.version == 6:
        return str(ipaddress.ip_network(f"{parsed}/64", strict=False))
    return str(parsed)


def visitor_id(scope: Mapping, config: GuestConfig) -> str:
    """A keyed hash of visitor_group: all the database ever sees of an address."""
    key = hashlib.sha256(f"personal-agent|guest-visitor|v1|{config.session_secret}".encode("utf-8")).digest()
    group = visitor_group(scope, config.trusted_proxies)
    return hmac.new(key, group.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def seed(storage) -> None:
    """The made-up to-dos and notes every guest starts with (tenant_storage's to-dos and notes)."""
    data = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    for item in data["todos"]:
        todo = storage.todos.add(item["title"])
        if item.get("done"):
            storage.todos.complete(todo.id)
    for note in data["notes"]:
        storage.notes.create(note["name"], note["content"])


# --- all guests together: answers at once and the daily messages -------------------------------------------------------

class GuestSlots:
    """A guest's answer takes one of the guests' own slots as well as one of the app's, so guests never occupy every
    slot (demo/session.py asks it as it asks the app's own)."""

    def __init__(self, guests, app):
        self.guests, self.app = guests, app

    def acquire(self) -> bool:
        if not self.guests.acquire():
            return False
        try:
            taken = self.app.acquire()
        except BaseException:
            self.guests.release()
            raise
        if not taken:
            self.guests.release()
        return taken

    def release(self) -> None:
        self.app.release()
        self.guests.release()


class GuestLedger:
    """The app's daily message budget as a guest meets it: a message, or a task's model call, counts against all
    guests' own total first, then the app's; refused by either, neither keeps it. refunds: how many of a guest's
    messages a day refund() may give back."""

    def __init__(self, database: db.Database, total: int, app, clock: Callable[[], float] | None = None,
                 refunds: int = 0):
        self.database, self.total, self.app, self._clock = database, int(total), app, clock
        self.refunds = int(refunds)

    def refund(self, tenant_id: str, totals: bool = False) -> bool:
        """Give back a guest's chat message that was refused for a temporary reason before anything was done: their own
        count and, with totals (reserve() had counted it too), the guests' and the app's day. One transaction on every
        worker, at most `refunds` a day for each guest, never below zero. True when given back; anything that fails
        leaves it counted (stricter, never looser)."""
        try:
            with shared_state.transaction(self.database) as conn:
                today = shared_state.utc_day(self._clock() if self._clock else shared_state.database_now(conn))
                # the guest's own row holds the cap: its condition is checked again under the row's lock
                given = conn.execute("UPDATE pa_guests SET messages = messages - 1, refunds = refunds + 1 "
                                     "WHERE tenant_id = ? AND day = ? AND messages > 0 AND refunds < ? "
                                     "RETURNING refunds", (tenant_id, today, self.refunds)).fetchone()
                if given is None:
                    return False
                if totals:  # in reserve()'s order, so that two workers never wait on each other's rows
                    for scope, key in ((ALL_GUESTS, "all"), (shared_state.APP_MESSAGES, "app")):
                        conn.execute("UPDATE pa_usage_totals SET requests = requests - 1 WHERE day = ? AND "
                                     "scope = ? AND key = ? AND requests > 0", (today, scope, key))
            return True
        except Exception:
            return False

    def reserve(self) -> bool:
        try:
            with shared_state.transaction(self.database) as conn:
                day = shared_state.utc_day(self._clock() if self._clock else shared_state.database_now(conn))
                conn.execute("INSERT INTO pa_usage_totals (day, scope, key) VALUES (?, ?, 'all') ON CONFLICT DO NOTHING",
                             (day, ALL_GUESTS))
                counted = conn.execute("UPDATE pa_usage_totals SET requests = requests + 1 WHERE day = ? AND scope = ? "
                                       "AND key = 'all' AND requests < ? RETURNING requests",
                                       (day, ALL_GUESTS, self.total)).fetchone()
        except Exception as exc:
            raise LimitUnavailable(type(exc).__name__) from exc
        if counted is None:
            return False
        try:
            allowed = self.app.reserve()
        except LimitUnavailable:
            self._give_back(day)
            raise
        if not allowed:
            self._give_back(day)
        return allowed

    def _give_back(self, day: str) -> None:
        try:
            with shared_state.transaction(self.database) as conn:
                conn.execute("UPDATE pa_usage_totals SET requests = requests - 1 WHERE day = ? AND scope = ? AND "
                             "key = 'all' AND requests > 0", (day, ALL_GUESTS))
        except Exception:
            pass  # it stays counted: stricter, never looser


# --- refused sign-ups, remembered by this worker -----------------------------------------------------------------------

class AttemptGate:
    """The refusals a worker still remembers: while one lasts, the same refusal is given again without touching the
    database. A refusal for everybody (the demo busy or full) closes every sign-up; one for a visitor only theirs. So
    however often somebody asks, each worker looks them up at most once per refusal."""

    def __init__(self, clock: Callable[[], float], size: int = REMEMBERED_VISITORS):
        self._clock, self.size = clock, size
        self._everybody: tuple[float, GuestRefused] | None = None
        self._visitors: OrderedDict[str, tuple[float, GuestRefused]] = OrderedDict()
        self._lock = threading.Lock()

    def refusal(self, visitor: str) -> GuestRefused | None:
        now = self._clock()
        with self._lock:
            for held in (self._everybody, self._visitors.get(visitor)):
                if held is not None and now < held[0]:
                    refused = held[1]
                    return GuestRefused(refused.code, str(refused), held[0] - now, refused.visitor_only)
        return None

    def remember(self, visitor: str, refused: GuestRefused) -> None:
        until = self._clock() + max(0.0, refused.retry_after_s or 0.0)
        with self._lock:
            if not refused.visitor_only:
                self._everybody = (until, refused)
                return
            self._visitors[visitor] = (until, refused)
            self._visitors.move_to_end(visitor)
            while len(self._visitors) > self.size:
                self._visitors.popitem(last=False)


# --- the registry ------------------------------------------------------------------------------------------------------

_ready: set[tuple] = set()
_ready_lock = threading.Lock()


def _add_refunds(conn) -> None:
    """A demo database made before refunds existed gains the column; nothing else changes. Under the schema lock."""
    if conn.dialect == "sqlite":
        if "refunds" not in {r[1] for r in conn.execute("PRAGMA table_info(pa_guests)").fetchall()}:
            conn.execute("ALTER TABLE pa_guests ADD COLUMN refunds INTEGER NOT NULL DEFAULT 0")
        return
    conn.execute("ALTER TABLE pa_guests ADD COLUMN IF NOT EXISTS refunds INTEGER NOT NULL DEFAULT 0")


def _table_exists(conn, name: str) -> bool:
    if conn.dialect == "sqlite":
        return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None
    return conn.execute("SELECT to_regclass(?)", (name,)).fetchone()[0] is not None


class Guests:
    """The guest registry on the shared database. Errors are raised as they are: callers refuse (fail closed). With
    config None (the demo off) it can only remove expired guests."""

    def __init__(self, database: db.Database, config: GuestConfig | None, clock: Callable[[], float] | None = None):
        self.database, self.config, self._clock = database, config, clock
        self.gate = AttemptGate(lambda: self._clock() if self._clock else time.monotonic())
        self._turn = threading.Lock()  # one sign-up looked at at a time in this process

    def _now(self, conn) -> float:
        return self._clock() if self._clock else shared_state.database_now(conn)

    def _identity(self) -> tuple:
        return (self.database.dialect, str(self.database.path or self.database.url),
                getattr(self.database, "schema", None))

    def ensure_schema(self) -> None:
        key = self._identity()
        with _ready_lock:
            if key in _ready:
                return
            with shared_state.transaction(self.database, LOCK + ":schema") as conn:
                for statement in SCHEMA:
                    conn.execute(statement)
                _add_refunds(conn)
            _ready.add(key)

    @contextmanager
    def _tx(self, lock: str | None = None):
        self.ensure_schema()
        with shared_state.transaction(self.database, lock) as conn:
            yield conn

    # --- creating ---

    def create(self, visitor: str) -> tuple[str, Tenant, float, float]:
        """A new guest for this visitor (visitor_id): (subject, tenant, created, expires), or GuestRefused. The attempt,
        the visitor's count, the number made in the last 60 minutes and the number alive are checked under one lock on
        every worker, so they are exact; the windows roll, so there is no boundary to wait for. A refusal is remembered
        (AttemptGate): the same caller is answered from memory until it can change."""
        refused = self.gate.refusal(visitor)
        if refused is not None:
            raise refused
        if not self._turn.acquire(timeout=WAIT_FOR_TURN_S):
            raise GuestRefused("demo_busy", TOO_MANY_NOW, WAIT_FOR_TURN_S)
        try:
            refused = self.gate.refusal(visitor)  # refused while this one waited
            if refused is not None:
                raise refused
            made = self._create(visitor)
            if isinstance(made, GuestRefused):
                self.gate.remember(visitor, made)
                raise made
            return made
        finally:
            self._turn.release()

    def _create(self, visitor: str):
        """The account, or the GuestRefused to give (returned, not raised, so the attempt stays counted)."""
        config = self.config
        with self._tx(LOCK) as conn:
            now = self._now(conn)
            conn.execute("DELETE FROM pa_guest_attempts WHERE at <= ?", (now - ATTEMPT_WINDOW_S,))
            looked, oldest = conn.execute("SELECT COUNT(*), MIN(at) FROM pa_guest_attempts").fetchone()
            if looked >= config.attempts_per_minute:
                return GuestRefused("demo_busy", TOO_MANY_NOW, oldest + ATTEMPT_WINDOW_S - now)
            conn.execute("INSERT INTO pa_guest_attempts (at) VALUES (?)", (now,))
            conn.execute("DELETE FROM pa_guest_creations WHERE created_at <= ?",
                         (now - max(config.visitor_window_s, 3600),))
            mine, first = conn.execute("SELECT COUNT(*), MIN(created_at) FROM pa_guest_creations WHERE visitor = ? AND "
                                       "created_at > ?", (visitor, now - config.visitor_window_s)).fetchone()
            if mine >= config.create_per_visitor:
                return GuestRefused("visitor_limit", TOO_MANY_HERE, first + config.visitor_window_s - now, True)
            recent, first = conn.execute("SELECT COUNT(*), MIN(created_at) FROM pa_guest_creations WHERE created_at > ?",
                                         (now - 3600,)).fetchone()
            if recent >= config.create_per_hour:
                return GuestRefused("demo_busy", TOO_MANY, first + 3600 - now)
            alive, ends = conn.execute("SELECT COUNT(*), MIN(expires_at) FROM pa_guests WHERE expires_at > ?",
                                       (now,)).fetchone()
            if alive >= config.max_active:
                return GuestRefused("demo_full", FULL, min(ends - now, FULL_RECHECK_S))
            subject = secrets.token_hex(16)  # the server's own randomness: nothing from the request
            tenant = Tenant.from_claims(GUEST_ISSUER, subject)
            expires = now + config.ttl_s
            conn.execute("INSERT INTO pa_guests (tenant_id, subject, created_at, expires_at) VALUES (?, ?, ?, ?)",
                         (tenant.id, subject, now, expires))
            conn.execute("INSERT INTO pa_guest_creations (visitor, created_at) VALUES (?, ?)", (visitor, now))
        return subject, tenant, now, expires

    def expires_at(self, tenant_id: str) -> float | None:
        """When this guest ends, or None when they have ended (or never existed)."""
        self.ensure_schema()
        with closing(self.database.connect()) as conn:
            now = self._now(conn)
            row = conn.execute("SELECT expires_at FROM pa_guests WHERE tenant_id = ? AND expires_at > ?",
                               (tenant_id, now)).fetchone()
        return float(row[0]) if row is not None else None

    def end(self, tenant_id: str) -> None:
        """Expire a guest now (their account setup failed): the purge then removes whatever was written."""
        with self._tx() as conn:
            conn.execute("UPDATE pa_guests SET expires_at = ? WHERE tenant_id = ?", (self._now(conn), tenant_id))

    # --- the day's allowances ---

    def take(self, tenant_id: str, kind: str) -> bool:
        """Count one message, task or task run for this guest today, or False when the allowance is used up (or the
        guest has ended). Never more than the limit, whatever runs at once on whatever worker."""
        column, limit = COUNTERS[kind], self.config.limit(kind)
        with self._tx() as conn:
            now = self._now(conn)
            today = shared_state.utc_day(now)
            conn.execute("UPDATE pa_guests SET day = ?, messages = 0, tasks = 0, task_runs = 0, refunds = 0 "
                         "WHERE tenant_id = ? AND day <> ?", (today, tenant_id, today))
            row = conn.execute(f"UPDATE pa_guests SET {column} = {column} + 1 WHERE tenant_id = ? AND expires_at > ? "
                               f"AND {column} < ? RETURNING {column}", (tenant_id, now, limit)).fetchone()
        return row is not None

    def give_back(self, tenant_id: str, kind: str) -> None:
        """The request was refused before anything happened: it doesn't count."""
        column = COUNTERS[kind]
        with self._tx() as conn:
            conn.execute(f"UPDATE pa_guests SET {column} = {column} - 1 WHERE tenant_id = ? AND {column} > 0",
                         (tenant_id,))

    # --- removing expired guests ---

    def purge(self, erase: Callable[[str], None], limit: int = PURGE_BATCH) -> int:
        """Remove expired guests' data with `erase(tenant_id)`, then their registry rows. Returns how many were
        removed. Safe on every worker at once: each guest is claimed by one UPDATE first, and a failed removal is tried
        again when the claim lapses. A guest with a task or reply still holding a live lease or slot is left for later.
        On a database that never had a guest, it only looks, and creates nothing."""
        with closing(self.database.connect()) as conn:
            if not _table_exists(conn, "pa_guests"):
                return 0
        self.ensure_schema()
        with self._tx() as conn:  # creation records no limit needs any more
            conn.execute("DELETE FROM pa_guest_creations WHERE created_at <= ?", (self._now(conn) - 86400,))
        with closing(self.database.connect()) as conn:
            now = self._now(conn)
            due = [(r[0], r[1]) for r in conn.execute(
                "SELECT tenant_id, subject FROM pa_guests WHERE expires_at < ? AND purge_until < ? "
                "ORDER BY expires_at LIMIT ?", (now - GRACE_S, now, limit)).fetchall()]
        removed = 0
        for tenant_id, subject in due:
            if Tenant.from_claims(GUEST_ISSUER, subject).id != tenant_id:  # never delete what isn't a guest's
                log.error("guest removal skipped: a registry row doesn't match a guest identity")
                continue
            if not self._claim(tenant_id):
                continue
            try:
                if self._working(tenant_id):
                    self._release(tenant_id, BUSY_RETRY_S)
                    continue
                erase(tenant_id)
                with self._tx() as conn:
                    conn.execute("DELETE FROM pa_guests WHERE tenant_id = ? AND purge_holder = ?",
                                 (tenant_id, shared_state.WORKER_ID))
                removed += 1
            except Exception as exc:  # by type only; the claim lapses and a later sweep tries again
                log.warning("removing an expired guest failed: %s", type(exc).__name__)
        return removed

    def _claim(self, tenant_id: str) -> bool:
        with self._tx() as conn:
            now = self._now(conn)
            row = conn.execute("UPDATE pa_guests SET purge_holder = ?, purge_until = ? WHERE tenant_id = ? AND "
                               "purge_until < ? AND expires_at < ? RETURNING tenant_id",
                               (shared_state.WORKER_ID, now + CLAIM_S, tenant_id, now, now - GRACE_S)).fetchone()
        return row is not None

    def _release(self, tenant_id: str, retry_in: float) -> None:
        with self._tx() as conn:
            conn.execute("UPDATE pa_guests SET purge_until = ? WHERE tenant_id = ? AND purge_holder = ?",
                         (self._now(conn) + retry_in, tenant_id, shared_state.WORKER_ID))

    def _working(self, tenant_id: str) -> bool:
        """A task (pa_task_leases, W8c), a reply (pa_chat_runs, W8d) or a message being answered (pa_usage_running,
        G3.4, renewed while it runs) of this guest is live."""
        with closing(self.database.connect()) as conn:
            now = self._now(conn)
            checks = (("pa_task_leases", "SELECT 1 FROM pa_task_leases WHERE owner = ? AND lease_expires_at >= ?", now),
                      ("pa_chat_runs", "SELECT 1 FROM pa_chat_runs WHERE tenant_id = ? AND lease_expires_at >= ? AND "
                                       "status IN ('running', 'asking')", now),
                      ("pa_usage_running", "SELECT 1 FROM pa_usage_running WHERE user_id = ? AND renewed_at >= ?",
                       now - STALE_SLOT_S))
            for table, query, since in checks:
                if _table_exists(conn, table) and conn.execute(query, (tenant_id, since)).fetchone() is not None:
                    return True
        return False


def ends_at(seconds: float | None = None) -> str:
    moment = datetime.datetime.fromtimestamp(time.time() if seconds is None else seconds, datetime.timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


__all__ = ["ATTEMPT_WINDOW_S", "AttemptGate", "GRACE_S", "GUEST_ISSUER", "GUEST_NAME", "GuestConfig", "GuestError", "GuestLedger", "GuestRefused",
           "GuestSlots", "Guests", "MODE_ENV", "PROXIES_ENV", "SETTINGS", "ends_at", "is_guest", "load", "load_mode",
           "parse_proxies", "seed", "visitor_group", "visitor_id"]
