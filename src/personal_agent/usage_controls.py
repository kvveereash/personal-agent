"""G3.4: per-person usage and cost limits for the hosted app (docs/g3-usage-controls.md).

Every remote model call a signed-in person causes is checked here BEFORE it is sent, against:

- **their own daily limits** (UserLimits): model requests, input tokens, output tokens and estimated cost per UTC day,
  requests running at once, and the longest answer one call may ask for;
- **the shared limits** (ProviderLimits, UsagePolicy.daily_cost_usd): each provider's requests, tokens and requests at
  once for everybody together (plus Cloudflare's neurons), and the app's estimated spending per day;
- then, unchanged and inside this check, **the G0.3 per-minute token window** (budget.guarded).

A call that doesn't fit is refused with a clear message (UsageRefused) and nothing is sent. Nothing is retried, nothing
waits, and nothing is ever sent to another model or provider instead.

Fairness: one person can't use up the shared allowance. UsagePolicy refuses (when the settings load) any setting in
which one person's daily allowance is more than `user_share` of a shared one, or their requests at once are not fewer
than the provider's. So at least 1 / user_share people always fit.

How a call is counted (UsageLedger, shared by every process through the database): the call's estimate is reserved
first (prompt size, plus its max_tokens allowance, priced with Price), in one locked transaction that checks every
limit. After the call the reservation is settled to the tokens the provider reported. A call the provider never
processed (refused by G0.3, a 4xx such as 429) is released. A call that failed or timed out after being sent keeps its
estimate: it may have been processed. A person's process that dies mid-call leaves its estimate counted (never less).

What is recorded per call (TenantStore.record_usage, in that person's own rows, deleted with their account): time,
provider, model, input and output tokens, estimated cost and outcome. Numbers only: never a prompt, an answer, a key.

Off unless a scope is active: the hosted app opens one per message (active()); the private app never does.
"""

from __future__ import annotations

import datetime
import math
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from personal_agent import db
from personal_agent.budget import DEFAULT_OUTPUT_ALLOWANCE, estimate_tokens, reset_ceiling, set_ceiling

LOCK = "personal_agent:usage"  # every usage write runs under this one lock (short transactions)
# W8e: the process answering a message renews its running-request slot every SLOT_RENEW_S; a slot not renewed for
# STALE_SLOT_S was left by a process that stopped (killed, crashed, redeployed) and is dropped, so that person's next
# message is taken within about two minutes instead of the 15 an unrenewed slot used to need. The slots live in
# pa_usage_running (renewed_at DOUBLE PRECISION): G3.4's pa_usage_active kept its time as REAL, which PostgreSQL stores
# as a 4-byte float, rounding a timestamp by about a minute either way. pa_usage_active stays as it was, unused.
STALE_SLOT_S = 120
SLOT_RENEW_S = 30
# Cloudflare Workers AI bills neurons; the price per 1,000 neurons above the free allocation. Check the current pricing
# page before relying on it (the neuron rates themselves are in cloudflare_ledger.NEURONS_PER_M).
CLOUDFLARE_USD_PER_1000_NEURONS = 0.011

# --- refusals (codes are content-free and go in the decision record) ---

QUOTA, SHARE_BUSY, CAPACITY, PROVIDER_BUSY, BUDGET, MODEL_UNAVAILABLE, OUTPUT_TOO_LARGE, UNVERIFIED = (
    "quota", "busy", "provider_capacity", "provider_busy", "budget", "model_unavailable", "output_too_large",
    "unavailable")
CODES = (QUOTA, SHARE_BUSY, CAPACITY, PROVIDER_BUSY, BUDGET, MODEL_UNAVAILABLE, OUTPUT_TOO_LARGE, UNVERIFIED)
# Refusals that pass by themselves: something is running, or the limits couldn't be read just then. A daily limit is
# not one of them.
TEMPORARY = frozenset({SHARE_BUSY, PROVIDER_BUSY, UNVERIFIED})
NOT_SENT, REST_NOT_SENT = "Nothing was sent", "The rest of this answer was not sent"
NO_SWITCH = "No other model was used instead."
MESSAGES = {
    QUOTA: "You've reached your daily limit for {what}. It resets at midnight UTC. {sent}.",
    SHARE_BUSY: "You already have {what} running. Wait for it to finish, then try again. {sent}.",
    CAPACITY: "Today's shared capacity for this model ({what}) is used up. Please try again tomorrow. {sent}. "
              + NO_SWITCH,
    PROVIDER_BUSY: "The model is busy with other people's requests right now. Try again in a moment. {sent}. "
                   + NO_SWITCH,
    BUDGET: "The app has reached its spending budget for today. Please try again tomorrow. {sent}. " + NO_SWITCH,
    MODEL_UNAVAILABLE: "This model isn't available here: {what}. {sent}. " + NO_SWITCH,
    OUTPUT_TOO_LARGE: "That request asks for a longer answer ({what}) than your limit allows. {sent}.",
    UNVERIFIED: "Your usage can't be checked right now, so the request was stopped. Try again shortly. {sent}.",
}


class UsageConfigError(ValueError):
    """Usage settings that are not safe (e.g. one person could use the whole shared allowance)."""


class UsageRefused(Exception):
    """A model call, or a whole message, refused before anything was sent. code: one of CODES. partial: an earlier
    call of the same message was already sent, so the message must not say that nothing was."""

    def __init__(self, code: str, what: str = "", partial: bool = False):
        self.code, self.what, self.partial = code, what, partial
        super().__init__(MESSAGES[code].format(what=what, sent=REST_NOT_SENT if partial else NOT_SENT))


# --- limits and prices ---

@dataclass(frozen=True)
class UserLimits:
    """One person's allowance per UTC day (and at any moment). The defaults fit the hosted app's shared defaults
    (demo/config.py): input plus output is a quarter of its 160,000 shared tokens, split about 85/15 like real chat
    traffic, and the daily cost sits just above what those tokens can cost at Groq's price ($0.051), so the token
    limits run out first and the cost limit is a backstop (docs/g3-usage-controls.md §6)."""
    daily_requests: int = 150  # model calls (one agent turn is usually two)
    daily_input_tokens: int = 34_000
    daily_output_tokens: int = 6_000
    daily_cost_usd: float = 0.06
    max_concurrent: int = 1  # messages being answered at once (several tabs count together)
    max_output_tokens: int = 600  # the longest answer one call may ask for (max_tokens)

    def __post_init__(self):
        for name in ("daily_requests", "daily_input_tokens", "daily_output_tokens", "max_concurrent",
                     "max_output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise UsageConfigError(f"{name} must be a whole number of at least 1")
        if not _positive(self.daily_cost_usd):
            raise UsageConfigError("daily_cost_usd must be a number above 0")


@dataclass(frozen=True)
class ProviderLimits:
    """What everybody together may use of one provider per UTC day, and at once."""
    daily_requests: int
    daily_tokens: int  # input plus output
    max_concurrent: int
    daily_neurons: float | None = None  # Cloudflare only: the shared neuron ceiling

    def __post_init__(self):
        for name in ("daily_requests", "daily_tokens", "max_concurrent"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise UsageConfigError(f"provider {name} must be a whole number of at least 1")
        if self.daily_neurons is not None and not _positive(self.daily_neurons):
            raise UsageConfigError("provider daily_neurons must be a number above 0")


@dataclass(frozen=True)
class PoolLimits:
    """What a group of people together may use of the shared allowances: per UTC day, requests being answered at once,
    and how far they may fill the per-minute token window. The guest demo's guests are one pool, so what the pool
    can't reach is always left for signed-in people."""
    name: str
    daily_requests: int
    daily_tokens: int  # input plus output
    daily_cost_usd: float
    max_concurrent: int
    tokens_per_minute: int | None = None

    def __post_init__(self):
        if not self.name or not self.name.isalpha():
            raise UsageConfigError("a pool needs a plain name")
        for name in ("daily_requests", "daily_tokens", "max_concurrent"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise UsageConfigError(f"pool {name} must be a whole number of at least 1")
        if not _positive(self.daily_cost_usd):
            raise UsageConfigError("pool daily_cost_usd must be a number above 0")
        if self.tokens_per_minute is not None and self.tokens_per_minute < 1:
            raise UsageConfigError("pool tokens_per_minute must be at least 1")


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens. An estimate for limits, not a bill."""
    input_per_m: float
    output_per_m: float

    def __post_init__(self):
        for value in (self.input_per_m, self.output_per_m):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or math.isnan(value):
                raise UsageConfigError("a price is a number of at least 0 (US dollars per million tokens)")

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_m + output_tokens * self.output_per_m) / 1_000_000


def cloudflare_prices() -> dict[tuple[str, str], Price]:
    """Cloudflare's models priced from their neuron rates (cloudflare_ledger.NEURONS_PER_M)."""
    from personal_agent.cloudflare_ledger import NEURONS_PER_M

    usd = CLOUDFLARE_USD_PER_1000_NEURONS / 1000
    return {("cloudflare", model): Price(rate_in * usd, rate_out * usd)
            for model, (rate_in, rate_out) in NEURONS_PER_M.items()}


@dataclass(frozen=True)
class UsagePolicy:
    user: UserLimits
    providers: Mapping[str, ProviderLimits]  # by provider ("groq", "cloudflare", ...): only these may be used
    prices: Mapping[tuple[str, str], Price]  # by (provider, model): a model without a price is refused
    daily_cost_usd: float  # the app's estimated spending per UTC day, everybody together
    user_share: float = 0.25  # the most of any shared daily allowance one person's own allowance may be
    pool: PoolLimits | None = None  # also limited together with others (the guest demo's guests)

    def __post_init__(self):
        if isinstance(self.user_share, bool) or not isinstance(self.user_share, (int, float)) \
                or not 0 < self.user_share <= 0.5:
            raise UsageConfigError("user_share must be above 0 and at most 0.5")
        if not _positive(self.daily_cost_usd):
            raise UsageConfigError("the daily cost budget must be a number above 0")
        if not self.providers:
            raise UsageConfigError("at least one provider needs shared limits")
        share, user = self.user_share, self.user
        if user.daily_cost_usd > share * self.daily_cost_usd:
            raise UsageConfigError(f"one person's daily cost ({user.daily_cost_usd}) may be at most {share:g} of the "
                                   f"app's ({self.daily_cost_usd})")
        for name, limits in self.providers.items():
            if user.daily_requests > share * limits.daily_requests:
                raise UsageConfigError(f"one person's daily requests may be at most {share:g} of {name}'s")
            if user.daily_input_tokens + user.daily_output_tokens > share * limits.daily_tokens:
                raise UsageConfigError(f"one person's daily tokens may be at most {share:g} of {name}'s")
            if user.max_concurrent >= limits.max_concurrent:
                raise UsageConfigError(f"one person's requests at once must be fewer than {name}'s")
            if name == "cloudflare" and limits.daily_neurons is None:
                raise UsageConfigError("Cloudflare needs a shared daily neuron ceiling")
        pool = self.pool
        if pool is not None and (user.daily_requests > pool.daily_requests
                                 or user.daily_input_tokens + user.daily_output_tokens > pool.daily_tokens
                                 or user.daily_cost_usd > pool.daily_cost_usd):
            raise UsageConfigError("one person's own allowance is larger than their whole pool's")


def _positive(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and value > 0 and not math.isnan(value) \
        and not math.isinf(value)


def provider_of(model: str) -> tuple[str, str]:
    """(provider, model) from a LiteLLM model string: "groq/qwen/qwen3.8-27b" -> ("groq", "qwen/qwen3.8-27b");
    Cloudflare's "openai/@cf/..." -> ("cloudflare", "@cf/...")."""
    model = model if isinstance(model, str) else ""
    if model.startswith("openai/@cf/"):
        return "cloudflare", model[len("openai/"):]
    rest = model[len("openai/"):]
    if model.startswith("openai/") and ":" in rest and not rest.startswith("ft:"):  # Ollama's "name:tag" ids
        return "ollama", rest  # reached through the OpenAI-compatible endpoint (demo/config.ollama_provider)
    provider, _, name = model.partition("/")
    return (provider, name) if name else ("unknown", model or "unknown")


@dataclass(frozen=True)
class Estimate:
    input_tokens: int
    output_tokens: int
    cost_usd: float
    neurons: float


def estimate(params: Mapping, provider: str, model: str, price: Price, output_cap: int) -> Estimate:
    """A call's worst case before it is sent: its prompt (budget.estimate_tokens' count, lengths only) and all of its
    max_tokens (output_cap when it sets none)."""
    max_tokens = params.get("max_tokens")
    asked = max_tokens if isinstance(max_tokens, int) and max_tokens > 0 else None
    input_tokens = estimate_tokens(params) - (asked if asked is not None else DEFAULT_OUTPUT_ALLOWANCE)
    output_tokens = asked if asked is not None else output_cap
    return Estimate(input_tokens, output_tokens, price.cost(input_tokens, output_tokens),
                    _neurons(provider, model, input_tokens, output_tokens))


def _neurons(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    if provider != "cloudflare":
        return 0.0
    from personal_agent.cloudflare_ledger import neurons

    return neurons(model, input_tokens, output_tokens)


# --- the shared ledger ---

SCHEMA = (
    # Running totals per UTC day. scope "user" (key: tenant id), "provider" (key: provider name), "app" (key "app").
    "CREATE TABLE IF NOT EXISTS pa_usage_totals (day TEXT NOT NULL, scope TEXT NOT NULL, key TEXT NOT NULL, "
    "requests INTEGER NOT NULL DEFAULT 0, input_tokens INTEGER NOT NULL DEFAULT 0, "
    "output_tokens INTEGER NOT NULL DEFAULT 0, cost_usd REAL NOT NULL DEFAULT 0, neurons REAL NOT NULL DEFAULT 0, "
    "PRIMARY KEY (day, scope, key))",
    # Messages being answered right now: one row each, with the person and the provider.
    "CREATE TABLE IF NOT EXISTS pa_usage_active (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, provider TEXT NOT NULL, "
    "started REAL NOT NULL)",
    # W8e: messages being answered right now, one row each, renewed by the process answering it (its last renewal in
    # full precision); replaces pa_usage_active, which is no longer written
    "CREATE TABLE IF NOT EXISTS pa_usage_running (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, provider TEXT NOT NULL, "
    "renewed_at DOUBLE PRECISION NOT NULL)",
)
COLUMNS = ("requests", "input_tokens", "output_tokens", "cost_usd", "neurons")
SQLITE_WAIT_S = 30  # how long a ledger write waits for the SQLite file before refusing (UsageLedger._connect)


@dataclass(frozen=True)
class Totals:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    neurons: float = 0.0


@dataclass
class Ticket:
    """One admitted call: what was reserved, so it can be settled or released."""
    day: str
    user_id: str
    provider: str
    reserved: Estimate
    pool: str | None = None

    def counted_under(self) -> list[tuple[str, str]]:
        return _counted_under(self.user_id, self.provider, self.pool)


def _counted_under(user_id: str, provider: str, pool: str | None) -> list[tuple[str, str]]:
    """The pa_usage_totals rows one call counts in: the person, the provider, the app and their pool."""
    rows = [("user", user_id), ("provider", provider), ("app", "app")]
    return rows + ([("pool", pool)] if pool else [])


POOLED = "pool:"  # a pool's own running slot rows carry this in place of the provider
CODE_ONLY = "code:"  # before the provider on a code-only message's row: the person's own turn, no one else's slot


PRECISE_TOTALS = (("cost_usd_dp", "cost_usd"), ("neurons_dp", "neurons"))


def _add_precise_totals(conn: db.Connection) -> None:
    """W8: full-precision copies of pa_usage_totals' cost_usd and neurons. Those are REAL, which PostgreSQL stores as a
    4-byte float (about 7 significant digits), so a day's running cost drifted by a share of each small call. Additive
    and safe: two nullable DOUBLE PRECISION columns are added (nothing rewritten, no row changed; on PostgreSQL a
    metadata-only change). A row's copy starts from its old value the first time this code adds to it (COALESCE), and
    the old columns are still written, so code from before this change reads what it always did. Readers here use the
    copy when it is set. Idempotent; runs under the schema lock."""
    if conn.dialect == "sqlite":
        have = {r[1] for r in conn.execute("PRAGMA table_info(pa_usage_totals)").fetchall()}
        for column, _old in PRECISE_TOTALS:
            if column not in have:
                conn.execute(f"ALTER TABLE pa_usage_totals ADD COLUMN {column} DOUBLE PRECISION")
        return
    for column, _old in PRECISE_TOTALS:
        conn.execute(f"ALTER TABLE pa_usage_totals ADD COLUMN IF NOT EXISTS {column} DOUBLE PRECISION")


class UsageLedger:
    """The usage totals and running requests of everybody, in a database every process shares (the hosted app's
    database: PostgreSQL, or a SQLite file on one machine). Any database failure refuses (UNVERIFIED): fail closed."""

    def __init__(self, database: db.Database, clock: Callable[[], float] | None = None):
        # W8a: no clock given, the time (and so the UTC day and the stale-slot cut-off) is the database's own on
        # PostgreSQL, so every worker and host agrees; SQLite (one machine) uses this process's clock
        self.database, self._clock = database, clock
        self._ready = False
        self._ready_lock = threading.Lock()
        self.stale_s, self.renew_s = STALE_SLOT_S, SLOT_RENEW_S
        self._held: set[str] = set()  # this process's running-request slots, renewed by _heartbeat
        self._held_lock = threading.Lock()
        self._beat: threading.Thread | None = None

    # plumbing

    def _connect(self) -> db.Connection:
        conn = self.database.connect()
        if conn.dialect == "sqlite":
            # One file, one writer at a time: wait for a turn as long as the people's store does (sql_store.py). With
            # the default 5 s, writers queued behind each other under load gave up, so a limit was answered as
            # "unavailable", and a slot that couldn't be released then read as "busy" (2026-11-30).
            conn.raw.execute(f"PRAGMA busy_timeout = {SQLITE_WAIT_S * 1000}")
        return conn

    @contextmanager
    def _tx(self) -> Iterator[db.Connection]:
        self._ensure_schema()
        try:
            with closing(self._connect()) as conn:
                conn.begin_write(LOCK)
                try:
                    yield conn
                except BaseException:
                    conn.rollback()
                    raise
                conn.commit()
        except UsageRefused:
            raise
        except (db.DatabaseError, *self.database.errors) as exc:
            raise UsageRefused(UNVERIFIED) from exc

    def _ensure_schema(self) -> None:
        with self._ready_lock:
            if self._ready:
                return
            for attempt in range(db.SCHEMA_RETRIES):
                try:
                    with closing(self._connect()) as conn:
                        # a transaction-scoped lock as the transaction's first statement: COMMIT or ROLLBACK releases
                        # it, so a transaction-mode pooler can't leave it held (G3.6); "already exists" means another
                        # process created the tables a moment earlier: roll back and try again
                        conn.begin_write(LOCK + ":schema")
                        try:
                            for statement in SCHEMA:
                                conn.execute(statement)
                            _add_precise_totals(conn)
                            conn.commit()
                        except BaseException:
                            conn.rollback()
                            raise
                    break
                except (db.DatabaseError, *self.database.errors) as exc:
                    if db.already_exists(exc) and attempt < db.SCHEMA_RETRIES - 1:
                        continue
                    raise UsageRefused(UNVERIFIED) from exc
            self._ready = True

    def clock(self) -> float:
        """Now, by the injected clock, else by the database's (a short read)."""
        if self._clock is not None:
            return self._clock()
        with closing(self.database.connect()) as conn:
            return self._now(conn)

    def _now(self, conn: db.Connection) -> float:
        if self._clock is not None:
            return self._clock()
        from personal_agent.shared_state import database_now
        return database_now(conn)

    def _day(self, conn: db.Connection) -> str:
        return datetime.datetime.fromtimestamp(self._now(conn), datetime.timezone.utc).date().isoformat()

    def day(self) -> str:
        return datetime.datetime.fromtimestamp(self.clock(), datetime.timezone.utc).date().isoformat()

    @staticmethod
    def _totals(conn: db.Connection, day: str, scope: str, key: str) -> Totals:
        row = conn.execute("SELECT requests, input_tokens, output_tokens, COALESCE(cost_usd_dp, cost_usd), "
                           "COALESCE(neurons_dp, neurons) FROM pa_usage_totals WHERE day = ? AND scope = ? AND key = ?",
                           (day, scope, key)).fetchone()
        return Totals(*row) if row else Totals()

    @staticmethod
    def _add(conn: db.Connection, day: str, scope: str, key: str, requests: int, est: Estimate,
             sign: int = 1) -> None:
        conn.execute("INSERT INTO pa_usage_totals (day, scope, key) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                     (day, scope, key))
        conn.execute("UPDATE pa_usage_totals SET requests = MAX(requests + ?, 0), "
                     "input_tokens = MAX(input_tokens + ?, 0), output_tokens = MAX(output_tokens + ?, 0), "
                     "cost_usd = MAX(cost_usd + ?, 0), neurons = MAX(neurons + ?, 0), "
                     "cost_usd_dp = MAX(COALESCE(cost_usd_dp, cost_usd) + ?, 0), "
                     "neurons_dp = MAX(COALESCE(neurons_dp, neurons) + ?, 0) "
                     "WHERE day = ? AND scope = ? AND key = ?" if conn.dialect == "sqlite" else
                     "UPDATE pa_usage_totals SET requests = GREATEST(requests + ?, 0), "
                     "input_tokens = GREATEST(input_tokens + ?, 0), output_tokens = GREATEST(output_tokens + ?, 0), "
                     "cost_usd = GREATEST(cost_usd + ?, 0), neurons = GREATEST(neurons + ?, 0), "
                     "cost_usd_dp = GREATEST(COALESCE(cost_usd_dp, cost_usd) + ?, 0), "
                     "neurons_dp = GREATEST(COALESCE(neurons_dp, neurons) + ?, 0) "
                     "WHERE day = ? AND scope = ? AND key = ?",
                     (sign * requests, sign * est.input_tokens, sign * est.output_tokens, sign * est.cost_usd,
                      sign * est.neurons, sign * est.cost_usd, sign * est.neurons, day, scope, key))

    # running requests (per message)

    def acquire(self, user_id: str, provider: str, policy: UsagePolicy, model: bool = True) -> str:
        """A slot for one message, or UsageRefused: SHARE_BUSY (this person's limit), PROVIDER_BUSY (everybody's).
        model=False (a message code answers, with no model call): the person's own slot only, so it still never runs
        beside another of their messages or a task's model call, and takes none of the provider's or the pool's."""
        limits = policy.providers.get(provider)
        if limits is None:
            raise UsageRefused(MODEL_UNAVAILABLE, f"no shared limits are set for {provider}")
        slot = uuid.uuid4().hex
        with self._tx() as conn:
            now = self._now(conn)
            conn.execute("DELETE FROM pa_usage_running WHERE renewed_at < ?", (now - self.stale_s,))
            mine = conn.execute("SELECT COUNT(*) FROM pa_usage_running WHERE user_id = ? AND provider NOT LIKE ?",
                                (user_id, POOLED + "%")).fetchone()[0]
            if mine >= policy.user.max_concurrent:
                raise UsageRefused(SHARE_BUSY, "a request" if policy.user.max_concurrent == 1
                                   else f"{policy.user.max_concurrent} requests")
            if model:
                theirs = conn.execute("SELECT COUNT(*) FROM pa_usage_running WHERE provider = ?",
                                      (provider,)).fetchone()[0]
                if theirs >= limits.max_concurrent:
                    raise UsageRefused(PROVIDER_BUSY)
            ids = [(slot, provider if model else CODE_ONLY + provider)]
            if model and policy.pool is not None:  # one of the pool's slots too, so its people never occupy them all
                pooled = POOLED + policy.pool.name
                if conn.execute("SELECT COUNT(*) FROM pa_usage_running WHERE provider = ?",
                                (pooled,)).fetchone()[0] >= policy.pool.max_concurrent:
                    raise UsageRefused(PROVIDER_BUSY)
                ids.append((slot + ":pool", pooled))
            for row_id, name in ids:
                conn.execute("INSERT INTO pa_usage_running (id, user_id, provider, renewed_at) VALUES (?, ?, ?, ?)",
                             (row_id, user_id, name, now))
        with self._held_lock:
            self._held.update(row_id for row_id, _name in ids)
            if self._beat is None:
                self._beat = threading.Thread(target=self._heartbeat, name="pa-usage-slots", daemon=True)
                self._beat.start()
        return slot

    def release_slot(self, slot: str) -> None:
        with self._held_lock:
            self._held.discard(slot)  # no longer renewed, even if the delete below fails (it then lapses)
            self._held.discard(slot + ":pool")
        with self._tx() as conn:
            conn.execute("DELETE FROM pa_usage_running WHERE id IN (?, ?)", (slot, slot + ":pool"))

    def _heartbeat(self) -> None:
        """While this process holds slots: renew them every renew_s. Ends when none are held. A renewal that fails
        is not retried early: the slot then lapses after stale_s (it frees, it never blocks for long)."""
        stop = threading.Event()
        while not stop.wait(self.renew_s):
            with self._held_lock:
                held = list(self._held)
                if not held:
                    self._beat = None
                    return
            try:
                with self._tx() as conn:
                    now = self._now(conn)
                    for slot in held:
                        conn.execute("UPDATE pa_usage_running SET renewed_at = ? WHERE id = ?", (now, slot))
            except Exception:
                pass

    # calls

    def check_open(self, user_id: str, provider: str, policy: UsagePolicy) -> None:
        """Before a message starts: refuse at once when a limit is already used up, so no tool runs and nothing is
        sent for a message that can't be answered. The calls are still checked one by one."""
        with self._tx() as conn:
            self._check(conn, self._day(conn), user_id, provider, policy, Estimate(0, 0, 0.0, 0.0), requests=1)

    def admit(self, user_id: str, provider: str, policy: UsagePolicy, est: Estimate) -> Ticket:
        """Check every limit for this call and reserve its estimate, in one locked transaction; or UsageRefused."""
        with self._tx() as conn:
            day = self._day(conn)
            self._check(conn, day, user_id, provider, policy, est, requests=1)
            pool = policy.pool.name if policy.pool is not None else None
            for scope, key in _counted_under(user_id, provider, pool):
                self._add(conn, day, scope, key, 1, est)
        return Ticket(day, user_id, provider, est, pool)

    def _check(self, conn, day: str, user_id: str, provider: str, policy: UsagePolicy, est: Estimate,
               requests: int) -> None:
        user, limits = policy.user, policy.providers[provider]
        mine = self._totals(conn, day, "user", user_id)
        for used, extra, limit, what in (
                (mine.requests, requests, user.daily_requests, "model requests"),
                (mine.input_tokens, est.input_tokens, user.daily_input_tokens, "input tokens"),
                (mine.output_tokens, est.output_tokens, user.daily_output_tokens, "output tokens"),
                (mine.cost_usd, est.cost_usd, user.daily_cost_usd, "estimated cost")):
            if used + extra > limit or (extra == 0 and used >= limit):
                raise UsageRefused(QUOTA, what)
        shared = self._totals(conn, day, "provider", provider)
        if shared.requests + requests > limits.daily_requests:
            raise UsageRefused(CAPACITY, "requests")
        tokens = est.input_tokens + est.output_tokens
        if shared.input_tokens + shared.output_tokens + tokens > limits.daily_tokens \
                or (tokens == 0 and shared.input_tokens + shared.output_tokens >= limits.daily_tokens):
            raise UsageRefused(CAPACITY, "tokens")
        if limits.daily_neurons is not None and (shared.neurons + est.neurons > limits.daily_neurons
                                                 or shared.neurons >= limits.daily_neurons):
            raise UsageRefused(CAPACITY, "neurons")
        app = self._totals(conn, day, "app", "app")
        if app.cost_usd + est.cost_usd > policy.daily_cost_usd or app.cost_usd >= policy.daily_cost_usd:
            raise UsageRefused(BUDGET)
        pool = policy.pool
        if pool is not None:  # everybody in the pool together, in the same locked transaction
            used = self._totals(conn, day, "pool", pool.name)
            if used.requests + requests > pool.daily_requests:
                raise UsageRefused(CAPACITY, "the demo's requests")
            pooled = used.input_tokens + used.output_tokens
            if pooled + tokens > pool.daily_tokens or (tokens == 0 and pooled >= pool.daily_tokens):
                raise UsageRefused(CAPACITY, "the demo's tokens")
            if used.cost_usd + est.cost_usd > pool.daily_cost_usd or used.cost_usd >= pool.daily_cost_usd:
                raise UsageRefused(CAPACITY, "the demo's spending")

    def settle(self, ticket: Ticket, actual: Estimate | None) -> Estimate:
        """After a call that was sent: replace the reservation by what the provider reported. None (nothing
        reported, a failure or timeout after sending): the estimate stays counted. Returns what is now counted."""
        if actual is None:
            return ticket.reserved
        r = ticket.reserved
        delta = Estimate(actual.input_tokens - r.input_tokens, actual.output_tokens - r.output_tokens,
                         actual.cost_usd - r.cost_usd, actual.neurons - r.neurons)
        with self._tx() as conn:
            for scope, key in ticket.counted_under():
                self._add(conn, ticket.day, scope, key, 0, delta)
        return actual

    def release(self, ticket: Ticket) -> None:
        """A call that was never processed (refused before sending, or by the provider): its reservation goes."""
        with self._tx() as conn:
            for scope, key in ticket.counted_under():
                self._add(conn, ticket.day, scope, key, 1, ticket.reserved, sign=-1)

    # reading and forgetting

    def today(self, user_id: str) -> Totals:
        """This person's totals today (for their usage view)."""
        with self._tx() as conn:
            return self._totals(conn, self._day(conn), "user", user_id)

    def provider_today(self, provider: str) -> Totals:
        """Everybody's totals today for one provider (an operator's view; no person in it)."""
        with self._tx() as conn:
            return self._totals(conn, self._day(conn), "provider", provider)

    def forget_user(self, user_id: str) -> None:
        """Account deletion: this person's totals and running requests. The shared totals keep their numbers."""
        with self._tx() as conn:
            conn.execute("DELETE FROM pa_usage_totals WHERE scope = 'user' AND key = ?", (user_id,))
            conn.execute("DELETE FROM pa_usage_active WHERE user_id = ?", (user_id,))  # rows from before W8e
            conn.execute("DELETE FROM pa_usage_running WHERE user_id = ?", (user_id,))

    def prune(self, keep_days: int = 35) -> None:
        with self._tx() as conn:
            cutoff = (datetime.date.fromisoformat(self._day(conn)) - datetime.timedelta(days=keep_days)).isoformat()
            conn.execute("DELETE FROM pa_usage_totals WHERE day < ?", (cutoff,))


# --- one person's scope, and the guard around every call ---

Recorder = Callable[[str, str, int, int, float, str], object]  # TenantStore.record_usage


@dataclass
class UsageScope:
    """A signed-in person's usage: their verified tenant id, the shared ledger and policy, and where each call is
    recorded (their TenantStore.record_usage)."""
    user_id: str
    provider: str  # the provider this app answers with (the hosted app has one)
    ledger: UsageLedger
    policy: UsagePolicy
    record: Recorder | None = None

    def today(self) -> Totals:
        return self.ledger.today(self.user_id)


@dataclass
class _Message:
    scope: UsageScope
    calls: int = 0
    model: bool = True  # False: a code-only message, which holds no model slot, so no model call may be sent in it
    sent: int = 0  # calls that reached the model, or may have
    held_back: bool = False  # a call was refused for a reason that passes by itself (TEMPORARY, the minute's budget)


@dataclass
class _Call:
    input_tokens: int | None = None
    output_tokens: int | None = None


_message: ContextVar[_Message | None] = ContextVar("pa_usage_message", default=None)
_call: ContextVar[_Call | None] = ContextVar("pa_usage_call", default=None)


def current() -> UsageScope | None:
    state = _message.get()
    return state.scope if state is not None else None


def enter(scope: UsageScope, model: bool = True) -> Callable[[], None]:
    """Open a message's scope (see active()); returns the function that closes it, which must run in the same
    thread. Raises UsageRefused when the message can't start: nothing is held then. model=False: a message code
    answers (UsageLedger.acquire). It takes the person's own turn, and the model's daily allowances (requests, tokens,
    cost) don't apply to it, because guarded() refuses any model call inside it; message limits are the caller's."""
    slot = scope.ledger.acquire(scope.user_id, scope.provider, scope.policy, model=model)
    try:
        if model:
            scope.ledger.check_open(scope.user_id, scope.provider, scope.policy)
    except BaseException:
        _quietly(lambda: scope.ledger.release_slot(slot))
        raise
    token = _message.set(_Message(scope, model=model))
    pool = scope.policy.pool
    ceiling = set_ceiling(pool.tokens_per_minute) if pool is not None and pool.tokens_per_minute else None

    def close() -> None:
        if ceiling is not None:
            reset_ceiling(ceiling)
        _message.reset(token)
        _quietly(lambda: scope.ledger.release_slot(slot))  # not released: it lapses after STALE_SLOT_S unrenewed
    return close


@contextmanager
def active(scope: UsageScope | None) -> Iterator[None]:
    """One message: holds a running-request slot (this person's and the provider's), refuses at once when a daily
    limit is already used up, and makes every model call inside it pass guarded(). None: nothing (no person)."""
    if scope is None:
        yield
        return
    close = enter(scope)
    try:
        yield
    finally:
        close()


def _quietly(step: Callable[[], None]) -> None:
    try:
        step()
    except Exception:
        pass


def _record(scope: UsageScope, provider: str, model: str, counted: Estimate, outcome: str) -> None:
    """The per-call record, numbers only. A record that can't be written must not lose an answer the provider already
    gave: the ledger has counted the call either way."""
    if scope.record is None:
        return
    _quietly(lambda: scope.record(provider, model[:100] or "unknown", max(0, int(counted.input_tokens)),
                                  max(0, int(counted.output_tokens)), round(max(0.0, counted.cost_usd), 8), outcome))


def held_back() -> bool:
    """True when the current message's model call was refused for a reason that passes by itself (something else was
    running, the shared per-minute budget was full) and no call of the message reached the model."""
    state = _message.get()
    return state is not None and state.held_back and state.sent == 0


def _passing(exc: BaseException) -> bool:
    """Our own refusal of a call that will work later: the per-minute budget is full or couldn't be read
    (budget.BudgetExhausted). Not one that is too large for it, which would be refused again."""
    return (type(exc).__name__ == "BudgetExhausted" and not getattr(exc, "partial", False)
            and (getattr(exc, "wait_s", None) is not None or getattr(exc, "reason", "") == "unavailable"))


def _generated(cur: BaseException) -> bool:
    """A 4xx answer for a call the model had already generated text for: Groq's 400 tool_use_failed, whose error
    carries the model's "failed_generation" (2 of 7 agent turns in the 2026-11-13 live check,
    docs/agent-live-check.md). The same detection as the message the person reads (failures.provider_error_code)."""
    from personal_agent.failures import TOOL_USE_FAILED, provider_error_code

    return provider_error_code(cur) == TOOL_USE_FAILED


def _not_processed(exc: BaseException) -> bool:
    """The provider certainly did not process the call: our own refusal, or its 4xx answer (429 included). Not a
    tool_use_failed: the model generated that answer, so its estimate stays counted (as after a timeout)."""
    cur, seen = exc, set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ in {"BudgetExhausted", "UsageRefused"}:
            return True
        status = getattr(cur, "status_code", None)
        if isinstance(status, int) and 400 <= status < 500:
            return not _generated(cur)
        cur = cur.__cause__ or cur.__context__
    return False


def _outcome(exc: BaseException) -> str:
    cur, seen = exc, set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__
        if name in {"BudgetExhausted", "UsageRefused"}:
            return "budget"
        if _generated(cur):
            return "failed"  # processed, then refused: counted, unlike a refusal
        status = getattr(cur, "status_code", None)
        if name == "RateLimitError" or (isinstance(status, int) and 400 <= status < 500):
            return "refused"  # the provider refused it (429 included)
        if "Timeout" in name or "timed out" in str(cur).lower():
            return "timeout"
        cur = cur.__cause__ or cur.__context__
    return "failed"


@contextmanager
def guarded(params: Mapping) -> Iterator[None]:
    """Before one remote model call is sent: check this person's limits, the shared limits and the price, and
    reserve the call's estimate (UsageRefused when it doesn't fit: nothing is sent). After it: settle to the
    reported tokens and record the call. Does nothing outside a person's scope (the private app, tests)."""
    state = _message.get()
    if state is None:
        yield
        return
    scope = state.scope
    provider, model = provider_of(params.get("model"))
    partial = state.calls > 0
    try:
        if not state.model:  # a code-only message holds no model slot: nothing is sent
            raise UsageRefused(PROVIDER_BUSY, partial=partial)
        if provider not in scope.policy.providers:
            raise UsageRefused(MODEL_UNAVAILABLE, f"no shared limits are set for {provider}", partial)
        price = scope.policy.prices.get((provider, model))
        if price is None:
            raise UsageRefused(MODEL_UNAVAILABLE, "no price is set for it, so its cost can't be checked", partial)
        max_tokens = params.get("max_tokens")
        if isinstance(max_tokens, int) and max_tokens > scope.policy.user.max_output_tokens:
            raise UsageRefused(OUTPUT_TOO_LARGE, f"{max_tokens} tokens; the limit is "
                                                 f"{scope.policy.user.max_output_tokens}", partial)
        est = estimate(params, provider, model, price, scope.policy.user.max_output_tokens)
        try:
            ticket = scope.ledger.admit(scope.user_id, provider, scope.policy, est)
        except UsageRefused as exc:
            raise UsageRefused(exc.code, exc.what, partial) from None
    except UsageRefused as exc:
        if state.model and exc.code in TEMPORARY:
            state.held_back = True
        _record(scope, provider, model, Estimate(0, 0, 0.0, 0.0), "budget")
        raise
    state.calls += 1
    call = _Call()
    token = _call.set(call)
    try:
        yield
    except BaseException as exc:
        if _not_processed(exc):
            if _passing(exc):
                state.held_back = True
            _quietly(lambda: scope.ledger.release(ticket))
            _record(scope, provider, model, Estimate(0, 0, 0.0, 0.0), _outcome(exc))
        else:  # sent and failed or timed out: it may have been processed, so its estimate stays counted
            state.sent += 1
            _record(scope, provider, model, est, _outcome(exc))
        raise
    else:
        state.sent += 1
        actual = None
        if call.input_tokens is not None and call.output_tokens is not None:
            actual = Estimate(call.input_tokens, call.output_tokens, price.cost(call.input_tokens, call.output_tokens),
                              _neurons(provider, model, call.input_tokens, call.output_tokens))
        counted = est
        try:
            counted = scope.ledger.settle(ticket, actual)
        except UsageRefused:
            pass  # the ledger couldn't be updated: the reserved estimate stays counted, and the answer is kept
        _record(scope, provider, model, counted, "ok")
    finally:
        _call.reset(token)


def note_usage(usage) -> None:
    """The tokens the provider reported for the call being guarded (prompt and completion, kept apart)."""
    call = _call.get()
    if call is None or usage is None:
        return
    get = usage.get if isinstance(usage, Mapping) else (lambda name: getattr(usage, name, None))
    prompt, completion = get("prompt_tokens"), get("completion_tokens")
    if isinstance(prompt, int) and isinstance(completion, int) and not isinstance(prompt, bool) \
            and not isinstance(completion, bool) and prompt >= 0 and completion >= 0:
        call.input_tokens, call.output_tokens = prompt, completion


__all__ = ["CODES", "Estimate", "PoolLimits", "Price", "ProviderLimits", "Totals", "UsageConfigError", "UsageLedger",
           "UsagePolicy", "UsageRefused", "UsageScope", "UserLimits", "active", "cloudflare_prices", "current",
           "enter", "estimate", "guarded", "note_usage", "provider_of"]
