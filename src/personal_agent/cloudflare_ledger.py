"""G2.14.1: conservative Cloudflare Workers AI usage accounting (docs/cloudflare-track-b-plan-g213.md §13).

Two sources, each incomplete on its own:
- **the local ledger**: an append-only JSON-lines file of every Cloudflare inference request our own scripts made
  (smoke test, pre-flight, benchmark): model, time, reported tokens, neurons. Exact for our requests, blind to anything
  else on the account (the dashboard playground, another app).
- **Cloudflare's analytics** (GraphQL aiInferenceAdaptiveGroups.totalNeurons): sees every request on the account, but
  late, and sampled: readings lag and can go down again (2026-11-11: 2,047.6, then 2,154.8, then 2,047.6).

Today's usage is counted per (UTC hour, model): the larger of what our ledger recorded for that hour and model and the
highest analytics reading ever seen for it (every new peak is kept in the ledger, so a later lower reading never
lowers it). Both sources describe the same requests, so taking the larger never counts one of our requests twice;
analytics above the ledger is usage we did not make, and is counted. Then the remaining part of every unreleased
reservation is added, and the next batch must fit under the ceiling (8,000 neurons a day by default, below the
10,000 free).

A reservation is also a hard limit for the run that made it: before each request the run's recorded neurons, plus a
worst case for the requests still in flight and this one, must stay within it, or the request is held back unsent.

Nothing here retries, switches models, or ever rewrites or truncates the ledger. A line that can't be read stops
everything (the usage can't be established). No prompt, answer, key or account ID is ever written to the ledger.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import threading
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path

from filelock import FileLock

from personal_agent.config import PROJECT_ROOT

LEDGER_ENV = "CLOUDFLARE_USAGE_LEDGER"
DEFAULT_LEDGER = PROJECT_ROOT / "data" / "cloudflare-usage-ledger.jsonl"  # data/ is git-ignored
FREE_NEURONS_PER_DAY = 10_000
SAFETY_CEILING = 8_000
# Cloudflare pricing page (last updated 2026-10-20): neurons per million tokens (input, output).
NEURONS_PER_M = {"@cf/qwen/qwen3.8-27b": (40_909, 290_909), "@cf/openai/gpt-oss-120b": (31_818, 68_182)}
CHARS_PER_TOKEN = 3  # as budget.CHARS_PER_TOKEN: errs towards more tokens
TOOL_SPEC_TOKENS = 150  # per tool definition sent, for a request's worst case
UNREPORTED_OUTPUT_TOKENS = 2_048  # a request that reports no usage and had no max_tokens: assumed this long
LOCK_TIMEOUT_S = 30
SCHEMA = 1
# Planning estimates per benchmark turn (neurons), for the default reservation. Track A: the gateway's prompt plus all
# 600 output tokens. Track B: 2,500 input and 800 output tokens a turn (G1c.4 on Groq measured about 1,981 in and 121
# out; Cloudflare's Qwen wrote ~4.6x longer answers on Track A). The reservation is also a hard stop, so an estimate
# that is too low ends a run early (turns "not run"); it can never let the day pass the ceiling.
TURN_TOKENS = {"A": (400, 600), "B": (2_500, 800)}


class UsageUnavailable(Exception):
    """Usage can't be established reliably: nothing may be sent."""


def neurons(model: str, input_tokens: float, output_tokens: float) -> float:
    if model not in NEURONS_PER_M:
        raise UsageUnavailable(f"no neuron rate for model {model!r}")
    rate_in, rate_out = NEURONS_PER_M[model]
    return (max(0.0, input_tokens) * rate_in + max(0.0, output_tokens) * rate_out) / 1_000_000


# The largest single request a run may send without its usage being known: a Track B agent step with the app's tool
# definitions and its context (12,000 characters, 10 tools, no max_tokens), a Track A gateway message (3,000 characters,
# 600 tokens). A reservation is never smaller than 1.2 of these, so a run can always send its first request.
REQUEST_FLOOR = {"A": (3_000, 0, 600), "B": (12_000, 10, None)}


def batch_estimate(track: str, model: str, turns: int) -> float:
    inp, out = TURN_TOKENS[track]
    chars, tools, max_output = REQUEST_FLOOR[track]
    floor = 1.2 * worst_case(model, chars, tools, max_output)
    return round(max(turns * neurons(model, inp, out), floor), 1)


def worst_case(model: str, chars: int, tools: int = 0, max_output: int | None = None) -> float:
    """The most one request can cost when it reports no usage: its prompt at CHARS_PER_TOKEN, its tool definitions,
    and all of its output allowance."""
    return neurons(model, math.ceil(chars / CHARS_PER_TOKEN) + tools * TOOL_SPEC_TOKENS,
                   max_output or UNREPORTED_OUTPUT_TOKENS)


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _hour(ts: datetime.datetime) -> str:
    return ts.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:00:00Z")


def default_path(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get(LEDGER_ENV) or DEFAULT_LEDGER)


class Ledger:
    """The append-only usage ledger. One line per event: "request" (one inference request), "observation" (a new
    analytics peak for an hour and model), "reserve" and "release". Lines are only ever appended, under a file lock."""

    def __init__(self, path: Path | None = None, clock: Callable[[], datetime.datetime] = _utcnow):
        self.path = Path(path) if path is not None else default_path()
        self.clock = clock
        self.lock = FileLock(str(self.path) + ".lock", timeout=LOCK_TIMEOUT_S)
        self.created = False

    def append(self, entry: dict) -> dict:
        entry = {"v": SCHEMA, "ts": self.clock().isoformat(timespec="seconds"), **entry}
        line = json.dumps(entry, sort_keys=True)
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                self.created = True
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
        return entry

    def entries(self) -> list[dict]:
        with self.lock:
            if not self.path.exists():
                return []
            raw = self.path.read_text(encoding="utf-8")
        out = []
        for n, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                datetime.datetime.fromisoformat(entry["ts"])
                if entry.get("v") != SCHEMA or entry.get("kind") not in {"request", "observation", "reserve",
                                                                          "release"}:
                    raise ValueError("unknown entry")
            except (ValueError, KeyError, TypeError) as exc:
                raise UsageUnavailable(f"the usage ledger has an unreadable line {n} ({exc}); nothing is sent until "
                                       "it is checked by hand") from None
            out.append(entry)
        return out

    def record_request(self, model: str, input_tokens: int | None, output_tokens: int | None, *, source: str,
                       run_id: str | None = None, worst: float | None = None, rejected: bool = False) -> dict:
        """One request. With reported tokens: its neurons. Without (a timeout after sending, no usage in the
        response): the worst case, marked estimated. rejected: the provider refused it before running it (a 4xx such
        as a rejected token, an unknown model or a rate limit): 0 neurons."""
        measured = input_tokens is not None or output_tokens is not None
        if rejected:
            value = 0.0
        elif measured:
            value = neurons(model, input_tokens or 0, output_tokens or 0)
        else:
            value = worst if worst is not None else neurons(model, 0, UNREPORTED_OUTPUT_TOKENS)
        return self.append({"kind": "request", "model": model, "source": source, "run_id": run_id,
                            "input_tokens": input_tokens, "output_tokens": output_tokens,
                            "neurons": round(value, 3), "estimated": not measured and not rejected,
                            "rejected": rejected})


def account(entries: list[dict], today: datetime.date, analytics: dict[tuple[str, str], float] | None = None) -> dict:
    """Today's conservative usage. analytics: this reading, {(hour, model): neurons}; earlier peaks come from the
    ledger's observation entries."""
    day = str(today)
    ledger_hm: dict[tuple[str, str], float] = {}
    peak_hm: dict[tuple[str, str], float] = {}
    run_used: dict[str, float] = {}
    reserved: dict[str, float] = {}
    released: set[str] = set()
    for e in entries:
        kind = e["kind"]
        if kind == "request":
            key = (_hour(datetime.datetime.fromisoformat(e["ts"])), e["model"])
            if e["run_id"]:
                run_used[e["run_id"]] = run_used.get(e["run_id"], 0.0) + e["neurons"]
            if key[0].startswith(day):
                ledger_hm[key] = ledger_hm.get(key, 0.0) + e["neurons"]
        elif kind == "observation" and e["hour"].startswith(day):
            key = (e["hour"], e["model"])
            peak_hm[key] = max(peak_hm.get(key, 0.0), e["neurons"])
        elif kind == "reserve":
            reserved[e["run_id"]] = reserved.get(e["run_id"], 0.0) + e["neurons"]
        elif kind == "release":
            released.add(e["run_id"])
    for key, value in (analytics or {}).items():
        if key[0].startswith(day):
            peak_hm[key] = max(peak_hm.get(key, 0.0), value)
    keys = set(ledger_hm) | set(peak_hm)
    per_key = {f"{h} {m}": round(max(ledger_hm.get((h, m), 0.0), peak_hm.get((h, m), 0.0)), 3) for h, m in keys}
    # A reservation still open counts in full, less what its run has already recorded (that is in the hours above).
    open_reserved = {rid: round(max(0.0, value - run_used.get(rid, 0.0)), 3) for rid, value in reserved.items()
                     if rid not in released}
    used = sum(per_key.values())
    return {"date_utc": day, "used_neurons": round(used, 1),
            "ledger_neurons": round(sum(ledger_hm.values()), 1),
            "analytics_peak_neurons": round(sum(peak_hm.values()), 1),
            "by_hour_model": dict(sorted(per_key.items())), "open_reservations": open_reserved,
            "reserved_neurons": round(sum(open_reserved.values()), 1)}


# --- analytics ------------------------------------------------------------------------------------------------

API = "https://api.cloudflare.com/client/v4"
QUERY = """query($a: String!, $day: Date!) { viewer { accounts(filter: {accountTag: $a}) {
  aiInferenceAdaptiveGroups(limit: 1000, filter: {date: $day}) {
    sum { totalNeurons } dimensions { datetimeHour modelId } } } } }"""


def analytics_credentials(env: Mapping[str, str]) -> tuple[str | None, str | None, str]:
    account_id = (env.get("CLOUDFLARE_ACCOUNT_ID") or "").strip() or None
    analytics = (env.get("CLOUDFLARE_ANALYTICS_TOKEN") or "").strip()
    token = analytics or (env.get("CLOUDFLARE_API_TOKEN") or "").strip() or None
    return account_id, token, "CLOUDFLARE_ANALYTICS_TOKEN" if analytics else "CLOUDFLARE_API_TOKEN"


def fetch_analytics(env: Mapping[str, str], day: datetime.date, post=None) -> dict[tuple[str, str], float]:
    """{(hour, model): neurons} for that UTC day. Raises UsageUnavailable (never with a secret in it)."""
    account_id, token, _ = analytics_credentials(env)
    if not account_id or not token:
        raise UsageUnavailable("CLOUDFLARE_ACCOUNT_ID and an analytics token (CLOUDFLARE_ANALYTICS_TOKEN, or "
                               "CLOUDFLARE_API_TOKEN with 'Account Analytics: Read') must be set")
    hide = lambda text: str(text).replace(account_id, "[ACCOUNT]").replace(token, "[TOKEN]")[:300]  # noqa: E731
    if post is None:
        import httpx

        post = httpx.Client(timeout=20).post
    try:
        response = post(f"{API}/graphql", headers={"Authorization": f"Bearer {token}"},
                        json={"query": QUERY, "variables": {"a": account_id, "day": str(day)}})
        data = response.json()
    except Exception as exc:  # noqa: BLE001 - nothing is retried
        raise UsageUnavailable(hide(f"analytics unreachable: {type(exc).__name__}: {exc}")) from None
    if data.get("errors") or not data.get("data"):
        reason = "; ".join(hide(e.get("message", "")) for e in data.get("errors") or []) or "no data"
        if "authoriz" in reason.lower():
            reason += " (the token needs 'Account Analytics: Read')"
        raise UsageUnavailable(f"analytics: {reason}")
    accounts = data["data"]["viewer"]["accounts"]
    out: dict[tuple[str, str], float] = {}
    for group in accounts[0]["aiInferenceAdaptiveGroups"] if accounts else []:
        hour = group["dimensions"]["datetimeHour"]
        hour = _hour(datetime.datetime.fromisoformat(hour.replace("Z", "+00:00")))
        key = (hour, group["dimensions"]["modelId"])
        out[key] = out.get(key, 0.0) + float(group["sum"]["totalNeurons"] or 0.0)
    return out


# --- the gate ---------------------------------------------------------------------------------------------------

def gate(ledger: Ledger, fetch: Callable[[datetime.date], dict], next_neurons: float = 0.0, *,
         ceiling: int = SAFETY_CEILING, reserve_for: str | None = None) -> dict:
    """Whether a batch of next_neurons fits today, all under the ledger's lock (so two runs can't both take the same
    room). With reserve_for, a fitting batch's reservation is appended in the same step. "exit": 0 fits, 1 doesn't,
    3 usage can't be established. Nothing is sent from here except the read-only analytics query."""
    if not 0 < ceiling <= FREE_NEURONS_PER_DAY:
        raise ValueError(f"the ceiling must be 1-{FREE_NEURONS_PER_DAY}: never above the free allocation")
    report: dict = {"ceiling": ceiling, "free_allocation": FREE_NEURONS_PER_DAY, "next_batch": next_neurons,
                    "ledger": str(ledger.path)}
    try:
        with ledger.lock:
            today = ledger.clock().date()
            entries = ledger.entries()
            analytics = fetch(today)
            peaks = account(entries, today)["by_hour_model"]
            for (hour, model), value in sorted(analytics.items()):  # keep every new peak: a lower reading never wins
                value = round(value, 3)  # as stored: an unchanged reading is never written again
                if hour.startswith(str(today)) and value > peaks.get(f"{hour} {model}", 0.0):
                    ledger.append({"kind": "observation", "hour": hour, "model": model, "neurons": value})
            state = account(ledger.entries(), today, analytics)
            committed = state["used_neurons"] + state["reserved_neurons"]
            fits = committed + next_neurons <= ceiling
            report.update(state, committed_neurons=round(committed, 1),
                          remaining_under_ceiling=round(ceiling - committed, 1), fits=fits, exit=0 if fits else 1,
                          status="ok", ledger_created=ledger.created)
            if fits and reserve_for:
                ledger.append({"kind": "reserve", "run_id": reserve_for, "neurons": round(next_neurons, 3)})
                report["reserved_for"] = reserve_for
    except UsageUnavailable as exc:
        report.update(status="cannot_check", reason=str(exc), fits=False, exit=3)
    return report


def _rejected(exc: BaseException | None) -> bool:
    seen, cur = set(), exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        for status in (getattr(cur, "status_code", None), getattr(getattr(cur, "response", None), "status_code", None)):
            if isinstance(status, int) and 400 <= status < 500 and status != 408:
                return True
        cur = cur.__cause__ or cur.__context__
    return False


def new_run_id(source: str) -> str:
    return f"{source}-{_utcnow().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"


class RunAccount:
    """One run's accounting: every request it sends is recorded, and none may take it past its reservation.
    Thread-safe (agent steps may run in worker threads)."""

    def __init__(self, ledger: Ledger, model: str, run_id: str, reservation: float, source: str,
                 max_output: int | None = None):
        self.ledger, self.model, self.run_id, self.source = ledger, model, run_id, source
        self.reservation, self.max_output = reservation, max_output
        self.used = 0.0
        self.pending: list[float] = []  # worst cases of requests sent and not yet accounted
        self._lock = threading.Lock()

    def before_request(self, chars: int, tools: int = 0) -> str | None:
        """None when the request may go; else why it must not (it would pass the reservation)."""
        worst = worst_case(self.model, chars, tools, self.max_output)
        with self._lock:
            if self.used + sum(self.pending) + worst > self.reservation + 1e-9:
                return (f"the run's neuron reservation ({self.reservation:,.0f}) could be passed by this request "
                        f"(worst case {worst:,.0f})")
            self.pending.append(worst)
        return None

    def on_usage(self, input_tokens: int | None, output_tokens: int | None) -> None:
        if input_tokens is None and output_tokens is None:
            return  # nothing measured: the request stays pending and is recorded at its worst case later
        with self._lock:
            if self.pending:
                self.pending.pop(0)
            entry = self.ledger.record_request(self.model, input_tokens, output_tokens, source=self.source,
                                               run_id=self.run_id)
            self.used += entry["neurons"]

    def on_failure(self, exc: BaseException | None = None) -> None:
        """A request that failed without reporting usage. Refused by the provider before running (HTTP 4xx other
        than a request timeout): 0 neurons. Anything else (a timeout, a server error, no status): its worst case,
        because it may have run."""
        rejected = _rejected(exc)
        with self._lock:
            if self.pending:
                worst = self.pending.pop(0)
                self.ledger.record_request(self.model, None, None, source=self.source, run_id=self.run_id,
                                           worst=worst, rejected=rejected)
                self.used += 0.0 if rejected else worst

    def close(self) -> None:
        """Every request still unaccounted (no usage reported, abandoned) is recorded at its worst case; then the
        reservation is released. The ledger keeps everything."""
        with self._lock:
            while self.pending:
                worst = self.pending.pop(0)
                self.ledger.record_request(self.model, None, None, source=self.source, run_id=self.run_id,
                                           worst=worst)
                self.used += worst
            self.ledger.append({"kind": "release", "run_id": self.run_id, "used_neurons": round(self.used, 3)})
