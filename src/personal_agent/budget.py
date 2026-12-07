"""G0.3: one per-minute token budget for the hosted app, shared by every visitor on its server.

Groq's limits belong to the organisation, not to a visitor: on the free plan Qwen 3.8 27B allows 8,000 tokens per
minute for every key of the account together (2026-11-02 staging: three research calls sent 6,785 input tokens in
22 s and the fourth was refused with 429). A per-session counter cannot see the other visitors, so the budget is
one sliding 60-second window kept in a file under a lock, which every session and every process on the server's
disk reads and writes. It aims below Groq's limit (DEFAULT_TOKENS_PER_MINUTE) to leave room for estimation error
and for the account's other keys.

Each remote model call reserves its estimate first (prompt size plus its max_tokens allowance); a call that does not
fit is not sent and the visitor is told how long to wait. After the call the reservation is settled to the tokens
Groq reported and moved to the call's finish time. Groq's x-ratelimit-remaining-tokens header, when LiteLLM passes
it on, can make the budget stricter, never looser. A 429 releases the refused call's reservation and refuses every
call until Groq's retry-after (or a minute) has passed: Groq stays the final authority. Nothing is retried, nothing
waits for the budget, and nothing is sent to another model.

Agent runs (G0.3b). One agent turn is several calls: a call that picks a tool, then a call that answers with the
tool's result. Checked one call at a time, a turn whose first call fits can have its second refused after the tool
has already run (the hosted app's 14-tool turn reserved 3,874 tokens, settled at about 2,500, and its second call
asked for 3,945 more: 6,430 > 5,800, on an empty window, at every retry). With admission on, a run's first call also
holds room for its expected second call (run_hold), so a turn that cannot fit is refused before anything is sent or
done, and one that fits is not cut short by another visitor taking that room. The hold is replaced by the second
call's own reservation, or released when the run ends. A refusal later in a run says the rest was not sent.

What this is NOT: a durable, organisation-wide quota system. The file lives on the hosted server's own disk: it
survives a Streamlit rerun or process restart on that disk, but not a redeploy, reboot or sleep that wipes the disk,
and it is not shared with other hosts. It cannot see tokens spent by the account's other keys (local development
included) except through Groq's headers and 429s. A durable quota needs a shared store and is out of scope here.

Off unless enable() is called: the hosted app turns it on; the private app never does.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock

from personal_agent.diagnostics import duration_s, parse_rate_limit, rate_headers

DEFAULT_TOKENS_PER_MINUTE = 5_800  # Groq's 8,000 for Qwen, less room for estimates and the account's other keys
WINDOW_S = 60.0
CHARS_PER_TOKEN = 3  # conservative: Qwen's tokenizer averages nearer 4 characters per token on English text
DEFAULT_OUTPUT_ALLOWANCE = 600  # a call without max_tokens (the hosted app always sets it)
UNKNOWN_WAIT_S = 60.0  # after a 429 without retry-after
# The longest a 429 refuses every call. A daily limit can ask for hours: after this, one call finds out (and its 429
# refuses again), so a damaged or huge retry-after cannot stop the app for days.
MAX_HOLD_S = 15 * 60.0
LOCK_TIMEOUT_S = 5  # the only wait: another visitor's read or write of the file; after that the call is refused
# What a run's second call may add to its first call's prompt: the first call's own answer (a tool call) and the
# tool's result. Short tool results are a few hundred characters; a long one is caught when the second call reserves.
RUN_STEP_MARGIN = 300
SHORTER = "Try a shorter or more specific request."


class BudgetExhausted(Exception):
    """A model call was not sent because it does not fit the shared budget. wait_s: None when it never can.
    partial: an earlier call of the same agent run was sent, so the message must not say that nothing was."""

    def __init__(self, wait_s: float | None, reason: str = "full", partial: bool = False):
        self.wait_s, self.reason, self.partial = wait_s, reason, partial
        not_sent = "so the rest of this answer was not sent" if partial else "so nothing was sent"
        if reason == "unavailable":
            text = f"The hosted app could not check its shared model budget, {not_sent}. Try again shortly."
        elif wait_s is None:
            if partial:
                text = (f"That request became too large for the hosted app's per-minute model budget partway "
                        f"through, {not_sent}. {SHORTER}")
            else:
                text = f"That request is too large for the hosted app's per-minute model budget, {not_sent}. {SHORTER}"
        else:
            ran_out = "ran out partway through this answer" if partial else "is used up"
            text = (f"The hosted app's shared per-minute model budget {ran_out}, {not_sent}. "
                    f"Try again in about {max(1, math.ceil(wait_s))} s.")
        super().__init__(text)


@dataclass(frozen=True)
class Reservation:
    id: str
    tokens: int


def estimate_tokens(params: Mapping) -> int:
    """Tokens one call may count against the window: its messages and tool definitions at CHARS_PER_TOKEN, plus the
    output it may generate (max_tokens). Only lengths are read, never the text itself."""
    chars = 0
    for message in params.get("messages") or []:
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            chars += sum(len(part.get("text") or "") for part in content if isinstance(part, Mapping))
        if isinstance(message, Mapping) and message.get("tool_calls"):
            chars += len(json.dumps(message["tool_calls"], default=str))
    if params.get("tools"):
        chars += len(json.dumps(params["tools"], default=str))
    max_tokens = params.get("max_tokens")
    output = max_tokens if isinstance(max_tokens, int) and max_tokens > 0 else DEFAULT_OUTPUT_ALLOWANCE
    return math.ceil(chars / CHARS_PER_TOKEN) + output


class TokenBudget:
    """Tokens counted in the last window_s seconds, in a JSON file under a lock (shared by every session and every
    process on this disk).

    A call counts from when it is reserved until window_s after it finished (settle moves it to its finish time, when
    Groq counts it). A file that cannot be locked, read or written refuses the call (fail closed); a file whose
    contents make no sense is replaced by an empty window that refuses calls for one window_s, so a damaged file
    stops the app for a minute, not for good."""

    def __init__(self, path: Path, tokens_per_minute: int = DEFAULT_TOKENS_PER_MINUTE, window_s: float = WINDOW_S,
                 now: Callable[[], float] = time.time, primary_model: str | None = None, admission: bool = False):
        self.path, self.limit, self.window_s, self._now = Path(path), int(tokens_per_minute), window_s, now
        self.primary_model = primary_model
        self.admission = admission  # agent runs hold room for their second call (the hosted app turns it on)
        self._lock = FileLock(str(self.path) + ".lock", timeout=LOCK_TIMEOUT_S)

    def for_model(self, model: str | None) -> TokenBudget:
        """The window for one model. Groq counts each model's tokens per minute separately (the primary hit 429 while
        GPT-OSS had 7,862 of 8,000 left), so another model gets its own file beside this one, with the same limit.
        Without a primary_model, or for the primary, this window."""
        if not model or self.primary_model is None or model == self.primary_model:
            return self
        slug = re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")
        return TokenBudget(self.path.with_name(f"{self.path.stem}-{slug}{self.path.suffix}"), self.limit,
                           self.window_s, self._now, primary_model=model, admission=self.admission)

    def _read(self, now: float) -> dict:
        if not self.path.exists():
            return self._parse(None, now)
        return self._parse(self.path.read_text(encoding="utf-8"), now)  # an OSError here refuses the call (_state)

    @staticmethod
    def _dump(data: dict) -> str:
        return json.dumps(data)

    def _parse(self, text: str | None, now: float) -> dict:
        """The stored window (W8a: a file's or a database row's JSON) as of `now`: calls older than the window
        dropped; anything damaged is an empty window that refuses calls for one window."""
        empty = {"entries": [], "blocked_until": 0.0, "groq": None, "pool": []}
        if text is None:
            return empty
        try:
            data = json.loads(text)
            entries = []
            for i, t, n, finished in data["entries"]:
                t = min(float(t), now)  # a time in the future (clock moved back, or a damaged file) counts as now
                if now - t < self.window_s:
                    entries.append([str(i), t, max(0, int(n)), bool(finished)])
            blocked = min(float(data.get("blocked_until") or 0.0), now + MAX_HOLD_S)
            groq = data.get("groq")
            if groq is not None:
                groq = {"remaining": float(groq["remaining"]), "reset_at": min(float(groq["reset_at"]),
                                                                                  now + self.window_s),
                        "included": [str(i) for i in groq["included"]]}
                if groq["reset_at"] <= now:
                    groq = None
            kept = {e[0] for e in entries}  # the guest pool's own calls still in the window
            pool = [str(i) for i in data.get("pool") or [] if str(i) in kept]
            return {"entries": entries, "blocked_until": blocked, "groq": groq, "pool": pool}
        except (ValueError, TypeError, KeyError, AttributeError):
            return {**empty, "blocked_until": now + self.window_s}

    def _write(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(self._dump(data), encoding="utf-8")
        os.replace(tmp, self.path)

    @contextmanager
    def _state(self) -> Iterator[tuple[dict, float]]:
        try:
            with self._lock:
                now = self._now()
                data = self._read(now)
                try:
                    yield data, now
                finally:
                    self._write(data)  # also after a refusal: old calls pruned, a damaged file replaced
        except BudgetExhausted:
            raise
        except Exception as exc:  # locked too long, unreadable, disk full: refuse
            raise BudgetExhausted(None, "unavailable") from exc

    def _wait(self, data: dict, now: float, tokens: int) -> float | None:
        """Seconds until `tokens` fit (0: now), or None when they never can. Everybody's calls fill the window. A caller
        under a ceiling (set_ceiling: the guests) must also keep their pool's own calls within it, so the rest of the
        window is always left for everybody else. Counted apart, another person's calls made between a guest's two
        agent calls can't cut the turn short."""
        ceiling = _ceiling.get()
        if tokens > self.limit or (ceiling is not None and tokens > ceiling):
            return None
        wait = max(0.0, data["blocked_until"] - now)
        wait = max(wait, self._room_in(data["entries"], now, tokens, self.limit))
        if ceiling is not None:
            own = set(data.get("pool") or ())
            wait = max(wait, self._room_in([e for e in data["entries"] if e[0] in own], now, tokens, ceiling))
        groq = data["groq"]
        if groq is not None:  # Groq said how many tokens it had left; calls it had not seen yet come off that
            included = set(groq["included"])
            since = sum(e[2] for e in data["entries"] if e[0] not in included)
            if tokens > groq["remaining"] - since:
                wait = max(wait, groq["reset_at"] - now)
        return wait

    def _room_in(self, entries: list, now: float, tokens: int, limit: int) -> float:
        """Seconds until `tokens` more would fit `limit` among these entries."""
        wait, need = 0.0, sum(e[2] for e in entries) + tokens - limit
        # A call still running is counted from when it finishes (settle), so it leaves the window no sooner than
        # window_s from now: waiting for it from when it started would promise room too early.
        leaves = [((t if finished else max(t, now)) + self.window_s, n) for _i, t, n, finished in entries]
        for at, n in sorted(leaves):
            if need <= 0:
                break
            need -= n
            wait = max(wait, at - now)
        return wait

    def wait_s(self, tokens: int) -> float | None:
        """How long until a call of this size fits; 0.0 when it fits now."""
        with self._state() as (data, now):
            return self._wait(data, now, tokens)

    def reserve(self, tokens: int) -> Reservation:
        """Count a call before it is sent, or raise BudgetExhausted with the wait. Check and count happen under one
        lock, so concurrent calls cannot both take the last tokens."""
        return self.admit(tokens)[0]

    def admit(self, tokens: int, hold: int = 0, replaces: Reservation | None = None,
              partial: bool = False) -> tuple[Reservation, Reservation | None]:
        """reserve(), for a call of an agent run: `hold` more tokens are counted too (room for the run's next call,
        returned as a second reservation), and `replaces` (the hold an earlier call of the run left) is given back
        first. Check and count happen under one lock. Refused: nothing is counted (a replaced hold is still given
        back: the run is over); partial says an earlier call of the run was sent."""
        with self._state() as (data, now):
            if replaces is not None:
                data["entries"] = [e for e in data["entries"] if e[0] != replaces.id]
            wait = self._wait(data, now, tokens + hold)
            if wait is None or wait > 0:
                raise BudgetExhausted(wait, partial=partial)
            reservation = Reservation(uuid.uuid4().hex, tokens)
            data["entries"].append([reservation.id, now, tokens, False])
            held = Reservation(uuid.uuid4().hex, hold) if hold > 0 else None
            if held is not None:
                data["entries"].append([held.id, now, hold, False])
            if _ceiling.get() is not None:  # one of the guests' own, counted against their ceiling too
                data.setdefault("pool", []).extend([r.id for r in (reservation, held) if r is not None])
            return reservation, held

    def settle(self, reservation: Reservation, tokens: int | None) -> None:
        """The call finished: count it from now (Groq counts it when processed) with the tokens Groq reported, or with
        the estimate when Groq reported none."""
        with self._state() as (data, now):
            for entry in data["entries"]:
                if entry[0] == reservation.id:
                    entry[1], entry[3] = max(entry[1], now), True
                    if tokens is not None:
                        entry[2] = max(0, int(tokens))

    def release(self, reservation: Reservation) -> None:
        """Forget a call that Groq refused (a 429 costs no tokens)."""
        with self._state() as (data, _now):
            data["entries"] = [e for e in data["entries"] if e[0] != reservation.id]

    def rate_limited(self, retry_after_s: float | None) -> None:
        """Groq refused a call: refuse every call until its retry-after (UNKNOWN_WAIT_S when it gave none, at most
        MAX_HOLD_S). Nothing waits or is retried: calls in that time are refused at once, with the wait."""
        wait = retry_after_s if retry_after_s is not None and retry_after_s >= 0 else UNKNOWN_WAIT_S
        with self._state() as (data, now):
            data["blocked_until"] = max(data["blocked_until"], now + min(wait, MAX_HOLD_S))

    def groq_remaining(self, remaining: int, reset_s: float) -> None:
        """Groq's x-ratelimit-remaining-tokens and -reset-tokens after a call. Until the reset (at most window_s), a
        call larger than what Groq had left, less the calls reserved since, waits even if this window has room: the
        account's other keys (local development, other apps) spend the same tokens. Never loosens this window.
        `included`: the calls Groq's number already counts, the finished ones (guarded settles a call before it
        reads the headers). Calls still running, and calls reserved later, come off what Groq had left."""
        with self._state() as (data, now):
            data["groq"] = {"remaining": float(remaining), "reset_at": now + min(max(reset_s, 0.0), self.window_s),
                            "included": [e[0] for e in data["entries"] if e[3]]}

    def used(self) -> int:
        with self._state() as (data, _now):
            return sum(e[2] for e in data["entries"])


_active: TokenBudget | None = None
_enable_lock = threading.Lock()
_call: ContextVar[dict | None] = ContextVar("pa_budget_call", default=None)
_run: ContextVar[dict | None] = ContextVar("pa_budget_run", default=None)


def enable(token_budget: TokenBudget) -> TokenBudget:
    """Turn the budget on for this process (the hosted app), replacing any earlier one. The state is in the file, so
    a new object loses nothing. The hosted page calls this on every run, so the budget stays on after a code update
    reloads this module (demo/streamlit_app.py drops stale modules)."""
    global _active
    with _enable_lock:
        _active = token_budget
        return _active


def disable() -> None:
    global _active
    _active = None


def active() -> TokenBudget | None:
    return _active


def _retry_after(exc: BaseException) -> float | None:
    wait = duration_s(rate_headers(getattr(getattr(exc, "response", None), "headers", None)).get("retry-after"))
    return wait if wait is not None else parse_rate_limit(str(exc)).retry_after_s


def _groq_view(headers: Mapping[str, str]) -> tuple[int, float] | None:
    """(remaining tokens, seconds to reset) from Groq's headers, or None when either is missing or malformed."""
    remaining, reset = headers.get("x-ratelimit-remaining-tokens"), duration_s(headers.get("x-ratelimit-reset-tokens"))
    if remaining is None or reset is None or not remaining.isdigit():
        return None
    return int(remaining), reset


def _after_call(step: Callable[[], None]) -> None:
    """Bookkeeping after a call has happened. A budget file that fails here must not lose the answer Groq already
    gave, or hide its error: the estimate simply stays counted."""
    try:
        step()
    except BudgetExhausted:
        pass


# The most of the window the caller's pool may use (None: no pool). The guest demo's guests together get less than the
# window, so the rest is always left for signed-in people (usage_controls.enter sets it from the guests' pool).
_ceiling: ContextVar[int | None] = ContextVar("pa_budget_ceiling", default=None)


def set_ceiling(tokens: int):
    return _ceiling.set(int(tokens))


def reset_ceiling(token) -> None:
    _ceiling.reset(token)


def run_hold(tokens: int) -> int:
    """The room a run's first call holds for its second: the first call's prompt again (the second call resends it
    with the tool's result), plus RUN_STEP_MARGIN. The output allowance is already counted in the first call."""
    return max(0, tokens - DEFAULT_OUTPUT_ALLOWANCE) + RUN_STEP_MARGIN


@contextmanager
def run() -> Iterator[None]:
    """One agent run (a CrewAI turn: several calls). Inside it, guarded() knows which call of the run it is: with
    admission on, the first holds room for the second; a refusal after the first says the rest was not sent. A hold
    left at the end (the run stopped after one call) is released. Does nothing when the budget is off."""
    state = {"calls": 0, "hold": None, "budget": None}
    token = _run.set(state)
    try:
        yield
    finally:
        _run.reset(token)
        held, owner = state["hold"], state["budget"]
        if held is not None and owner is not None:
            _after_call(lambda: owner.release(held))


def _reserve(token_budget: TokenBudget, params: Mapping) -> Reservation:
    """This call's reservation, with the run's hold handled (see run())."""
    tokens = estimate_tokens(params)
    state = _run.get()
    if state is None:
        return token_budget.reserve(tokens)
    first = state["calls"] == 0
    state["calls"] += 1
    if not token_budget.admission:
        try:
            return token_budget.reserve(tokens)
        except BudgetExhausted as exc:
            raise BudgetExhausted(exc.wait_s, exc.reason, partial=not first) from None
    hold = run_hold(tokens) if first else 0
    replaces, state["hold"] = state["hold"], None
    reservation, state["hold"] = token_budget.admit(tokens, hold, replaces, partial=not first)
    state["budget"] = token_budget
    return reservation


@contextmanager
def guarded(params: Mapping) -> Iterator[None]:
    """Reserve one call's tokens before it is sent (raises BudgetExhausted when it does not fit: nothing is sent);
    after a successful call settle them to Groq's reported usage and note Groq's remaining tokens; on a 429 release
    them and refuse every call until Groq's retry-after. Never retries and never waits. Does nothing when off.
    Inside run(), the call is one step of an agent run (see run())."""
    token_budget = _active
    if token_budget is None:
        yield
        return
    token_budget = token_budget.for_model(params.get("model"))  # each Groq model has its own per-minute budget
    reservation = _reserve(token_budget, params)
    call = {"usage": None, "headers": {}}
    token = _call.set(call)
    try:
        yield
    except BaseException as exc:
        if getattr(exc, "status_code", None) == 429:
            _after_call(lambda: token_budget.release(reservation))
            _after_call(lambda: token_budget.rate_limited(_retry_after(exc)))
        raise  # any other failure keeps the estimate: the call may have been processed
    else:
        _after_call(lambda: token_budget.settle(reservation, call["usage"]))
        view = _groq_view(call["headers"])
        if view is not None:
            _after_call(lambda: token_budget.groq_remaining(*view))
    finally:
        _call.reset(token)


def note_usage(usage) -> None:
    """The tokens Groq reported for the call being guarded (prompt plus completion)."""
    call = _call.get()
    if call is None or usage is None:
        return
    get = usage.get if isinstance(usage, Mapping) else (lambda name: getattr(usage, name, None))
    prompt, completion = get("prompt_tokens"), get("completion_tokens")
    if isinstance(prompt, int) and isinstance(completion, int):
        call["usage"] = prompt + completion


def note_response(response) -> None:
    """Groq's rate-limit headers for the call being guarded, from a LiteLLM response or stream (LiteLLM 1.106 gives
    them for streams only). Missing or malformed values are ignored: the window alone then decides."""
    call = _call.get()
    if call is None:
        return
    hidden = getattr(response, "_hidden_params", None) or {}
    call["headers"].update(rate_headers(hidden.get("additional_headers") or hidden.get("headers")))
