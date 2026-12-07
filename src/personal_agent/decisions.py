"""Decision records (G1b.6): one structured line per message saying how Personal Agent handled it, and nothing of
what was said (docs/g1b6-decision-records-plan.md).

A record is built only from values code already owns: capability ids and names from the registry, route step
names, fixed reason codes, enum members, counts and durations. No field takes text from the person, a page, a tool
argument, a model or an exception message: validate() blanks any value that is not on its list or pattern before a
record is written. Recording never gets in the way of a reply: every Recorder method and DecisionLog.write catch
every error, and a failed write loses the record, never the answer.

Where it is written: <workspace>/logs/decisions.jsonl, next to timings.jsonl (the hosted app's workspace is the
visitor's own folder, deleted with it). Rotated at MAX_DECISIONS_BYTES to at most KEEP_DECISION_FILES files, and
files older than DECISION_RETENTION_DAYS are removed. PA_DECISIONS=off turns recording off.

G1b.6a records the capability, step, route, execution type, reason, outcome, failure kind and latency. G1b.6b.1
adds the model and provider, the tools that ran (by name and count: the model's calls and code's own), the web
search and page-read counts, which stores changed, each confirmation and how it ended, the answer-check codes, and
the time spent in tools and waiting for the person. G1b.6b.2 adds the tokens each model stage reported: from the
CrewAI model object's own counters (agent, research crew), the remote stream's last chunk (llm.py, beside the
budget's own note) and the cloud request's result. A stage that reported nothing is never estimated: "partial" or
"not_reported" say so.

G1c.2 adds an optional "selection" section: the advisory model recommendation (model_selection.py), computed after
the reply from codes and configured model ids only. It never changes which model runs.

G0.3d adds a "context" section on the hosted app's agent route: how many recent exchanges and matching saved facts
were read and how many were sent (bounded_context.py), the turn's token estimate as budget.py works it out, and
whether the message was refused because the exchange it refers back to could not be sent. Counts only, never text.

Imports only the standard library and the data-only registry and failure kinds, so it has no side effect on import
and no import cycle.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from functools import wraps
from pathlib import Path

from personal_agent import model_selection
from personal_agent.capabilities import REGISTRY, Execution
from personal_agent.failures import FailureKind
from personal_agent.model_profiles import PROFILE_VERSION

SCHEMA_VERSION = 1
DECISIONS_FILE = Path("logs") / "decisions.jsonl"
MAX_DECISIONS_BYTES = 1_000_000
KEEP_DECISION_FILES = 3  # decisions.jsonl, decisions.1.jsonl, decisions.2.jsonl
DECISION_RETENTION_DAYS = 30
SWITCH_ENV = "PA_DECISIONS"
OFF_WORDS = {"off", "0", "false", "no"}


class Outcome(StrEnum):
    SUCCESS = "success"  # an answer, help or a command's reply
    PARTIAL = "partial"  # an error after something was done or part of the answer was shown
    FAILURE = "failure"  # an error with nothing done and nothing shown
    CANCELLED = "cancelled"  # Ctrl-C, or the person declined sending to the cloud
    REFUSED = "refused"  # a rule declined the message before any work


class Status(StrEnum):
    MEASURED = "measured"
    NOT_REPORTED = "not_reported"  # the provider gave nothing
    NOT_APPLICABLE = "not_applicable"  # nothing of this kind can have happened
    UNAVAILABLE = "unavailable"  # not recorded (yet): never a guess
    PARTIAL = "partial"  # some calls reported, some did not


APPS = frozenset({"private", "hosted"})
ENTRIES = frozenset({"chat", "cloud", "backup"})
ROUTES = frozenset({"none", "code", "calc", "chat", "research", "plan", "agent", "cloud"})
NO_MODEL_ROUTES = frozenset({"none", "code", "calc"})  # ChatSession._route stays here unless a model is called
EXECUTIONS = frozenset({e.value for e in Execution} | {"none"})

# Why a capability was chosen, or why the message was refused. Fixed strings only.
REASONS = frozenset({
    "step_matched",  # a route step's matcher took it
    "fallback_agent",  # no step matched: the agent
    "plan_offer_answer",  # yes / no right after a plan offer
    "command_matched",  # help or a command
    "research_search_off", "verify_no_topic", "verify_off", "verify_search_off",  # fixed replies, no model
    "cloud_sent", "backup_sent",  # the gateway passed and the person approved
    "cloud_kept_local", "cloud_not_approved", "cloud_off", "backup_off", "backup_text_only", "cloud_key_missing",
    "refused_too_long",
    # G1b.6c: the hosted app's limits, before any model (demo/session.py DemoChatSession._limited_reply)
    "refused_personal_data", "refused_session_quota", "refused_busy", "refused_limit_unverified",
    "refused_daily_budget",
    # G3.4: a signed-in person's usage limits or the shared ones, before the message starts (usage_controls.py)
    "refused_usage_quota", "refused_usage_busy", "refused_usage_provider_capacity",
    "refused_usage_provider_busy", "refused_usage_budget", "refused_usage_model_unavailable",
    "refused_usage_output_too_large", "refused_usage_unavailable",
})
# The cloud path's reasons that end before anything is sent: no model, no tokens, no answer checks.
UNSENT_CLOUD = frozenset({"cloud_kept_local", "cloud_not_approved", "cloud_off", "backup_off", "backup_text_only",
                          "cloud_key_missing"})
FAILURE_KINDS = frozenset({k.value for k in FailureKind} | {"local_error"})
# G1b.6c: why the hosted app's token budget refused a model call (budget.BudgetExhausted, read by its attributes):
# full for now (a wait is given), too large ever to fit (no wait), or the budget could not be read.
FAILURE_DETAILS = frozenset({"token_budget_full", "token_budget_too_large", "token_budget_unavailable",
                             # G3.4: which usage limit refused a call (usage_controls.UsageRefused.code)
                             "usage_quota", "usage_busy", "usage_provider_capacity", "usage_provider_busy",
                             "usage_budget", "usage_model_unavailable", "usage_output_too_large",
                             "usage_unavailable"})

CAPABILITIES = {c.id: c for c in REGISTRY}
COMMAND_CAPABILITIES = {c.key: c.id for c in REGISTRY if "command" in c.request_types}  # "memory backup" -> id
STEP_CAPABILITIES: dict[str, list[str]] = {}
for _cap in REGISTRY:
    if _cap.route_step is not None:
        STEP_CAPABILITIES.setdefault(_cap.route_step, []).append(_cap.id)
STEPS = frozenset(STEP_CAPABILITIES)
TOOL_NAMES = frozenset(c.key for c in REGISTRY if c.execution == Execution.TOOL)
NOTE_ACTIONS = {"create": "notes.save", "missing_name": "notes.save", "missing_content": "notes.save",
                "read": "notes.read", "list": "notes.list"}
# What the answer checks and shaping did to a model's answer (G1a, research.py, action_claims.py). Codes only: the
# correction sentences and any memory id in them are never recorded.
CHECK_CODES = frozenset({
    "phishing_replaced", "fact_conflict_warning", "unknown_todos_flagged",  # answer_checks.check_answer
    "extra_structure_dropped", "sentences_trimmed",  # the fast chat route's shaping
    "plan_replaced", "plan_notes_added",  # the planner's checks
    "links_unverified", "quotes_flagged",  # research.finalize_answer's markers
    "unsearched_sources_flagged", "unbacked_claim_flagged", "unbacked_action_flagged",  # action_claims, todo_commands
    "reply_from_verified_data",  # verified_reply: a local model's data reply written from the stores
    "unsupported_terms_noted", "coverage_noted",  # research run by code
    # G0.3e: the answer against add_todo's and create_note's own results (action_claims.check_action_results)
    "action_claim_replaced", "action_result_noted", "action_rejection_noted",
    # G1c.3a: the allergy guard (allergy_guard.py)
    "allergy_conflict_replaced", "allergy_conflict_removed", "allergy_unverified_noted",
    "allergy_offer_withheld", "allergy_restatement_corrected", "allergy_safety_unverified",
    "allergy_saved_title_noted", "allergy_safety_claim_removed", "allergy_user_content_noted",
    "allergy_fallback_replaced",
    # G1c.3b.7: a dish whose ingredients vary, not suggested in answer to a request for food
    "allergy_unverified_withheld",
    # G1c.3b.7 release restriction: a request to choose or approve food, with an allergy known, got the fixed statement
    "allergy_recommendation_restricted",
})
STORES = ("todos", "notes", "memory")
CONFIRM_RESULTS = ("approved", "declined", "timed_out", "interrupted")
CONFIRM_NOTES = frozenset({"timed_out", "interrupted"})
# What a confirmation was for: the tool that asked, or the capability (a command, the cloud approval).
SUBJECTS = TOOL_NAMES | frozenset(CAPABILITIES)
MAX_COUNT = 10_000
MAX_TOKENS = 100_000_000

_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_CLASS_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,79}$")
_AT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)$")
_STAGE = re.compile(r"^[a-z_]{1,20}$")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,99}$")  # a provider or model name from configuration
FIELDS = ("v", "id", "session", "at", "app", "entry", "capability", "capability_name", "step", "route",
          "execution", "reason", "model", "tools", "confirmation", "outcome", "failure", "checks", "latency_ms",
          "tokens", "selection", "context")
GROUPS = ("model", "tools", "confirmation", "checks", "tokens", "selection", "context")
MAX_SELECTION_MODELS = 8


def causes(exc: BaseException):
    """exc and the exceptions behind it (cause, then context), each once."""
    seen, cur = set(), exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def budget_refusal(exc: BaseException):
    """The token budget's refusal behind exc (by class name, as failures.classify finds it), or None."""
    return next((c for c in causes(exc) if type(c).__name__ in {"BudgetExhausted", "UsageRefused"}), None)


def budget_detail(refusal) -> str:
    """Which refusal it was, as a code: from its reason and wait only, never its text."""
    if type(refusal).__name__ == "UsageRefused":  # G3.4: the usage limit's code
        return f"usage_{getattr(refusal, 'code', 'unavailable')}"
    if getattr(refusal, "reason", None) == "unavailable":
        return "token_budget_unavailable"
    return "token_budget_too_large" if getattr(refusal, "wait_s", None) is None else "token_budget_full"


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(SWITCH_ENV, "")).strip().lower() not in OFF_WORDS


def _safe(method):
    """A recorder method that never raises: recording must not get in the way of a reply."""
    @wraps(method)
    def safe(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except Exception:
            return None
    return safe


def _status_only(status: Status) -> dict:
    return {"status": status.value}


# --- what code outside the session tells the current message's record, per thread ---
# A confirm implementation that knows more than yes/no (the web worker's wait timed out, the command line's input
# ended) says so here just before it returns False; ChatSession's confirm wrapper reads it in the same thread.
# Tools that code runs itself (not the model) report to the sink the session sets for its own thread.
_local = threading.local()


def note_confirmation(outcome: str) -> None:
    """Called by a confirm implementation: "timed_out" or "interrupted". Never raises."""
    try:
        if outcome in CONFIRM_NOTES:
            _local.confirmation = outcome
    except Exception:
        pass


def reset_confirmation_note() -> None:
    try:
        _local.confirmation = None
    except Exception:
        pass


def take_confirmation_note() -> str | None:
    try:
        outcome, _local.confirmation = getattr(_local, "confirmation", None), None
        return outcome if outcome in CONFIRM_NOTES else None
    except Exception:
        return None


class code_tools:
    """While open, tools run by code in this thread (no on_run of their own) report to watch(name), a context
    manager or None. Restores the previous sink on exit."""

    def __init__(self, watch: Callable[[str], object] | None):
        self.watch, self.previous = watch, None

    def __enter__(self):
        self.previous = getattr(_local, "code_sink", None)
        _local.code_sink = self.watch
        return self

    def __exit__(self, *exc) -> bool:
        _local.code_sink = self.previous
        return False


def begin_usage():
    """Open this thread's usage sink for one model stage; returns what end_usage needs. Never raises."""
    try:
        previous = getattr(_local, "usage", None)
        _local.usage = {"prompt": 0, "completion": 0, "calls": 0}
        return previous
    except Exception:
        return None


def end_usage(previous) -> dict:
    """Close the sink: what was noted in it, and the sink before it restored."""
    try:
        collected = getattr(_local, "usage", None) or {"prompt": 0, "completion": 0, "calls": 0}
        _local.usage = previous
        return collected
    except Exception:
        return {"prompt": 0, "completion": 0, "calls": 0}


def _whole(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_TOKENS else None


def note_usage_counts(prompt, completion) -> None:
    """One model call's reported tokens, into this thread's open sink (none open: dropped). Never raises."""
    try:
        sink = getattr(_local, "usage", None)
        prompt, completion = _whole(prompt), _whole(completion)
        if sink is None or (prompt is None and completion is None):
            return
        sink["prompt"] += prompt or 0
        sink["completion"] += completion or 0
        sink["calls"] += 1
    except Exception:
        pass


def note_usage(usage) -> None:
    """A provider's usage (an object or a dict; Ollama's names too), as note_usage_counts. None: nothing."""
    try:
        if usage is None:
            return
        get = usage.get if isinstance(usage, dict) else (lambda name: getattr(usage, name, None))
        prompt = get("prompt_tokens")
        completion = get("completion_tokens")
        note_usage_counts(prompt if prompt is not None else get("prompt_eval_count"),
                          completion if completion is not None else get("eval_count"))
    except Exception:
        pass


def counters_delta(before, after) -> tuple[int, int, int]:
    """Prompt, completion and reported calls between two snapshots of a CrewAI model object's counters."""
    def diff(name):
        a, b = getattr(after, name, None), getattr(before, name, None)
        return max(0, a - b) if _whole(a) is not None and _whole(b) is not None else 0
    return diff("prompt_tokens"), diff("completion_tokens"), diff("successful_requests")


def code_tool_watch(name: str):
    """The current thread's sink for a tool code runs itself: a context manager, or None. Never raises."""
    try:
        sink = getattr(_local, "code_sink", None)
        return sink(name) if sink is not None else None
    except Exception:
        return None


class _ToolWatch:
    """One tool run, counted when it starts and timed until it ends. Never raises; never swallows the tool's own
    exception."""

    def __init__(self, recorder: "Recorder", name: str, by_code: bool):
        self.recorder, self.name, self.by_code, self.started = recorder, name, by_code, None

    def __enter__(self):
        try:
            self.started = time.monotonic()
            self.recorder._tool_started(self.name, self.by_code)
        except Exception:
            pass
        return self

    def __exit__(self, *exc) -> bool:
        try:
            self.recorder._tool_finished(time.monotonic() - self.started if self.started is not None else 0.0)
        except Exception:
            pass
        return False


class Recorder:
    """What one message did, filled in as it is handled. finish() returns the record as a validated dict."""

    def __init__(self, session_id: str, app: str, entry: str):
        self.id = uuid.uuid4().hex
        self.session_id = session_id
        self.app, self.entry = app, entry
        self.at = datetime.now().astimezone().isoformat(timespec="seconds")
        self._started = time.monotonic()
        self.capability_id: str | None = {"cloud": "cloud.send", "backup": "backup.send"}.get(entry)
        self.step_name: str | None = None
        self.reason_code: str | None = None
        self.outcome_kind: Outcome | None = None
        self.failure_info: dict | None = None
        self.partial_work = False
        self.refused_in_reply = False  # a rule refused the message after its route was chosen (the token budget)
        self.stages: dict[str, float] = {}
        self._lock = threading.Lock()  # tools may run on CrewAI's own threads
        self._subjects = threading.local()  # the tool running in this thread, for its confirmations
        self.model_info: dict | None = None
        self.tool_calls: dict[str, int] = {}
        self.offered_tools: list[str] = []  # G0.3c: the tools the model was offered, by name
        self.code_calls: dict[str, int] = {}
        self.web = {"searches": 0, "fetches": 0}
        self.stores_changed: list[str] | None = None
        self.confirm_counts = dict.fromkeys(("requested",) + CONFIRM_RESULTS, 0)
        self.confirm_subjects: dict[str, dict[str, int]] = {}
        self.checks_ran = False
        self.check_codes: list[str] = []
        self.in_tools = self.in_confirm = 0.0
        self.tokens = {"prompt": 0, "completion": 0, "calls": 0}
        self.stages_reported = self.stages_unreported = 0
        self.selection_info: dict | None = None
        self.context_info: dict | None = None  # G0.3d: the hosted agent's bounded context, as counts

    @_safe
    def capability(self, capability_id: str) -> None:
        if capability_id in CAPABILITIES:
            self.capability_id = capability_id

    @_safe
    def command(self, name: str) -> None:
        """help or a command, by its name as the session's command table has it."""
        capability_id = COMMAND_CAPABILITIES.get(name)
        if capability_id is not None:
            self.capability_id = capability_id
        self.reason("command_matched")

    @_safe
    def step(self, name: str) -> None:
        """The route step that answered. A step with one capability names it; the steps with several (to-dos, notes,
        about) were named by the step itself. The default reason follows the step."""
        if name not in STEPS:
            return
        self.step_name = name
        candidates = STEP_CAPABILITIES[name]
        if (self.capability_id is None or self.capability_id not in candidates) and len(candidates) == 1:
            self.capability_id = candidates[0]
        if self.reason_code is None:
            self.reason_code = {"plan_offer": "plan_offer_answer", "agent": "fallback_agent"}.get(name, "step_matched")

    @_safe
    def reason(self, code: str) -> None:
        if code not in REASONS:
            return
        self.reason_code = code
        if code.startswith("refused_") or code in UNSENT_CLOUD - {"cloud_not_approved"}:
            self.outcome_kind = Outcome.REFUSED
        elif code == "cloud_not_approved":
            self.outcome_kind = Outcome.CANCELLED

    @_safe
    def cancelled(self) -> None:
        self.outcome_kind = Outcome.CANCELLED

    @_safe
    def failure(self, exc: BaseException, kind: str | None) -> None:
        """The failure's kind (failures.FailureKind) and the exception's class name. Never its message."""
        name = type(exc).__name__
        self.failure_info = {"kind": kind if kind in FAILURE_KINDS else "unknown",
                             "exception": name if _CLASS_NAME.match(name) else None}

    @_safe
    def set_entry(self, entry: str) -> None:
        """A record opened by an outer caller (the hosted app) learns how the message was sent: "/cloud" and
        "/backup" are only told apart inside ChatSession.reply."""
        if entry in ENTRIES and entry != self.entry:
            self.entry = entry
            if self.capability_id is None:
                self.capability_id = {"cloud": "cloud.send", "backup": "backup.send"}.get(entry)

    @_safe
    def failure_detail(self, detail: str) -> None:
        if detail in FAILURE_DETAILS and self.failure_info is not None:
            self.failure_info["detail"] = detail

    @_safe
    def refused(self) -> None:
        """Refused after the route was chosen, with nothing sent (the token budget's first-call refusal)."""
        self.refused_in_reply = True

    @_safe
    def escaped(self, exc: BaseException) -> None:
        """An exception that left the message's handling: its class, unless a failure is already recorded."""
        if self.failure_info is None:
            self.failure(exc, None)

    @_safe
    def failure_kind(self, kind: str) -> None:
        """A failure with no exception (an empty answer): its kind only."""
        self.failure_info = {"kind": kind if kind in FAILURE_KINDS else "unknown", "exception": None}

    @_safe
    def partial(self, done: bool) -> None:
        """An error reply: True when something was done or part of the answer was shown first. Once partial, a
        message stays partial."""
        self.partial_work = self.partial_work or done is True

    @_safe
    def model(self, provider) -> None:
        """The model a model call went to: the provider's configured name and model, and whether it is local."""
        name, model = getattr(provider, "name", None), getattr(provider, "model", None)
        if isinstance(name, str) and isinstance(model, str):
            self.model_info = {"provider": name, "model": model, "local": bool(getattr(provider, "is_local", False))}

    def tool_watch(self, name: str, by_code: bool = False):
        """A context manager for one tool run (tools.py calls it around the tool's _run): the name only."""
        return _ToolWatch(self, name, by_code)

    def _tool_started(self, name: str, by_code: bool) -> None:
        if name not in TOOL_NAMES:
            return
        with self._lock:
            counts = self.code_calls if by_code else self.tool_calls
            counts[name] = counts.get(name, 0) + 1
        stack = getattr(self._subjects, "stack", None)
        if stack is None:
            stack = self._subjects.stack = []
        stack.append(name)

    def _tool_finished(self, seconds: float) -> None:
        stack = getattr(self._subjects, "stack", None)
        if stack:
            stack.pop()
        with self._lock:
            self.in_tools += max(0.0, seconds)

    @_safe
    def confirmation(self, approved, note: str | None, seconds: float) -> None:
        """One confirmation: approved, declined, or (said by the confirm implementation) timed out or interrupted;
        for the tool running in this thread, else this message's capability."""
        # read as the callers read it (they test truthiness); a note only explains a "no"
        result = "approved" if approved else (note if note in CONFIRM_NOTES else "declined")
        stack = getattr(self._subjects, "stack", None)
        subject = stack[-1] if stack else self.capability_id
        with self._lock:
            self.confirm_counts["requested"] += 1
            self.confirm_counts[result] += 1
            if subject in SUBJECTS:
                counts = self.confirm_subjects.setdefault(subject, dict.fromkeys(CONFIRM_RESULTS, 0))
                counts[result] += 1
            self.in_confirm += max(0.0, seconds)

    @_safe
    def usage(self, prompt: int, completion: int, calls: int) -> None:
        """One model stage's reported tokens: calls is how many of its model calls reported usage (0: none did)."""
        if not all(_whole(v) is not None for v in (prompt, completion, calls)):
            return
        with self._lock:
            if calls > 0:
                self.stages_reported += 1
                self.tokens["prompt"] += prompt
                self.tokens["completion"] += completion
                self.tokens["calls"] += calls
            else:
                self.stages_unreported += 1

    def selection(self, available) -> None:
        """G1c.2: the advisory model recommendation for this message, from codes and configured model ids only
        (model_selection.select). A failure leaves "unavailable"; it never changes the reply or the model."""
        try:
            entry = "local" if self.entry == "chat" else self.entry
            gateway = (self.reason_code,) if entry in ("cloud", "backup") and self.reason_code else ()
            choice = model_selection.select(model_selection.SelectionInput(
                capability_id=self.capability_id or "", app=self.app, entry=entry, gateway_codes=gateway,
                current_model=(self.model_info or {}).get("model"), available=tuple(available)))
            self.selection_info = choice.record()
        except Exception:
            self.selection_info = _status_only(Status.UNAVAILABLE)

    @_safe
    def context(self, counts: dict) -> None:
        """G0.3d: the hosted agent's context as bounded_context.Bounded.record() gives it: counts, an estimate and a
        flag. Anything else is dropped by validate()."""
        if isinstance(counts, dict):
            self.context_info = dict(counts)

    def _tokens(self) -> dict:
        if not self.model_info:
            return _status_only(Status.NOT_APPLICABLE)
        if self.refused_in_reply and not self.partial_work and self.tokens["calls"] == 0:
            return {"status": Status.MEASURED.value, "prompt": 0, "completion": 0, "calls": 0}  # nothing was sent
        if self.stages_reported + self.stages_unreported == 0:
            return _status_only(Status.UNAVAILABLE)  # the stage's usage could not be read
        if self.stages_reported == 0:
            return _status_only(Status.NOT_REPORTED)
        if self.stages_unreported:
            return {"status": Status.PARTIAL.value, **self.tokens, "unreported_stages": self.stages_unreported}
        return {"status": Status.MEASURED.value, **self.tokens}

    @_safe
    def checks(self, codes=()) -> None:
        """The answer checks ran on this message's answer; codes for what they changed."""
        self.checks_ran = True
        for code in codes:
            self.check_code(code)

    @_safe
    def check_code(self, code: str) -> None:
        if code in CHECK_CODES and code not in self.check_codes:
            self.check_codes.append(code)

    @_safe
    def offered(self, names) -> None:
        """The tool names offered to the model (G0.3c): registry tool names only, in order, each once."""
        with self._lock:
            for name in names:
                if name in TOOL_NAMES and name not in self.offered_tools:
                    self.offered_tools.append(name)

    @_safe
    def web_counts(self, log) -> None:
        """A research log's search and page-read counts (never its queries, URLs or text)."""
        for key in ("searches", "fetches"):
            value = getattr(log, key, 0)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                self.web[key] += value

    @_safe
    def stores(self, before, after) -> None:
        """Which stores this message changed, from two failures.DataSnapshot values (None: unknown)."""
        if before is None or after is None:
            self.stores_changed = None
            return
        self.stores_changed = [name for name, attr in (("todos", "todos"), ("notes", "notes"), ("memory", "facts"))
                               if getattr(before, attr) != getattr(after, attr)]

    @_safe
    def timings(self, stages: dict[str, float]) -> None:
        self.stages = {name: seconds for name, seconds in stages.items() if isinstance(seconds, (int, float))}

    def finish(self, route: str, reply_kind: str | None) -> dict | None:
        """The record, validated. None if it cannot be built (then nothing is written)."""
        try:
            return validate(self._build(route, reply_kind))
        except Exception:
            return None

    def _outcome(self, reply_kind: str | None) -> Outcome | None:
        """In this order: cancelled, partial, refused, failure, success."""
        if self.outcome_kind == Outcome.CANCELLED:
            return Outcome.CANCELLED
        if self.partial_work:
            return Outcome.PARTIAL
        if self.outcome_kind == Outcome.REFUSED or self.refused_in_reply:
            return Outcome.REFUSED
        if reply_kind == "error" or (reply_kind is None and self.failure_info is not None):
            return Outcome.FAILURE
        if reply_kind in ("answer", "help", "command"):
            return Outcome.SUCCESS
        return None

    def _build(self, route: str, reply_kind: str | None) -> dict:
        total = time.monotonic() - self._started
        refused_early = self.capability_id is None and self.outcome_kind == Outcome.REFUSED
        route = "none" if refused_early else route
        outcome = self._outcome(reply_kind)
        capability = CAPABILITIES.get(self.capability_id) if self.capability_id else None
        not_applicable, unavailable = _status_only(Status.NOT_APPLICABLE), _status_only(Status.UNAVAILABLE)
        measured = Status.MEASURED.value
        latency = {"total": round(total * 1000)}
        for name, seconds in self.stages.items():
            latency[name] = round(seconds * 1000)
        if len(latency) > 1:  # context + model + other = total; in_tools and in_confirm are contained in those
            latency["other"] = max(0, latency["total"] - sum(v for k, v in latency.items() if k != "total"))
        if self.tool_calls or self.code_calls:  # present whenever a tool ran, even when it took under a tick
            latency["in_tools"] = round(self.in_tools * 1000)
        if self.confirm_counts["requested"]:
            latency["in_confirm"] = round(self.in_confirm * 1000)
        with self._lock:
            tools = {"status": measured, "calls": dict(self.tool_calls), "by_code": dict(self.code_calls),
                     "web": dict(self.web), "stores_changed": self.stores_changed,
                     "offered": list(self.offered_tools)}
            confirmation = {"status": measured, **self.confirm_counts,
                            "by_subject": {k: dict(v) for k, v in self.confirm_subjects.items()}}
        return {
            "v": SCHEMA_VERSION, "id": self.id, "session": self.session_id, "at": self.at, "app": self.app,
            "entry": self.entry,
            "capability": capability.id if capability else None,
            "capability_name": capability.name if capability else None,
            "step": self.step_name, "route": route,
            "execution": capability.execution.value if capability else "none",
            "reason": self.reason_code,
            "model": {"status": measured, **self.model_info} if self.model_info else not_applicable,
            "tools": not_applicable if refused_early or route == "cloud" else tools,  # the cloud model has no tools
            "confirmation": not_applicable if refused_early else confirmation,
            "outcome": outcome.value if outcome else None,
            "failure": self.failure_info,
            "checks": {"status": measured, "codes": list(self.check_codes)} if self.checks_ran else not_applicable,
            "latency_ms": latency,
            "tokens": self._tokens(),
            "selection": not_applicable if refused_early or capability is None
            else (self.selection_info or unavailable),
            "context": {"status": measured, **self.context_info} if self.context_info is not None else not_applicable,
        }


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_COUNT


def _counts(value, keys) -> dict:
    """Only known keys with whole, bounded counts."""
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if k in keys and _count(v)}


def _valid_group(value, measured: Callable[[dict], dict] | None = None) -> dict | None:
    """A group: its status, and for "measured" the contents its checker keeps. Anything else is dropped."""
    if not isinstance(value, dict):
        return None
    status = value.get("status")
    if status in (Status.MEASURED.value, Status.PARTIAL.value) and measured is not None:
        return {"status": status, **measured(value)}
    if status in (Status.NOT_APPLICABLE.value, Status.UNAVAILABLE.value, Status.NOT_REPORTED.value):
        return {"status": status}
    return None


def _model_parts(value: dict) -> dict:
    name, model = value.get("provider"), value.get("model")
    return {"provider": name if isinstance(name, str) and _NAME.match(name) else None,
            "model": model if isinstance(model, str) and _NAME.match(model) else None,
            "local": value.get("local") if isinstance(value.get("local"), bool) else None}


def _tools_parts(value: dict) -> dict:
    stores = value.get("stores_changed")
    return {"calls": _counts(value.get("calls"), TOOL_NAMES), "by_code": _counts(value.get("by_code"), TOOL_NAMES),
            "web": {k: v for k, v in _counts(value.get("web"), ("searches", "fetches")).items()},
            "stores_changed": [x for x in STORES if x in stores] if isinstance(stores, list) else None,
            "offered": list(dict.fromkeys(n for n in value.get("offered") if n in TOOL_NAMES))
            if isinstance(value.get("offered"), list) else []}


def _confirmation_parts(value: dict) -> dict:
    counts = _counts(value, ("requested",) + CONFIRM_RESULTS)
    out = {k: counts.get(k, 0) for k in ("requested",) + CONFIRM_RESULTS}
    subjects = value.get("by_subject")
    out["by_subject"] = ({k: {r: _counts(v, CONFIRM_RESULTS).get(r, 0) for r in CONFIRM_RESULTS}
                          for k, v in subjects.items() if k in SUBJECTS}
                         if isinstance(subjects, dict) else {})
    return out


def _checks_parts(value: dict) -> dict:
    codes = value.get("codes")
    return {"codes": list(dict.fromkeys(c for c in codes if c in CHECK_CODES)) if isinstance(codes, list) else []}


def _tokens_parts(value: dict) -> dict:
    out = {k: value[k] if _whole(value.get(k)) is not None else 0 for k in ("prompt", "completion", "calls")}
    if value.get("status") == Status.PARTIAL.value:
        out["unreported_stages"] = value["unreported_stages"] if _whole(value.get("unreported_stages")) else 0
    return out


def _selection_parts(value: dict) -> dict:
    """G1c.2: only the policy and profile versions this code knows, configured model ids, and the selector's own
    reason and exclusion codes."""
    def model(v):
        return v if isinstance(v, str) and _NAME.match(v) else None

    def models(v):
        return list(dict.fromkeys(x for x in v if model(x)))[:MAX_SELECTION_MODELS] if isinstance(v, list) else []

    reasons = value.get("reasons")
    exclusions = value.get("exclusions")
    return {
        "policy": value["policy"] if value.get("policy") == model_selection.POLICY_VERSION else None,
        "profile": value["profile"] if value.get("profile") == PROFILE_VERSION else None,
        "candidates": models(value.get("candidates")),
        "eligible": models(value.get("eligible")),
        "recommended": model(value.get("recommended")),
        "current": model(value.get("current")),
        "differs": value.get("differs") is True,
        "suggestion_made": value.get("suggestion_made") is True,
        "reasons": list(dict.fromkeys(c for c in reasons if c in model_selection.REASONS))
        if isinstance(reasons, list) else [],
        "exclusions": {m: [c for c in codes if c in model_selection.EXCLUSIONS]
                       for m, codes in list(exclusions.items())[:MAX_SELECTION_MODELS]
                       if model(m) and isinstance(codes, list)} if isinstance(exclusions, dict) else {},
    }


def _context_parts(value: dict) -> dict:
    """G0.3d: whole, bounded counts and the refused flag; nothing else (no text, no lengths of it)."""
    out = {k: value[k] if _count(value.get(k)) else 0
           for k in ("turns_available", "turns_included", "facts_available", "facts_included")}
    out["estimated_tokens"] = value["estimated_tokens"] if _whole(value.get("estimated_tokens")) is not None else None
    out["refused"] = value.get("refused") is True
    return out


_GROUP_PARTS = {"model": _model_parts, "tools": _tools_parts, "confirmation": _confirmation_parts,
                "checks": _checks_parts, "tokens": _tokens_parts, "selection": _selection_parts,
                "context": _context_parts}


def _valid_latency(value) -> dict | None:
    if not isinstance(value, dict) or not isinstance(value.get("total"), int):
        return None
    out = {}
    for name, ms in value.items():
        if isinstance(name, str) and _STAGE.match(name) and isinstance(ms, int) and not isinstance(ms, bool) \
                and 0 <= ms < 10**9:
            out[name] = ms
    return out if "total" in out else None


def _valid_failure(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    kind = value.get("kind")
    exception = value.get("exception")
    out = {"kind": kind if kind in FAILURE_KINDS else "unknown",
           "exception": exception if isinstance(exception, str) and _CLASS_NAME.match(exception) else None}
    if value.get("detail") in FAILURE_DETAILS:  # G1b.6c, optional: a G1b.6a/6b.1 failure has none
        out["detail"] = value["detail"]
    return out


def validate(record: dict) -> dict:
    """The record with every field checked against its list or pattern: anything else becomes None. Unknown fields
    are dropped. This is the last line of defence: a free-text value can never reach the file."""
    def pick(name, ok):
        value = record.get(name)
        return value if ok(value) else None

    capability = record.get("capability")
    known = capability in CAPABILITIES
    out = {
        "v": SCHEMA_VERSION,
        "id": pick("id", lambda v: isinstance(v, str) and bool(_HEX32.match(v))),
        "session": pick("session", lambda v: isinstance(v, str) and bool(_HEX32.match(v))),
        "at": pick("at", lambda v: isinstance(v, str) and bool(_AT.match(v))),
        "app": pick("app", lambda v: v in APPS),
        "entry": pick("entry", lambda v: v in ENTRIES),
        "capability": capability if known else None,
        "capability_name": CAPABILITIES[capability].name if known else None,  # from the registry, never the record
        "step": pick("step", lambda v: v in STEPS),
        "route": pick("route", lambda v: v in ROUTES),
        "execution": pick("execution", lambda v: v in EXECUTIONS),
        "reason": pick("reason", lambda v: v in REASONS),
        "outcome": pick("outcome", lambda v: v in {o.value for o in Outcome}),
        "failure": _valid_failure(record.get("failure")),
        "latency_ms": _valid_latency(record.get("latency_ms")),
    }
    for group in GROUPS:
        out[group] = _valid_group(record.get(group), _GROUP_PARTS[group])
    return {name: out[name] for name in FIELDS}


def to_line(record: dict) -> str:
    return json.dumps(record, separators=(",", ":"), ensure_ascii=True)


class DecisionLog:
    """Appends records to one file, rotated by size and pruned by age. Never raises."""

    def __init__(self, path: Path, is_enabled: bool | None = None, max_bytes: int = MAX_DECISIONS_BYTES,
                 keep: int = KEEP_DECISION_FILES, retention_days: int = DECISION_RETENTION_DAYS,
                 clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self.enabled = enabled() if is_enabled is None else is_enabled
        self.max_bytes, self.keep, self.retention_days, self.clock = max_bytes, max(1, keep), retention_days, clock

    def rotated(self, n: int) -> Path:
        return self.path.with_name(f"{self.path.stem}.{n}{self.path.suffix}")

    def files(self) -> list[Path]:
        return [p for p in [self.path] + [self.rotated(n) for n in range(1, self.keep)] if p.exists()]

    def write(self, record: dict | None) -> bool:
        if not self.enabled or record is None:
            return False
        try:
            line = to_line(validate(record)) + "\n"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size >= self.max_bytes:
                self._rotate()
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)
            return True
        except Exception:
            return False  # diagnostics only: never fail a reply over a record

    def _rotate(self) -> None:
        oldest = self.rotated(self.keep - 1) if self.keep > 1 else self.path
        if oldest.exists():
            oldest.unlink()
        for n in range(self.keep - 2, 0, -1):
            if self.rotated(n).exists():
                self.rotated(n).replace(self.rotated(n + 1))
        if self.keep > 1 and self.path.exists():
            self.path.replace(self.rotated(1))

    def prune(self) -> int:
        """Remove rotated files last written more than retention_days ago, and start a new live file when its first
        record is that old. Returns how many files were removed. Never raises."""
        removed = 0
        try:
            if not self.enabled:
                return 0
            cutoff = self.clock() - self.retention_days * 86400
            for n in range(1, self.keep):
                path = self.rotated(n)
                try:
                    if path.exists() and path.stat().st_mtime < cutoff:
                        path.unlink()
                        removed += 1
                except OSError:
                    continue
            if self.path.exists() and self._first_at(self.path) is not None \
                    and self._first_at(self.path) < datetime.fromtimestamp(cutoff).astimezone():
                if self.path.stat().st_mtime < cutoff:
                    self.path.unlink()
                    removed += 1
                else:
                    self._rotate()
        except Exception:
            pass
        return removed

    @staticmethod
    def _first_at(path: Path) -> datetime | None:
        try:
            with path.open("r", encoding="utf-8") as f:
                first = f.readline()
            return datetime.fromisoformat(json.loads(first)["at"])
        except Exception:
            return None  # an unreadable or corrupt first line: left alone, size rotation still bounds it


__all__ = ["CHECK_CODES", "DECISIONS_FILE", "DecisionLog", "NOTE_ACTIONS", "Outcome", "REASONS", "Recorder",
           "Status", "begin_usage", "code_tool_watch", "code_tools", "counters_delta", "enabled", "end_usage",
           "note_confirmation", "note_usage", "note_usage_counts", "reset_confirmation_note",
           "take_confirmation_note", "to_line", "validate"]
