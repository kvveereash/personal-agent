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

G1b.6a records the capability, step, route, execution type, reason, outcome, failure kind and latency. The model,
tools, confirmations, answer checks and tokens say "not_applicable" when nothing of that kind can have happened
(for example no model on a code route) and "unavailable" otherwise, until G1b.6b records them.

Imports only the standard library and the data-only registry and failure kinds, so it has no side effect on import
and no import cycle.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from functools import wraps
from pathlib import Path

from personal_agent.capabilities import REGISTRY, Execution
from personal_agent.failures import FailureKind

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
})
# The cloud path's reasons that end before anything is sent: no model, no tokens, no answer checks.
UNSENT_CLOUD = frozenset({"cloud_kept_local", "cloud_not_approved", "cloud_off", "backup_off", "backup_text_only",
                          "cloud_key_missing"})
FAILURE_KINDS = frozenset({k.value for k in FailureKind} | {"local_error"})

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

_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_CLASS_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,79}$")
_AT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)$")
_STAGE = re.compile(r"^[a-z]{1,20}$")
FIELDS = ("v", "id", "session", "at", "app", "entry", "capability", "capability_name", "step", "route",
          "execution", "reason", "model", "tools", "confirmation", "outcome", "failure", "checks", "latency_ms",
          "tokens")
GROUPS = ("model", "tools", "confirmation", "checks", "tokens")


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
        self.stages: dict[str, float] = {}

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
    def failure_kind(self, kind: str) -> None:
        """A failure with no exception (an empty answer): its kind only."""
        self.failure_info = {"kind": kind if kind in FAILURE_KINDS else "unknown", "exception": None}

    @_safe
    def partial(self, done: bool) -> None:
        """An error reply: True when something was done or part of the answer was shown first."""
        self.partial_work = bool(done)

    @_safe
    def timings(self, stages: dict[str, float]) -> None:
        self.stages = {name: seconds for name, seconds in stages.items() if isinstance(seconds, (int, float))}

    def finish(self, route: str, reply_kind: str | None) -> dict | None:
        """The record, validated. None if it cannot be built (then nothing is written)."""
        try:
            return validate(self._build(route, reply_kind))
        except Exception:
            return None

    def _build(self, route: str, reply_kind: str | None) -> dict:
        total = time.monotonic() - self._started
        refused_early = self.capability_id is None and self.outcome_kind == Outcome.REFUSED
        route = "none" if refused_early else route
        outcome = self.outcome_kind
        if outcome is None:
            if reply_kind == "error":
                outcome = Outcome.PARTIAL if self.partial_work else Outcome.FAILURE
            elif reply_kind in ("answer", "help", "command"):
                outcome = Outcome.SUCCESS
        capability = CAPABILITIES.get(self.capability_id) if self.capability_id else None
        unsent = self.reason_code in UNSENT_CLOUD
        no_model = route in NO_MODEL_ROUTES or unsent
        is_command = capability is not None and "command" in capability.request_types
        not_applicable, unavailable = _status_only(Status.NOT_APPLICABLE), _status_only(Status.UNAVAILABLE)
        latency = {"total": round(total * 1000)}
        for name, seconds in self.stages.items():
            latency[name] = round(seconds * 1000)
        if len(latency) > 1:
            latency["other"] = max(0, latency["total"] - sum(v for k, v in latency.items() if k != "total"))
        return {
            "v": SCHEMA_VERSION, "id": self.id, "session": self.session_id, "at": self.at, "app": self.app,
            "entry": self.entry,
            "capability": capability.id if capability else None,
            "capability_name": capability.name if capability else None,
            "step": self.step_name, "route": route,
            "execution": capability.execution.value if capability else "none",
            "reason": self.reason_code,
            "model": not_applicable if no_model else unavailable,
            "tools": not_applicable if refused_early or route == "cloud" or is_command else unavailable,
            "confirmation": not_applicable if refused_early or self.reason_code in UNSENT_CLOUD - {"cloud_not_approved"}
            else unavailable,
            "outcome": outcome.value if outcome else None,
            "failure": self.failure_info,
            "checks": not_applicable if no_model else unavailable,
            "latency_ms": latency,
            "tokens": not_applicable if no_model else unavailable,
        }


def _valid_group(value) -> dict | None:
    """G1b.6a: a group is its status only. G1b.6b widens this for the measured contents."""
    if isinstance(value, dict) and set(value) == {"status"} and value["status"] in {s.value for s in Status}:
        return {"status": value["status"]}
    return None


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
    return {"kind": kind if kind in FAILURE_KINDS else "unknown",
            "exception": exception if isinstance(exception, str) and _CLASS_NAME.match(exception) else None}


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
        out[group] = _valid_group(record.get(group))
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


__all__ = ["DECISIONS_FILE", "DecisionLog", "NOTE_ACTIONS", "Outcome", "REASONS", "Recorder", "Status", "enabled",
           "to_line", "validate"]
