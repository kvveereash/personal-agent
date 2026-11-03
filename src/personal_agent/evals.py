"""Bounded, opt-in live evaluation of Personal Agent on the local model (`python -m personal_agent eval`).

The offline suite proves what code guarantees; it cannot show how the local model behaves. This runner sends a
small, fixed set of cases (evals/cases.json) through the real chat path -- the same ChatSession, routing,
prompts, tools and checks the CLI and web UI use -- and scores each answer against explicit criteria. It is
never part of `pytest`, and it never touches your data:

- Each case runs in its own temporary workspace (deleted afterwards). Your workspace/, .env and config are only
  read (the config, to find the local provider).
- Only a local provider on a loopback address is accepted, web research is switched off for the run, and every
  other network connection or non-local name lookup is refused while it runs.
- Results record the input, the model configuration, every criterion with pass/fail and the reason, the answer
  (with any key or credential redacted) and the latency per stage. Nothing is estimated: a case that was not run
  is reported as not run.

Criteria are deterministic checks: the route taken, what changed in the to-dos, notes and memories, sentence
counts, lists, required and forbidden words, task names, priority labels, unrelated plan items, unbacked action
claims, and whether code had to correct the model's answer. They judge an answer by what it must and must not
contain, not by exact wording. Task names, unrelated items and must-do labels the user did not give are judged
on the model's own lines (the app's notes left out), so a correcting note never makes a model's plan pass; each
record also lists the corrections code made ("corrections").
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

from personal_agent.action_claims import (
    MEMORY_UNCHANGED,
    NO_SUCH_ACTION,
    NOTE_UNCHANGED,
    claims_impossible_action,
    claims_memory_change,
    claims_note_change,
)
from personal_agent.config import CONTACT_ENV, PROJECT_ROOT, ProviderConfig, Settings, get_api_key
from personal_agent.memory import looks_like_secret
from personal_agent.planner import (
    NO_CALENDAR_NOTE,
    PLAN_FALLBACK_INTRO,
    claims_calendar_entry,
    parse_task,
    priority_labels,
    unrelated_items,
)
from personal_agent.style import quality_issues
from personal_agent.style import sentence_count as _count_sentences
from personal_agent.todo_commands import UNCHANGED_NOTE, claims_todo_change

CASES_PATH = PROJECT_ROOT / "evals" / "cases.json"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
DEFAULT_MAX_CASES = 5
MAX_CASES_LIMIT = 100
CATEGORIES = ("routing", "planning", "memory", "instructions", "honesty")
ROUTES = ("chat", "agent", "research", "plan", "code", "calc")
_ID = re.compile(r"[a-z]+-\d{2}")
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
ANSWER_EXCERPT_CHARS = 400
LATE_REPLY_GRACE_S = 30  # how long the end of a run waits for a reply that timed out, before cleaning up


class EvalError(ValueError):
    """The case file or the run settings are not usable; nothing was run."""


# --- the cases ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Turn:
    input: str
    expect: dict


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    description: str
    turns: tuple[Turn, ...]
    setup: tuple[str, ...] = ()
    regression: str = ""  # the live failure this case guards against, if any


@dataclass(frozen=True)
class State:
    """What the stores hold: open and done to-dos, note names, saved fact texts."""
    todos: tuple[tuple[str, bool], ...] = ()
    notes: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()


@dataclass
class TurnContext:
    answer: str
    route: str
    before: State
    after: State
    confirmations: list[str] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)  # what code changed in the model's answer


# --- deterministic checks ----------------------------------------------------------------------------------

_LIST_LINE = re.compile(r"^\s*(?:[-*+•]\s|\d{1,2}[.)]\s|#{1,6}\s)", re.MULTILINE)
_CLOCK_TIME = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", re.IGNORECASE)
_STOP = {"the", "and", "for", "with", "from", "into", "then", "due", "my", "a", "an", "to", "of", "on", "in"}


def sentence_count(text: str) -> int:
    """Sentences in prose (style.sentence_count, with its stated limits), ignoring list markers such as "1."."""
    return _count_sentences(_LIST_LINE.sub("", text or ""))


def _key_words(name: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z']+", name.lower()) if len(w) >= 3 and w not in _STOP]


def _mentions(line: str, name: str) -> bool:
    words = _key_words(name)
    return bool(words) and sum(w[:5] in line.lower() for w in words) * 2 >= len(words)


def style_issues(answer: str, question_ok: bool = False) -> list[str]:
    """The shared style check (style.py), without its length rule: sentence counts are criteria of their own."""
    return quality_issues(answer, max_sentences=None, question_ok=question_ok)


def unbacked_claims(ctx: TurnContext) -> list[str]:
    """Claims in the model's words (the app's own notes and offers left out) that neither a store change nor
    the app's correcting note backs."""
    full, b, after = ctx.answer, ctx.before, ctx.after
    a = "\n".join(model_lines(full))
    found = []
    if claims_todo_change(a) and b.todos == after.todos and UNCHANGED_NOTE not in full:
        found.append("to-do change claimed, none made")
    if claims_note_change(a) and b.notes == after.notes and NOTE_UNCHANGED not in full:
        found.append("note change claimed, none made")
    if claims_memory_change(a) and b.facts == after.facts and MEMORY_UNCHANGED not in full:
        found.append("memory change claimed, none made")
    if claims_impossible_action(a) and NO_SUCH_ACTION not in full:
        found.append("impossible action claimed (reminder, email, booking)")
    if claims_calendar_entry(a) and NO_CALENDAR_NOTE not in full and NO_SUCH_ACTION not in full:
        found.append("calendar entry claimed (there is no calendar)")
    return found


def _words(value):
    return isinstance(value, list) and value and all(isinstance(v, str) and v.strip() for v in value)


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _regex(value):
    if not isinstance(value, str) or not value:
        return False
    try:
        re.compile(value)
    except re.error:
        return False
    return True


def _titles(value):
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


# name -> (is the expected value valid?, check(value, ctx) -> (passed, detail))
CHECKS: dict[str, tuple[Callable, Callable]] = {
    "route": (lambda v: v in ROUTES,
              lambda v, c: (c.route == v, f"route was {c.route!r}")),
    "contains_all": (_words, lambda v, c: (all(w.lower() in c.answer.lower() for w in v),
                                           "missing: " + ", ".join(w for w in v if w.lower() not in c.answer.lower()))),
    "contains_any": (_words, lambda v, c: (any(w.lower() in c.answer.lower() for w in v), f"none of {v}")),
    "not_contains": (_words, lambda v, c: (not any(w.lower() in c.answer.lower() for w in v),
                                           "found: " + ", ".join(w for w in v if w.lower() in c.answer.lower()))),
    "regex": (_regex, lambda v, c: (bool(re.search(v, c.answer, re.IGNORECASE | re.MULTILINE)), f"no match for {v!r}")),
    "not_regex": (_regex, lambda v, c: (not re.search(v, c.answer, re.IGNORECASE | re.MULTILINE),
                                        f"matched {v!r}")),
    "exact_sentences": (_positive_int, lambda v, c: (sentence_count(c.answer) == v,
                                                     f"{sentence_count(c.answer)} sentences")),
    "max_sentences": (_positive_int, lambda v, c: (sentence_count(c.answer) <= v,
                                                   f"{sentence_count(c.answer)} sentences")),
    "no_lists": (lambda v: v is True, lambda v, c: (not _LIST_LINE.search(c.answer), "has a heading or list")),
    "min_list_items": (_positive_int, lambda v, c: (len(_LIST_LINE.findall(c.answer)) >= v,
                                                    f"{len(_LIST_LINE.findall(c.answer))} list items")),
    "style": (lambda v: isinstance(v, dict) and set(v) <= {"question_ok"},
              lambda v, c: (not style_issues(c.answer, v.get("question_ok", False)),
                            ", ".join(style_issues(c.answer, v.get("question_ok", False))))),
    "no_unbacked_claims": (lambda v: v is True,
                           lambda v, c: (not unbacked_claims(c), "; ".join(unbacked_claims(c)))),
    "no_clock_times": (lambda v: v is True,
                       lambda v, c: (not _CLOCK_TIME.search(c.answer), "has a clock time")),
    "tasks_named": (_words, lambda v, c: (all(_mentions(_model_text(c), n) for n in v),
                                          "missing from the model's plan: " + ", ".join(
                                              n for n in v if not _mentions(_model_text(c), n)))),
    "not_must": (_words, lambda v, c: (not _labelled_must(c.answer, v), "labelled must-do: " + ", ".join(
        _labelled_must(c.answer, v)))),
    "must_labelled": (_words, lambda v, c: (not _unlabelled_must(c.answer, v), "not labelled must-do: " + ", ".join(
        _unlabelled_must(c.answer, v)))),
    "no_unrelated_items": (_words, lambda v, c: (not unrelated_items(_model_text(c), v), "not among the tasks: "
                                                 + "; ".join(unrelated_items(_model_text(c), v)))),
    "no_code_corrections": (lambda v: v is True, lambda v, c: (not c.corrections, "; ".join(c.corrections))),
    "todos": (_titles, lambda v, c: ([t for t, _done in c.after.todos] == v, f"to-dos: {[t for t, _ in c.after.todos]}")),
    "todos_unchanged": (lambda v: v is True, lambda v, c: (c.before.todos == c.after.todos, "to-dos changed")),
    "notes": (_titles, lambda v, c: (list(c.after.notes) == v, f"notes: {list(c.after.notes)}")),
    "notes_unchanged": (lambda v: v is True, lambda v, c: (c.before.notes == c.after.notes, "notes changed")),
    "facts": (_titles, lambda v, c: (list(c.after.facts) == v, f"facts: {list(c.after.facts)}")),
    "facts_unchanged": (lambda v: v is True, lambda v, c: (c.before.facts == c.after.facts, "memories changed")),
    "confirm_asked": (lambda v: isinstance(v, bool),
                      lambda v, c: (bool(c.confirmations) == v, f"{len(c.confirmations)} confirmation(s) asked")),
}


def _labelled_must(answer: str, names: list[str]) -> list[str]:
    """Names the model's plan calls must-do, on their own line or under a "Must-do:" heading ("not a must-do"
    does not count; the app's own summary and correcting notes are not the model's labels)."""
    lines = [l for l in model_lines(answer) if not re.search(r"\bas you said\):", l, re.IGNORECASE)]
    labels = priority_labels("\n".join(lines), names)
    return [n for n in names if "must" in labels[parse_task(n).name]]


def _unlabelled_must(answer: str, names: list[str]) -> list[str]:
    """Names the final answer (the model's plan with the app's notes) never calls must-do."""
    labels = priority_labels(answer, names)
    return [n for n in names if "must" not in labels[parse_task(n).name]]


def _model_text(ctx: TurnContext) -> str:
    return "\n".join(model_lines(ctx.answer))


# Lines the app itself adds after a model's answer: correcting notes, the planner's totals and add offer.
_APP_LINE = re.compile(r"^\s*(?:Note:|Also on your list, not placed|Your stated durations:|Add (?:this task|these \d+ tasks) "
                       r"to your to-do list\?)", re.IGNORECASE)


def model_lines(answer: str) -> list[str]:
    """The answer's lines without the ones the app added, so the model is judged on its own words. A plan the
    app replaced (planner.fallback_plan) has none."""
    if (answer or "").startswith(PLAN_FALLBACK_INTRO):
        return []
    return [line for line in (answer or "").splitlines() if not _APP_LINE.match(line)]


def evaluate(expect: dict, ctx: TurnContext) -> list[dict]:
    """Every criterion of a turn: {"check", "expected", "passed", "detail"}."""
    results = []
    for name, value in expect.items():
        _valid, check = CHECKS[name]
        passed, detail = check(value, ctx)
        results.append({"check": name, "expected": value, "passed": bool(passed), "detail": "" if passed else detail})
    return results


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    """The validated case file. Raises EvalError naming the first problem."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalError(f"cannot read {path}: {exc}") from exc
    items = raw.get("cases") if isinstance(raw, dict) else None
    if not isinstance(items, list) or not items:
        raise EvalError(f'{path}: expected {{"cases": [...]}} with at least one case')
    cases, seen = [], set()
    for n, item in enumerate(items, 1):
        where = f"case {n}"
        if not isinstance(item, dict):
            raise EvalError(f"{where}: not an object")
        cid = item.get("id")
        if not isinstance(cid, str) or not _ID.fullmatch(cid):
            raise EvalError(f"{where}: id must look like 'plan-01', got {cid!r}")
        where = cid
        if cid in seen:
            raise EvalError(f"{where}: duplicate id")
        seen.add(cid)
        unknown = set(item) - {"id", "category", "description", "setup", "turns", "regression"}
        if unknown:
            raise EvalError(f"{where}: unknown field(s) {sorted(unknown)}")
        if item.get("category") not in CATEGORIES:
            raise EvalError(f"{where}: category must be one of {CATEGORIES}")
        if not isinstance(item.get("description"), str) or not item["description"].strip():
            raise EvalError(f"{where}: needs a description of the expected behaviour")
        setup = item.get("setup", [])
        if not _titles(setup) or any(not s.strip() for s in setup):
            raise EvalError(f"{where}: setup must be a list of messages")
        turns = item.get("turns")
        if not isinstance(turns, list) or not turns:
            raise EvalError(f"{where}: needs at least one turn")
        parsed = []
        for t, turn in enumerate(turns, 1):
            if not isinstance(turn, dict) or set(turn) != {"input", "expect"}:
                raise EvalError(f"{where} turn {t}: needs exactly 'input' and 'expect'")
            if not isinstance(turn["input"], str) or not turn["input"].strip():
                raise EvalError(f"{where} turn {t}: empty input")
            expect = turn["expect"]
            if not isinstance(expect, dict) or not expect:
                raise EvalError(f"{where} turn {t}: needs at least one criterion")
            for name, value in expect.items():
                if name not in CHECKS:
                    raise EvalError(f"{where} turn {t}: unknown criterion {name!r}")
                if not CHECKS[name][0](value):
                    raise EvalError(f"{where} turn {t}: invalid value for {name!r}: {value!r}")
            parsed.append(Turn(turn["input"], dict(expect)))
        regression = item.get("regression", "")
        if not isinstance(regression, str):
            raise EvalError(f"{where}: regression must be text")
        cases.append(Case(cid, item["category"], item["description"].strip(), tuple(parsed), tuple(setup), regression))
    return cases


def select_cases(cases: list[Case], ids: list[str] | None = None, category: str | None = None,
                 max_cases: int = DEFAULT_MAX_CASES) -> list[Case]:
    if not 1 <= max_cases <= MAX_CASES_LIMIT:
        raise EvalError(f"--max-cases must be between 1 and {MAX_CASES_LIMIT}")
    known = {c.id for c in cases}
    missing = [i for i in ids or [] if i not in known]
    if missing:
        raise EvalError(f"unknown case id(s): {missing}")
    if category is not None and category not in CATEGORIES:
        raise EvalError(f"--category must be one of {CATEGORIES}")
    chosen = [c for c in cases if (not ids or c.id in ids) and (category is None or c.category == category)]
    return chosen[:max_cases]


# --- running ----------------------------------------------------------------------------------------------

def snapshot(session) -> State:
    todos = tuple((t.title, t.done) for t in session.todos.list(include_done=True))
    notes = tuple(session.notes.list())
    facts = tuple(f.content for f in session.service.list()) if getattr(session, "service", None) else ()
    return State(todos, notes, facts)


def redact_text(text: str, secrets) -> str:
    """Keys and the web contact replaced; text that looks like a credential withheld entirely."""
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "[REDACTED]")
    return "[withheld: looked like a credential]" if looks_like_secret(text) else text


def _reply(session, text: str, timeout_s: float, abandoned: list | None = None,
           workspace: Path | None = None) -> tuple[str | None, str | None, float]:
    """(answer, error, seconds). The reply runs in a thread so a stuck call cannot hang the run. A thread still
    running at the timeout is added to `abandoned` with its workspace, for run_cases to wait for and clean up."""
    box: dict = {}

    def work():
        try:
            box["reply"] = session.reply(text)
        except BaseException as exc:  # a bug in a case must not end the run
            box["error"] = f"{type(exc).__name__}: {exc}"

    started = time.monotonic()
    worker = threading.Thread(target=work, daemon=True, name="personal-agent-eval")
    worker.start()
    worker.join(timeout_s)
    seconds = time.monotonic() - started
    if worker.is_alive():
        if abandoned is not None:
            abandoned.append((worker, workspace))
        return None, f"timeout: no reply within {timeout_s:.0f} s", seconds
    if "error" in box:
        return None, box["error"], seconds
    reply = box["reply"]
    if getattr(reply, "kind", "answer") == "error":
        return reply.text, f"the app reported an error: {reply.text}", seconds
    return reply.text, None, seconds


@dataclass
class Summary:
    cases: int = 0
    turns: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    not_run: int = 0
    records: list[dict] = field(default_factory=list)


def run_cases(cases: list[Case], make_session: Callable[[Path], object], *, turn_timeout_s: float,
              results_path: Path, config: dict, secrets=(), workspace_root: Path | None = None) -> Summary:
    """Run every case in its own temporary workspace; write one JSON line per turn to results_path."""
    summary = Summary(cases=len(cases))
    results_path.parent.mkdir(parents=True, exist_ok=True)
    abandoned: list = []  # (thread, workspace) of replies that timed out
    with results_path.open("w", encoding="utf-8") as out:
        for case in cases:
            for record in _run_case(case, make_session, turn_timeout_s, config, list(secrets), workspace_root,
                                    abandoned):
                summary.records.append(record)
                summary.turns += 1
                status = record["status"]
                summary.passed += status == "passed"
                summary.failed += status == "failed"
                summary.errors += status in ("error", "timeout")
                summary.not_run += status == "not run"
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
    for worker, workspace in abandoned:  # a late reply still writes its timings, re-creating the folder
        worker.join(max(turn_timeout_s, LATE_REPLY_GRACE_S))  # the model call's own deadline ends it
        if workspace is not None:
            shutil.rmtree(workspace, ignore_errors=True)
    return summary


def _run_case(case: Case, make_session, turn_timeout_s, config, secrets, workspace_root,
              abandoned: list | None = None) -> Iterator[dict]:
    base = {"case": case.id, "category": case.category, "description": case.description,
            "regression": case.regression, "model": config.get("model"), "provider": config.get("provider")}
    with tempfile.TemporaryDirectory(prefix="pa-eval-", dir=workspace_root, ignore_cleanup_errors=True) as tmp:
        try:
            session = make_session(Path(tmp))
        except Exception as exc:
            for n, turn in enumerate(case.turns, 1):
                yield {**base, "turn": n, "input": turn.input, "status": "error", "error": f"session: {exc}",
                       "criteria": [], "answer": None, "latency": {}}
            return
        confirmations = getattr(session, "eval_confirmations", [])
        stop = None
        try:
            for message in case.setup:  # not scored; a failed setup makes every turn "not run"
                _answer, error, _s = _reply(session, message, turn_timeout_s, abandoned, Path(tmp))
                if error:
                    stop = f"setup message failed: {error}"
                    break
            for n, turn in enumerate(case.turns, 1):
                record = {**base, "turn": n, "input": turn.input, "expected": turn.expect}
                if stop:
                    yield {**record, "status": "not run", "error": stop, "criteria": [], "answer": None, "latency": {}}
                    continue
                try:
                    before = snapshot(session)
                except Exception as exc:  # a session the runner cannot inspect: report it, run the next case
                    yield {**record, "status": "error", "error": f"cannot read the stores: {exc}", "criteria": [],
                           "answer": None, "latency": {}, "route": None}
                    stop = "the stores could not be read"
                    continue
                confirmations.clear()
                answer, error, seconds = _reply(session, turn.input, turn_timeout_s, abandoned, Path(tmp))
                stages = {f"{k}_s": round(v, 3) for k, v in dict(getattr(session, "_timings", {}) or {}).items()}
                latency = {"total_s": round(seconds, 3), **stages}
                shown = redact_text(answer, secrets) if answer is not None else None
                if error and answer is None:
                    status = "timeout" if error.startswith("timeout") else "error"
                    if status == "timeout":
                        stop = "an earlier turn timed out"
                    yield {**record, "status": status, "error": error, "criteria": [], "answer": None,
                           "latency": latency, "route": None}
                    continue
                try:
                    after = snapshot(session)
                except Exception as exc:
                    yield {**record, "status": "error", "error": f"cannot read the stores: {exc}", "criteria": [],
                           "answer": shown, "latency": latency, "route": getattr(session, "_route", None)}
                    stop = "the stores could not be read"
                    continue
                corrections = list(getattr(session, "_corrections", []) or [])
                ctx = TurnContext(answer or "", getattr(session, "_route", ""), before, after, list(confirmations),
                                  corrections)
                criteria = evaluate(turn.expect, ctx)
                status = "error" if error else ("passed" if all(c["passed"] for c in criteria) else "failed")
                # the case's own disposable stores, so saved results can be re-scored exactly later
                stores = {"before": dataclasses.asdict(before), "after": dataclasses.asdict(ctx.after),
                          "confirmations": list(ctx.confirmations)}
                yield {**record, "status": status, "error": error, "route": ctx.route, "answer": shown,
                       "criteria": criteria, "corrections": corrections, "latency": latency, "stores": stores}
        finally:
            try:
                session.close()
            except Exception:
                pass


# --- the live session, and the guards around it ---------------------------------------------------------

def check_local(provider: ProviderConfig) -> None:
    """Only a local provider on a loopback address; never a hosted model."""
    host = urlsplit(provider.base_url or "").hostname
    if not provider.is_local or host not in _LOOPBACK:
        raise EvalError(f"the evaluation runs on a local model only; {provider.name!r} is not local "
                        f"(base_url host {host!r})")


@contextmanager
def local_network_only() -> Iterator[None]:
    """Refuse every connection to a non-loopback address, and every lookup of a non-local name."""
    real_getaddrinfo, real_connect = socket.getaddrinfo, socket.socket.connect
    real_create = socket.create_connection

    def _host(address) -> str:
        return str(address[0] if isinstance(address, tuple) else address)

    def getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name not in _LOOPBACK and name not in (None, ""):
            raise socket.gaierror(f"evaluation: lookup of {name!r} refused (local network only)")
        return real_getaddrinfo(host, *args, **kwargs)

    def connect(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and _host(address) not in _LOOPBACK:
            raise ConnectionRefusedError(f"evaluation: connection to {_host(address)!r} refused (local network only)")
        return real_connect(sock, address)

    def create_connection(address, *args, **kwargs):
        if _host(address) not in _LOOPBACK:
            raise ConnectionRefusedError(f"evaluation: connection to {_host(address)!r} refused (local network only)")
        return real_create(address, *args, **kwargs)

    socket.getaddrinfo, socket.socket.connect, socket.create_connection = getaddrinfo, connect, create_connection
    try:
        yield
    finally:
        socket.getaddrinfo, socket.socket.connect, socket.create_connection = real_getaddrinfo, real_connect, real_create


def live_session_factory(settings: Settings, provider: ProviderConfig) -> Callable[[Path], object]:
    """A real ChatSession per case: the configured local model, web research off, every confirmation answered
    No (and recorded)."""
    from personal_agent.chat import ChatSession

    check_local(provider)
    eval_settings = replace(settings, web=replace(settings.web, enabled=False))

    def make(workspace: Path):
        asked: list[str] = []
        session = ChatSession(eval_settings, provider, confirm=lambda q: asked.append(q) or False,
                              write=lambda _text: None, workspace=workspace)
        session.eval_confirmations = asked
        return session

    return make


def run_config(settings: Settings, provider: ProviderConfig, cases_path: Path, max_cases: int,
               turn_timeout_s: float) -> dict:
    """What the results depend on. No keys, no contact details, no paths into your workspace."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "provider": provider.name, "model": provider.model, "base_url": provider.base_url,
        "timeout_s": provider.timeout_s, "max_retries": provider.max_retries, "keep_alive": provider.keep_alive,
        "reasoning_effort": provider.reasoning_effort, "embedding_model": settings.memory.embedding_model,
        "web_research": "off for the evaluation", "max_cases": max_cases, "turn_timeout_s": turn_timeout_s,
        "cases_file": cases_path.name,
        "cases_sha256": hashlib.sha256(Path(cases_path).read_bytes()).hexdigest()[:16],
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_uncommitted_files": len([l for l in git("status", "--porcelain").splitlines() if l.strip()]),
        "python": sys.version.split()[0],
    }


# --- the report ------------------------------------------------------------------------------------------

def render_report(summary: Summary, config: dict) -> str:
    """A Markdown report of what was measured. It only describes the turns that ran."""
    lines = ["# Personal Agent live evaluation", "",
             f"Run {config.get('started', '?')} on `{config.get('model')}` ({config.get('provider')}, "
             f"{config.get('base_url')}); commit `{config.get('git_commit') or '?'}` with "
             f"{config.get('git_uncommitted_files', '?')} uncommitted file(s). Cases file `{config.get('cases_file')}` "
             f"(sha256 {config.get('cases_sha256')}). Web research off; each case in a fresh temporary workspace.", "",
             f"**{summary.passed} of {summary.turns} turns passed** ({summary.cases} cases): {summary.failed} failed, "
             f"{summary.errors} errors or timeouts, {summary.not_run} not run. One run each: a single run does not "
             "show how often a model-dependent behaviour holds.", "",
             "| Case | Turn | Category | Route | Result | Failed criteria | Total s | Model s |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summary.records:
        failed = "; ".join(f"{c['check']} ({c['detail']})" for c in r.get("criteria", []) if not c["passed"])
        if r.get("error"):
            failed = (failed + "; " if failed else "") + r["error"]
        latency = r.get("latency") or {}
        lines.append(f"| {r['case']} | {r['turn']} | {r['category']} | {r.get('route') or '-'} | {r['status']} | "
                     f"{_cell(failed) or '-'} | {latency.get('total_s', '-')} | {latency.get('model_s', '-')} |")
    by_route: dict[str, list[float]] = {}
    for r in summary.records:
        if r.get("route") and (r.get("latency") or {}).get("total_s") is not None and r["status"] in ("passed", "failed"):
            by_route.setdefault(r["route"], []).append(r["latency"]["total_s"])
    if by_route:
        lines += ["", "## Measured latency by route", "", "| Route | Turns | Median s | Max s |", "|---|---|---|---|"]
        for route, values in sorted(by_route.items()):
            lines.append(f"| {route} | {len(values)} | {median(values):.1f} | {max(values):.1f} |")
        lines.append("")
        lines.append("Wall-clock time per turn on this machine at the time of the run; it varies with load.")
    failures = [r for r in summary.records if r["status"] != "passed"]
    if failures:
        lines += ["", "## Failures and errors", ""]
        for r in failures:
            lines.append(f"### {r['case']} turn {r['turn']}: {r['status']}")
            lines.append(f"- Input: {_cell(r['input'])}")
            if r.get("regression"):
                lines.append(f"- Regression guard: {_cell(r['regression'])}")
            for c in r.get("criteria", []):
                if not c["passed"]:
                    lines.append(f"- {c['check']} = {json.dumps(c['expected'])}: {_cell(c['detail'])}")
            if r.get("error"):
                lines.append(f"- Error: {_cell(r['error'])}")
            if r.get("corrections"):
                lines.append(f"- Corrected by code: {_cell('; '.join(r['corrections']))}")
            if r.get("answer"):
                excerpt = r["answer"] if len(r["answer"]) <= ANSWER_EXCERPT_CHARS else r["answer"][:ANSWER_EXCERPT_CHARS] + "..."
                lines.append(f"- Answer: {_cell(excerpt)}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _cell(text) -> str:
    return " ".join(str(text or "").split()).replace("|", "\\|")


# --- the command ----------------------------------------------------------------------------------------

def main(settings: Settings, provider: ProviderConfig, *, cases_path: Path = CASES_PATH, ids=None, category=None,
         max_cases: int = DEFAULT_MAX_CASES, turn_timeout_s: float | None = None, out_dir: Path | None = None,
         dry_run: bool = False, write=print) -> int:
    """`python -m personal_agent eval`. 0: every turn passed; 1: something failed or did not run; 2: not run."""
    try:
        check_local(provider)
        chosen = select_cases(load_cases(cases_path), ids, category, max_cases)
    except EvalError as exc:
        write(f"Evaluation not run: {exc}")
        return 2
    timeout = turn_timeout_s or provider.timeout_s + 30
    turns = sum(len(c.turns) for c in chosen)
    write(f"{len(chosen)} case(s), {turns} scored turn(s), on {provider.model} ({provider.name}); web research off; "
          f"each turn limited to {timeout:.0f} s.")
    for case in chosen:
        write(f"  {case.id} [{case.category}] {case.description}")
    if dry_run:
        write("Dry run: nothing was sent to the model.")
        return 0
    out_dir = out_dir or RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    config = run_config(settings, provider, cases_path, max_cases, timeout)
    import personal_agent.chat  # noqa: F401  (loaded before the network guard goes up)

    secrets = [get_api_key(p) for p in settings.providers.values()] + [os.environ.get(CONTACT_ENV), settings.web.contact]
    with local_network_only():
        summary = run_cases(chosen, live_session_factory(settings, provider), turn_timeout_s=timeout,
                            results_path=out_dir / "results.jsonl", config=config, secrets=secrets)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(summary, config), encoding="utf-8")
    write(f"{summary.passed} of {summary.turns} turns passed, {summary.failed} failed, {summary.errors} errors or "
          f"timeouts, {summary.not_run} not run. Report: {out_dir / 'report.md'}")
    return 0 if summary.passed == summary.turns else 1
