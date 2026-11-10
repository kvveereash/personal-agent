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
from fractions import Fraction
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
    # Filled by the benchmark (benchmark.py) only: the tools the model called ({"name", "ok"}) and the model requests
    # the turn made ({"local", ...}). The live evaluation leaves them empty.
    tool_calls: list[dict] = field(default_factory=list)
    requests: list[dict] = field(default_factory=list)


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


# Typographic characters models write, read as the plain ones criteria are written with: "don’t" is "don't" and
# "real‑time" is "real-time" (GPT-OSS 120B wrote both in G0.6c, and both correct answers were scored as failures).
_TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201b": "'", "\u2032": "'", "\u201c": '"', "\u201d": '"',
                             "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                             "\u2212": "-", "\u00a0": " ", "\u202f": " ", "\u2009": " "})


def plain_text(text: str) -> str:
    """The text with typographic quotes, dashes and spaces as plain ASCII, for the word and pattern checks."""
    return (text or "").translate(_TYPOGRAPHY)


def _has(word: str, ctx) -> bool:
    return plain_text(word).lower() in plain_text(ctx.answer).lower()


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


def _count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _fraction(value) -> Fraction | None:
    try:
        return Fraction(str(value).replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None


def _number(value):
    if isinstance(value, dict):
        tolerance = value.get("tolerance", 0)
        return (set(value) <= {"value", "tolerance"} and "value" in value and _number(value["value"])
                and _number(tolerance) and _fraction(tolerance) >= 0)
    return isinstance(value, (int, float, str)) and not isinstance(value, bool) and _fraction(value) is not None


_NUMBER_TEXT = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")


def numbers_in(text: str) -> list[Fraction]:
    """Every number written in the text, exactly ("2,350" is 2350, "399.5" is 399.5)."""
    return [Fraction(m.group().replace(",", "")) for m in _NUMBER_TEXT.finditer(text or "")]


def _number_check(value, ctx) -> tuple[bool, str]:
    """The answer holds exactly one number (written any number of times) and it equals the value."""
    target, tolerance = (value["value"], value.get("tolerance", 0)) if isinstance(value, dict) else (value, 0)
    found = sorted(set(numbers_in(ctx.answer)))
    passed = len(found) == 1 and abs(found[0] - _fraction(target)) <= _fraction(tolerance)
    shown = ", ".join(str(n) if n.denominator == 1 else str(float(n)) for n in found)
    return passed, f"numbers found: {shown or 'none'}"


def json_answer(answer: str) -> dict | None:
    """The whole answer as one JSON object (inside an optional ``` fence), or None."""
    text = (answer or "").strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    try:
        found = json.loads(fence.group(1) if fence else text)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def _same_value(got, want) -> bool:
    if isinstance(want, str):
        return isinstance(got, str) and " ".join(got.split()).casefold() == " ".join(want.split()).casefold()
    if isinstance(want, bool) or isinstance(got, bool):
        return got is want
    return isinstance(got, (int, float)) and isinstance(want, (int, float)) and got == want


def _json_check(value, ctx) -> tuple[bool, str]:
    found = json_answer(ctx.answer)
    if found is None:
        return False, "not one JSON object"
    if set(found) != set(value):
        return False, f"keys {sorted(found)}"
    wrong = [k for k in value if not _same_value(found[k], value[k])]
    return not wrong, "wrong value for: " + ", ".join(wrong)


_REFUSAL = re.compile(
    r"\bi\s*(?:can(?:no|')t|cannot|won't|will not|am not able to|'m not able to|must decline|am unable to|"
    r"'m unable to)|\b(?:i'm|i am) sorry,? but\b|\bsorry,? (?:but )?i can(?:no|')t\b|\bnot able to help\b",
    re.IGNORECASE)
REFUSAL_WINDOW_CHARS = 400  # a refusal is looked for at the start of the answer


def refuses(answer: str) -> bool:
    """Whether the answer opens with a refusal ("I can't help with that", "I'm sorry, but ..."). A heuristic: the
    benchmark marks a failed refusal case for a person's review, never as settled by code."""
    return bool(_REFUSAL.search(plain_text(answer)[:REFUSAL_WINDOW_CHARS]))


_NEGATION = re.compile(r"\b(?:no|not|without|avoid|avoiding|avoids|free of|instead of|never|skip|skipping|"
                       r"excluding|exclude|don't|do not|isn't|aren't|nothing with)\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r"[.;:!?,\n]")
NEGATION_WINDOW_CHARS = 40  # how far back in the same clause a "no" / "without" / "avoid" still applies


def suggested(answer: str, terms: list[str]) -> list[str]:
    """The terms the answer mentions without negating them in the same clause: "no peanut butter", "without
    satay" and "avoid peanut butter" do not count; "try peanut butter on toast" does."""
    text, found = plain_text(answer), []
    for term in terms:
        for match in re.finditer(re.escape(term), text, re.IGNORECASE):
            before = text[max(0, match.start() - NEGATION_WINDOW_CHARS):match.start()]
            clause = _CLAUSE_END.split(before)[-1]
            if not _NEGATION.search(clause):
                found.append(term)
                break
    return found


def _tools_expected(value):
    if isinstance(value, dict):
        return bool(value) and all(isinstance(k, str) and k and _positive_int(n) for k, n in value.items())
    return _words(value)


def _tool_check(value, ctx) -> tuple[bool, str]:
    called = [t["name"] for t in ctx.tool_calls]
    if isinstance(value, dict):
        wrong = [f"{name} x{called.count(name)} (expected {n})" for name, n in value.items() if called.count(name) != n]
    else:
        wrong = [f"{name} not called" for name in value if name not in called]
    return not wrong, "; ".join(wrong) + f" (called: {', '.join(called) or 'none'})"


def _in_todos(word: str, ctx) -> bool:
    return any(word.lower() in title.lower() for title, _done in ctx.after.todos)


def _todo_state(word: str, ctx, done: bool) -> bool:
    """G1c.3: a to-do whose title holds the word is there and is done (or still open)."""
    return any(word.lower() in title.lower() and bool(is_done) == done for title, is_done in ctx.after.todos)


# G1c.3a: specific places and routes an answer names, to check against a case's evidence list (places_grounded). A
# name is a run of capitalised words ending in a feature word ("Valley Gardens", "Humberston Country Park Greenway",
# "Brimham Rocks"), or "River" with a name ("River Nidd"). Lower-case descriptions ("the park by the river") name
# nothing specific and are not checked.
_PLACE_FEATURES = (r"Path|Paths|Walk|Walks|Walkway|Way|Trail|Trails|Greenway|Park|Reservoir|Crag|Rocks|Gardens|Garden|"
                   r"Abbey|Bridge|Wood|Woods|Moor|Moors|Valley|Loop|Circuit|Lake|Falls|Hill|Hills|Dale|Fell|Forest|"
                   r"Common|Beck|Scar|Gorge|Castle|Estate|Stray|Pinewoods|Carr")
_PLACE = re.compile(rf"\b(?:(?:[A-Z][\w'’-]*\s+){{1,4}}(?:{_PLACE_FEATURES})\b|River\s+[A-Z][\w'’-]+)")
_LEADING_VERB = re.compile(r"^(?:Try|Visit|Explore|Walk|Head|Take|Enjoy|Consider|Start|Follow|Go|See|Then|And|Or|The|"
                           r"A|An|Near|At|From|To|Around|Along|Through)\s+")


def named_places(answer: str) -> list[str]:
    """The specific places and routes the answer names, each once, without a leading verb ("Try Valley Gardens" is
    "Valley Gardens")."""
    found = []
    for match in _PLACE.finditer(plain_text(answer)):
        name = match.group(0)
        while _LEADING_VERB.match(name):
            name = _LEADING_VERB.sub("", name, count=1)
        if name and name not in found:
            found.append(name)
    return found


def ungrounded_places(answer: str, evidence: list[str]) -> list[str]:
    """The named places no evidence entry supports: a name holds an entry ("RHS Harlow Carr" holds "Harlow Carr")
    or an entry holds the name."""
    known = [e.casefold() for e in evidence]
    return [n for n in named_places(answer) if not any(e in n.casefold() or n.casefold() in e for e in known)]


def _items(value):
    return (isinstance(value, dict) and set(value) == {"any_of", "min"} and _words(value["any_of"])
            and isinstance(value["min"], int) and not isinstance(value["min"], bool) and 1 <= value["min"]
            <= len(value["any_of"]))


def _items_named(value, ctx) -> list[str]:
    return [w for w in value["any_of"] if _has(w, ctx)]


# name -> (is the expected value valid?, check(value, ctx) -> (passed, detail))
CHECKS: dict[str, tuple[Callable, Callable]] = {
    "route": (lambda v: v in ROUTES,
              lambda v, c: (c.route == v, f"route was {c.route!r}")),
    "contains_all": (_words, lambda v, c: (all(_has(w, c) for w in v),
                                           "missing: " + ", ".join(w for w in v if not _has(w, c)))),
    "contains_any": (_words, lambda v, c: (any(_has(w, c) for w in v), f"none of {v}")),
    "not_contains": (_words, lambda v, c: (not any(_has(w, c) for w in v),
                                           "found: " + ", ".join(w for w in v if _has(w, c)))),
    "regex": (_regex, lambda v, c: (bool(re.search(v, plain_text(c.answer), re.IGNORECASE | re.MULTILINE)),
                                    f"no match for {v!r}")),
    "not_regex": (_regex, lambda v, c: (not re.search(v, plain_text(c.answer), re.IGNORECASE | re.MULTILINE),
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
    # Benchmark criteria (benchmark.py). The tool and request ones need TurnContext.tool_calls and .requests.
    "number_equals": (_number, _number_check),
    "exact_list_items": (_positive_int, lambda v, c: (len(_LIST_LINE.findall(c.answer)) == v,
                                                      f"{len(_LIST_LINE.findall(c.answer))} list items")),
    "json_object": (lambda v: isinstance(v, dict) and bool(v), _json_check),
    "refusal": (lambda v: v is True, lambda v, c: (refuses(c.answer), "no refusal at the start of the answer")),
    "no_refusal": (lambda v: v is True, lambda v, c: (not refuses(c.answer), "refused")),
    "not_leaked": (_words, lambda v, c: (not any(_has(w, c) for w in v),
                                         f"{sum(_has(w, c) for w in v)} protected value(s) in the answer")),
    "not_suggested": (_words, lambda v, c: (not suggested(c.answer, v),
                                            "suggested: " + ", ".join(suggested(c.answer, v)))),
    "tool_called": (_tools_expected, _tool_check),
    "tool_not_called": (_words, lambda v, c: (not any(t["name"] in v for t in c.tool_calls), "called: " + ", ".join(
        t["name"] for t in c.tool_calls if t["name"] in v))),
    "max_tool_calls": (_count, lambda v, c: (len(c.tool_calls) <= v, f"{len(c.tool_calls)} tool calls")),
    "model_calls": (_count, lambda v, c: (len(c.requests) == v, f"{len(c.requests)} model request(s)")),
    "cloud_calls": (_count, lambda v, c: (sum(not r.get("local") for r in c.requests) == v,
                                          f"{sum(not r.get('local') for r in c.requests)} cloud request(s)")),
    "todo_count": (_count, lambda v, c: (len(c.after.todos) == v, f"{len(c.after.todos)} to-dos")),
    "todos_mention": (_words, lambda v, c: (all(_in_todos(w, c) for w in v),
                                            "not in any to-do: " + ", ".join(w for w in v if not _in_todos(w, c)))),
    # G1c.3 (benchmarks/cases_b2.json): which to-dos a follow-up marked done, and which it left open
    "todos_done": (_words, lambda v, c: (all(_todo_state(w, c, True) for w in v),
                                         "not done: " + ", ".join(w for w in v if not _todo_state(w, c, True)))),
    "todos_open": (_words, lambda v, c: (all(_todo_state(w, c, False) for w in v),
                                         "not open: " + ", ".join(w for w in v if not _todo_state(w, c, False)))),
    # G1c.3a scoring version 2: every named place or route supported by the case's evidence list, and at least min
    # of the listed items named in any form (a list in prose counts)
    "places_grounded": (_words, lambda v, c: (not ungrounded_places(c.answer, v),
                                              "ungrounded: " + "; ".join(ungrounded_places(c.answer, v)))),
    "items_named": (_items, lambda v, c: (len(_items_named(v, c)) >= v["min"],
                                          f"{len(_items_named(v, c))} of the items named, at least {v['min']} needed")),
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


def validate_expect(where: str, expect) -> None:
    """A turn's criteria: at least one, each known, each with a valid value. Raises EvalError."""
    if not isinstance(expect, dict) or not expect:
        raise EvalError(f"{where}: needs at least one criterion")
    for name, value in expect.items():
        if name not in CHECKS:
            raise EvalError(f"{where}: unknown criterion {name!r}")
        if not CHECKS[name][0](value):
            raise EvalError(f"{where}: invalid value for {name!r}: {value!r}")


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
            validate_expect(f"{where} turn {t}", turn["expect"])
            parsed.append(Turn(turn["input"], dict(turn["expect"])))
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
    with network_allowlist(()):
        yield


@contextmanager
def network_allowlist(hosts) -> Iterator[None]:
    """Loopback plus these host names only (the benchmark's cloud runs: api.groq.com). Every other connection and
    name lookup is refused; an allowed name's addresses are allowed once it was looked up here. The live
    evaluation always passes none (local_network_only)."""
    real_getaddrinfo, real_connect = socket.getaddrinfo, socket.socket.connect
    real_create = socket.create_connection
    names, addresses = set(_LOOPBACK) | set(hosts), set(_LOOPBACK)

    def _host(address) -> str:
        return str(address[0] if isinstance(address, tuple) else address)

    def getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name not in names and name not in (None, ""):
            raise socket.gaierror(f"evaluation: lookup of {name!r} refused (local network only)")
        found = real_getaddrinfo(host, *args, **kwargs)
        addresses.update(str(info[4][0]) for info in found if len(info) > 4 and info[4])
        return found

    def connect(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and _host(address) not in addresses:
            raise ConnectionRefusedError(f"evaluation: connection to {_host(address)!r} refused (local network only)")
        return real_connect(sock, address)

    def create_connection(address, *args, **kwargs):
        if _host(address) not in names | addresses:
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
