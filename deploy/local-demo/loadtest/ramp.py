"""The 10-guest ramp and 15-minute soak of the local demo, with a stand-in for Ollama (see docs/w9-zero-cost-demo.md).

TEST ONLY. Run as `python deploy\\local-demo\\loadtest\\ramp.py` it only PRINTS its plan. `--execute` is what starts the
test, in a NEW Compose project (pa-ramp-<MMDD-HHMMSS>, so a new database volume) and never removes a volume.

What it does, in order (the plan is shown by the dry run):
  preflight -> up (compose.yaml + compose.loadtest.yaml) -> what each container can reach -> sampler (every 2 s) ->
  A. registration limits (3 guests from one visitor, the 4th refused) -> B. ramp (1 to 10 guests, one more each minute) ->
  soak (15 minutes at 10 guests) -> app restart and persistence -> backup -> the 11th guest refused -> logs saved, containers
  stopped (volumes kept).

Every production limit stays as compose.yaml has it: the app is told only to trust the gate as a proxy, so each test guest can
send its own simulated X-Forwarded-For address (198.51.100.0/24) and count as a separate visitor. That tests the app's
rate-limit logic. It does NOT test how Tailscale Funnel identifies a real visitor.

The whole run may send at most CEILING (46) of the 50 messages a day all guests share; refusals that are given back (a busy
model) are not counted. Available RAM under 2 GiB for 3 samples in a row, an out-of-memory kill or a restart stops the load.
Everything written is passed through redact(): no secret is saved. The pieces below are plain functions so that
tests/test_w9_loadtest.py can check them without Docker."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import ctypes
import datetime
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
ENV_FILE = DEMO / ".env.e2e"
RESULTS = DEMO / "backups" / "ramp"  # git-ignored (.gitignore: deploy/local-demo/backups/)
BASE_COMPOSE, OVERRIDE = DEMO / "compose.yaml", DEMO / "compose.loadtest.yaml"
IMAGE = "personal-agent-demo:local"
MIB, GIB = 2**20, 2**30

DAILY_MESSAGES = 50  # PA_GUEST_TOTAL_DAILY_MESSAGES: all guests together, per UTC day
CEILING = 46  # the most this run may count against it
GUESTS = 10  # PA_GUEST_MAX_ACTIVE
RAM_START_GIB, RAM_FLOOR_GIB, RAM_CONSECUTIVE = 4.0, 2.0, 3
SAMPLE_S, SAMPLE_FAILURES = 2.0, 5
CAPS = {"app": 1280 * MIB, "db": 256 * MIB, "gate": 128 * MIB, "standin": 128 * MIB}  # compose.yaml and the override
PASS_BELOW = {"app": 1024 * MIB, "db": 200 * MIB, "gate": 100 * MIB, "standin": 100 * MIB}
SERVICES = ("app", "db", "gate", "standin")

# Every prompt must take the app's streaming chat route (routing.is_chat_request) and none a code route or the agent: the agent
# sends tools, and the stand-in counts those. tests/test_w9_loadtest.py checks each one.
PROMPTS = (
    "give me one tip for a calm evening", "name three colours that go well with green",
    "what is a good way to learn a new word?", "suggest a short stretch to loosen the shoulders",
    "what is the capital of Portugal?", "what is a good snack for a long walk?", "describe the sound of rain in one sentence",
    "recommend a quiet hobby for winter", "what is a haiku?", "explain what a prime number is",
    "give me a fun fact about octopuses", "how many minutes are in a week?", "suggest a name for a small fern",
    "what rhymes with window?", "describe a lighthouse in ten words", "describe the colour of the sea at dawn",
    "why is the sky blue?", "tell me a short riddle", "what is a good breathing exercise?",
    "name two flowers that grow in shade")
ITEMS = ("oil the hinges", "call the florist", "pack the camera", "return library books", "sharpen pencils",
         "book the dentist", "mend the fence", "sort the seeds", "label the jars", "clean the lens")
READS = ("/api/me", "/api/todos", "/api/chat", "/api/usage", "/api/notes")


def load_e2e():
    spec = importlib.util.spec_from_file_location("demo_e2e", DEMO / "e2e.py")
    module = importlib.util.module_from_spec(spec)
    wrote, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = wrote
    return module


E2E = load_e2e()


# --- nothing secret is saved ------------------------------------------------------------------------------------------

SECRET_NAME = re.compile(r"SECRET|PASSWORD|TOKEN|KEY", re.I)
URL_PASSWORD = re.compile(r"(postgres(?:ql)?://[^:/\s]+:)[^@\s]+@")
KEY_VALUE = re.compile(r"(?i)\b([A-Z_]*(?:SECRET|PASSWORD|TOKEN|API_KEY)[A-Z_]*)\s*[=:]\s*\S+")
COOKIE = re.compile(r"(?i)\b((?:set-)?cookie)\s*:[^\n]*")


def load_secrets(env_file: Path = ENV_FILE) -> list[str]:
    """The values in the settings file that are secrets (never printed, only used to remove them from output)."""
    values = []
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if SECRET_NAME.search(name) and not line.lstrip().startswith("#") and len(value.strip()) >= 6:
                values.append(value.strip())
    except OSError:
        pass
    return values


def redact(text: str, secrets=()) -> str:
    for value in sorted(secrets, key=len, reverse=True):
        text = text.replace(value, "[redacted]")
    text = URL_PASSWORD.sub(r"\1[redacted]@", text)
    text = KEY_VALUE.sub(lambda m: f"{m.group(1)}=[redacted]", text)
    return COOKIE.sub(lambda m: f"{m.group(1)}: [redacted]", text)


def save_text(path: Path, text: str, secrets=()) -> None:
    path.write_text(redact(text, secrets), encoding="utf-8", newline="\n")


def files_with_secrets(root: Path, secrets) -> list[str]:
    """Every file under root that holds a secret value (the check run on the results before they are reported)."""
    found = []
    needles = [s.encode("utf-8") for s in secrets if s]
    for path in root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            if any(n in data for n in needles):
                found.append(path.relative_to(root).as_posix())
    return found


class Log:
    def __init__(self, path: Path | None = None, secrets=()):
        self.path, self.secrets = path, secrets

    def __call__(self, message: str) -> None:
        message = redact(message, self.secrets)
        print(message, flush=True)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(message + "\n")


# --- the shared daily budget ------------------------------------------------------------------------------------------

class BudgetCeiling(Exception):
    """The next message would take this run past CEILING."""


class Budget:
    """Every message goes through reserve() and settle(). A message given back (the model was busy, or the guest's own
    message still running) is not counted; one in flight is, so two at once can't both slip under the ceiling."""

    def __init__(self, ceiling: int = CEILING):
        self.ceiling, self.counted, self.pending, self.given_back = ceiling, 0, 0, 0
        self.by_purpose: dict[str, int] = {}
        self.lock = threading.Lock()

    def reserve(self, purpose: str) -> None:
        with self.lock:
            if self.counted + self.pending + 1 > self.ceiling:
                raise BudgetCeiling(f"{self.counted} counted and {self.pending} in flight: the ceiling is {self.ceiling}")
            self.pending += 1

    def settle(self, purpose: str, counted: bool) -> None:
        with self.lock:
            self.pending -= 1
            if counted:
                self.counted += 1
                self.by_purpose[purpose] = self.by_purpose.get(purpose, 0) + 1
            else:
                self.given_back += 1

    def snapshot(self) -> dict:
        with self.lock:
            return {"counted": self.counted, "given_back": self.given_back, "in_flight": self.pending,
                    "ceiling": self.ceiling, "daily_limit": DAILY_MESSAGES, "by_purpose": dict(self.by_purpose)}


# --- what was asked and what came back --------------------------------------------------------------------------------

class Recorder:
    """Every request: who (g1..g10, never an id or a cookie), what, when, how long, what came back."""

    def __init__(self, path: Path | None = None, secrets=()):
        self.rows, self.lock, self.secrets = [], threading.Lock(), secrets
        self.file = path.open("a", encoding="utf-8", newline="\n") if path is not None else None

    def add(self, **row) -> dict:
        row = {"at": round(time.time(), 3), **row}
        with self.lock:
            self.rows.append(row)
            if self.file is not None:
                self.file.write(redact(json.dumps(row), self.secrets) + "\n")
                self.file.flush()
        return row

    def where(self, kind: str, **match) -> list[dict]:
        with self.lock:
            return [r for r in self.rows if r.get("kind") == kind and all(r.get(k) == v for k, v in match.items())]

    def close(self) -> None:
        if self.file is not None:
            self.file.close()


def percentile(values, share: float) -> float | None:
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, max(0, math.ceil(share * len(values)) - 1))]


def why(outcome: dict) -> str:
    """What came back, for a check's detail: the class, the HTTP status and code, and the start of the app's own words."""
    parts = [outcome.get("class") or "no reply", outcome.get("status"), outcome.get("code"), str(outcome.get("text") or "")[:100]]
    return " ".join(str(p) for p in parts if p)


def visitor_ip(n: int) -> str:
    """A simulated visitor address (RFC 5737's 198.51.100.0/24): guests 1-3 are one visitor, the others one each."""
    return "198.51.100.1" if n <= 3 else f"198.51.100.{n}"


class Guest(E2E.Visitor):
    """One test guest: its own cookies, a simulated visitor address, every request timed and recorded."""

    def __init__(self, label: str, base: str, origin: str, ip: str, budget: Budget, recorder: Recorder):
        super().__init__(base, origin)
        self.label, self.ip, self.budget, self.recorder = label, ip, budget, recorder
        self.item = None

    def _request(self, method, path, body=None):
        request = super()._request(method, path, body)
        request.add_header("X-Forwarded-For", self.ip)  # simulated: only the app's rate-limit logic reads it
        return request

    def sign_in(self) -> tuple[int, str | None]:
        started = time.monotonic()
        status, body = self.call("POST", "/auth/guest")
        code = body.get("error", {}).get("code") if isinstance(body, dict) else None
        self.recorder.add(kind="sign_in", guest=self.label, status=status, code=code,
                          seconds=round(time.monotonic() - started, 3))
        return status, code

    def read(self, path: str) -> int:
        started = time.monotonic()
        try:
            status, _ = self.call("GET", path, timeout=30)
        except OSError:
            status = 0
        self.recorder.add(kind="read", guest=self.label, path=path, status=status,
                          seconds=round(time.monotonic() - started, 3))
        return status

    def say(self, text: str, purpose: str, *, abort: bool = False, started: threading.Event | None = None,
            timeout: float = 300) -> dict:
        """One chat message, through the budget. Outcome class: answer, command, busy_provider, busy_self, limit,
        aborted (the stream was dropped on purpose once the model was called) or error. The app tells the browser the
        stage and then the whole reply: in this configuration it sends no partial text (no delta events)."""
        self.budget.reserve(purpose)
        t0 = time.monotonic()
        marks: dict[str, float] = {}
        outcome = {"class": "error", "status": None}
        counted = True
        try:
            with self.opener.open(self._request("POST", "/api/chat/messages", {"text": text}), timeout=timeout) as r:
                outcome["status"] = r.status
                marks["headers"] = time.monotonic() - t0
                event = None
                for raw in r:
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith("event: "):
                        event = line[7:]
                        marks.setdefault("first_event", time.monotonic() - t0)
                    elif line.startswith("data: "):
                        if event == "status":  # the app tells the browser when the model has been called ("model": true)
                            try:
                                thinking = bool(json.loads(line[6:]).get("model"))
                            except ValueError:
                                thinking = False
                            if thinking:
                                marks.setdefault("model_started", time.monotonic() - t0)
                                if started is not None:
                                    started.set()  # now the model is held: a second message will find it busy
                                if abort:
                                    outcome["class"] = "aborted"
                                    break
                        elif event == "delta":
                            marks.setdefault("first_delta", time.monotonic() - t0)
                            if abort:
                                outcome["class"] = "aborted"
                                break
                        elif event == "done":
                            done = json.loads(line[6:])
                            reply = str(done.get("text") or "").lower()
                            if done.get("kind") == "error" and ("you already have" in reply or "still being answered" in reply):
                                outcome["class"] = "busy_self"  # this guest's own message is still running
                                counted = False
                            elif done.get("kind") == "error" and "busy" in reply:
                                outcome["class"] = "busy_provider"  # the model is held by someone else's message
                                counted = False
                            elif (done.get("kind") == "error" and "per-minute model budget" in reply
                                  and "try again in about" in reply and "partway" not in reply):
                                outcome["class"] = "held_back"  # nothing was sent and the app gives the message back
                                counted = False
                            elif done.get("kind") == "error":
                                outcome["class"] = "error"
                            elif "today's message limit" in reply or "session's message limit" in reply:
                                outcome["class"] = "limit"  # the day's allowance is used up: a failure of this run
                            else:
                                outcome["class"] = "answer" if done.get("model") else "command"
                            outcome["text"] = str(done.get("text") or "")[:200]
                            break
        except urllib.error.HTTPError as exc:
            outcome["status"] = exc.code
            try:
                code = json.loads(exc.read().decode() or "{}").get("error", {}).get("code")
            except ValueError:
                code = None
            outcome["code"] = code
            outcome["class"] = "busy_self" if exc.code == 409 else "limit" if exc.code == 429 else "error"
            counted = False
        except (OSError, ValueError) as exc:
            outcome["error"] = type(exc).__name__
        finally:
            if started is not None:
                started.set()  # whatever happened, nobody keeps waiting for it
            self.budget.settle(purpose, counted)
            seconds = time.monotonic() - t0
            self.recorder.add(kind="message", guest=self.label, purpose=purpose, seconds=round(seconds, 3),
                              first_event_s=round(marks["first_event"], 3) if "first_event" in marks else None,
                              model_started_s=round(marks["model_started"], 3) if "model_started" in marks else None,
                              first_delta_s=round(marks["first_delta"], 3) if "first_delta" in marks else None,
                              counted=counted, **{k: v for k, v in outcome.items() if k != "text"},
                              **({"detail": str(outcome.get("text") or "")[:100]}
                                 if outcome["class"] not in ("answer", "command") else {}))
        return outcome


# --- the schedule and the run -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Schedule:
    ramp_step_s: float = 60.0  # one more guest each step: 10 steps
    soak_s: float = 900.0
    message_every_s: float = 45.0  # a model message in the soak
    read_every_s: float = 6.0  # each guest reads one page
    cancel_at: tuple = (240.0, 480.0, 720.0)  # into the soak: the next message is dropped after its first words
    busy_steps: tuple = (2, 4, 6, 8, 10)  # ramp steps that get a provider-busy probe
    probe_after_s: float = 1.0  # a probe goes this long after the first message has started
    probe_every: int = 3  # soak: messages k with k % 3 == 1 get a provider-busy probe (7 of 20)
    same_guest_at: tuple = (3, 9, 15)  # soak: messages that get a second one from the same guest

    def scaled(self, factor: float) -> "Schedule":
        return replace(self, ramp_step_s=self.ramp_step_s * factor, soak_s=self.soak_s * factor,
                       message_every_s=self.message_every_s * factor, read_every_s=self.read_every_s * factor,
                       cancel_at=tuple(c * factor for c in self.cancel_at), probe_after_s=max(0.15, self.probe_after_s * factor))


class Load:
    def __init__(self, base: str, origin: str, schedule: Schedule, budget: Budget, recorder: Recorder,
                 abort: threading.Event | None = None, clock=time.monotonic, sleep=time.sleep):
        self.base, self.origin, self.schedule, self.budget, self.recorder = base, origin, schedule, budget, recorder
        self.abort = abort or threading.Event()
        self.clock, self.sleep = clock, sleep
        self.guests: list[Guest] = []
        self.checks: list[tuple[str, bool, str]] = []
        self.stop_reads = threading.Event()
        self.threads: list[threading.Thread] = []
        self.prompt_n = 0
        self.stopped_by_ceiling = False

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append((name, bool(ok), detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
        return bool(ok)

    def wait_until(self, target: float) -> bool:
        """Sleep until the clock reads target; False when the run was told to stop."""
        while not self.abort.is_set():
            left = target - self.clock()
            if left <= 0:
                return True
            self.sleep(min(0.25, left))
        return False

    def new_guest(self, n: int, ip: str | None = None) -> Guest:
        return Guest(f"g{n}", self.base, self.origin, ip or visitor_ip(n), self.budget, self.recorder)

    def prompt(self) -> str:
        text = PROMPTS[self.prompt_n % len(PROMPTS)]
        self.prompt_n += 1
        return text

    # A. the registration limits, as they are
    def registration_limits(self) -> None:
        print("== A. registration limits (the real limits, unchanged)")
        for n in (1, 2, 3):
            guest = self.new_guest(n)
            self.guests.append(guest)
            status, code = guest.sign_in()
            self.check(f"guest {n} from one visitor starts", status == 201, f"HTTP {status} {code or ''}".strip())
        status, code = self.new_guest(99, visitor_ip(1)).sign_in()
        self.check("a 4th guest from that visitor is refused", status == 429 and code == "visitor_limit",
                   f"HTTP {status} {code}")

    def reader(self, guest: Guest, offset: float) -> None:
        end_wait = self.schedule.read_every_s
        if self.stop_reads.wait(offset) or self.abort.is_set():
            return
        n = 0
        while not self.stop_reads.is_set() and not self.abort.is_set():
            guest.read(READS[n % len(READS)])
            n += 1
            self.stop_reads.wait(end_wait)

    def start_reading(self, index: int) -> None:
        thread = threading.Thread(target=self.reader, args=(self.guests[index], index * self.schedule.read_every_s / GUESTS),
                                  daemon=True, name=f"reads-g{index + 1}")
        thread.start()
        self.threads.append(thread)

    def model_message(self, guest: Guest, purpose: str, *, prober: Guest | None = None, same_guest: bool = False,
                      abort: bool = False) -> dict:
        """A model message, with a second one sent while it is being answered when asked for."""
        started, result = threading.Event(), {}
        thread = threading.Thread(target=lambda: result.update(guest.say(self.prompt(), purpose, started=started, abort=abort)),
                                  daemon=True)
        thread.start()
        probe = None
        if prober is not None or same_guest:
            started.wait(60)
            self.sleep(self.schedule.probe_after_s)
            who = guest if same_guest else prober
            probe = who.say(self.prompt(), "busy_probe_self" if same_guest else "busy_probe")
            expected = "busy_self" if same_guest else "busy_provider"
            self.check(f"{'the same guest' if same_guest else 'another guest'}'s second message is refused as busy",
                       probe.get("class") == expected, f"{who.label}: {why(probe)}")
        thread.join(300)
        return result

    # B. the ramp
    def ramp(self) -> None:
        print("== B. ramp: one more guest each step, up to 10")
        start = self.clock()
        for step in range(1, GUESTS + 1):
            if not self.wait_until(start + (step - 1) * self.schedule.ramp_step_s):
                return
            if step > 3:
                guest = self.new_guest(step)
                self.guests.append(guest)
                status, code = guest.sign_in()
                if not self.check(f"guest {step} signs in", status == 201, f"HTTP {status} {code or ''}".strip()):
                    return
            guest = self.guests[step - 1]
            self.start_reading(step - 1)
            guest.item = ITEMS[step - 1]
            try:
                wrote = guest.say(f"add {guest.item} to my list", "persist")
                self.check(f"guest {step}'s to-do is saved by code", wrote.get("class") == "command"
                           and guest.item in str(wrote.get("text", "")), why(wrote))
                prober = self.guests[step - 2] if step in self.schedule.busy_steps and step > 1 else None
                answer = self.model_message(guest, "ramp", prober=prober)
                self.check(f"guest {step} gets a streamed answer", answer.get("class") in ("answer", "held_back"),
                           why(answer))
            except BudgetCeiling as exc:
                self.stopped_by_ceiling = True
                self.check("the message ceiling holds", True, str(exc))
                return
        self.check("10 guests are active", len(self.guests) == GUESTS)
        self.wait_until(start + GUESTS * self.schedule.ramp_step_s)  # the soak starts one step after the last guest joined

    # the soak
    def soak(self) -> None:
        print("== soak: 10 guests, steady load")
        start, cancels = self.clock(), list(self.schedule.cancel_at)
        slots = int(self.schedule.soak_s / self.schedule.message_every_s)
        for k in range(slots):
            if not self.wait_until(start + k * self.schedule.message_every_s):
                return
            guest = self.guests[k % len(self.guests)]
            elapsed = self.clock() - start
            abort = bool(cancels) and elapsed >= cancels[0]
            if abort:
                cancels.pop(0)
            prober = self.guests[(k + 1) % len(self.guests)] if not abort and k % self.schedule.probe_every == 1 else None
            same = not abort and prober is None and k in self.schedule.same_guest_at
            try:
                answer = self.model_message(guest, "soak", prober=prober, same_guest=same, abort=abort)
            except BudgetCeiling as exc:
                self.stopped_by_ceiling = True
                self.check("the message ceiling holds", True, str(exc))
                break
            expected = ("aborted", "held_back") if abort else ("answer", "held_back")
            self.check(f"soak message {k + 1}{' (dropped on purpose)' if abort else ''}",
                       answer.get("class") in expected, why(answer))
        self.wait_until(start + self.schedule.soak_s)
        self.stop_reads.set()
        for thread in self.threads:
            thread.join(10)

    def persistence(self, after: str) -> None:
        print(f"== persistence after {after}")
        signed_in = [g.label for g in self.guests if g.call("GET", "/api/me")[0] == 200]
        have_item = [g.label for g in self.guests if g.item and g.item in " ".join(g.todos())]
        self.check(f"after {after}: every guest is still signed in", len(signed_in) == len(self.guests),
                   f"{len(signed_in)}/{len(self.guests)}")
        self.check(f"after {after}: every guest's to-do is there", len(have_item) == len(self.guests),
                   f"{len(have_item)}/{len(self.guests)}")

    def eleventh_guest(self) -> None:
        print("== A. registration limits, again with 10 guests alive")
        status, code = self.new_guest(11).sign_in()
        self.check("an 11th guest is refused", status == 429 and code == "demo_full", f"HTTP {status} {code}")

    def run(self, between=None) -> None:
        self.registration_limits()
        if all(ok for _, ok, _ in self.checks):
            self.ramp()
        if len(self.guests) == GUESTS and not self.abort.is_set() and not self.stopped_by_ceiling:
            self.soak()
        self.stop_reads.set()
        if self.guests and not self.abort.is_set():
            self.persistence("the soak")
            if between is not None:
                between(self)
            self.eleventh_guest()


# --- what happened ----------------------------------------------------------------------------------------------------

def summarize(recorder: Recorder, budget: Budget) -> dict:
    rows = list(recorder.rows)
    messages = [r for r in rows if r["kind"] == "message"]
    reads = [r for r in rows if r["kind"] == "read"]
    classes: dict[str, int] = {}
    for r in messages:
        classes[r["class"]] = classes.get(r["class"], 0) + 1
    answers = [r for r in messages if r["class"] == "answer"]

    def stats(values):
        return {"n": len(values), "p50": percentile(values, .5), "p95": percentile(values, .95),
                "p99": percentile(values, .99), "max": max(values) if values else None}

    return {"messages": classes, "budget": budget.snapshot(),
            "answer_seconds": stats([r["seconds"] for r in answers]),
            "answer_model_started_s": stats([r["model_started_s"] for r in answers if r.get("model_started_s") is not None]),
            "answer_first_delta_s": stats([r["first_delta_s"] for r in answers if r.get("first_delta_s") is not None]),
            "read_seconds": stats([r["seconds"] for r in reads]),
            "reads": len(reads), "read_failures": sum(1 for r in reads if r["status"] != 200),
            "model_errors": sum(1 for r in messages if r["class"] in ("error", "limit"))}


def evaluate(peaks: dict, events: dict, restarts: dict, load: dict, checks, abort_reason: str | None) -> list[tuple]:
    """(verdict, what, detail) lines; verdict is PASS, WARN or FAIL."""
    out = []
    for name in SERVICES:
        peak, cap = peaks.get(name), CAPS[name]
        if peak is None:
            out.append(("FAIL", f"{name} memory peak", "never measured"))
            continue
        detail = f"{peak / MIB:.0f} MiB of {cap / MIB:.0f} MiB"
        if peak >= cap:
            out.append(("FAIL", f"{name} memory peak", detail))
        elif peak >= PASS_BELOW[name]:
            out.append(("WARN", f"{name} memory peak", detail + f" (pass is under {PASS_BELOW[name] / MIB:.0f})"))
        else:
            out.append(("PASS", f"{name} memory peak", detail))
        e = events.get(name) or {}
        kills = int(e.get("oom_kill", 0) or 0) + int(e.get("oom", 0) or 0)
        out.append(("FAIL" if kills else "PASS", f"{name} out-of-memory events", str(kills)))
        if int(e.get("max", 0) or 0):
            out.append(("WARN", f"{name} reached its memory limit (memory.events max)", str(e["max"])))
        out.append(("FAIL" if restarts.get(name) else "PASS", f"{name} restarts", str(restarts.get(name, 0))))
    counted = load["budget"]["counted"]
    out.append(("PASS" if counted <= CEILING else "FAIL", "messages counted", f"{counted} of the ceiling {CEILING} (day: {DAILY_MESSAGES})"))
    out.append(("PASS" if not load["read_failures"] else "FAIL", "page reads that failed", str(load["read_failures"])))
    out.append(("PASS" if not load["model_errors"] else "FAIL", "messages that errored", str(load["model_errors"])))
    held = load.get("messages", {}).get("held_back", 0)
    out.append(("WARN" if held else "PASS", "messages the per-minute budget held back (given back by the app)", str(held)))
    failed = [name for name, ok, _ in checks if not ok]
    out.append(("PASS" if not failed else "FAIL", "scenario checks", f"{len(checks) - len(failed)}/{len(checks)}"
                + (f"; failed: {failed}" if failed else "")))
    out.append(("FAIL" if abort_reason else "PASS", "run completed without an abort", abort_reason or "yes"))
    return out


# --- watching this computer and the containers ------------------------------------------------------------------------

class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]


def windows_memory() -> dict:
    """Available RAM and the commit charge, in bytes (GlobalMemoryStatusEx: no subprocess, no extra package)."""
    try:
        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
    except AttributeError as exc:
        raise OSError("not Windows") from exc
    return {"available": status.available, "total": status.total, "commit_limit": status.page_total,
            "committed": status.page_total - status.page_available}


def parse_tasklist(text: str) -> int | None:
    """The working set of vmmemWSL in bytes from `tasklist /FO CSV /NH` output."""
    for line in text.splitlines():
        try:
            fields = next(csv.reader([line]))
        except StopIteration:
            continue
        if len(fields) >= 5 and fields[0].lower().startswith("vmmem"):
            digits = re.sub(r"\D", "", fields[4])
            return int(digits) * 1024 if digits else None
    return None


def vmmem_bytes() -> int | None:
    done = subprocess.run(["tasklist", "/FI", "IMAGENAME eq vmmemWSL.exe", "/FO", "CSV", "/NH"], capture_output=True,
                          text=True, timeout=10)
    return parse_tasklist(done.stdout)


# Read inside a container (not in a WSL distribution): its own cgroup's memory and CPU, its processes' resident memory, and
# the virtual machine's memory as the kernel reports it. CG and PROC let a test point it at a made-up tree.
CGROUP_SCRIPT = r"""CG=${CG:-/sys/fs/cgroup}; PROC=${PROC:-/proc}
for f in memory.current memory.peak memory.max memory.swap.current pids.current; do echo "$f $(cat $CG/$f 2>/dev/null)"; done
echo events; cat $CG/memory.events 2>/dev/null
echo stat; grep -E '^(anon|file|shmem|kernel|sock) ' $CG/memory.stat 2>/dev/null
echo cpu; grep '^usage_usec' $CG/cpu.stat 2>/dev/null
echo rss; for p in $PROC/[0-9]*; do n=$(cat $p/comm 2>/dev/null); v=$(grep '^VmRSS' $p/status 2>/dev/null); [ -n "$v" ] && echo "${p##*/} $n $v"; done
echo meminfo; grep -E '^(MemTotal|MemAvailable|Cached|SwapTotal|SwapFree):' $PROC/meminfo 2>/dev/null
true
"""


def _int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def parse_cgroup(text: str) -> dict:
    out: dict = {"events": {}, "stat": {}, "rss": {}, "meminfo": {}}
    section = "head"
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line in ("events", "stat", "cpu", "rss", "meminfo"):
            section = line
            continue
        words = line.split()
        if section == "head" and len(words) >= 1:
            out[words[0]] = _int(words[1]) if len(words) > 1 else None
            if len(words) > 1 and words[1] == "max":
                out[words[0]] = "max"
        elif section in ("events", "stat") and len(words) == 2:
            out[section][words[0]] = _int(words[1])
        elif section == "cpu" and len(words) == 2:
            out["cpu_usec"] = _int(words[1])
        elif section == "rss" and len(words) >= 4:
            out["rss"][words[0]] = {"name": words[1], "kb": _int(words[-2])}
        elif section == "meminfo" and len(words) >= 2:
            out["meminfo"][words[0].rstrip(":")] = _int(words[1])
    return out


def read_container(container: str, runner=subprocess.run, timeout: float = 8) -> dict:
    done = runner(["docker", "exec", container, "sh", "-c", CGROUP_SCRIPT], capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise OSError(f"docker exec failed: {done.stderr.strip()[-120:]}")
    parsed = parse_cgroup(done.stdout)
    if parsed.get("memory.current") is None:
        raise OSError("no cgroup memory.current")
    return parsed


class RamWatch:
    """Available RAM under the floor for `consecutive` samples in a row: stop. One good sample starts the count again."""

    def __init__(self, floor: float = RAM_FLOOR_GIB * GIB, consecutive: int = RAM_CONSECUTIVE):
        self.floor, self.consecutive, self.low, self.reason = floor, consecutive, 0, None

    def feed(self, available: float) -> bool:
        self.low = self.low + 1 if available < self.floor else 0
        if self.low >= self.consecutive:
            self.reason = (f"available RAM was under {self.floor / GIB:.1f} GiB in {self.low} samples in a row "
                           f"(last {available / GIB:.2f} GiB)")
            return True
        return False


class Sampler(threading.Thread):
    """Every `interval` seconds: this computer's available RAM and commit charge, the Docker virtual machine's working
    set, and each container's cgroup. One JSON line a sample. Sets abort_reason (and the abort event) on low RAM for three
    samples in a row, any out-of-memory event, or five failed samples in a row; it keeps sampling afterwards."""

    def __init__(self, path: Path | None, containers: dict, *, abort: threading.Event | None = None, memory=windows_memory,
                 vmmem=vmmem_bytes, interval: float = SAMPLE_S, watch: RamWatch | None = None, clock=time.monotonic,
                 secrets=(), failures: int = SAMPLE_FAILURES):
        super().__init__(daemon=True, name="sampler")
        self.containers, self.memory, self.vmmem, self.interval = containers, memory, vmmem, interval
        self.abort, self.watch, self.clock, self.secrets = abort or threading.Event(), watch or RamWatch(), clock, secrets
        self.failure_limit, self.failed_in_row = failures, 0
        self.stop_event = threading.Event()
        self.abort_reason: str | None = None
        self.ticks = self.late = 0
        self.max_gap = 0.0
        self.peaks: dict[str, int] = {}
        self.last_events: dict[str, dict] = {}
        self.min_available: float | None = None
        self.file = path.open("a", encoding="utf-8", newline="\n") if path is not None else None
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(containers) + 2)

    def _trip(self, reason: str) -> None:
        if self.abort_reason is None:
            self.abort_reason = reason
        self.abort.set()

    def sample(self) -> dict:
        wall = self.pool.submit(self.memory)
        vm = self.pool.submit(self.vmmem)
        reads = {name: self.pool.submit(read) for name, read in self.containers.items()}
        record: dict = {"t": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),
                        "mono": round(self.clock(), 3)}
        failed = False
        try:
            record["windows"] = wall.result(timeout=10)
        except Exception as exc:
            record["windows"] = {"error": type(exc).__name__}
            failed = True
        try:
            record["vmmem"] = vm.result(timeout=10)
        except Exception:
            record["vmmem"] = None
        record["containers"] = {}
        for name, future in reads.items():
            try:
                record["containers"][name] = future.result(timeout=15)
            except Exception as exc:
                record["containers"][name] = {"error": f"{type(exc).__name__}: {str(exc)[:80]}"}
                failed = True
        record["failed"] = failed
        return record

    def handle(self, record: dict) -> None:
        windows = record["windows"]
        if "available" in windows:
            self.min_available = windows["available"] if self.min_available is None else min(self.min_available,
                                                                                            windows["available"])
            if self.watch.feed(windows["available"]):
                self._trip(self.watch.reason)
        self.failed_in_row = self.failed_in_row + 1 if record["failed"] else 0
        if self.failed_in_row >= self.failure_limit:
            self._trip(f"{self.failed_in_row} samples in a row could not be taken: the run can no longer be watched")
        for name, data in record["containers"].items():
            if "error" in data:
                continue
            peak = max(data.get("memory.peak") or 0, data.get("memory.current") or 0)
            self.peaks[name] = max(self.peaks.get(name, 0), peak)
            self.last_events[name] = data.get("events", {})
            kills = (data["events"].get("oom") or 0) + (data["events"].get("oom_kill") or 0)
            if kills:
                self._trip(f"{name}: out-of-memory event in memory.events ({data['events']})")

    def run(self) -> None:
        next_at, last_start = self.clock(), None
        while not self.stop_event.is_set():
            start = self.clock()
            if last_start is not None:
                self.max_gap = max(self.max_gap, start - last_start)
            last_start = start
            record = self.sample()
            self.ticks += 1
            self.handle(record)
            if self.file is not None:
                self.file.write(redact(json.dumps(record), self.secrets) + "\n")
                self.file.flush()
            next_at += self.interval
            delay = next_at - self.clock()
            if delay < 0:
                self.late += 1
                next_at = self.clock()
            else:
                self.stop_event.wait(delay)
        if self.file is not None:
            self.file.close()
        self.pool.shutdown(wait=False)

    def stop(self) -> None:
        self.stop_event.set()


# --- the Docker side --------------------------------------------------------------------------------------------------

FORBIDDEN = ("-v", "--volumes", "volume", "rm", "prune", "--remove-orphans")


class Stack:
    """The test project: compose.yaml and compose.loadtest.yaml under a name of its own. Nothing here removes a volume."""

    def __init__(self, project: str, runner=subprocess.run, env_file: Path = ENV_FILE):
        self.project, self.runner, self.env_file = project, runner, env_file

    def args(self, *words: str) -> list[str]:
        if any(w in FORBIDDEN for w in words):
            raise ValueError(f"not allowed in the load test: {words}")
        return ["docker", "compose", "--env-file", str(self.env_file), "-f", str(BASE_COMPOSE), "-f", str(OVERRIDE),
                "-p", self.project, *words]

    def compose(self, *words: str, ok: bool = True, timeout: float = 900):
        done = self.runner(self.args(*words), capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
        if ok and done.returncode:
            raise SystemExit(f"docker compose {' '.join(words[:3])} failed:\n{redact(done.stderr[-1500:], load_secrets())}")
        return done

    def container(self, service: str) -> str:
        return self.compose("ps", "-q", service).stdout.strip().splitlines()[0]


def docker(*words: str, ok: bool = True, timeout: float = 120):
    done = subprocess.run(["docker", *words], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if ok and done.returncode:
        raise SystemExit(f"docker {' '.join(words[:3])} failed: {done.stderr[-300:]}")
    return done


def ollama_state() -> dict:
    """Read-only: what Ollama has loaded (nothing is loaded by asking) and how big its log is."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=5) as r:
            loaded = [m.get("name") for m in json.load(r).get("models", [])]
    except OSError:
        loaded = None
    log = Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" / "server.log"
    return {"loaded": loaded, "log_bytes": log.stat().st_size if log.exists() else None}


def utc_midnight_soon(now: datetime.datetime, minutes: int = 45) -> bool:
    """The guest quotas reset at UTC midnight: not within the next `minutes`."""
    midnight = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (midnight - now) < datetime.timedelta(minutes=minutes)


def preflight(stack: Stack, out: Path, log: Log) -> bool:
    problems = []

    def need(name: str, ok: bool, detail: str = "") -> None:
        log(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
        if not ok:
            problems.append(name)

    log("== preflight")
    need("settings file exists", stack.env_file.exists(), stack.env_file.name)
    image = docker("image", "inspect", IMAGE, "--format", "{{.Id}}", ok=False)
    need("app image is built", image.returncode == 0, image.stdout.strip()[:30])
    standin = re.search(r"image:\s*(python:\S+)", OVERRIDE.read_text(encoding="utf-8")).group(1)
    need("stand-in image is already here (no download)", docker("image", "inspect", standin, ok=False).returncode == 0)
    others = docker("ps", "-a", "-q").stdout.split()
    need("no other container exists", not others, f"{len(others)} found")
    volumes = sorted(docker("volume", "ls", "-q").stdout.split())
    save_text(out / "volumes_before.txt", "\n".join(volumes) + "\n")
    need("existing volumes listed", True, f"{len(volumes)}")
    networks = docker("network", "ls", "-q").stdout.split()
    subnets = []
    if networks:
        for net in json.loads(docker("network", "inspect", *networks).stdout):
            subnets += [c.get("Subnet") for c in (net.get("IPAM") or {}).get("Config") or []]
    need("subnet 172.30.2.0/24 is free", "172.30.2.0/24" not in subnets)
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 8080))
        free = True
    except OSError:
        free = False
    need("127.0.0.1:8080 is free", free)
    available = windows_memory()["available"] / GIB
    need(f"available RAM is at least {RAM_START_GIB:g} GiB", available >= RAM_START_GIB, f"{available:.2f} GiB")
    state = ollama_state()
    need("Ollama has nothing loaded", state["loaded"] == [], str(state["loaded"]))
    save_text(out / "ollama_before.json", json.dumps(state))
    need("no UTC midnight in the next 45 minutes", not utc_midnight_soon(datetime.datetime.now(datetime.timezone.utc)))
    config = stack.compose("config", "--quiet", ok=False)
    need("the two compose files render", config.returncode == 0, redact(config.stderr[-200:], load_secrets()))
    return not problems


def gate_log_summary(text: str) -> dict:
    forwarded = [float(m.group(1)) for m in re.finditer(r"model forwarded \d+ ([0-9.]+)s", text)]
    return {"forwarded": len(forwarded), "dropped_by_app": len(re.findall(r"model dropped by the app", text)),
            "failed": len(re.findall(r"model failed", text)), "refused": len(re.findall(r"model refused", text)),
            "forwarded_p95_s": percentile(forwarded, .95)}


def standin_log_summary(text: str) -> dict:
    events = []
    for line in text.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    starts = [e for e in events if e.get("event") == "start"]
    return {"requests": len(starts), "done": sum(e.get("event") == "done" for e in events),
            "disconnected": sum(e.get("event") == "disconnected" for e in events),
            "with_tools": sum(bool(e.get("tools")) for e in starts),
            "peak_in_flight": max([e.get("in_flight", 0) for e in starts] or [0])}


def execute(args) -> int:
    stamp = args.stamp or time.strftime("%m%d-%H%M%S")
    project, out = f"pa-ramp-{stamp}", RESULTS / stamp
    out.mkdir(parents=True, exist_ok=False)
    secrets = load_secrets()
    log = Log(out / "run.log", secrets)
    stack = Stack(project)
    log(f"project {project}; results in {out}")
    if not preflight(stack, out, log):
        log("preflight failed: nothing was started")
        return 2
    schedule = Schedule().scaled(args.scale)
    budget, recorder, abort = Budget(), Recorder(out / "requests.jsonl", secrets), threading.Event()
    base, origin = "http://127.0.0.1:8080", "http://localhost:8080"
    sampler = events = None
    load = None
    status = 1
    try:
        stack.compose("up", "-d", "--no-build", "--pull", "never")
        if not E2E.wait_for_app(base):
            raise SystemExit("the app never answered")
        E2E.reach_checks(E2E.Project(project))
        sampler = Sampler(out / "samples.jsonl", {name: (lambda c=stack.container(name): read_container(c))
                                                  for name in SERVICES}, abort=abort, secrets=secrets)
        events = subprocess.Popen(["docker", "events", "--filter", "type=container", "--filter", "event=oom",
                                   "--filter", "event=die", "--filter", "event=restart", "--filter",
                                   f"label=com.docker.compose.project={project}", "--format", "{{json .}}"],
                                  stdout=(out / "docker_events.jsonl").open("w", encoding="utf-8"), stderr=subprocess.DEVNULL)
        sampler.start()
        load = Load(base, origin, schedule, budget, recorder, abort)

        def restart_and_back_up(run: Load) -> None:
            stack.compose("restart", "app")
            E2E.wait_for_app(base)
            run.persistence("an app restart")
            done = subprocess.run(["powershell", "-NoProfile", "-File", str(DEMO / "backup.ps1"), "-EnvFile",
                                   str(stack.env_file), "-Out", str(out)], capture_output=True, text=True,
                                  env={**os.environ, "COMPOSE_PROJECT_NAME": project}, timeout=300)
            run.check("backup.ps1 makes a dump while the guests are signed in", done.returncode == 0)

        load.run(between=restart_and_back_up)
        status = 0
    except BudgetCeiling as exc:
        log(f"stopped at the message ceiling: {exc}")
    finally:
        abort.set()
        if load is not None:
            load.stop_reads.set()
        if sampler is not None:
            sampler.stop()
            sampler.join(15)
        if events is not None:
            events.terminate()
        finish(stack, out, log, secrets, sampler, load, budget, recorder, project)
    return status


def finish(stack, out: Path, log: Log, secrets, sampler, load, budget, recorder, project: str) -> None:
    """Save everything, then stop the containers (never the volumes)."""
    recorder.close()
    for service in SERVICES:
        save_text(out / f"{service}.log", stack.compose("logs", "--no-color", "--no-log-prefix", service, ok=False).stdout,
                  secrets)
    ids = [i for i in docker("ps", "-a", "-q", "--filter", f"label=com.docker.compose.project={project}", ok=False).stdout.split()]
    state = docker("inspect", "--format", "{{.Name}} oom_killed={{.State.OOMKilled}} exit={{.State.ExitCode}} "
                   "restarts={{.RestartCount}}", *ids, ok=False).stdout if ids else ""
    save_text(out / "containers.txt", state, secrets)
    restarts = {}
    for line in state.splitlines():
        m = re.match(r"/?\S*?-(app|db|gate|standin)-\d+ .*restarts=(\d+)", line)
        if m:
            restarts[m.group(1)] = int(m.group(2))
    gate = gate_log_summary((out / "gate.log").read_text(encoding="utf-8"))
    standin = standin_log_summary((out / "standin.log").read_text(encoding="utf-8"))
    if sampler is not None and load is not None:
        summary = summarize(recorder, budget)
        verdicts = evaluate(sampler.peaks, sampler.last_events, restarts, summary, load.checks, sampler.abort_reason)
        report = {"summary": summary, "verdicts": verdicts, "gate": gate, "standin": standin,
                  "sampler": {"ticks": sampler.ticks, "late_ticks": sampler.late, "longest_gap_s": round(sampler.max_gap, 2),
                              "lowest_available_gib": round((sampler.min_available or 0) / GIB, 2)},
                  "abort_reason": sampler.abort_reason}
        save_text(out / "summary.json", json.dumps(report, indent=1, default=str), secrets)
        for verdict, what, detail in verdicts:
            log(f"  {verdict:4} {what}: {detail}")
        log(f"gate: {gate}\nstand-in: {standin}")
    stack.compose("down", "--timeout", "30", ok=False)  # containers and networks; the volume stays
    after = sorted(docker("volume", "ls", "-q", ok=False).stdout.split())
    before = (out / "volumes_before.txt").read_text(encoding="utf-8").split()
    log(f"volumes: {len(before)} before, {len(after)} now; all kept: {set(before) <= set(after)}; new: "
        f"{sorted(set(after) - set(before))}")
    log(f"Ollama before {json.loads((out / 'ollama_before.json').read_text())} / after {ollama_state()}")
    leaks = files_with_secrets(out, secrets)
    log(f"secrets found in saved files: {leaks or 'none'}")


def plan(args) -> str:
    stamp = args.stamp or "<MMDD-HHMMSS>"
    stack = Stack(f"pa-ramp-{stamp}")
    schedule = Schedule().scaled(args.scale)
    lines = ["DRY RUN: nothing was started. Add --execute to run it.", "",
             f"project pa-ramp-{stamp} (a new database volume pa-ramp-{stamp}_pgdata); results in backups/ramp/{stamp}", "",
             "commands:", "  " + " ".join(stack.args("up", "-d", "--no-build", "--pull", "never")),
             "  docker compose ... exec (what each container can reach), then the sampler (docker exec, every 2 s)",
             "  " + " ".join(stack.args("restart", "app")) + "   (after the soak)",
             "  powershell backup.ps1 (a dump while the guests are signed in)",
             "  " + " ".join(stack.args("logs", "--no-color", "--no-log-prefix", "<service>")) + "   (saved before stopping)",
             "  " + " ".join(stack.args("down", "--timeout", "30")) + "   (containers and networks only; the volume stays)", "",
             f"timeline: A registration limits; B ramp {GUESTS} steps of {schedule.ramp_step_s:g} s; soak {schedule.soak_s:g} s with a "
             f"message every {schedule.message_every_s:g} s; restart; persistence; 11th guest",
             f"messages: at most {CEILING} counted of the day's {DAILY_MESSAGES}; busy refusals given back are not counted",
             f"stops if available RAM < {RAM_FLOOR_GIB:g} GiB in {RAM_CONSECUTIVE} samples in a row, on any out-of-memory event, a "
             "restart, or 5 failed samples in a row"]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="10-guest ramp and soak with a stand-in model (prints its plan unless --execute).")
    parser.add_argument("--execute", action="store_true", help="really run it (needs Docker; creates a new project and volume)")
    parser.add_argument("--scale", type=float, default=1.0, help="shrinks every time in the schedule (1 = the planned run)")
    parser.add_argument("--stamp", help="project and results name; default is the time")
    args = parser.parse_args(argv)
    if not args.execute:
        print(plan(args))
        return 0
    return execute(args)


if __name__ == "__main__":
    sys.exit(main())
