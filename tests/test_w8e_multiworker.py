"""W8e: the API as separate server processes on one database (docs/w8-shared-infrastructure-plan.md §7).

Each "worker" is a real uvicorn process (tests/w8e_server.py), spawned on 127.0.0.1 with the whole API in database
mode, a fake model and a stand-in for Google. They share only the database: a SQLite file, or a fresh schema of the
local test PostgreSQL (PA_TEST_DATABASE_URL). Workers are stopped the hard way (the process is killed, as when a machine
dies), restarted, and given skewed clocks. The tests talk HTTP to them like a browser behind a load balancer: one
cookie, any worker. These tests may connect to 127.0.0.1 only (the "loopback" marker); no other address, no Neon,
Groq or Cloudflare.

Checked across workers:
- the daily message budget, each person's daily request limit and the shared provider limit are exact;
- the per-minute token window holds, and a 429 seen by one worker blocks every worker;
- the app-wide concurrency cap holds;
- signing out, and deleting the account, end the session on every worker;
- a task whose worker is killed mid-step is recovered by another worker (a write that happened is recognised and
  not repeated; a cut-off one runs again; an unknown one waits for the person) and finishes there;
- restarting every worker keeps the limits, the revocations, recovers the abandoned task, and shows the chat that
  was being answered as interrupted;
- two people at once never see or block each other, and deleting one account removes that person's rows only;
- an unreachable database refuses (503) and nothing reaches the model;
- workers with clocks 90 s fast and slow agree (PostgreSQL's clock decides)."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from pgtest import fresh_schema, requires_postgres

from personal_agent import db
from personal_agent.tenancy import Tenant

pytestmark = [pytest.mark.loopback]

REPO = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
SERVER = REPO / "tests" / "w8e_server.py"
GOOGLE = "https://accounts.google.com"
PUBLIC = "http://localhost:8000"  # the one origin the browser sees (the load balancer), whichever worker answers
PLAN = "plan my day: gym for 1 hour, groceries for 30 minutes"  # planned by code: no model call
GYM, GROCERIES = "gym for 1 hour", "groceries for 30 minutes"
PAIRS = [("swim for 1 hour", "bake for 30 minutes"), ("read for 1 hour", "cook for 30 minutes"),
         ("walk for 1 hour", "write for 30 minutes")]
BASE_ENV = {
    "GROQ_DEMO_API_KEY": "gsk_test_not_a_real_key_000000000000000000000000000",
    "PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": GOOGLE, "PA_STORAGE": "database",
    "PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3", "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6",
    "PA_SHARED_STATE": "database", "PA_API_PUBLIC_URL": PUBLIC,
    "PA_OIDC_CLIENT_ID": "w8e-test-client.apps.example.test",
    "PA_OIDC_CLIENT_SECRET": "w8e-test-client-secret-not-real-000",
    "PA_OIDC_METADATA_URL": GOOGLE + "/.well-known/openid-configuration",
    "PA_SESSION_SECRET": "w8e-test-session-secret-not-real-0123456789",  # shared by every worker, as in production
    "W8E_LEASE_S": "2", "W8E_SWEEP_S": "1",
}
DROP_ENV = ("GROQ_API_KEY", "PA_DATABASE_URL", "PA_DEMO_WEB_CONTACT", "WEB_CONCURRENCY", "RUN_LIVE", "RUN_LIVE_WEB")
BACKENDS = ["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])]


def tenant_id(who: str) -> str:
    return Tenant.from_claims(GOOGLE, f"w8e-{who}").id


def free_port() -> int:
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(check, timeout: float = 20.0, step: float = 0.1, what: str = "the condition"):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(step)
    raise AssertionError(f"timed out waiting for {what}")


class Worker:
    def __init__(self, name: str, env: dict, folder: Path):
        self.name, self.port = name, free_port()
        self.calls = folder / f"calls-{name}-{self.port}.log"
        self.log = folder / f"server-{name}-{self.port}.log"
        self.flag = folder / f"hang-{name}-{self.port}.flag"
        full = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
        full.update(env)
        full.update({"W8E_PORT": str(self.port), "W8E_CALLS_FILE": str(self.calls), "W8E_HANG_FLAG": str(self.flag)})
        self._out = open(self.log, "w", encoding="utf-8")
        self.proc = subprocess.Popen([PYTHON, str(SERVER)], env=full, cwd=str(REPO), stdout=self._out,
                                     stderr=subprocess.STDOUT)
        self.base = f"http://127.0.0.1:{self.port}"

    def ready(self, timeout: float = 90.0) -> None:
        def up():
            if self.proc.poll() is not None:
                raise AssertionError(f"worker {self.name} exited:\n{self.output()}")
            try:
                return httpx.get(self.base + "/healthz", timeout=2).status_code == 200
            except httpx.HTTPError:
                return False
        wait_for(up, timeout, 0.25, f"worker {self.name} to start")

    def model_calls(self) -> list[tuple[float, float]]:
        """(start, end) of every model call this worker made."""
        if not self.calls.exists():
            return []
        starts, out = [], []
        for line in self.calls.read_text(encoding="utf-8").splitlines():
            what, at = line.split()
            if what == "start":
                starts.append(float(at))
            else:
                out.append((starts.pop(0), float(at)))
        return out + [(s, float("inf")) for s in starts]

    def kill(self) -> None:
        """The process stops at once, as when its machine dies: no shutdown, no cleanup."""
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(30)

    def stop(self) -> None:
        self.kill()
        self._out.close()

    def output(self) -> str:
        self._out.flush()
        return self.log.read_text(encoding="utf-8", errors="replace")[-4000:]


class Person:
    """One browser: its session cookie goes to whichever worker the load balancer picks."""

    def __init__(self, who: str, cookie: str):
        self.who, self.cookie = who, cookie

    def headers(self, csrf: bool = False) -> dict:
        h = {"Cookie": f"pa_session={self.cookie}"}
        if csrf:
            h.update({"Origin": PUBLIC, "X-PA-CSRF": "1"})
        return h

    def get(self, worker: Worker, path: str, **kw) -> httpx.Response:
        return httpx.get(worker.base + path, headers=self.headers(), timeout=30, **kw)

    def post(self, worker: Worker, path: str, body: dict | None = None) -> httpx.Response:
        return httpx.post(worker.base + path, json=body, headers=self.headers(True), timeout=30)

    def delete(self, worker: Worker, path: str, body: dict | None = None) -> httpx.Response:
        return httpx.request("DELETE", worker.base + path, json=body, headers=self.headers(True), timeout=30)

    def send(self, worker: Worker, text: str) -> dict:
        """A chat message: {"status": http status, "events": [(event, data)], "done": the final reply or None}."""
        events: list[tuple[str, dict]] = []
        with httpx.stream("POST", worker.base + "/api/chat/messages", json={"text": text},
                          headers=self.headers(True), timeout=90) as r:
            if r.status_code != 200:
                r.read()
                return {"status": r.status_code, "events": [], "done": None, "body": r.json()}
            event = None
            for line in r.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: ") and event:
                    events.append((event, json.loads(line[6:])))
        done = next((data for event, data in events if event == "done"), None)
        return {"status": 200, "events": events, "done": done}

    def todos(self, worker: Worker) -> list[str]:
        return [t["title"] for t in self.get(worker, "/api/todos", params={"include_done": "true"}).json()["todos"]]


class Cluster:
    """Workers on one shared database, and the people using them."""

    def __init__(self, folder: Path, backend: str, pg: tuple[str, str] | None, env: dict):
        self.folder, self.backend, self.pg = folder, backend, pg
        self.env = {**BASE_ENV, "PA_DATABASE_PATH": str(folder / "shared.db"), "PA_DEMO_ROOT": str(folder / "root"),
                    **env}
        if pg:
            self.env.update({"W8E_DB_URL": pg[0], "W8E_DB_SCHEMA": pg[1]})
        self.workers: list[Worker] = []

    def spawn(self, *names: str, **extra) -> list[Worker]:
        started = [Worker(n, {**self.env, **{k: v for k, v in extra.items() if v is not None}}, self.folder)
                   for n in names]
        self.workers += started
        for w in started:
            w.ready()
        return started

    def database(self) -> db.Database:
        if self.pg:
            return db.Database.postgres(self.pg[0], schema=self.pg[1])
        return db.Database.sqlite(self.folder / "shared.db")

    def rows(self, sql: str, params: tuple = ()) -> list:
        with closing(self.database().connect()) as conn:
            return [tuple(r) for r in conn.execute(sql, params).fetchall()]

    def sign_in(self, who: str, start: Worker, finish: Worker | None = None) -> Person:
        """Google sign-in started on one worker and finished on another (the handshake cookie is sealed with the
        shared secret, so any worker can finish it)."""
        finish = finish or start
        r = httpx.get(start.base + "/auth/login", timeout=30)
        assert r.status_code == 302, r.text
        handshake = r.cookies.get("pa_oauth")
        q = parse_qs(urlsplit(r.headers["location"]).query)
        r = httpx.get(start.base + "/fake-google/authorize",
                      params={"state": q["state"][0], "nonce": q["nonce"][0], "who": who}, timeout=30)
        q = parse_qs(urlsplit(r.headers["location"]).query)
        r = httpx.get(finish.base + "/auth/callback", params={"code": q["code"][0], "state": q["state"][0]},
                      headers={"Cookie": f"pa_oauth={handshake}"}, timeout=30)
        assert r.status_code == 303 and r.headers["location"] == "/", (r.status_code, r.headers.get("location"))
        return Person(who, r.cookies["pa_session"])

    def model_calls(self) -> list[tuple[float, float]]:
        return sorted(c for w in self.workers for c in w.model_calls())

    def close(self) -> None:
        for w in self.workers:
            w.stop()


@pytest.fixture(params=BACKENDS)
def cluster(request, tmp_path):
    """make(**env) -> a Cluster on SQLite or a fresh local PostgreSQL schema; every worker is killed afterwards."""
    with contextlib.ExitStack() as stack:
        pg = stack.enter_context(fresh_schema()) if request.param == "postgres" else None
        made: list[Cluster] = []

        def make(**env) -> Cluster:
            c = Cluster(tmp_path, request.param, pg, {k: str(v) for k, v in env.items()})
            made.append(c)
            return c

        try:
            yield make
        finally:
            for c in made:
                c.close()


def parallel(jobs) -> list:
    results: list = [None] * len(jobs)
    errors: list = []

    def run(i, job):
        try:
            results[i] = job()
        except BaseException as exc:  # reported below, never lost in a thread
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i, job)) for i, job in enumerate(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(180)
    if errors:
        raise errors[0]
    return results


def answered(result: dict) -> bool:
    return result["status"] == 200 and result["done"] is not None and result["done"]["kind"] == "answer"


# --- shared limits ---

def test_daily_limits_are_exact_across_three_workers(cluster):
    # Only the daily limits may refuse here. The app-wide concurrency cap and the per-minute token window (each has its
    # own test below) refuse according to timing, and a refused message uses up one of a person's three tries, so on a
    # slow machine the day's budget was never reached. Room for all six people at once keeps them out of the way, and
    # puts six reservations of the same budget in flight together.
    c = cluster(PA_DEMO_DAILY_BUDGET=7, PA_USAGE_USER_DAILY_REQUESTS=2, PA_USAGE_PROVIDER_DAILY_REQUESTS=8,
                PA_DEMO_MAX_CONCURRENT=6, PA_DEMO_TOKENS_PER_MINUTE=7500, PA_DEMO_MAX_OUTPUT_TOKENS=350)
    workers = c.spawn("w1", "w2", "w3")
    people = [c.sign_in(f"p{i}", workers[i % 3], workers[(i + 1) % 3]) for i in range(6)]

    def drive(i, person):  # three messages, one after another, each on the next worker
        return [person.send(workers[(i + k) % 3], f"tell me fact number {k}") for k in range(3)]

    results = parallel([lambda i=i, p=p: drive(i, p) for i, p in enumerate(people)])
    replies = [r for per in results for r in per]
    assert len(replies) == 18 and all(r["status"] == 200 for r in replies), [r.get("body") for r in replies]
    done = sum(answered(r) for r in replies)
    calls = c.model_calls()
    assert done == len(calls) <= 7  # every answer is one model call, within the day's 7 messages
    for per in results:
        assert sum(answered(r) for r in per) <= 2  # each person's own 2 requests
    [(day_total,)] = c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'app_messages'")
    assert day_total == 7  # exactly the budget, though 18 were tried on three workers at once
    per_person = dict(c.rows("SELECT key, requests FROM pa_usage_totals WHERE scope = 'user'"))
    assert all(n <= 2 for n in per_person.values()) and sum(per_person.values()) == done
    [(provider,)] = c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'provider'")
    assert provider == done <= 8
    assert done == 7  # the whole budget bought answers: no refused message used any of it
    refused = [r["done"]["text"].lower() for r in replies if not answered(r)]
    # refused by the day's budget or the person's own limit, and by nothing else
    assert len(refused) == 11 and all("today's message limit" in t or "your daily limit" in t for t in refused), refused


def test_a_429_on_one_worker_blocks_every_worker(cluster):
    c = cluster()
    w1, w2, w3 = c.spawn("w1", "w2", "w3")
    alice, bob = c.sign_in("alice", w1), c.sign_in("bob", w2)
    first = alice.send(w1, "trigger429 please")
    assert first["done"] is not None and first["done"]["kind"] != "answer"
    assert len(w1.model_calls()) == 1  # Groq refused it (429): the window is now blocked for everyone
    for w in (w2, w3):
        reply = bob.send(w, "tell me a short joke")
        assert reply["done"] is not None and reply["done"]["kind"] != "answer"
    assert w2.model_calls() == [] and w3.model_calls() == []  # nothing was sent from the other workers
    [(state,)] = c.rows("SELECT state FROM pa_token_state")
    assert json.loads(state)["blocked_until"] > 0


def test_the_per_minute_window_holds_across_workers(cluster):
    c = cluster(PA_DEMO_TOKENS_PER_MINUTE=1500)
    workers = c.spawn("w1", "w2", "w3")
    people = [c.sign_in(f"p{i}", workers[i % 3]) for i in range(6)]
    replies = parallel([lambda i=i, p=p: p.send(workers[i % 3], "tell me something short") for i, p in
                        enumerate(people)])
    done = sum(answered(r) for r in replies)
    assert 1 <= done < 6  # some fit in the minute; the rest were refused, on whichever worker they arrived
    assert len(c.model_calls()) == done
    [(state,)] = c.rows("SELECT state FROM pa_token_state")
    assert sum(e[2] for e in json.loads(state)["entries"]) <= 1500  # never over the window


def test_the_app_wide_concurrency_cap_holds_across_workers(cluster):
    c = cluster(PA_DEMO_MAX_CONCURRENT=2, W8E_SLOW_S=3)
    workers = c.spawn("w1", "w2", "w3")
    people = [c.sign_in(f"p{i}", workers[i % 3]) for i in range(6)]
    replies = parallel([lambda i=i, p=p: p.send(workers[i % 3], "answer slowly please") for i, p in
                        enumerate(people)])
    calls = c.model_calls()
    overlap = max(sum(1 for s, e in calls if s <= t < e) for t, _ in calls)
    assert overlap <= 2  # never more than two answered at once, across all three workers
    done = sum(answered(r) for r in replies)
    assert done >= 2 and done == len(calls)
    busy = [r for r in replies if not answered(r)]
    assert busy and all(r["done"]["kind"] == "error" and "busy" in r["done"]["text"] for r in busy)


# --- sessions ---

def test_signing_out_on_one_worker_ends_the_session_on_every_worker(cluster):
    c = cluster()
    w1, w2, w3 = c.spawn("w1", "w2", "w3")
    alice = c.sign_in("alice", w1, w2)  # started on one worker, finished on another
    bob = c.sign_in("bob", w3)
    assert all(alice.get(w, "/api/me").status_code == 200 for w in (w1, w2, w3))
    assert alice.post(w1, "/auth/logout").status_code == 204
    assert [alice.get(w, "/api/me").status_code for w in (w1, w2, w3)] == [401, 401, 401]
    assert all(bob.get(w, "/api/me").status_code == 200 for w in (w1, w2, w3))  # nobody else is signed out
    # deleting the account ends every one of the person's sessions (two devices here), on every worker
    phone, laptop = c.sign_in("carol", w1), c.sign_in("carol", w2)
    assert phone.delete(w3, "/api/account", {"confirm": "DELETE"}).status_code == 204
    assert [p.get(w, "/api/me").status_code for p in (phone, laptop) for w in (w1, w2, w3)] == [401] * 6
    assert all(bob.get(w, "/api/me").status_code == 200 for w in (w1, w2, w3))


# --- tasks ---

def start_task(person: Person, plan_on: Worker, plan: str = PLAN) -> str:
    """A planned and approved task (planned by code: no model call). The planner leaves out to-dos the person already
    has, so a repeated plan needs new ones."""
    r = person.post(plan_on, "/api/tasks", {"request": plan, "client_token": os.urandom(8).hex()})
    assert r.status_code == 201, r.text
    task_id = r.json()["task"]["id"]
    fingerprint = person.get(plan_on, f"/api/tasks/{task_id}/preview").json()["fingerprint"]
    assert person.post(plan_on, f"/api/tasks/{task_id}/approve", {"fingerprint": fingerprint}).status_code == 200
    return task_id


def status(person: Person, worker: Worker, task_id: str) -> dict:
    r = person.get(worker, f"/api/tasks/{task_id}/status")
    assert r.status_code == 200, r.text
    return r.json()


def finish(person: Person, worker: Worker, task_id: str) -> dict:
    r = person.post(worker, f"/api/tasks/{task_id}/execute")
    assert r.status_code == 202, r.text
    return wait_for(lambda: (s := status(person, worker, task_id)) and not s["running"] and s, 30, 0.1,
                    "the task to stop running")


@pytest.mark.parametrize("cut,step_after,todos_after", [
    ("after", "succeeded", [GYM, GROCERIES]),  # the write happened: recognised, never repeated
    ("before", "failed", [GYM, GROCERIES]),  # cut off before its write: safe to run again
    ("twice", None, [GYM, GYM, GROCERIES]),  # can't tell: waits for the person
])
def test_a_task_whose_worker_is_killed_mid_step_is_recovered_by_another(cluster, cut, step_after, todos_after):
    c = cluster()
    [w2] = c.spawn("w2")
    [w1] = c.spawn("w1", W8E_HANG_ADD=cut)
    alice = c.sign_in("alice", w2)
    task_id = start_task(alice, w2)
    assert alice.post(w1, f"/api/tasks/{task_id}/execute").status_code == 202
    wait_for(w1.flag.exists, 30, 0.05, "worker 1 to be mid-step")
    assert status(alice, w2, task_id)["running"] is True  # worker 2 sees worker 1's run
    assert alice.post(w2, f"/api/tasks/{task_id}/execute").status_code == 409  # and never runs it twice
    time.sleep(3)
    assert status(alice, w2, task_id)["status"] == "running"  # a live worker keeps its lease, however long the step
    w1.kill()
    # the lease lapses (2 s here) and worker 2's sweep (every second) decides the cut-off step
    wait_for(lambda: status(alice, w2, task_id)["status"] == "waiting", 20, 0.2, "the sweep to recover the task")
    steps = alice.get(w2, f"/api/tasks/{task_id}").json()["steps"]
    if step_after is not None:
        assert steps[2]["status"] == step_after
        state = finish(alice, w2, task_id)
        assert state["status"] == "completed" and state["verification"] == "verified"
    else:
        assert steps[2]["needs"] == "decision"
        state = finish(alice, w2, task_id)
        assert state["status"] == "waiting" and state["needs_decision"] == [steps[2]["id"]]
    assert alice.todos(w2) == todos_after


# --- restarts ---

def test_restarting_every_worker_keeps_the_shared_state(cluster):
    c = cluster(W8E_SLOW_S=30)
    w1, w2 = c.spawn("w1", W8E_HANG_ADD="after")[0], c.spawn("w2")[0]
    alice, bob, carol, dave = (c.sign_in(who, w2) for who in ("alice", "bob", "carol", "dave"))
    assert answered(alice.send(w2, "tell me a short joke"))
    used = alice.get(w2, "/api/usage").json()
    assert bob.post(w2, "/auth/logout").status_code == 204
    task_id = start_task(dave, w2)
    assert dave.post(w1, f"/api/tasks/{task_id}/execute").status_code == 202
    wait_for(w1.flag.exists, 30, 0.05, "dave's task to be mid-step")
    talking = threading.Thread(target=lambda: carol.send(w1, "answer slowly please"), daemon=True)
    talking.start()
    wait_for(lambda: carol.get(w2, "/api/chat").json()["busy"], 30, 0.1, "carol's reply to be under way")
    [(day_total,)] = c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'app_messages'")

    w1.kill()
    w2.kill()  # every worker gone at once
    n1, n2 = c.spawn("n1", "n2")

    assert alice.get(n1, "/api/usage").json() == used  # nothing reset by the restart
    assert c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'app_messages'") == [(day_total,)]
    assert [bob.get(w, "/api/me").status_code for w in (n1, n2)] == [401, 401]  # still signed out
    assert alice.get(n2, "/api/me").status_code == 200
    chat = wait_for(lambda: (s := carol.get(n1, "/api/chat").json())["interrupted"] and s, 20, 0.2,
                    "carol's reply to show as interrupted")
    assert chat["busy"] is False and chat["last"] is None  # never resent, never shown as done
    dave.get(n2, "/api/tasks")  # the restarted worker's sweeper starts with its first task request
    wait_for(lambda: status(dave, n2, task_id)["status"] == "waiting", 20, 0.2, "the abandoned task to be recovered")
    assert finish(dave, n2, task_id)["status"] == "completed"
    assert dave.todos(n1) == [GYM, GROCERIES]
    # the next message is taken by a new worker once the dead worker's running-request slot lapses unrenewed (2 s
    # here, 120 s in production; before W8e it was 15 minutes)
    wait_for(lambda: answered(carol.send(n2, "tell me a short joke")), 10, 0.5, "carol's next message to be answered")


# --- people apart ---

def test_two_people_at_once_never_see_or_block_each_other(cluster):
    c = cluster()
    workers = c.spawn("w1", "w2", "w3")
    alice, bob = c.sign_in("alice", workers[0]), c.sign_in("bob", workers[1])

    def drive(person, offset):
        out = []
        for k, (a, b) in enumerate(PAIRS):
            w = workers[(k + offset) % 3]
            out.append(answered(person.send(w, f"tell me fact {k}")))
            task_id = start_task(person, workers[(k + offset + 1) % 3], f"plan my day: {a}, {b}")
            out.append(finish(person, workers[(k + offset + 2) % 3], task_id)["status"] == "completed")
        return out

    assert parallel([lambda: drive(alice, 0), lambda: drive(bob, 1)]) == [[True] * 6, [True] * 6]
    for person in (alice, bob):
        for w in workers:
            tasks = person.get(w, "/api/tasks").json()["tasks"]
            assert len(tasks) == 3
            assert person.todos(w) == [t for pair in PAIRS for t in pair]
    a, b = tenant_id("alice"), tenant_id("bob")
    owners = {row[0] for row in c.rows("SELECT owner FROM pa_task_leases")}
    assert owners == {a, b}
    assert {row[0] for row in c.rows("SELECT tenant_id FROM pa_chat_runs")} == {a, b}
    # deleting Alice's account removes her rows from every shared table, and nobody else's
    assert alice.delete(workers[2], "/api/account", {"confirm": "DELETE"}).status_code == 204
    assert {row[0] for row in c.rows("SELECT owner FROM pa_task_leases")} == {b}
    assert {row[0] for row in c.rows("SELECT tenant_id FROM pa_chat_runs")} == {b}
    assert {row[0] for row in c.rows("SELECT key FROM pa_usage_totals WHERE scope = 'user'")} == {b}
    assert c.rows("SELECT COUNT(*) FROM pa_session_floor WHERE tenant_id = ?", (b,)) == [(0,)]
    assert len(bob.get(workers[0], "/api/tasks").json()["tasks"]) == 3
    assert answered(bob.send(workers[0], "still here?"))


# --- the database unreachable ---

@pytest.mark.postgres
@requires_postgres
def test_an_unreachable_database_refuses_and_nothing_reaches_the_model(tmp_path):
    closed = free_port()  # nothing listens here
    with fresh_schema() as (url, schema):
        healthy = Cluster(tmp_path, "postgres", (url, schema), {})
        down = Cluster(tmp_path, "postgres", (f"postgresql://pa_test@127.0.0.1:{closed}/pa_test", schema), {})
        try:
            [w1] = healthy.spawn("w1")
            alice = healthy.sign_in("alice", w1)  # a valid cookie, sealed with the shared secret
            [dead] = down.spawn("dead")
            r = alice.get(dead, "/api/me")
            assert r.status_code == 503 and r.json()["error"]["code"] == "session_unverified"
            assert alice.send(dead, "tell me a short joke")["status"] == 503
            assert alice.post(dead, "/api/tasks", {"request": PLAN, "client_token": "abcdefgh"}).status_code == 503
            assert dead.model_calls() == []
            assert answered(alice.send(w1, "tell me a short joke"))  # the healthy worker is unaffected
        finally:
            healthy.close()
            down.close()


# --- clocks ---

@pytest.mark.postgres
@requires_postgres
def test_workers_with_skewed_clocks_agree(tmp_path):
    with fresh_schema() as (url, schema):
        c = Cluster(tmp_path, "postgres", (url, schema), {"W8E_SLOW_S": "6"})
        try:
            [fast] = c.spawn("fast", W8E_CLOCK_SKEW_S="90")
            [slow] = c.spawn("slow", W8E_CLOCK_SKEW_S="-90")
            # one day, one set of totals: a message on each counts in the same rows
            alice = c.sign_in("alice", fast)
            assert answered(alice.send(fast, "tell me a short joke"))
            assert answered(alice.send(slow, "tell me another"))
            assert c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'app_messages'") == [(2,)]
            assert c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'user'") == [(2,)]
            # a run on the fast worker is live, not lapsed, to the slow one (and the other way round)
            for answering, other in ((fast, slow), (slow, fast)):
                t = threading.Thread(target=lambda w=answering: alice.send(w, "answer slowly please"), daemon=True)
                t.start()
                state = wait_for(lambda o=other: (s := alice.get(o, "/api/chat").json())["busy"] and s, 20, 0.1,
                                 "the run to show on the other worker")
                assert state["interrupted"] is False
                time.sleep(3)  # longer than the 2 s lease: renewals, on the database's clock, keep it live
                assert alice.get(other, "/api/chat").json()["busy"] is True
                t.join(30)
            # a session from the fast worker (its clock 90 s ahead) still ends when the account is deleted
            bob_fast, bob_slow = c.sign_in("bob", fast), c.sign_in("bob", slow)
            assert bob_slow.delete(slow, "/api/account", {"confirm": "DELETE"}).status_code == 204
            assert [p.get(w, "/api/me").status_code for p in (bob_fast, bob_slow) for w in (fast, slow)] == [401] * 4
            # signing in again right after works, on either worker
            again = c.sign_in("bob", slow)
            assert [again.get(w, "/api/me").status_code for w in (fast, slow)] == [200, 200]
            # a 429 seen by one blocks the other
            carol = c.sign_in("carol", slow)
            assert not answered(carol.send(slow, "trigger429 now"))
            calls = len(fast.model_calls())
            assert not answered(alice.send(fast, "tell me a short joke"))
            assert len(fast.model_calls()) == calls
        finally:
            c.close()
