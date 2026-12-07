"""W9 stage 3: the production command, as real processes.

    python -m uvicorn personal_agent.api:create_app --factory --workers 2 --no-access-log --timeout-worker-healthcheck 30
    (+ --host and --port here)

The health-check time: uvicorn's supervisor kills a worker that doesn't answer its ping within it (default 5 s), a worker
still booting included, with no traceback. On a loaded machine a healthy worker can take longer than 5 s to boot (seen
here with every core busy: three workers killed before one had started).

Every test starts the real command in its own process group, on a SQLite file or an EMPTY schema of the local test
PostgreSQL (PA_TEST_DATABASE_URL), and only ever talks to 127.0.0.1 (the "loopback" marker). tests/w9_netguard is loaded
into every process it starts (PYTHONPATH) and refuses and records any attempt to reach another address, so the app can't
reach the internet by accident (the OAuth metadata, a model call) and a test can prove it never tried. No Google, no Groq,
no Neon: a session is a cookie sealed with the test secret, and the "main endpoint" cases use single-word host names that
resolve nowhere, so even a regression in the guard couldn't contact anything.

Checked:
- both workers initialise on an empty database started together, connect to the shared database, and serve requests (their
  own pids, matched through the request ids the log records); uvicorn's access log is off; no error in any log;
- a graceful stop (CTRL_BREAK on Windows, SIGTERM elsewhere) ends both workers and their sweepers cleanly, exit code 0, with
  nothing left running; a worker killed hard is replaced by the supervisor and the replacement serves too;
- an abandoned task is recovered by the workers' startup sweep, once, with no request made;
- limits kept in files and memory are refused with several workers, by WEB_CONCURRENCY and by a bare `--workers 2`, and a
  single worker on local limits still starts. A refusal never crash-loops: the factory exits with uvicorn's startup-failure
  code, the supervisor stops by itself within seconds with no worker ever started (its own exit status is 0 with several
  workers, uvicorn's behaviour, and 3 with one);
- a preview on the main endpoint (direct or pooled) is refused before anything connects, missing or malformed preview
  settings are refused, and the configured preview database is accepted;
- the callback's OAuth code and state, cookies and query strings reach no log; a refusal's output holds no host, password
  or URL."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest
from pgtest import fresh_schema, requires_postgres
from test_api_w2 import claims
from test_w8e_multiworker import BASE_ENV, DROP_ENV, free_port
from test_w9_serving import dist  # noqa: F401  (the synthetic web build)
from test_w9_sweeper import abandon, failed_events, owner_id

from personal_agent import db
from personal_agent.api import session
from personal_agent.task_store import TaskStore

pytestmark = [pytest.mark.loopback]

REPO = Path(__file__).resolve().parents[1]
NETGUARD = Path(__file__).resolve().parent / "w9_netguard"
IS_WINDOWS = os.name == "nt"
PASSWORD = "SECRETPASS-w9-0451"
PREVIEW_ID, MAIN_ID = "ep-cool-preview-123456", "ep-main-endpoint-654321"
MAIN_FQDN = f"{MAIN_ID}.c-9.us-east-2.aws.neon.tech"


# --- process helpers ---

# Windows has no SIGTERM: uvicorn stops a worker with CTRL_BREAK_EVENT, which Windows may deliver to EVERY process on the
# console (its supervisor sends it to worker pids that are not process-group leaders). Run in the same console as the
# tests, that could stop pytest and the shell it runs in (it did, intermittently). So the command gets its OWN hidden
# console, and the break is sent by this helper, which attaches to that console: the event can only reach the tree under
# test. The helper sits on that console too and is stopped by its own event; its exit status says nothing.
BREAK_HELPER = (
    "import ctypes, sys\n"
    "k = ctypes.WinDLL('kernel32', use_last_error=True)\n"
    "k.FreeConsole()\n"
    "if not k.AttachConsole(int(sys.argv[1])): sys.exit(2)\n"
    "k.SetConsoleCtrlHandler(None, True)\n"
    "sys.exit(0 if k.GenerateConsoleCtrlEvent(1, 0) else 3)\n")
BREAK_DELIVERED = {0, 0xC000013A}  # the helper's own exit: fine, or stopped by the event it sent
# A second Windows quirk, found by dumping the stacks of a worker that would not stop (about 1 stop in 15 with PostgreSQL):
# both workers wake for one incoming connection, one accepts it, and the other sits in a blocking socket.accept() on the
# shared listening socket, where it cannot see the stop signal until ANOTHER connection arrives. One new connection
# releases it (confirmed: 2 of 2 captured hangs). Not the app's code, and not Linux: its workers accept without blocking.
# On Windows only, stop() makes that connection; the number it needed is counted and capped by the tests.
MAX_POKES = 3
# A third Windows quirk, seen in the log of a run that logged a third worker: both workers call listen() on the shared
# listening socket at the same moment while starting, and one gets WinError 10022 and dies before it serves anything;
# uvicorn's supervisor replaces it and the replacement starts normally. Allowed ONLY on Windows, ONLY with exactly this
# error, and each death must be matched by one such error (an unexplained death still fails). Linux: never happens.
LISTEN_RACE = "[WinError 10022] An invalid argument was supplied"
MAX_RACES = 2  # a worker lost at most once each; a worker that keeps dying is a real failure

def pid_alive(pid: int) -> bool:
    if IS_WINDOWS:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = wintypes.DWORD()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill_hard(pid: int) -> None:
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def wait_until(check, timeout: float = 30.0, step: float = 0.1) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(step)
    return False


class Production:
    """The production command in its own process group, its output in one file. command/cwd: another command to run the
    same way (test_w9_docker runs the Dockerfile's own); it is given the port as "{port}"."""

    def __init__(self, tmp_path: Path, *, workers: int = 2, env: dict | None = None, extra_args=(),
                 command: list[str] | None = None, cwd: Path | None = None):
        self.workers = workers
        self.pokes = 0  # Windows only: connections made to release a worker stuck in accept() while stopping
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.log_path = tmp_path / f"uvicorn-{self.port}.log"
        self.net_path = tmp_path / f"netguard-{self.port}.log"
        full = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
        full.update({k: v for k, v in BASE_ENV.items() if not k.startswith("W8E_")})
        full.update({"PA_API_PUBLIC_URL": f"http://localhost:{self.port}", "PA_DEMO_ROOT": str(tmp_path / "root"),
                     "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYTHONUNBUFFERED": "1",
                     "W9_NETGUARD_LOG": str(self.net_path),
                     "PYTHONPATH": os.pathsep.join(filter(None, [str(NETGUARD), os.environ.get("PYTHONPATH")]))})
        full.update(env or {})  # a None value removes the setting
        self.env = {k: v for k, v in full.items() if v is not None}
        self.cmd = [sys.executable, "-m", "uvicorn", "personal_agent.api:create_app", "--factory", "--workers", str(workers),
                    "--no-access-log", "--timeout-worker-healthcheck", "30", "--host", "127.0.0.1", "--port", str(self.port),
                    *extra_args]
        if command is not None:
            self.cmd = [part.replace("{port}", str(self.port)) for part in command]
        self._out = open(self.log_path, "wb")
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if IS_WINDOWS else 0
        self.proc = subprocess.Popen(self.cmd, env=self.env, cwd=str(cwd or REPO), stdout=self._out,
                                     stderr=subprocess.STDOUT,
                                     creationflags=flags)

    # --- reading ---
    def text(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def lines(self) -> list[dict]:
        out = []
        for line in self.text().splitlines():
            if line.startswith('{"t":'):
                out.append(json.loads(line))
        return out

    def worker_pids(self) -> list[int]:
        seen: list[int] = []
        for pid in re.findall(r"Started server process \[(\d+)\]", self.text()):
            if int(pid) not in seen:
                seen.append(int(pid))
        return seen

    def serving_pids(self) -> list[int]:
        """The workers that started and have not died: each logged its own startup line, and the supervisor did not report it
        dead (the Windows listen() race kills a worker AFTER its application started, so it did log a startup line)."""
        died = {int(p) for p in re.findall(r"Child process \[(\d+)\] died", self.text())}
        seen: list[int] = []
        for line in self.lines():
            if line.get("event") == "startup" and line["pid"] not in seen and line["pid"] not in died:
                seen.append(line["pid"])
        return seen

    def startup_races(self) -> int:
        """Workers that died in the Windows listen() race (see LISTEN_RACE); always 0 elsewhere."""
        return self.text().count(LISTEN_RACE) if IS_WINDOWS else 0

    def parent_pid(self) -> int | None:
        found = re.search(r"Started parent process \[(\d+)\]", self.text())
        return int(found.group(1)) if found else None

    def netguard(self) -> list[str]:
        return self.net_path.read_text(encoding="utf-8").splitlines() if self.net_path.exists() else []

    # --- talking to it ---
    def get(self, path: str, headers: dict | None = None, timeout: float = 10) -> httpx.Response:
        return httpx.get(self.base + path, headers={"Connection": "close", **(headers or {})}, timeout=timeout,
                         follow_redirects=False)

    def ready(self, timeout: float = 120) -> None:
        def up():
            if self.proc.poll() is not None:
                raise AssertionError(f"the command exited ({self.proc.returncode}):\n{self.text()[-3000:]}")
            try:
                return httpx.get(self.base + "/healthz", timeout=2).status_code == 200
            except httpx.HTTPError:
                return False
        assert wait_until(up, timeout, 0.25), f"not ready in {timeout} s:\n{self.text()[-3000:]}"

    def request_ids(self, path: str, headers: dict, until_pids: int = 2, cap: int = 400) -> set[str]:
        """Requests, each on its own connection, until `until_pids` different workers have answered (matched through the
        request ids in the log)."""
        ids: set[str] = set()
        for _ in range(cap):
            ids.add(self.get(path, headers).headers["X-Request-ID"])
            if len(ids) % 10 == 0 and len(self.pids_for(ids)) >= until_pids:
                break
        wait_until(lambda: len(self.pids_for(ids)) >= min(until_pids, 2), 5)
        return ids

    def pids_for(self, ids: set[str]) -> set[int]:
        return {x["pid"] for x in self.lines() if x.get("request_id") in ids}

    # --- stopping ---
    def stop(self, timeout: float = 45) -> int | None:
        if self.proc.poll() is None:
            if IS_WINDOWS:
                helper = subprocess.run([sys.executable, "-c", BREAK_HELPER, str(self.proc.pid)], capture_output=True)
                assert helper.returncode in BREAK_DELIVERED, f"the stop signal was not delivered ({helper.returncode})"
            else:
                self.proc.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + timeout
        while True:
            try:
                return self.proc.wait(min(4.0, max(0.1, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    return None
                if IS_WINDOWS:  # see MAX_POKES: one more connection frees a worker blocked in accept()
                    self.pokes += 1
                    try:
                        httpx.get(self.base + "/healthz", timeout=2, headers={"Connection": "close"})
                    except httpx.HTTPError:
                        pass

    def close(self) -> None:
        if self.proc.poll() is None:
            kill_hard(self.proc.pid)
        for pid in [*self.worker_pids(), self.parent_pid() or 0]:
            if pid and pid_alive(pid):
                kill_hard(pid)
        try:
            self._out.close()
        except OSError:
            pass


@pytest.fixture()
def production(tmp_path):
    made: list[Production] = []

    def start(**kwargs) -> Production:
        server = Production(tmp_path, **kwargs)
        made.append(server)
        return server

    yield start
    for server in made:
        server.close()


@dataclass
class Backend:
    kind: str
    env: dict
    database: db.Database
    admin_url: str | None = None


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, requires_postgres])])
def backend(request, tmp_path):
    if request.param == "sqlite":
        path = tmp_path / "shared.db"
        yield Backend("sqlite", {"PA_DATABASE_PATH": str(path), "PA_DATABASE_URL": None}, db.Database.sqlite(path))
        return
    with fresh_schema() as (url, schema):  # an empty schema of the local test PostgreSQL, selected through the URL
        options = quote(f"-c search_path={schema}", safe="")
        yield Backend("postgres", {"PA_DATABASE_PATH": None, "PA_DATABASE_URL": f"{url}?options={options}"},
                      db.Database.postgres(url, schema=schema), url)


@pytest.fixture()
def pg(request, tmp_path):
    """A fresh empty schema of the local test PostgreSQL: a Backend (skips without PA_TEST_DATABASE_URL)."""
    if not os.environ.get("PA_TEST_DATABASE_URL"):
        pytest.skip("set PA_TEST_DATABASE_URL to a local test PostgreSQL database to run these")
    with fresh_schema() as (url, schema):
        options = quote(f"-c search_path={schema}", safe="")
        yield Backend("postgres", {"PA_DATABASE_PATH": None, "PA_DATABASE_URL": f"{url}?options={options}"},
                      db.Database.postgres(url, schema=schema), url)


def session_headers(who: str = "alice") -> dict:
    """A valid session cookie for a synthetic person, sealed with the test secret: what /auth/callback would have set."""
    person = claims(who, age_s=60)
    return {"Cookie": f"pa_session={session.seal(person, BASE_ENV['PA_SESSION_SECRET'], time.time())}"}


def tables(database: db.Database) -> set[str]:
    from contextlib import closing

    with closing(database.connect()) as conn:
        if database.dialect == "sqlite":
            return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
        return {r[0] for r in conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = ?",
                                           (database.schema,)).fetchall()}


def assert_clean_stop(server: Production, pids: list[int], killed: int = 0) -> None:
    """A graceful stop: exit 0, every worker ran its shutdown with the sweeper stopped, nothing is left running."""
    parent = server.parent_pid()
    code = server.stop()
    # A supervisor (several workers) exits 0. A single uvicorn process re-raises the stop signal once it has shut down
    # cleanly, by design, so its exit is "ended by the signal": -SIGTERM on POSIX, 3 on Windows.
    accepted = {0} if server.workers > 1 else {0, 3 if IS_WINDOWS else -signal.SIGTERM}
    assert code in accepted, f"exit code {code}:\n{server.text()[-3000:]}"
    assert server.pokes <= MAX_POKES, f"a worker needed {server.pokes} extra connections to stop"
    text = server.text()
    assert_only_the_listen_race(server, text, killed)
    stopped = {x["pid"] for x in server.lines() if x.get("event") == "shutdown" and x.get("sweeper_stopped") is True}
    assert set(pids) <= stopped, f"workers {sorted(set(pids) - stopped)} logged no clean shutdown"
    assert text.count("Finished server process") >= len(pids)
    assert wait_until(lambda: not any(pid_alive(p) for p in [*pids, parent or 0] if p), 15), "a process is left running"


def assert_only_the_listen_race(server: Production, text: str, killed: int = 0) -> None:
    """No traceback or worker death at all, except the `killed` workers the test itself killed and (Windows only) a worker
    that lost the listen() race while starting: one death per race, its traceback made only of the OSError itself and the
    startup it cancelled."""
    deaths = len(re.findall(r"Child process \[\d+\] died", text))
    races = deaths - killed
    assert 0 <= races <= MAX_RACES, text[-3000:]
    assert races == 0 or server.startup_races() > 0, ("a worker died of something other than the listen() race", text[-3000:])
    if races == 0:
        assert "Traceback" not in text, text[-3000:]
        return
    kinds = set(re.findall(r"^\s*(?:[\w.]+\.)?(\w*(?:Error|Exception))\b", text, re.MULTILINE))
    assert kinds <= {"OSError", "CancelledError"}, (kinds, text[-3000:])


def assert_no_errors(server: Production) -> None:
    text = server.text()
    assert_only_the_listen_race(server, text)
    if not server.startup_races():
        assert "Error" not in text.replace("ErrorHandler", ""), text[-3000:]
    assert "already exists" not in text


# --- both workers, an empty database, started together ---

def test_two_workers_start_together_on_an_empty_database_both_connect_and_serve_and_stop_cleanly(production, backend, dist):
    assert not tables(backend.database) or backend.kind == "postgres" and tables(backend.database) == set()
    server = production(env={**backend.env, "PA_WEB_DIR": str(dist)})
    server.ready()
    burst, errors = [], []

    def hit(path):  # the first requests all at once, while the schema is still being made
        try:
            burst.append(server.get(path, session_headers()).status_code)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=hit, args=(path,)) for path in ["/healthz", "/", "/api/me"] * 4]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors, errors
    assert sorted(set(burst)) == [200]

    me = server.get("/api/me", session_headers())
    assert me.status_code == 200 and me.json()["email"] == claims("alice")["email"]
    assert server.get("/healthz").json() == {"status": "ok"}
    assert "<div id=\"root\">" in server.get("/chat/anything").text  # the web build is served by both workers
    ids = server.request_ids("/api/me", session_headers())
    pids = server.serving_pids()
    assert len(pids) == 2 and server.pids_for(ids) == set(pids), ("both workers must answer requests that use the database", server.text()[-3500:])

    # both are connected to the shared database, and the empty database was initialised once, without an error
    # (the task tables are made when a person first opens a task page; the shared coordination tables, by the workers)
    assert {"pa_usage_totals", "pa_slots", "pa_token_state", "pa_task_leases", "pa_chat_runs", "pa_session_revoked",
            "pa_session_floor"} <= tables(backend.database)
    if backend.kind == "postgres":
        import psycopg

        with psycopg.connect(backend.admin_url) as conn:
            backends = conn.execute("SELECT count(DISTINCT pid) FROM pg_stat_activity WHERE application_name = %s",
                                    ("personal-agent",)).fetchone()[0]
        assert backends >= 2, "each worker holds its own connection to the database"
    starts = [x for x in server.lines() if x.get("event") == "startup" and x["pid"] in pids]
    assert {x["pid"] for x in starts} == set(pids)  # a worker lost in the Windows listen() race is not one of them
    assert all(x["shared_state"] == "database" and x["sweeper"] is True and x["web"] is True and
               x["environment"] == "unspecified" and x["database_guard"] == "not_applicable" for x in starts)
    assert not re.search(r'"(GET|POST) [^"]* HTTP/1\.1" \d{3}', server.text()), "uvicorn's own access log must be off"
    request_lines = [x for x in server.lines() if "method" in x]
    assert request_lines and all(x["pid"] in pids for x in request_lines)
    assert_no_errors(server)
    assert server.netguard() == []  # nothing tried to leave this computer
    assert_clean_stop(server, pids)


def test_a_worker_killed_hard_is_replaced_and_everything_still_stops_cleanly(production, backend, dist):
    server = production(env={**backend.env, "PA_WEB_DIR": str(dist)})
    server.ready()
    before = set(server.pids_for(server.request_ids("/api/me", session_headers())))
    original = server.serving_pids()
    assert len(original) == 2 and before == set(original)
    victim = original[0]
    kill_hard(victim)
    assert wait_until(lambda: len(server.serving_pids()) == 2 and victim not in server.serving_pids(), 90), \
        ("the supervisor must start a replacement worker", server.text()[-3000:])
    assert f"Child process [{victim}] died" in server.text()
    replacement = [p for p in server.serving_pids() if p not in original][0]
    again = server.request_ids("/api/me", session_headers())
    assert wait_until(lambda: {original[1], replacement} <= server.pids_for(again), 30)
    assert victim not in server.pids_for(again) and not pid_alive(victim)
    assert_clean_stop(server, server.serving_pids(), killed=1)


def test_an_abandoned_task_is_recovered_once_by_the_production_workers_with_no_request(production, backend):
    owner = owner_id(0)
    task_id, step_id = abandon(backend.database, owner)  # the previous worker died mid-step, its lease long lapsed
    server = production(env=backend.env)
    server.ready()
    checker = TaskStore(owner=owner, database=backend.database, runner="checker")
    assert wait_until(lambda: checker.get_task(task_id).status == "waiting", 60), server.text()[-2000:]
    time.sleep(1.0)  # let the other worker's startup sweep finish too
    decisions = failed_events(checker, task_id, step_id)
    assert len(decisions) == 1, ("two workers, one decision", decisions, checker.get_task(task_id).status, server.text()[-2500:])
    pids = server.serving_pids()
    assert all(x["sweeper"] is True for x in server.lines() if x.get("event") == "startup")
    assert_no_errors(server)
    assert_clean_stop(server, pids)  # the sweepers stop with the workers


# --- local limits and several workers ---

def test_local_limits_with_several_workers_are_refused_by_web_concurrency(production, tmp_path):
    server = production(env={"PA_SHARED_STATE": "local", "WEB_CONCURRENCY": "2",
                             "PA_DATABASE_PATH": str(tmp_path / "local.db"), "PA_DATABASE_URL": None})
    text = refused(server)
    assert "PA_SHARED_STATE" in text and "workers can't share limits" in text


def test_local_limits_with_a_bare_workers_flag_are_refused_with_no_environment_variable_at_all(production, tmp_path):
    server = production(env={"PA_SHARED_STATE": "local", "WEB_CONCURRENCY": None,
                             "PA_DATABASE_PATH": str(tmp_path / "local.db"), "PA_DATABASE_URL": None})
    assert "can't be shared by several worker processes" in refused(server)


def test_one_worker_on_local_limits_still_starts_serves_and_stops(production, tmp_path):
    server = production(workers=1, env={"PA_SHARED_STATE": "local", "WEB_CONCURRENCY": None,
                                        "PA_DATABASE_PATH": str(tmp_path / "local.db"), "PA_DATABASE_URL": None})
    server.ready()
    assert server.get("/api/me", session_headers()).status_code == 200
    start = [x for x in server.lines() if x.get("event") == "startup"]
    assert len(start) == 1 and start[0]["shared_state"] == "local"
    assert_clean_stop(server, server.serving_pids())


# --- the preview database guard ---

def preview_env(backend: Backend, **overrides) -> dict:
    env = {**backend.env, "PA_ENVIRONMENT": "preview", "PA_PREVIEW_DATABASE_HOST": "127.0.0.1",
           "PA_MAIN_DATABASE_HOSTS": MAIN_FQDN, "PA_API_ALLOWED_EMAILS": "@example.test"}
    env.update(overrides)
    return env


def refused(server: Production) -> str:
    """The command refused to start: it stopped by itself, quickly, with nothing started or served, and said why."""
    started = time.monotonic()
    try:
        code = server.proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the supervisor must stop by itself, not respawn workers for ever:\n{server.text()[-2000:]}")
    text = server.text()
    assert time.monotonic() - started < 60
    # several workers: uvicorn's supervisor returns normally after a worker's startup failure (exit 0); one: it exits 3
    assert code == (0 if server.workers > 1 else 3), f"exit code {code}:\n{text[-2000:]}"
    assert "can't start" in text and "Traceback" not in text and "died" not in text, text[-2000:]
    assert "Started server process" not in text and not [x for x in server.lines() if x.get("event") == "startup"]
    with pytest.raises(httpx.HTTPError):
        server.get("/healthz", timeout=2)
    assert server.netguard() == []
    for secret in (PASSWORD, PREVIEW_ID, MAIN_ID, "postgresql://", "neondb_owner"):
        assert secret not in text, f"the refusal's output must hold no host, password or URL ({secret!r})"
    return text


@pytest.mark.parametrize("pooled,workers", [(False, 2), (True, 2), (False, 1)])
def test_a_preview_on_the_main_endpoint_is_refused_before_anything_connects(production, tmp_path, pooled, workers):
    main_url = f"postgresql://neondb_owner:{PASSWORD}@{MAIN_ID}{'-pooler' if pooled else ''}/neondb"
    server = production(workers=workers,
                        env={"PA_ENVIRONMENT": "preview", "PA_DATABASE_PATH": None, "PA_DATABASE_URL": main_url,
                             "PA_PREVIEW_DATABASE_HOST": f"{PREVIEW_ID}.c-9.us-east-2.aws.neon.tech",
                             "PA_MAIN_DATABASE_HOSTS": MAIN_FQDN})
    text = refused(server)
    assert "PA_MAIN_DATABASE_HOSTS" in text and "a preview never runs on it" in text


@pytest.mark.postgres
def test_the_local_database_is_refused_too_when_it_is_listed_as_main(production, pg):
    server = production(env=preview_env(pg, PA_PREVIEW_DATABASE_HOST=f"{PREVIEW_ID}.c-9.us-east-2.aws.neon.tech",
                                        PA_MAIN_DATABASE_HOSTS="127.0.0.1"))
    assert "a preview never runs on it" in refused(server)


@pytest.mark.postgres
@pytest.mark.parametrize("name,overrides,message", [
    ("missing preview host", {"PA_PREVIEW_DATABASE_HOST": None}, "PA_PREVIEW_DATABASE_HOST is required"),
    ("missing main hosts", {"PA_MAIN_DATABASE_HOSTS": None}, "PA_MAIN_DATABASE_HOSTS is required"),
    ("malformed preview host", {"PA_PREVIEW_DATABASE_HOST": "https://ep-x.neon.tech/db"}, "plain database host names"),
    ("malformed main hosts", {"PA_MAIN_DATABASE_HOSTS": f"{MAIN_FQDN},,x"}, "plain database host names"),
    ("another host", {"PA_PREVIEW_DATABASE_HOST": f"{PREVIEW_ID}.c-9.us-east-2.aws.neon.tech"}, "not the configured preview host"),
    ("no environment", {"PA_ENVIRONMENT": None}, "belong to PA_ENVIRONMENT = preview"),
    ("no allowlist", {"PA_API_ALLOWED_EMAILS": None}, "PA_API_ALLOWED_EMAILS"),
    ("empty allowlist", {"PA_API_ALLOWED_EMAILS": " , "}, "PA_API_ALLOWED_EMAILS"),
])
def test_a_preview_with_missing_or_malformed_settings_is_refused_before_anything_connects(production, pg, name, overrides,
                                                                                         message):
    server = production(env=preview_env(pg, **overrides))
    assert message in refused(server), name


@pytest.mark.postgres
def test_the_configured_preview_database_is_accepted_and_served_by_both_workers(production, pg, dist):
    server = production(env={**preview_env(pg), "PA_WEB_DIR": str(dist)})
    server.ready()
    ids = server.request_ids("/api/me", session_headers())
    pids = server.serving_pids()
    assert len(pids) == 2 and server.pids_for(ids) == set(pids), server.text()[-3500:]
    starts = [x for x in server.lines() if x.get("event") == "startup" and x["pid"] in pids]
    assert {x["pid"] for x in starts} == set(pids)  # a worker lost in the Windows listen() race is not one of them
    assert all(x["environment"] == "preview" and x["database_guard"] == "passed" for x in starts)
    assert "127.0.0.1" not in json.dumps(starts) and PASSWORD not in server.text()
    assert_no_errors(server)
    assert_clean_stop(server, pids)


# --- no OAuth secrets and no query strings in any log ---

def test_the_callbacks_code_and_state_cookies_and_query_strings_reach_no_log(production, tmp_path, dist):
    server = production(extra_args=("--timeout-graceful-shutdown", "15"),
                        env={"PA_DATABASE_PATH": str(tmp_path / "shared.db"), "PA_DATABASE_URL": None,
                             "PA_WEB_DIR": str(dist)})
    server.ready()
    secrets = ["SECRETCODE-4471", "SECRETSTATE-9921", "SECRETOAUTH-1177", "SECRETCOOKIE-3030", "SECRETBEARER-5151",
               "trip-ideas-private", "private.person@example.test", "SECRETQUERY-6262"]
    for _ in range(6):  # several connections, so both workers see some
        r = server.get(f"/auth/callback?code={secrets[0]}&state={secrets[1]}&email={secrets[6]}",
                       headers={"Cookie": f"pa_oauth={secrets[2]}; pa_session={secrets[3]}",
                                "Authorization": f"Bearer {secrets[4]}", "Referer": f"http://x.example/?code={secrets[0]}"})
        assert r.status_code == 303 and r.headers["location"] == "/?signin=failed"
        server.get(f"/api/notes/{secrets[5]}?q={secrets[7]}&email={secrets[6]}", session_headers())
    lines = server.lines()
    assert {x["path"] for x in lines if "method" in x} >= {"/auth/callback", "/api/notes/{name}"}
    text = server.text()
    for secret in secrets:
        assert secret not in text, f"{secret} reached a log"
    for line in lines:
        assert "?" not in json.dumps(line) and "=" not in line.get("path", "")
    # the only network the OAuth failure path may have tried is the identity provider's own metadata, and it was refused
    assert set(server.netguard()) <= {"resolve accounts.google.com", "connect accounts.google.com"}
    assert_clean_stop(server, server.serving_pids())
