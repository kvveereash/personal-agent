"""W9 runbook checks 7, 8 and 10: scripts/preview_interrupt.py (stops the app mid-work, preview only) and
scripts/preview_db_sample.py (connections and lock waits). Offline; the queries against the app's real tables need
PostgreSQL. No process is ever really killed here."""

from __future__ import annotations

import importlib.util
import signal
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pgtest import requires_postgres
from test_api_w2 import claims
from test_api_w4 import groq_stream, model, send  # noqa: F401
from test_api_w5 import approve, create, wait_run, world  # noqa: F401

from personal_agent.api import create_app

REPO = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool, sampler = load("preview_interrupt"), load("preview_db_sample")

SERVER = "/opt/venv/bin/python /opt/venv/bin/uvicorn personal_agent.api:create_app --factory --workers 2"
SPAWNED = "/opt/venv/bin/python -c from multiprocessing.spawn import spawn_main; spawn_main(tracker_fd=5)"


def fake_proc(tmp_path, environ=b"PA_ENVIRONMENT=preview\0PA_DATABASE_URL=postgresql://u:SECRETPW@h/db\0"):
    for pid, parent, command in ((1, 0, "/fly/init"), (40, 1, SERVER), (41, 40, SPAWNED), (42, 40, SPAWNED),
                                 (43, 40, "python -c from multiprocessing.resource_tracker import main"),
                                 (90, 1, "sh -c sleep 5")):
        folder = tmp_path / str(pid)
        folder.mkdir()
        (folder / "cmdline").write_bytes(command.replace(" ", "\0").encode())
        (folder / "status").write_text(f"Name:\tx\nPPid:\t{parent}\n", encoding="utf-8")
    (tmp_path / "40" / "environ").write_bytes(environ)
    (tmp_path / "self").mkdir()
    return tmp_path


def test_it_finds_the_apps_server_and_its_processes_and_nothing_else(tmp_path):
    assert tool.app_processes(tool.processes(fake_proc(tmp_path))) == (40, [41, 42])
    assert tool.app_processes({7: (1, "python -m http.server")}) == (None, [])
    # an init that repeats the server's command, as "docker run --init" does (found by the local rehearsal)
    table = {1: (0, f"/sbin/docker-init -- {SERVER}"), 7: (1, SERVER), 8: (7, SPAWNED), 9: (7, SPAWNED)}
    assert tool.app_processes(table) == (7, [8, 9])
    assert tool.app_processes({1: (0, f"/sbin/docker-init -- {SERVER}"), 7: (1, SERVER)}) == (None, [])  # no processes


def test_settings_come_from_the_shell_or_the_servers_own_environment(tmp_path, monkeypatch):
    proc = fake_proc(tmp_path)
    monkeypatch.delenv("PA_ENVIRONMENT", raising=False)
    assert tool.setting("PA_ENVIRONMENT", 40, proc) == "preview"
    monkeypatch.setenv("PA_ENVIRONMENT", "local")
    assert tool.setting("PA_ENVIRONMENT", 40, proc) == "local"
    assert tool.setting("PA_NOT_SET", 40, proc) == "" and tool.setting("PA_NOT_SET", None, proc) == ""


def test_the_holder_names_the_process():
    assert tool.holder_pid("e2865b1:41:9f3a1c7e") == 41
    assert [tool.holder_pid(x) for x in ("", None, "nonsense", "a:b:c")] == [None] * 4


def test_one_process_or_the_whole_app_is_stopped_and_never_anything_else():
    killed = []
    kill = lambda pid, sig: killed.append((pid, sig))  # noqa: E731
    assert tool.stop("worker", 42, 40, [41, 42], kill) == [42]
    assert tool.stop("machine", 41, 40, [41, 42], kill) == [40, 41, 42]  # the supervisor first: no replacement starts
    assert [p for p, _ in killed] == [42, 40, 41, 42]
    assert {s for _, s in killed} == {getattr(signal, "SIGKILL", signal.SIGTERM)}
    for holder in (1, 90, None):
        with pytest.raises(RuntimeError):
            tool.stop("worker", holder, 40, [41, 42], kill)
    assert len(killed) == 4


@pytest.mark.parametrize("environ,said", [
    (b"PA_ENVIRONMENT=local\0", "not preview"),
    (b"", "not preview"),
    (b"PA_ENVIRONMENT=preview\0", "database setting was not found"),
])
def test_it_refuses_anything_but_a_preview(tmp_path, monkeypatch, capsys, environ, said):
    proc = fake_proc(tmp_path, environ)
    for name in ("PA_ENVIRONMENT", "PA_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    real_processes, real_setting = tool.processes, tool.setting
    monkeypatch.setattr(tool, "processes", lambda: real_processes(proc))
    monkeypatch.setattr(tool, "setting", lambda name, supervisor: real_setting(name, supervisor, proc))
    monkeypatch.setattr(tool.os, "kill", lambda *a: pytest.fail("killed"))
    assert tool.main(["task", "--scope", "machine"]) == 1
    assert said in capsys.readouterr().out


def test_nothing_in_progress_is_inconclusive_and_a_database_error_shows_no_detail(tmp_path, monkeypatch, capsys):
    proc = fake_proc(tmp_path)
    for name in ("PA_ENVIRONMENT", "PA_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    real_processes, real_setting = tool.processes, tool.setting
    monkeypatch.setattr(tool, "processes", lambda: real_processes(proc))
    monkeypatch.setattr(tool, "setting", lambda name, supervisor: real_setting(name, supervisor, proc))
    monkeypatch.setattr(tool.os, "kill", lambda *a: pytest.fail("killed"))
    monkeypatch.setattr(tool, "watch", lambda *a, **k: None)
    assert tool.main(["reply", "--scope", "machine", "--timeout", "1"]) == tool.NOT_CAUGHT == 2
    assert "inconclusive" in capsys.readouterr().out

    def broken(*a, **k):
        raise ConnectionError("connection to postgresql://u:SECRETPW@h/db failed")

    monkeypatch.setattr(tool, "watch", broken)
    assert tool.main(["reply", "--scope", "machine"]) == 1
    out = capsys.readouterr().out
    assert "ConnectionError" in out and "SECRETPW" not in out and "postgresql" not in out


def test_watching_stops_at_the_timeout():
    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a):
            return self

        def fetchone(self):
            return None

    ticks = iter(range(100))
    assert tool.watch(Conn, "x", {}, 3, clock=lambda: next(ticks), sleep=lambda s: None) is None


# --- the queries against the app's own tables, on PostgreSQL ---

def connector(cfg):
    import psycopg

    return lambda: psycopg.connect(cfg.storage.url, autocommit=True, options=f"-c search_path={cfg.db_schema}")


@pytest.fixture()
def preview(world):  # noqa: F811
    """(cfg, client, model) as the preview runs: PostgreSQL with the limits and chat runs shared through it."""
    cfg, identity, _client, fake = world
    cfg = replace(cfg, shared_state="database")
    client = TestClient(create_app(cfg, identity=identity), raise_server_exceptions=False)
    identity.current = claims("alice")
    try:
        yield cfg, client, fake
    finally:
        client.app.state.chat_hub.close()
        client.app.state.task_hub.close()


@requires_postgres
@pytest.mark.postgres
@pytest.mark.parametrize("world", ["postgres"], indirect=True)
def test_a_running_task_is_seen_with_its_holder_and_not_before_or_after(preview):
    from personal_agent.shared_state import WORKER_ID

    cfg, client, fake = preview
    task = create(client, "plan my day: email Sam, buy milk")["task"]  # no durations: the model plans, while it runs
    approve(client, task["id"])
    assert tool.watch(connector(cfg), tool.TASK_SQL, {"task": task["id"]}, 0.2) is None
    fake.gate = threading.Event()  # the model call holds until released: the task stays running
    assert client.post(f"/api/tasks/{task['id']}/execute").status_code == 202
    found = tool.watch(connector(cfg), tool.TASK_SQL, {"task": task["id"]}, 20)
    assert found is not None and tool.holder_pid(found[0]) == tool.holder_pid(WORKER_ID)
    assert tool.watch(connector(cfg), tool.TASK_SQL, {"task": None}, 5) is not None
    assert tool.watch(connector(cfg), tool.TASK_SQL, {"task": "another"}, 0.2) is None
    fake.gate.set()
    wait_run(client, task["id"])
    assert tool.watch(connector(cfg), tool.TASK_SQL, {"task": task["id"]}, 0.3) is None


@requires_postgres
@pytest.mark.postgres
@pytest.mark.parametrize("world", ["postgres"], indirect=True)
def test_a_live_reply_is_seen_and_a_finished_one_is_not(preview):
    cfg, client, fake = preview
    assert client.get("/api/chat").status_code == 200  # before any message: nothing running
    fake.gate = threading.Event()
    fake.script.append(groq_stream(["A short answer."]))
    answered = threading.Thread(target=send, args=(client, "tell me a short joke"), daemon=True)
    answered.start()
    found = tool.watch(connector(cfg), tool.REPLY_SQL, {}, 20)
    assert found is not None and tool.holder_pid(found[0]) is not None
    assert found[1] in ("no text yet", "text already streaming")
    fake.gate.set()
    answered.join(30)
    deadline = time.monotonic() + 10
    while tool.watch(connector(cfg), tool.REPLY_SQL, {}, 0.1) is not None:
        assert time.monotonic() < deadline, "a finished reply is still seen as running"


@requires_postgres
@pytest.mark.postgres
def test_the_sampler_counts_connections_and_a_waiting_app_lock(capsys, monkeypatch):
    import psycopg
    from pgtest import test_url

    url = test_url()
    monkeypatch.delenv("PA_DATABASE_URL", raising=False)
    with psycopg.connect(url, application_name="holder") as holder:
        holder.execute("SELECT pg_advisory_xact_lock(424242)")
        waiter_conn = psycopg.connect(url, autocommit=True, application_name="waiter")

        def wait():
            with waiter_conn.transaction():
                waiter_conn.execute("SELECT pg_advisory_xact_lock(424242)")

        waiter = threading.Thread(target=wait, daemon=True)
        waiter.start()
        time.sleep(0.5)
        assert sampler.main(["--seconds", "2", "--every", "0.5"]) == 1  # no URL given: refused
        monkeypatch.setenv("PA_DATABASE_URL", url)
        assert sampler.main(["--seconds", "2", "--every", "0.5"]) == 0
    waiter.join(10)
    waiter_conn.close()
    out = capsys.readouterr().out
    assert "advisory locks waiting: 1" in out
    assert any(line.split() == ["advisory_locks_waiting", "1"] for line in out.splitlines())
    assert any(line.split()[0] == "connections[waiter]" for line in out.splitlines() if line.startswith("  "))
    assert url not in out


def test_the_summary_keeps_the_highest_of_each():
    rows_a = [("personal-agent", "idle", False, 3), ("personal-agent", "active", True, 2), ("", "active", False, 1)]
    rows_b = [("personal-agent", "idle in transaction", False, 1)]
    top = sampler.summarise([(rows_a, (2, 3)), (rows_b, (0, 5))])
    assert top["connections"] == 6 and top["connections[personal-agent]"] == 5 and top["connections[(no name)]"] == 1
    assert (top["active"], top["idle_in_transaction"], top["sessions_waiting_on_a_lock"]) == (3, 1, 2)
    assert (top["advisory_locks_waiting"], top["advisory_locks_held"]) == (2, 5)


def test_the_sampler_reads_the_url_from_the_secrets_file_and_never_prints_it(tmp_path):
    secrets = tmp_path / "preview.toml"
    secrets.write_text('PA_DATABASE_URL = "postgresql://u:SECRETPW@h/db"\n', encoding="utf-8")
    assert sampler.database_url(str(secrets)) == "postgresql://u:SECRETPW@h/db"
