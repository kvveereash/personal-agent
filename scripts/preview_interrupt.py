"""W9 runbook checks 7, 7b and 8: stop the app at a moment when something is really in progress. PREVIEW ONLY.

    python preview_interrupt.py task  --scope machine|worker [--task-id ID] [--timeout 180] [--dry-run]
    python preview_interrupt.py reply --scope machine|worker                  [--timeout 180] [--dry-run]

Run it INSIDE the app's machine (it reads /proc and signals the app's processes), with the app's own Python:
`/opt/venv/bin/python /tmp/preview_interrupt.py ...`. Start it first, then do the action in the browser or with curl.
It looks at the database every 50 ms for
  task:  a task with a step running, held under a live lease (--task-id: only that one);
  reply: a chat reply that is running under a live lease;
and, the moment it sees one, kills with SIGKILL:
  worker:  the one server process that holds it (the server starts a replacement);
  machine: the server and all its processes (the host restarts the machine).
It prints what it saw and when, which is the evidence that the stop landed mid-work. Seeing nothing within the timeout
exits 2: the check is then INCONCLUSIVE, never a pass.

It refuses to run unless PA_ENVIRONMENT is "preview". It never prints a setting's value, a task's text or a reply."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import signal
import sys
import time
from pathlib import Path

NOT_CAUGHT = 2
POLL_S = 0.05
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # the app's machine is Linux

# a STEP is running (not only the task marked as started): the stop lands inside the work
TASK_SQL = ("SELECT l.holder, 'step ' || s.capability FROM tasks t JOIN pa_task_leases l ON l.task_id = t.id "
            "JOIN task_steps s ON s.task_id = t.id AND s.status = 'running' "
            "WHERE t.status = 'running' AND l.lease_expires_at > extract(epoch FROM clock_timestamp()) "
            "AND (%(task)s::text IS NULL OR t.id = %(task)s::text) LIMIT 1")
REPLY_SQL = ("SELECT holder, CASE WHEN coalesce(partial, '') = '' THEN 'no text yet' ELSE 'text already streaming' END "
             "FROM pa_chat_runs WHERE status = 'running' AND lease_expires_at > extract(epoch FROM clock_timestamp()) "
             "LIMIT 1")


def processes(proc: Path = Path("/proc")) -> dict[int, tuple[int, str]]:
    """{pid: (parent pid, command line)} of every process that can be read."""
    found = {}
    for folder in proc.iterdir():
        if not folder.name.isdigit():
            continue
        try:
            command = (folder / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            parent = int((folder / "status").read_text().split("PPid:")[1].split()[0])
        except (OSError, IndexError, ValueError):
            continue
        found[int(folder.name)] = (parent, command)
    return found


def app_processes(table: dict[int, tuple[int, str]]) -> tuple[int | None, list[int]]:
    """(the uvicorn supervisor running this app, its server processes). An init process above it can carry the same
    command line (a container's does), so the supervisor is the one whose own children are the server processes."""
    for pid, (_, command) in sorted(table.items()):
        if "uvicorn" in command and "personal_agent.api:create_app" in command:
            workers = sorted(child for child, (parent, line) in table.items() if parent == pid and "spawn_main" in line)
            if workers:
                return pid, workers
    return None, []


def setting(name: str, supervisor: int | None, proc: Path = Path("/proc")) -> str:
    """A setting from this shell, or, as a console session may not have the app's, from the server's own environment."""
    value = os.environ.get(name)
    if value or supervisor is None:
        return value or ""
    try:
        pairs = (proc / str(supervisor) / "environ").read_bytes().split(b"\0")
    except OSError:
        return ""
    for pair in pairs:
        key, _, found = pair.partition(b"=")
        if key.decode(errors="replace") == name:
            return found.decode(errors="replace")
    return ""


def holder_pid(holder: str) -> int | None:
    """The process id in shared_state.WORKER_ID ("host:pid:random")."""
    parts = (holder or "").split(":")
    return int(parts[-2]) if len(parts) >= 3 and parts[-2].isdigit() else None


def watch(connect, sql: str, params: dict, timeout_s: float, clock=time.monotonic, sleep=time.sleep):
    """The first (holder, note) the query returns, or None after timeout_s."""
    end = clock() + timeout_s
    with connect() as conn:
        while clock() < end:
            try:
                row = conn.execute(sql, params).fetchone()
            except Exception as exc:
                if type(exc).__name__ != "UndefinedTable":  # a new database: the tables are made on first use
                    raise
                row = None
            if row is not None:
                return row
            sleep(POLL_S)
    return None


def stop(scope: str, holder: int | None, supervisor: int, workers: list[int], kill=os.kill) -> list[int]:
    """Kill what the scope names; returns the pids killed. The supervisor first, so it can't start replacements."""
    if scope == "worker":
        if holder not in workers:
            raise RuntimeError("the process holding the work is not one of this app's server processes")
        targets = [holder]
    else:
        targets = [supervisor, *workers]
    for pid in targets:
        kill(pid, KILL)
    return targets


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3] + " UTC"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("task", "reply"))
    parser.add_argument("--scope", choices=("machine", "worker"), required=True)
    parser.add_argument("--task-id")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--dry-run", action="store_true", help="report what would be killed; kill nothing")
    args = parser.parse_args(argv)

    supervisor, workers = app_processes(processes())
    if supervisor is None or not workers:
        print("Refused: the app's server processes were not found (run this inside the app's machine).")
        return 1
    if setting("PA_ENVIRONMENT", supervisor).strip().lower() != "preview":
        print("Refused: PA_ENVIRONMENT is not preview.")
        return 1
    url = setting("PA_DATABASE_URL", supervisor)
    if not url:
        print("Refused: the database setting was not found.")
        return 1
    import psycopg

    sql = TASK_SQL if args.what == "task" else REPLY_SQL
    print(f"{now()} watching for a live {args.what} (server {supervisor}, processes {workers})", flush=True)
    try:
        found = watch(lambda: psycopg.connect(url, autocommit=True, connect_timeout=15), sql,
                      {"task": args.task_id} if args.what == "task" else {}, args.timeout)
    except Exception as exc:  # the type only: a database error's text can hold the connection's details
        print(f"Could not watch the database: {type(exc).__name__}")
        return 1
    if found is None:
        print(f"{now()} NOT CAUGHT: nothing was in progress within {args.timeout:.0f} s. The check is inconclusive.")
        return NOT_CAUGHT
    holder, note = holder_pid(found[0]), found[1]
    seen = f"{now()} CAUGHT a live {args.what} held by process {holder}" + (f" ({note})" if note else "")
    print(seen, flush=True)
    if args.dry_run:
        print("Dry run: nothing was killed.")
        return 0
    try:
        killed = stop(args.scope, holder, supervisor, workers)
    except (RuntimeError, OSError) as exc:
        print(f"Could not stop it: {type(exc).__name__}")
        return 1
    print(f"{now()} killed {args.scope}: processes {killed}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
