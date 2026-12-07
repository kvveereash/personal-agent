"""W9 stage 2, with real processes: two uvicorn workers (tests/w8e_server.py) that start together on one database, on a
SQLite file and, with PA_TEST_DATABASE_URL, a fresh schema of the local test PostgreSQL. They may connect to 127.0.0.1
only (the "loopback" marker); no other address.

Checked:
- an abandoned task is recovered by the workers' own startup sweep, with NO request ever made to either of them, and
  exactly once though both start at the same moment; neither worker logs a traceback;
- each worker's request log says which process answered (its own pid and worker id, two different ones across the two),
  holds the server-made request id the client received, and holds none of the sign-in's secrets: the code, the state, the
  handshake and session cookies, the email, nor a message's text or a note's name."""

from __future__ import annotations

import json
import re
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from test_api_w2 import GOOGLE  # noqa: F401
from test_w8e_multiworker import Cluster, Person, cluster, tenant_id, wait_for  # noqa: F401
from test_w9_sweeper import abandon, failed_events

from personal_agent.task_store import TaskStore

pytestmark = [pytest.mark.loopback]


def test_two_real_workers_starting_together_recover_an_abandoned_task_once_with_no_request(cluster):
    c = cluster()
    owner = tenant_id("alice")
    database = c.database()
    task_id, step_id = abandon(database, owner)  # the previous worker died mid-step: a lapsed lease, a running step
    c.spawn("w1", "w2")  # both boot at the same moment; this test never sends either a request
    checker = TaskStore(owner=owner, database=database, runner="checker")
    wait_for(lambda: checker.get_task(task_id).status == "waiting", 40, 0.2, "the startup sweep to recover the task")
    assert checker.steps(task_id)[0].status == "failed"
    assert len(failed_events(checker, task_id, step_id)) == 1, "two workers, one decision"
    for w in c.workers:
        assert w.proc.poll() is None and "Traceback" not in w.log.read_text(encoding="utf-8", errors="replace")


def sign_in_capturing(c: Cluster, who: str, start, finish) -> tuple[Person, list[str]]:
    """The cluster's sign-in, keeping every secret value it passes through, to look for them in the logs afterwards."""
    secrets = []
    r = httpx.get(start.base + "/auth/login", timeout=30)
    handshake = r.cookies.get("pa_oauth")
    q = parse_qs(urlsplit(r.headers["location"]).query)
    secrets += [handshake, q["state"][0], q["nonce"][0]]
    r = httpx.get(start.base + "/fake-google/authorize",
                  params={"state": q["state"][0], "nonce": q["nonce"][0], "who": who}, timeout=30)
    q = parse_qs(urlsplit(r.headers["location"]).query)
    secrets.append(q["code"][0])
    r = httpx.get(finish.base + "/auth/callback", params={"code": q["code"][0], "state": q["state"][0]},
                  headers={"Cookie": f"pa_oauth={handshake}"}, timeout=30)
    assert r.status_code == 303
    secrets.append(r.cookies["pa_session"])
    return Person(who, r.cookies["pa_session"]), [s for s in secrets if s]


def real_pid(worker) -> int:
    """The worker's own pid, as it printed it when ready (Popen.pid can be a launcher's on Windows)."""
    text = worker.log.read_text(encoding='utf-8', errors='replace')
    return int(re.search(r'W8E READY \d+ (\d+)', text).group(1))


def log_lines(worker) -> list[dict]:
    out = []
    for line in worker.log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith('{"t":'):
            out.append(json.loads(line))
    return out


def test_each_real_worker_logs_its_own_pid_and_never_the_sign_in_secrets(cluster):
    c = cluster()
    w1, w2 = c.spawn("w1", "w2")
    alice, secrets = sign_in_capturing(c, "alice", w1, w2)  # started on one worker, finished on the other
    ids = {w1: [], w2: []}
    for worker in (w1, w2, w1, w2):
        r = alice.get(worker, "/api/me")
        assert r.status_code == 200
        ids[worker].append(r.headers["X-Request-ID"])
    note = "PRIVATE-NOTE-NAME"
    alice.get(w1, f"/api/notes/{note}")
    reply = alice.send(w1, "PRIVATE-MESSAGE-TEXT-98765 tell me a short joke")
    assert reply["done"] is not None
    secrets += ["alice@example.test", "PRIVATE-MESSAGE-TEXT-98765", note, "Alice"]

    mine = {w: log_lines(w) for w in (w1, w2)}
    for worker, lines in mine.items():
        assert lines, f"{worker.name} logged nothing"
        assert {x["pid"] for x in lines} == {real_pid(worker)}, "a worker logs its own pid, and only that"
        assert len({x["worker"] for x in lines}) == 1 and all(re.fullmatch(r"[0-9a-f]{8}", x["worker"]) for x in lines)
        requests = [x for x in lines if "event" not in x]  # stage 3 adds lifecycle lines (startup/shutdown) with an "event"
        assert any(x.get("event") == "startup" for x in lines), "each worker logs its startup"
        assert {x["request_id"] for x in requests} >= set(ids[worker]), "the id the client received is in the log"
        text = worker.log.read_text(encoding="utf-8", errors="replace")
        for secret in secrets:
            assert secret not in text, f"{worker.name}'s log holds a secret ({len(secret)} characters)"
        assert "code=" not in text and "state=" not in text
    assert mine[w1][0]["worker"] != mine[w2][0]["worker"] and real_pid(w1) != real_pid(w2)
    callback = [x for x in mine[w2] if x.get("path") == "/auth/callback"]
    assert callback and callback[0]["status"] == 303 and callback[0]["method"] == "GET"
    assert any(x.get("path") == "/api/notes/{name}" for x in mine[w1])  # the template, never the name
    assert any(x.get("path") == "/api/chat/messages" and x["status"] == 200 for x in mine[w1])
