"""The guest demo mode (api/guests.py) with several real worker processes on one database (the W8e harness, fake
Google and fake model; SQLite, and PostgreSQL when PA_TEST_DATABASE_URL is set). Checked: the creation caps are exact
whatever runs at once; a demo session and its limits are the same on every worker; expired guests are removed once,
by the sweeps of every worker; removal waits for a task a worker is running and doesn't get in recovery's way."""

from __future__ import annotations

import threading
import time

import httpx
import pytest
from test_w8e_multiworker import (  # noqa: F401
    PUBLIC,
    Person,
    answered,
    cluster,
    parallel,
    start_task,
    status,
    wait_for,
)

from personal_agent.shared_state import transaction

pytestmark = [pytest.mark.loopback]

GUEST = {"PA_GUEST_MODE": "on", "PA_GUEST_TTL_MINUTES": 60, "PA_GUEST_MAX_ACTIVE": 20,
         "PA_GUEST_CREATE_PER_HOUR": 100, "PA_GUEST_DAILY_MESSAGES": 3, "PA_GUEST_DAILY_REFUNDS": 10,
         "PA_GUEST_DAILY_TASKS": 5,
         "PA_GUEST_DAILY_TASK_RUNS": 5, "PA_GUEST_DAILY_MODEL_REQUESTS": 20, "PA_GUEST_DAILY_INPUT_TOKENS": 20000,
         "PA_GUEST_DAILY_OUTPUT_TOKENS": 3000, "PA_GUEST_TOTAL_DAILY_MESSAGES": 40, "PA_DEMO_DAILY_BUDGET": 100,
         "PA_GUEST_CREATE_PER_VISITOR": 100, "PA_GUEST_VISITOR_WINDOW_MINUTES": 60, "PA_GUEST_TRUSTED_PROXIES": "none",
         "PA_GUEST_ATTEMPTS_PER_MINUTE": 600,
         "PA_GUEST_DAILY_SHARE_PERCENT": 50, "PA_GUEST_TOKENS_PER_MINUTE": 4800}
OWN = {"Origin": PUBLIC, "X-PA-CSRF": "1"}


def guest_start(worker, forwarded: str | None = None) -> httpx.Response:
    headers = {**OWN, "X-Forwarded-For": forwarded} if forwarded else OWN
    return httpx.post(worker.base + "/auth/guest", headers=headers, timeout=60)


def guest(worker) -> Person:
    r = guest_start(worker)
    assert r.status_code == 201, r.text
    return Person("guest", r.cookies["pa_session"])


def write(c, sql: str, params: tuple = ()) -> None:
    with transaction(c.database()) as conn:
        conn.execute(sql, params)


def expire_all(c) -> None:
    write(c, "UPDATE pa_guests SET expires_at = ?, purge_until = 0", (time.time() - 1000,))


def count(c, sql: str, params: tuple = ()) -> int:
    return c.rows(sql, params)[0][0]


def test_the_number_alive_at_once_is_exact_across_workers(cluster):  # noqa: F811
    c = cluster(**{**GUEST, "PA_GUEST_MAX_ACTIVE": 4})
    workers = c.spawn("w1", "w2", "w3")
    replies = parallel([lambda i=i: guest_start(workers[i % 3]) for i in range(12)])
    made = [r for r in replies if r.status_code == 201]
    refused = [r for r in replies if r.status_code == 429]
    assert len(made) == 4 and len(refused) == 8, [(r.status_code, r.text[:80]) for r in replies]
    assert {r.json()["error"]["code"] for r in refused} == {"demo_full"}
    assert count(c, "SELECT COUNT(*) FROM pa_guests") == 4
    assert len({r.cookies["pa_session"] for r in made}) == 4


def test_the_number_made_in_an_hour_is_exact_across_workers(cluster):  # noqa: F811
    c = cluster(**{**GUEST, "PA_GUEST_CREATE_PER_HOUR": 5})
    workers = c.spawn("w1", "w2", "w3")
    replies = parallel([lambda i=i: guest_start(workers[i % 3]) for i in range(15)])
    assert sum(r.status_code == 201 for r in replies) == 5  # a rolling window: exactly 5, whatever the clock hour
    assert {r.json()["error"]["code"] for r in replies if r.status_code != 201} == {"demo_busy"}
    assert count(c, "SELECT COUNT(*) FROM pa_guests") == 5 == count(c, "SELECT COUNT(*) FROM pa_guest_creations")


def test_one_visitors_limit_is_exact_across_workers(cluster):  # noqa: F811
    c = cluster(**{**GUEST, "PA_GUEST_CREATE_PER_VISITOR": 3})  # every request comes from 127.0.0.1: one visitor
    workers = c.spawn("w1", "w2", "w3")
    claimed = [f"198.51.100.{i}" for i in range(1, 13)]  # no proxy is listed: what they claim changes nothing
    replies = parallel([lambda i=i: guest_start(workers[i % 3], claimed[i]) for i in range(12)])
    assert sum(r.status_code == 201 for r in replies) == 3, [(r.status_code, r.text[:80]) for r in replies]
    assert {r.json()["error"]["code"] for r in replies if r.status_code != 201} == {"visitor_limit"}
    assert count(c, "SELECT COUNT(*) FROM pa_guests") == 3
    text = " ".join(str(row) for row in c.rows("SELECT * FROM pa_guest_creations"))
    assert "127.0.0.1" not in text and "198.51.100" not in text
    for worker in workers:
        log = worker.log.read_text(encoding="utf-8", errors="replace")
        assert "198.51.100" not in log and "Traceback" not in log


def test_behind_a_listed_proxy_each_visitors_limit_is_exact_across_workers(cluster):  # noqa: F811
    c = cluster(**{**GUEST, "PA_GUEST_CREATE_PER_VISITOR": 2, "PA_GUEST_TRUSTED_PROXIES": "127.0.0.1"})
    workers = c.spawn("w1", "w2", "w3")
    addresses = [f"198.51.100.{1 + i % 4}" for i in range(16)]  # four visitors, four tries each, all at once
    replies = parallel([lambda i=i: guest_start(workers[i % 3], f"6.6.6.{i}, {addresses[i]}") for i in range(16)])
    made = [addresses[i] for i, r in enumerate(replies) if r.status_code == 201]
    assert sorted(made) == sorted(2 * [f"198.51.100.{n}" for n in range(1, 5)]), [r.status_code for r in replies]
    assert count(c, "SELECT COUNT(DISTINCT visitor) FROM pa_guest_creations") == 4


def test_the_guests_model_budget_is_exact_across_workers_and_leaves_signed_in_people_theirs(cluster):  # noqa: F811
    # everybody may make 12 model calls today, so all guests together 6 (their share), however they are spread
    c = cluster(**{**GUEST, "PA_USAGE_PROVIDER_DAILY_REQUESTS": 12, "PA_USAGE_USER_DAILY_REQUESTS": 3,
                   "PA_GUEST_DAILY_MODEL_REQUESTS": 3, "PA_DEMO_MAX_CONCURRENT": 8,
                   "PA_DEMO_TOKENS_PER_MINUTE": 7500, "PA_GUEST_TOKENS_PER_MINUTE": 6000})
    workers = c.spawn("w1", "w2", "w3")
    alice = c.sign_in("alice", workers[0])
    visitors = [guest(workers[i % 3]) for i in range(4)]

    def drive(i, person):  # three messages, one after another, each on the next worker
        return [person.send(workers[(i + k) % 3], f"short fact {k} please") for k in range(3)]

    results = parallel([lambda i=i, v=v: drive(i, v) for i, v in enumerate(visitors)])
    replies = [r for per in results for r in per]
    assert sum(answered(r) for r in replies) == 6 == len(c.model_calls()), [r["done"] for r in replies]
    assert c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'pool' AND key = 'guests'") == [(6,)]
    assert all(answered(alice.send(w, "mine please")) for w in workers)  # a signed-in person's three
    assert c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'provider'") == [(9,)]


def test_with_the_demo_switched_off_expired_guests_still_go_and_running_work_is_waited_for(cluster):  # noqa: F811
    c = cluster(**GUEST)
    [w2] = c.spawn("w2")
    alice = c.sign_in("alice", w2)
    assert alice.post(w2, "/api/tasks", {"request": "plan my day: read for 1 hour", "client_token": "abcdefgh12"}
                      ).status_code == 201
    visitor = guest(w2)  # made before the hanging worker starts: it would hang while seeding a new account
    [(tenant_id,)] = c.rows("SELECT tenant_id FROM pa_guests")
    task_id = start_task(visitor, w2, "plan my day: swim for 1 hour, groceries for 30 minutes")
    [w1] = c.spawn("w1", W8E_HANG_ADD="after")
    assert visitor.post(w1, f"/api/tasks/{task_id}/execute").status_code == 202
    wait_for(w1.flag.exists, 30, 0.05, "worker 1 to be mid-step")
    w2.kill()
    [off] = c.spawn("off1", PA_GUEST_MODE="off")  # restarted with the demo off: only this one can clean up now
    assert visitor.get(off, "/api/me").status_code == 401 and guest_start(off).status_code == 404
    expire_all(c)
    for _ in range(8):  # the sweeps (every second) keep trying, past the busy delay each time
        time.sleep(0.5)
        write(c, "UPDATE pa_guests SET purge_until = 0")
    assert count(c, "SELECT COUNT(*) FROM pa_guests") == 1  # the task still holds its lease on w1
    assert count(c, "SELECT COUNT(*) FROM pa_todos WHERE tenant_id = ?", (tenant_id,)) > 0
    w1.kill()

    def removed():
        write(c, "UPDATE pa_guests SET purge_until = 0")
        return count(c, "SELECT COUNT(*) FROM pa_guests") == 0

    wait_for(removed, 30, 0.3, "the guest to be removed with the demo off")
    for table, column in (("pa_todos", "tenant_id"), ("pa_notes", "tenant_id"), ("tasks", "owner"),
                          ("pa_task_leases", "owner")):
        assert count(c, f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (tenant_id,)) == 0, table
    assert len(alice.get(off, "/api/tasks").json()["tasks"]) == 1 and alice.get(off, "/api/me").status_code == 200
    assert "Traceback" not in off.log.read_text(encoding="utf-8", errors="replace")


def test_sign_up_attempts_are_limited_across_workers_and_refusals_cost_no_writes(cluster):  # noqa: F811
    c = cluster(**{**GUEST, "PA_GUEST_ATTEMPTS_PER_MINUTE": 5})
    workers = c.spawn("w1", "w2", "w3")
    replies = parallel([lambda i=i: guest_start(workers[i % 3]) for i in range(15)])
    assert sum(r.status_code == 201 for r in replies) == 5
    assert {r.json()["error"]["code"] for r in replies if r.status_code != 201} == {"demo_busy"}
    assert all(r.headers.get("retry-after") for r in replies if r.status_code != 201)
    more = parallel([lambda i=i: guest_start(workers[i % 3]) for i in range(30)])
    assert {r.status_code for r in more} == {429}
    assert count(c, "SELECT COUNT(*) FROM pa_guest_attempts") == 5 == count(c, "SELECT COUNT(*) FROM pa_guests")


def test_a_demo_session_and_its_limits_are_the_same_on_every_worker(cluster):  # noqa: F811
    c = cluster(**GUEST)
    w1, w2, w3 = c.spawn("w1", "w2", "w3")
    visitor = guest(w1)
    assert [visitor.get(w, "/api/me").json().get("guest") for w in (w1, w2, w3)] == [True, True, True]
    for worker in (w2, w3, w1):
        assert answered(visitor.send(worker, "tell me something short"))
    reply = visitor.send(w2, "and another")
    assert reply["status"] == 429 and reply["body"]["error"]["code"] == "guest_limit"
    assert len(c.model_calls()) == 3
    assert visitor.post(w3, "/api/account/logout").status_code == 204
    assert [visitor.get(w, "/api/me").status_code for w in (w1, w2, w3)] == [401, 401, 401]


def test_messages_sent_at_once_to_every_worker_never_exceed_the_day(cluster):  # noqa: F811
    c = cluster(**{**GUEST, "PA_GUEST_DAILY_MESSAGES": 2, "PA_DEMO_MAX_CONCURRENT": 6,
                   "PA_DEMO_TOKENS_PER_MINUTE": 7500})
    workers = c.spawn("w1", "w2", "w3")
    visitor = guest(workers[0])
    results = [r for _ in range(4) for r in parallel([lambda w=w: visitor.send(w, "short please") for w in workers])]
    done = sum(answered(r) for r in results)
    assert done == 2 == len(c.model_calls())
    assert c.rows("SELECT messages FROM pa_guests") == [(2,)]
    assert {r["status"] for r in results if not answered(r)} <= {409, 429}  # busy, or the day used up


def test_all_guests_total_is_exact_across_workers(cluster):  # noqa: F811
    # 8 at once leaves the guests 4 slots: four guests together never meet "busy", only the day's total of 3
    c = cluster(**{**GUEST, "PA_GUEST_TOTAL_DAILY_MESSAGES": 3, "PA_DEMO_MAX_CONCURRENT": 8,
                   "PA_DEMO_TOKENS_PER_MINUTE": 7500, "PA_GUEST_TOKENS_PER_MINUTE": 6000})
    workers = c.spawn("w1", "w2", "w3")
    visitors = [guest(workers[i % 3]) for i in range(4)]
    results = parallel([lambda i=i, v=v: v.send(workers[i % 3], "short please") for i, v in enumerate(visitors)])
    assert sum(answered(r) for r in results) == 3 == len(c.model_calls())
    assert c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'guest_messages'") == [(3,)]


def test_every_workers_sweep_removes_expired_guests_once_and_leaves_signed_in_people(cluster):  # noqa: F811
    c = cluster(**GUEST)
    w1, w2, w3 = c.spawn("w1", "w2", "w3")
    alice = c.sign_in("alice", w1)
    assert alice.post(w2, "/api/tasks", {"request": "plan my day: swim for 1 hour", "client_token": "abcdefgh12"}
                      ).status_code == 201
    visitors = [guest(w) for w in (w1, w2, w3, w1, w2, w3)]
    expire_all(c)
    assert [v.get(w1, "/api/me").status_code for v in visitors] == [401] * 6
    wait_for(lambda: count(c, "SELECT COUNT(*) FROM pa_guests") == 0, 30, 0.2, "the sweeps to remove the guests")
    assert count(c, "SELECT COUNT(*) FROM pa_todos") == 0 and count(c, "SELECT COUNT(*) FROM pa_notes") == 0
    assert len(alice.get(w3, "/api/tasks").json()["tasks"]) == 1 and alice.get(w3, "/api/me").status_code == 200
    for worker in (w1, w2, w3):
        text = worker.log.read_text(encoding="utf-8", errors="replace")
        assert "removing an expired guest failed" not in text and "Traceback" not in text


def test_removal_waits_for_a_running_task_and_recovery_still_works(cluster):  # noqa: F811
    c = cluster(**GUEST)
    [w2] = c.spawn("w2")
    visitor = guest(w2)  # made on w2: the hanging worker would hang while seeding a new account
    [w1] = c.spawn("w1", W8E_HANG_ADD="after")
    [(tenant_id,)] = c.rows("SELECT tenant_id FROM pa_guests")
    task_id = start_task(visitor, w2, "plan my day: swim for 1 hour, groceries for 30 minutes")
    assert visitor.post(w1, f"/api/tasks/{task_id}/execute").status_code == 202
    wait_for(w1.flag.exists, 30, 0.05, "worker 1 to be mid-step")
    assert status(visitor, w2, task_id)["running"] is True
    expire_all(c)
    for _ in range(8):  # the sweeps (every second) keep trying, past the busy delay each time
        time.sleep(0.5)
        write(c, "UPDATE pa_guests SET purge_until = 0")
    assert count(c, "SELECT COUNT(*) FROM pa_guests") == 1
    assert count(c, "SELECT COUNT(*) FROM pa_todos WHERE tenant_id = ?", (tenant_id,)) > 0
    w1.kill()  # the lease lapses (2 s here); recovery decides the step, then removal can take everything

    def removed():
        write(c, "UPDATE pa_guests SET purge_until = 0")
        return count(c, "SELECT COUNT(*) FROM pa_guests") == 0

    wait_for(removed, 30, 0.3, "the guest to be removed after its worker died")
    assert count(c, "SELECT COUNT(*) FROM pa_todos WHERE tenant_id = ?", (tenant_id,)) == 0
    assert count(c, "SELECT COUNT(*) FROM tasks WHERE owner = ?", (tenant_id,)) == 0
    assert count(c, "SELECT COUNT(*) FROM pa_task_leases WHERE owner = ?", (tenant_id,)) == 0
    assert "Traceback" not in w2.log.read_text(encoding="utf-8", errors="replace")


def test_instant_commands_are_answered_on_any_worker_while_the_model_is_busy(cluster):  # noqa: F811
    # 2 answers at once leave the guests 1 model slot; the first guest's reply is slow on w1
    c = cluster(**{**GUEST, "PA_GUEST_DAILY_MESSAGES": 10, "PA_DEMO_MAX_CONCURRENT": 2,
                   "PA_DEMO_TOKENS_PER_MINUTE": 7500, "W8E_SLOW_S": 8})
    w1, w2, w3 = c.spawn("w1", "w2", "w3")
    slow_guest = guest(w1)
    others = [guest(w) for w in (w2, w3, w1)]
    result: list = []
    thread = threading.Thread(target=lambda: result.append(slow_guest.send(w1, "tell me something slowly")))
    thread.start()
    wait_for(w1.model_calls, 30, 0.05, "the slow model call to start")
    try:
        instant = parallel([lambda i=i, p=p: p.send((w2, w3, w1)[i], f"add errand {i} to my list")
                            for i, p in enumerate(others)])
        assert all(answered(r) and r["done"]["text"].startswith("Added #") for r in instant), instant
        busy = others[0].send(w3, "what makes a good day?")  # needs the model: waits its turn, on any worker
        assert busy["done"]["kind"] == "error" and "model is busy" in busy["done"]["text"], busy
        own = slow_guest.send(w2, "add eggs to my list")  # their own message is still being answered on w1
        assert own["status"] == 409, own
        assert thread.is_alive(), "the slow reply ended before the checks: raise W8E_SLOW_S"
    finally:
        thread.join(60)
    assert answered(result[0]) and len(c.model_calls()) == 1
    assert count(c, "SELECT COUNT(*) FROM pa_todos WHERE title LIKE 'errand %'") == 3
    assert count(c, "SELECT COUNT(*) FROM pa_todos WHERE title = 'eggs'") == 0
    assert count(c, "SELECT COUNT(*) FROM pa_usage_running") == 0 == count(c, "SELECT COUNT(*) FROM pa_slots")


def test_one_guests_instant_commands_sent_to_every_worker_at_once_never_overlap_or_pass_the_day(cluster):  # noqa: F811
    c = cluster(**{**GUEST, "PA_GUEST_DAILY_MESSAGES": 4, "PA_DEMO_MAX_CONCURRENT": 2,
                   "PA_DEMO_TOKENS_PER_MINUTE": 7500})
    workers = c.spawn("w1", "w2", "w3")
    visitor = guest(workers[0])
    results = [r for round_ in range(4) for r in parallel(
        [lambda i=i, w=w: visitor.send(w, f"add item {round_}-{i} to my list") for i, w in enumerate(workers)])]
    done = [r for r in results if answered(r)]
    assert len(done) == 4 and all(r["done"]["text"].startswith("Added #") for r in done), results
    assert {r["status"] for r in results if not answered(r)} <= {409, 429}  # busy with their own, or the day used up
    assert c.rows("SELECT messages FROM pa_guests") == [(4,)]
    assert count(c, "SELECT COUNT(*) FROM pa_todos WHERE title LIKE 'item %'") == 4
    assert c.rows("SELECT COUNT(DISTINCT id) FROM pa_todos") == c.rows("SELECT COUNT(*) FROM pa_todos")
    assert c.model_calls() == []


def test_busy_refusals_are_given_back_on_any_worker_and_never_past_the_cap(cluster):  # noqa: F811
    # one guest model reply at a time: while the first guest's is slow, the second's messages are refused as busy
    c = cluster(**{**GUEST, "PA_GUEST_DAILY_MESSAGES": 3, "PA_GUEST_DAILY_REFUNDS": 4, "PA_DEMO_MAX_CONCURRENT": 2,
                   "PA_DEMO_TOKENS_PER_MINUTE": 7500, "W8E_SLOW_S": 12})
    workers = c.spawn("w1", "w2", "w3")
    slow_guest, other = guest(workers[0]), guest(workers[1])
    result: list = []
    thread = threading.Thread(target=lambda: result.append(slow_guest.send(workers[0], "tell me something slowly")))
    thread.start()
    wait_for(workers[0].model_calls, 30, 0.05, "the slow model call to start")
    try:
        results = [r for _ in range(5) for r in parallel(
            [lambda w=w: other.send(w, "what makes a good day?") for w in workers])]
        assert thread.is_alive(), "the slow reply ended before the checks: raise W8E_SLOW_S"
        refused = [r for r in results if r["status"] == 200]
        assert all(r["done"]["kind"] == "error" and "model is busy" in r["done"]["text"] for r in refused), refused
        assert {r["status"] for r in results if r["status"] != 200} <= {409, 429}  # their own running, or day used up
        _first, (messages, refunds) = c.rows("SELECT messages, refunds FROM pa_guests ORDER BY created_at")
        # every refusal was counted once: given back while refunds lasted (4), then kept; at most 3 + 4 got through
        assert (messages, refunds) == (max(0, len(refused) - 4), min(len(refused), 4)) and len(refused) <= 7, refused
        assert len(refused) >= 4, "too few refusals to reach the cap"
        # nothing of the refused ones is in the day's totals: only the slow guest's message
        assert c.rows("SELECT requests FROM pa_usage_totals WHERE scope = 'guest_messages'") == [(1,)]
    finally:
        thread.join(60)
    assert answered(result[0]) and len(c.model_calls()) == 1
