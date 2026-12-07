"""Guest demo protections (api/guests.py), offline; the model is a fake. Checked: who counts as one visitor (the
connection's address, X-Forwarded-For only from a listed proxy, IPv6 by /64); the per-visitor and everybody's creation
limits over rolling windows, with nothing but a keyed hash stored and no address logged; the guests' pool never takes
what signed-in people keep (model requests, tokens, spending, daily messages, answers at once, the per-minute window,
open chats and task services); and expired guests are still removed with the demo switched off. PostgreSQL variants skip
without PA_TEST_DATABASE_URL."""

from __future__ import annotations

import logging
import time
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from test_api_w2 import tenant
from test_api_w3 import APP, SESSION_SECRET, no_outgoing_http, oidc_env  # noqa: F401
from test_api_w4 import model  # noqa: F401
from test_guest_mode import (  # noqa: F401
    GUEST,
    OWN,
    PLAN,
    environment,
    expire,
    google,
    guests_of,
    make,
    rows,
    send,
    start,
    stored,
    visitor,
    world,
    write,
)

from personal_agent import budget
from personal_agent.api import create_app, preflight
from personal_agent.api.app import remove_expired_guests
from personal_agent.api.config import ApiConfigError, load_config
from personal_agent.api.deps import _connector, shared_database, usage_ledger
from personal_agent.api.guests import GuestLedger, GuestSlots, parse_proxies, visitor_group
from personal_agent.demo.limits import LimitUnavailable
from personal_agent.demo.session import GUEST_BUSY
from personal_agent.sql_store import SqlStore
from personal_agent.usage_controls import PROVIDER_BUSY, UsageRefused

PROXY = "172.30.0.1"  # the container network's gateway, as a published port shows it


def came_from(app, address: str, **headers) -> TestClient:
    return TestClient(app, base_url=APP, raise_server_exceptions=False, client=(address, 50000), headers=headers)


def begin(app, address: str, **headers):
    """A new visitor (no cookie) from `address` asking for a demo: the response."""
    return came_from(app, address, **headers).post("/auth/guest", headers=OWN)


def code(response) -> str:
    return response.json()["error"]["code"]


# --- who is one visitor ----------------------------------------------------------------------------------------------

def scope(peer: str | None, *forwarded: str) -> dict:
    return {"client": None if peer is None else (peer, 1),
            "headers": [(b"x-forwarded-for", value.encode("latin-1")) for value in forwarded]}


@pytest.mark.parametrize("peer,forwarded,trusted,expected", [
    ("203.0.113.9", (), "none", "203.0.113.9"),
    ("203.0.113.9", ("198.51.100.1",), "none", "203.0.113.9"),  # anyone's header is just their word
    ("203.0.113.9", ("198.51.100.1",), PROXY, "203.0.113.9"),  # not from the proxy: ignored
    (PROXY, ("198.51.100.7",), PROXY, "198.51.100.7"),
    (PROXY, ("6.6.6.6, 198.51.100.7",), PROXY, "198.51.100.7"),  # the proxy's own entry, not what the caller claimed
    (PROXY, ("6.6.6.6", "198.51.100.7"), PROXY, "198.51.100.7"),  # several headers: the same, joined in order
    (PROXY, (f"198.51.100.7, {PROXY}",), PROXY, "198.51.100.7"),  # a chain of listed proxies
    (PROXY, (), PROXY, PROXY),  # nothing forwarded: one shared bucket, never a free one
    (PROXY, ("198.51.100.7, not-an-address",), PROXY, PROXY),
    (PROXY, (PROXY,), PROXY, PROXY),
    ("::ffff:203.0.113.9", (), "none", "203.0.113.9"),
    (f"::ffff:{PROXY}", ("198.51.100.7",), PROXY, "198.51.100.7"),
    ("2001:db8:1:2:aaaa::1", (), "none", "2001:db8:1:2::/64"),
    ("2001:db8:1:2:bbbb:cccc:dddd:eeee", (), "none", "2001:db8:1:2::/64"),  # a new address inside the /64: the same
    (PROXY, ("2001:db8:9:9::5",), PROXY, "2001:db8:9:9::/64"),
    (None, ("198.51.100.1",), PROXY, "other:"),
    ("testclient", ("198.51.100.1",), PROXY, "other:testclient"),
])
def test_who_counts_as_one_visitor(peer, forwarded, trusted, expected):
    assert visitor_group(scope(peer, *forwarded), parse_proxies(trusted)) == expected


def test_which_proxies_may_be_listed():
    assert parse_proxies("none") == () == parse_proxies(" None ")
    assert [str(n) for n in parse_proxies("127.0.0.1, ::1,172.30.0.0/24")] == ["127.0.0.1/32", "::1/128",
                                                                             "172.30.0.0/24"]
    for bad in ("", "0.0.0.0/0", "10.0.0.0/7", "::/0", "2000::/3", "localhost", "127.0.0.1;::1", "*"):
        with pytest.raises(Exception, match="PA_GUEST_"):
            parse_proxies(bad)


def test_the_server_must_not_rewrite_addresses_itself(tmp_path):
    env = environment(tmp_path)
    command = ["uvicorn", "personal_agent.api:create_app", "--factory", "--workers", "2"]
    assert "--no-proxy-headers" in preflight.check(command, env)
    assert preflight.check([*command, "--no-proxy-headers"], env) is None
    assert preflight.check(command, oidc_env(tmp_path, PA_SHARED_STATE="database")) is None  # no demo: as before


# --- per-visitor and everybody's creation limits -----------------------------------------------------------------------

def test_one_visitor_can_start_only_so_many_demos(make):
    cfg, app, _model = make(PA_GUEST_CREATE_PER_VISITOR="2")
    assert [begin(app, "203.0.113.5").status_code for _ in range(2)] == [201, 201]
    again = begin(app, "203.0.113.5")
    assert again.status_code == 429 and code(again) == "visitor_limit" and not again.cookies
    # nothing the browser sends makes them someone else
    claimed = begin(app, "203.0.113.5", **{"X-Forwarded-For": "198.51.100.1", "X-Real-IP": "198.51.100.2",
                                           "Forwarded": "for=198.51.100.3", "X-Tenant-ID": "tenant:other"})
    assert code(claimed) == "visitor_limit"
    assert begin(app, "203.0.113.6").status_code == 201 and len(guests_of(cfg)) == 3


def test_behind_a_listed_proxy_visitors_are_told_apart(make):
    cfg, app, _model = make(PA_GUEST_TRUSTED_PROXIES=PROXY, PA_GUEST_CREATE_PER_VISITOR="1")

    def through_proxy(forwarded: str):
        return begin(app, PROXY, **{"X-Forwarded-For": forwarded})

    assert through_proxy("198.51.100.1").status_code == 201
    assert code(through_proxy("198.51.100.1")) == "visitor_limit"
    assert through_proxy("198.51.100.2").status_code == 201
    assert code(through_proxy("9.9.9.9, 198.51.100.1")) == "visitor_limit"  # claiming an extra hop changes nothing
    assert begin(app, "203.0.113.5", **{"X-Forwarded-For": "198.51.100.9"}).status_code == 201  # direct: own address
    assert code(begin(app, "203.0.113.5", **{"X-Forwarded-For": "198.51.100.10"})) == "visitor_limit"
    assert len(guests_of(cfg)) == 3


def test_a_signed_out_or_expired_demo_still_counts_for_its_visitor(make):
    cfg, app, _model = make(PA_GUEST_CREATE_PER_VISITOR="1")
    first = came_from(app, "203.0.113.5")
    assert first.post("/auth/guest", headers=OWN).status_code == 201
    assert first.post("/api/account/logout", headers=OWN).status_code == 204
    assert code(first.post("/auth/guest", headers=OWN)) == "visitor_limit"
    expire(cfg, guests_of(cfg)[0][0])
    assert remove_expired_guests(app) == 1  # removing the account does not forget that it was made
    assert code(begin(app, "203.0.113.5")) == "visitor_limit"


def boundary() -> float:
    """A coming clock-hour boundary: what a fixed window would reset at."""
    return (int(time.time() // 3600) + 2) * 3600.0


def test_the_visitor_window_rolls_with_no_boundary_to_wait_for(make):
    _cfg, app, _model = make(PA_GUEST_CREATE_PER_VISITOR="2", PA_GUEST_VISITOR_WINDOW_MINUTES="30")
    now = [boundary() - 1]
    app.state.guests._clock = lambda: now[0]
    assert [begin(app, "203.0.113.5").status_code for _ in range(2)] == [201, 201]
    for later in (2, 60, 1799):  # just past the hour, and until the 30 minutes are really over
        now[0] = boundary() - 1 + later
        assert code(begin(app, "203.0.113.5")) == "visitor_limit", later
    now[0] = boundary() - 1 + 1800.5  # refused attempts did not push it further out
    assert [begin(app, "203.0.113.5").status_code for _ in range(2)] == [201, 201]
    assert code(begin(app, "203.0.113.5")) == "visitor_limit"


def test_everybodys_hour_rolls_too(make):
    cfg, app, _model = make(PA_GUEST_CREATE_PER_HOUR="3")
    now = [boundary() - 1]
    app.state.guests._clock = lambda: now[0]
    assert [begin(app, f"203.0.113.{i}").status_code for i in range(1, 4)] == [201] * 3
    for later in (1, 1800, 3599):  # three just before the hour, three just after, is what a fixed window lets through
        now[0] = boundary() - 1 + later
        assert code(begin(app, "203.0.113.99")) == "demo_busy", later
    now[0] = boundary() - 1 + 3600.5
    assert begin(app, "203.0.113.99").status_code == 201
    assert len(guests_of(cfg)) == 4


def everything_stored(cfg) -> str:
    database = shared_database(cfg)
    with closing(database.connect()) as conn:
        names = ("SELECT name FROM sqlite_master WHERE type = 'table'" if conn.dialect == "sqlite" else
                 "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()")
        tables = [r[0] for r in conn.execute(names).fetchall()]
        assert "pa_guest_creations" in tables
        return "\n".join(str(tuple(row)) for t in tables for row in conn.execute(f'SELECT * FROM "{t}"').fetchall())


def test_no_address_is_stored_or_logged(world, caplog, capfd):
    cfg, app, _model = world
    object.__setattr__(app.state.guests.config, "trusted_proxies", parse_proxies(PROXY))
    object.__setattr__(app.state.guests.config, "create_per_visitor", 1)
    caplog.set_level(logging.DEBUG)
    assert begin(app, "203.0.113.77").status_code == 201
    assert begin(app, PROXY, **{"X-Forwarded-For": "198.51.100.88"}).status_code == 201
    assert code(begin(app, "203.0.113.77")) == "visitor_limit"
    assert code(begin(app, PROXY, **{"X-Forwarded-For": "198.51.100.88"})) == "visitor_limit"
    out = capfd.readouterr()
    text = everything_stored(cfg) + caplog.text + out.out + out.err
    for address in ("203.0.113.77", "198.51.100.88"):
        assert address not in text
    hashes = [r[0] for r in rows(cfg, "SELECT visitor FROM pa_guest_creations")]
    assert len(set(hashes)) == 2 and all(len(h) == 32 and int(h, 16) >= 0 for h in hashes)


# --- all guests together never take what signed-in people keep ----------------------------------------------------------

POOL_TOTALS = ("SELECT requests, input_tokens + output_tokens, COALESCE(cost_usd_dp, cost_usd) FROM pa_usage_totals "
               "WHERE scope = 'pool' AND key = 'guests'")


@pytest.mark.parametrize("field,needle", [("daily_requests", "the demo's requests"),
                                          ("daily_tokens", "the demo's tokens"),
                                          ("daily_cost_usd", "the demo's spending")])
def test_guests_stop_at_their_share_and_signed_in_people_keep_the_rest(world, field, needle):
    cfg, app, fake = world
    first, second, alice = start(app), start(app), google(app, cfg)
    assert send(first, "one")[1]["kind"] == "answer"
    [(requests, tokens, cost)] = rows(cfg, POOL_TOTALS)
    assert requests == 1 and tokens > 0 and cost > 0  # counted for the guests together, as for everybody
    used = {"daily_requests": requests, "daily_tokens": tokens, "daily_cost_usd": cost}[field]
    object.__setattr__(cfg.guest.policy.pool, field, used)  # the guests have now used all of their share
    calls = len(fake.sent)
    for guest in (first, second):
        status, done = send(guest, "two")
        assert status == 200 and done["kind"] == "error" and needle in done["text"], done
    assert len(fake.sent) == calls and rows(cfg, POOL_TOTALS) == [(requests, tokens, cost)]
    assert send(alice, "mine")[1]["kind"] == "answer"
    assert rows(cfg, POOL_TOTALS) == [(requests, tokens, cost)]  # a signed-in person is not in the pool
    expire(cfg, guests_of(cfg)[0][0])
    expire(cfg, guests_of(cfg)[1][0])
    assert remove_expired_guests(app) == 2 and rows(cfg, POOL_TOTALS) == [(requests, tokens, cost)]  # no refund


def test_guests_never_take_the_last_answer_slot(world):
    cfg, app, fake = world
    guest, alice = start(app), google(app, cfg)
    slots = app.state.chat_hub.guest_slots
    assert isinstance(slots, GuestSlots) and slots.acquire() is True  # one guest's answer is being given
    try:
        assert slots.acquire() is False  # the guests' share of 2 at once is 1
        assert send(guest, "hello")[1]["text"] == GUEST_BUSY and fake.sent == []
        assert send(alice, "hello")[1]["kind"] == "answer"
    finally:
        slots.release()
    assert send(guest, "hello again")[1]["kind"] == "answer"
    assert rows(cfg, "SELECT COUNT(*) FROM pa_slots") == [(0,)]


def test_guests_never_take_the_providers_last_request_slot(world):
    cfg, app, fake = world
    guest, alice = start(app), google(app, cfg)
    ledger = usage_ledger(cfg)
    held = ledger.acquire("another-guest", "groq", cfg.guest.policy)  # another guest's answer, on some worker
    try:
        with pytest.raises(UsageRefused) as refused:
            ledger.acquire("a-third-guest", "groq", cfg.guest.policy)
        assert refused.value.code == PROVIDER_BUSY
        done = send(guest, "hello")[1]
        assert done["kind"] == "error" and "busy" in done["text"] and fake.sent == []
        assert send(alice, "hello")[1]["kind"] == "answer"
    finally:
        ledger.release_slot(held)
    assert send(guest, "hello again")[1]["kind"] == "answer"
    assert rows(cfg, "SELECT COUNT(*) FROM pa_usage_running") == [(0,)]


def test_a_guests_calls_fit_in_less_of_the_per_minute_window(world):
    cfg, app, fake = world
    guest, alice = start(app), google(app, cfg)
    object.__setattr__(cfg.guest.policy.pool, "tokens_per_minute", 100)
    done = send(guest, "hello")[1]
    assert done["kind"] == "error" and "per-minute model budget" in done["text"] and fake.sent == []
    assert send(alice, "hello")[1]["kind"] == "answer"


def as_guest(step, part: int = 600):
    ceiling = budget.set_ceiling(part)
    try:
        return step()
    finally:
        budget.reset_ceiling(ceiling)


def test_the_guests_own_calls_stay_within_their_part_and_everybody_within_the_window(tmp_path):
    window = budget.TokenBudget(tmp_path / "w.json", 1000)
    window.reserve(100)  # a signed-in person's call
    as_guest(lambda: window.reserve(500))
    with pytest.raises(budget.BudgetExhausted):
        as_guest(lambda: window.reserve(101))  # the guests together: 600
    window.reserve(400)  # a signed-in person has all the rest
    assert window.used() == 1000
    with pytest.raises(budget.BudgetExhausted):
        as_guest(lambda: window.reserve(1))  # and the whole window still counts everybody


def test_another_persons_calls_never_cut_a_guests_agent_turn_short(tmp_path):
    """Seen on the local model (2026-11-27): the owner's turn, admitted between a guest's two calls, got the second
    one refused after its tool had run."""
    window = budget.TokenBudget(tmp_path / "w.json", 16000, admission=True)
    first, held = as_guest(lambda: window.admit(2411, hold=2111), 8000)
    window.admit(2395, hold=2095)  # the owner's turn starts while the guest's runs
    window.settle(first, 1497)
    as_guest(lambda: window.admit(2461, replaces=held, partial=True), 8000)  # the guest's second call fits


def test_guests_never_fill_the_open_chats_or_task_services(make):
    cfg, app, _model = make(PA_GUEST_DAILY_TASKS="5")
    alice = google(app, cfg)
    first, second = start(app), start(app)
    app.state.chat_hub.guest_max_chats = 1
    assert send(first, "hello")[0] == 200
    status, error = send(second, "hello")
    assert status == 503 and error["code"] == "busy"
    assert send(alice, "hello")[0] == 200

    app.state.chat_hub.guest_max_chats = 5
    app.state.task_hub.max_services = 3  # the guests' share of 3 is 1

    def create(client, token):
        return client.post("/api/tasks", json={"request": PLAN, "client_token": token}, headers=OWN)

    assert create(first, "token-guest-one").status_code == 201
    r = create(second, "token-guest-two")
    assert r.status_code == 503 and code(r) == "busy"
    assert create(alice, "token-alice-one").status_code == 201


def test_a_guests_session_uses_the_guests_ceilings_and_a_signed_in_one_the_apps(make):
    cfg, app, _model = make()
    guest, alice = start(app), google(app, cfg)
    send(guest, "hello"), send(alice, "hello")
    hub = app.state.chat_hub
    [(tenant_id, _)] = guests_of(cfg)
    theirs, hers = hub._chats[tenant_id].worker.session, hub._chats[tenant("alice").id].worker.session
    assert theirs.ledger is hub.guest_ledger and theirs.concurrency is hub.guest_slots  # tasks ask these too (G2.9)
    assert hers.ledger is hub.ledger and hers.concurrency is hub.concurrency
    assert theirs.context_allowance.tokens_per_minute == 4800 and hers.context_allowance.tokens_per_minute == 5800
    assert theirs.usage.policy.pool.name == "guests" and hers.usage.policy.pool is None


class AppLedger:
    def __init__(self):
        self.left, self.broken = 1, False

    def reserve(self) -> bool:
        if self.broken:
            raise LimitUnavailable("OSError")
        self.left -= 1
        return self.left >= 0


def test_all_guests_daily_count_keeps_only_what_the_app_allowed(make):
    cfg, _app, _model = make()
    inner = AppLedger()
    ledger = GuestLedger(shared_database(cfg), 2, inner)
    total = "SELECT requests FROM pa_usage_totals WHERE scope = 'guest_messages'"
    usage_ledger(cfg).today("nobody")  # makes pa_usage_totals
    assert ledger.reserve() is True and rows(cfg, total) == [(1,)]
    assert ledger.reserve() is False and rows(cfg, total) == [(1,)]  # the app refused: given back
    inner.broken = True
    with pytest.raises(LimitUnavailable):
        ledger.reserve()
    assert rows(cfg, total) == [(1,)]
    inner.broken, inner.left = False, 5
    assert ledger.reserve() is True and ledger.reserve() is False  # the guests' total of 2
    assert inner.left == 4 and rows(cfg, total) == [(2,)]  # the app was not asked for the refused one


def test_the_pool_never_allows_less_than_one_persons_own_limit(tmp_path):
    with pytest.raises(ApiConfigError, match="guest limits"):
        load_config(environment(tmp_path, PA_GUEST_DAILY_SHARE_PERCENT="50", PA_USAGE_PROVIDER_DAILY_REQUESTS="100",
                                PA_USAGE_USER_DAILY_REQUESTS="20", PA_GUEST_DAILY_MODEL_REQUESTS="60"))


# --- expired guests are removed with the demo switched off ---------------------------------------------------------------

@pytest.fixture()
def switched_off(world, tmp_path):
    """(cfg, on, off, model): the same database served with the demo on, then off (as after a restart)."""
    from dataclasses import replace

    cfg, app, fake = world
    off_cfg = load_config(oidc_env(tmp_path, PA_SHARED_STATE="database"))
    off = create_app(replace(off_cfg, storage=cfg.storage, db_schema=cfg.db_schema))
    assert off.state.config.guest is None
    yield cfg, app, off, fake
    off.state.chat_hub.close()
    off.state.task_hub.close()


def test_expired_guests_are_removed_with_the_demo_off_and_signed_in_people_are_not(switched_off):
    cfg, app, off, _model = switched_off
    alice = google(app, cfg)
    send(alice, "alice keeps this")
    SqlStore(_connector(cfg), tenant("alice")).add_todo("alice-todo")
    gone = start(app)
    [(gone_id, _)] = guests_of(cfg)
    send(gone, "this goes")
    gone.post("/api/tasks", json={"request": PLAN, "client_token": "abcdefgh12"}, headers=OWN)
    before = stored(cfg, tenant("alice").id)
    cookie_client = visitor(off)
    cookie_client.cookies.update(gone.cookies)
    assert cookie_client.get("/api/me").status_code == 401  # the demo's session means nothing now
    expire(cfg, gone_id)
    assert remove_expired_guests(off) == 1
    assert stored(cfg, gone_id) == {"todos": 0, "notes": 0, "turns": 0, "tasks": 0} and guests_of(cfg) == []
    assert rows(cfg, "SELECT COUNT(*) FROM pa_usage_totals WHERE scope = 'user' AND key = ?", (gone_id,)) == [(0,)]
    assert rows(cfg, "SELECT COUNT(*) FROM pa_chat_runs WHERE tenant_id = ?", (gone_id,)) == [(0,)]
    assert stored(cfg, tenant("alice").id) == before


@pytest.mark.parametrize("work", ["task", "reply", "message"])
def test_with_the_demo_off_live_work_is_still_waited_for(switched_off, work):
    cfg, app, off, _model = switched_off
    start(app)
    [(tenant_id, _)] = guests_of(cfg)
    later = time.time() + 120
    if work == "task":
        write(cfg, "INSERT INTO pa_task_leases (task_id, owner, holder, fence, lease_expires_at) VALUES (?, ?, ?, 1, ?)",
              ("live-task", tenant_id, "another-worker", later))
        ended = "UPDATE pa_task_leases SET lease_expires_at = 0"
    elif work == "reply":
        write(cfg, "INSERT INTO pa_chat_runs (tenant_id, run_id, holder, lease_expires_at, status, updated_at) "
                   "VALUES (?, 'r', 'another-worker', ?, 'running', ?)", (tenant_id, later, time.time()))
        ended = "UPDATE pa_chat_runs SET lease_expires_at = 0"
    else:  # a message being answered on another worker: its renewed running slot (G3.4)
        usage_ledger(cfg).today(tenant_id)  # makes the table
        write(cfg, "INSERT INTO pa_usage_running (id, user_id, provider, renewed_at) VALUES ('s', ?, 'groq', ?)",
              (tenant_id, time.time()))
        ended = "DELETE FROM pa_usage_running"
    expire(cfg, tenant_id)
    assert remove_expired_guests(off) == 0 and stored(cfg, tenant_id)["notes"] == 2
    write(cfg, ended)
    write(cfg, "UPDATE pa_guests SET purge_until = 0")  # the busy retry delay has passed
    assert remove_expired_guests(off) == 1 and stored(cfg, tenant_id)["notes"] == 0


def test_the_sweeper_of_an_app_with_the_demo_off_removes_them(switched_off):
    cfg, app, off, _model = switched_off
    start(app)
    [(tenant_id, _)] = guests_of(cfg)
    expire(cfg, tenant_id)
    off.state.task_hub.SWEEP_S = 0.05
    off.state.task_hub.start()
    deadline = time.monotonic() + 20
    while guests_of(cfg) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert guests_of(cfg) == [] and stored(cfg, tenant_id)["notes"] == 0
