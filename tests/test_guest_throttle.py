"""Sign-up attempts are limited (api/guests.py: pa_guest_attempts and AttemptGate). Offline. Checked: attempts, not only
accounts, are limited for everybody in any minute; a refused caller is answered from memory without database work until
the refusal can change, with Retry-After; everybody's refusals close everybody, a visitor's only that visitor; the
memory is bounded; nothing about an address is stored; and visitors who can't be told apart share one bucket."""

from __future__ import annotations

import time

import pytest
from test_api_w3 import no_outgoing_http  # noqa: F401
from test_api_w4 import model  # noqa: F401
from test_guest_mode import OWN, guests_of, make, rows, start, world  # noqa: F401
from test_guest_protection import begin, came_from, code  # noqa: F401

from personal_agent.api.guests import ATTEMPT_WINDOW_S, AttemptGate, GuestRefused


@pytest.fixture()
def counted(monkeypatch):
    """counted(app) -> a list with one entry per sign-up attempt that reached the database."""
    def watch(app) -> list:
        looked: list = []
        real = app.state.guests._create

        def create(visitor):
            looked.append(visitor)
            return real(visitor)

        monkeypatch.setattr(app.state.guests, "_create", create)
        return looked
    return watch


def clocked(app) -> list[float]:
    later = [0.0]
    app.state.guests._clock = lambda: time.time() + later[0]
    return later


def test_attempts_are_limited_for_everybody_in_any_minute(world):
    cfg, app, _model = world
    object.__setattr__(app.state.guests.config, "attempts_per_minute", 3)
    later = clocked(app)
    assert [begin(app, f"203.0.113.{i}").status_code for i in range(1, 4)] == [201] * 3
    r = begin(app, "203.0.113.4")
    assert r.status_code == 429 and code(r) == "demo_busy" and 1 <= int(r.headers["retry-after"]) <= 60
    assert rows(cfg, "SELECT COUNT(*) FROM pa_guest_attempts") == [(3,)] and len(guests_of(cfg)) == 3
    later[0] = ATTEMPT_WINDOW_S + 1
    assert begin(app, "203.0.113.4").status_code == 201


def test_a_refused_visitor_is_answered_from_memory(make, counted):
    cfg, app, _model = make(PA_GUEST_CREATE_PER_VISITOR="1")
    later = clocked(app)
    looked = counted(app)
    assert begin(app, "203.0.113.5").status_code == 201
    for _ in range(40):
        r = begin(app, "203.0.113.5")
        assert code(r) == "visitor_limit" and int(r.headers["retry-after"]) > 3000
    assert len(looked) == 2  # the account, and one look that found the limit reached
    assert rows(cfg, "SELECT COUNT(*) FROM pa_guest_attempts") == [(2,)]
    assert begin(app, "203.0.113.6").status_code == 201 and len(looked) == 3  # others are not closed
    later[0] = 3601
    assert begin(app, "203.0.113.5").status_code == 201  # looked at again once the window has passed


def test_a_refusal_for_everybody_closes_everybody_without_database_work(make, counted):
    _cfg, app, _model = make(PA_GUEST_CREATE_PER_HOUR="1")
    clocked(app)
    looked = counted(app)
    assert begin(app, "203.0.113.5").status_code == 201
    for i in range(30):
        assert code(begin(app, f"198.51.100.{i}")) == "demo_busy"
    assert len(looked) == 2


def test_a_full_demo_is_looked_at_again_after_a_few_seconds(make, counted):
    _cfg, app, _model = make(PA_GUEST_MAX_ACTIVE="1")
    later = clocked(app)
    looked = counted(app)
    start(app)
    for i in range(10):
        assert code(begin(app, f"198.51.100.{i}")) == "demo_full"
    assert len(looked) == 2
    later[0] = 6
    assert code(begin(app, "198.51.100.99")) == "demo_full" and len(looked) == 3


def test_what_is_kept_of_an_attempt_is_only_when(world):
    cfg, app, _model = world
    begin(app, "203.0.113.77")
    [(at,)] = rows(cfg, "SELECT * FROM pa_guest_attempts")
    assert abs(at - time.time()) < 120


def test_visitors_who_cant_be_told_apart_share_one_limit(make):
    # behind a proxy that isn't listed, every visitor arrives from the same address: one bucket, never a free one
    _cfg, app, _model = make(PA_GUEST_CREATE_PER_VISITOR="2")
    claimed = [begin(app, "172.30.0.1", **{"X-Forwarded-For": f"198.51.100.{i}"}) for i in range(4)]
    assert [r.status_code for r in claimed] == [201, 201, 429, 429]


def test_the_remembered_refusals_are_bounded_and_forgotten_in_time():
    now = [100.0]
    gate = AttemptGate(lambda: now[0], size=3)
    for i in range(5):
        gate.remember(f"v{i}", GuestRefused("visitor_limit", "m", 60, True))
    assert [gate.refusal(f"v{i}") is not None for i in range(5)] == [False, False, True, True, True]
    again = gate.refusal("v4")
    assert again.code == "visitor_limit" and again.retry_after_s == 60
    gate.remember("v9", GuestRefused("demo_busy", "m", 10))
    assert gate.refusal("never-seen").code == "demo_busy"
    now[0] = 111.0
    assert gate.refusal("never-seen") is None and gate.refusal("v4") is not None
    now[0] = 161.0
    assert gate.refusal("v4") is None


def test_refused_attempts_still_need_the_apps_origin(world):
    _cfg, app, _model = world
    client = came_from(app, "203.0.113.5")
    assert client.post("/auth/guest", headers={"Origin": "https://evil.example", "X-PA-CSRF": "1"}).status_code == 403
    assert client.post("/auth/guest", headers=OWN).status_code == 201
