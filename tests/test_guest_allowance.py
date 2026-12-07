"""What a refusal costs a guest. A message refused only because something was busy, or because the minute's shared
budget was full, is given back (api/guests.GuestLedger.refund): atomically, at most PA_GUEST_DAILY_REFUNDS a day, so a
guest still sends a bounded number of messages. Everything else counts as before, and signed-in people are untouched.
Offline: the model is a fake. SQLite, and PostgreSQL when PA_TEST_DATABASE_URL is set."""

from __future__ import annotations

import threading
import time

import pytest
from test_api_w4 import model, tool_calls  # noqa: F401
from test_guest_mode import google, guests_of, make, rows, send, start, write  # noqa: F401
from test_instant_commands import MODEL_MESSAGE, Held, app_with, by_code, todos  # noqa: F401
from test_ollama_provider import ASK

from personal_agent import budget, shared_state
from personal_agent.api import guests as guest_module
from personal_agent.api.deps import GUEST_LIMITS, usage_ledger
from personal_agent.api.guests import GuestLedger
from personal_agent.demo.session import GUEST_BUSY, DemoChatSession


def new_guest(app, cfg):
    before = {tenant for tenant, _ in guests_of(cfg)}
    client = start(app)
    [tenant] = {tenant for tenant, _ in guests_of(cfg)} - before
    return client, tenant


def total(cfg, scope) -> int:
    found = rows(cfg, "SELECT requests FROM pa_usage_totals WHERE scope = ?", (scope,))
    return found[0][0] if found else 0


def day(cfg, tenant) -> tuple:
    """(the guest's messages, given back, all guests' messages, the app's messages) today."""
    [(messages, refunds)] = rows(cfg, "SELECT messages, refunds FROM pa_guests WHERE tenant_id = ?", (tenant,))
    return messages, refunds, total(cfg, guest_module.ALL_GUESTS), total(cfg, shared_state.APP_MESSAGES)


def refuse_the_minute(monkeypatch, wait, reason="full", after=0):
    """The shared per-minute budget refuses every model call after the first `after`."""
    real, calls = budget._reserve, []

    def reserve(token_budget, params):
        calls.append(1)
        if len(calls) <= after:
            return real(token_budget, params)
        raise budget.BudgetExhausted(wait, reason)

    monkeypatch.setattr(budget, "_reserve", reserve)


# --- given back ---------------------------------------------------------------------------------------------------------

def test_a_busy_refusal_gives_the_message_back(app_with):
    cfg, app, fake = app_with()
    holder, (guest, tenant) = start(app), new_guest(app, cfg)
    held = Held(fake, holder)
    try:
        status, done = send(guest, MODEL_MESSAGE)
        assert status == 200 and done["kind"] == "error" and done["text"] == GUEST_BUSY, done
        assert day(cfg, tenant) == (0, 1, 1, 1)  # the day's totals hold only the first guest's message
    finally:
        held.release()
    assert send(guest, MODEL_MESSAGE)[1]["kind"] == "answer"
    assert day(cfg, tenant) == (1, 1, 2, 2) and len(fake.sent) == 2


@pytest.mark.parametrize("text", ["add stamps to my list", MODEL_MESSAGE])
def test_a_message_refused_while_the_persons_own_task_asks_the_model_is_given_back(app_with, text):
    cfg, app, fake = app_with()
    guest, tenant = new_guest(app, cfg)
    ledger = usage_ledger(cfg)
    slot = ledger.acquire(tenant, "groq", cfg.guest.policy)  # as a task's model call holds it, on any worker
    try:
        status, done = send(guest, text)
        assert status == 200 and done["kind"] == "error" and "already have a request running" in done["text"], done
        assert day(cfg, tenant) == (0, 1, 0, 0) and fake.sent == [] and "stamps" not in todos(guest)
    finally:
        ledger.release_slot(slot)


@pytest.mark.parametrize("wait,reason", [(30.0, "full"), (None, "unavailable")])
def test_a_full_minute_gives_back_the_message_and_the_days_counts(app_with, monkeypatch, wait, reason):
    cfg, app, fake = app_with()
    guest, tenant = new_guest(app, cfg)
    refuse_the_minute(monkeypatch, wait, reason)
    status, done = send(guest, MODEL_MESSAGE)
    assert status == 200 and done["kind"] == "error" and "nothing was sent" in done["text"], done
    assert day(cfg, tenant) == (0, 1, 0, 0) and fake.sent == []


def test_refunds_stop_at_the_cap_so_a_guests_attempts_stay_bounded(app_with):
    cfg, app, fake = app_with(PA_GUEST_DAILY_MESSAGES="3", PA_GUEST_DAILY_REFUNDS="2")
    holder, (guest, tenant) = start(app), new_guest(app, cfg)
    held = Held(fake, holder)
    try:
        answers = [send(guest, MODEL_MESSAGE) for _ in range(7)]
    finally:
        held.release()
    assert [status for status, _ in answers] == [200] * 5 + [429] * 2  # three messages and two given back: five
    assert all(body["text"] == GUEST_BUSY for status, body in answers if status == 200)
    assert answers[-1][1]["message"] == GUEST_LIMITS["message"]
    assert day(cfg, tenant)[:2] == (3, 2)


# --- counted, as before -------------------------------------------------------------------------------------------------

def test_a_request_too_large_for_the_minute_is_counted(app_with, monkeypatch):
    cfg, app, fake = app_with()
    guest, tenant = new_guest(app, cfg)
    refuse_the_minute(monkeypatch, None)  # it would be refused again: not a temporary refusal
    assert "too large" in send(guest, MODEL_MESSAGE)[1]["text"]
    assert day(cfg, tenant) == (1, 0, 1, 1)


def test_a_message_is_counted_once_a_model_call_was_sent(app_with, monkeypatch):
    cfg, app, fake = app_with()
    guest, tenant = new_guest(app, cfg)
    fake.script[:] = [tool_calls(("list_todos", "{}"))]  # a call that changes nothing, then the second is refused
    refuse_the_minute(monkeypatch, 30.0, after=1)
    status, done = send(guest, ASK)
    assert status == 200 and done["kind"] == "error" and len(fake.sent) == 1, done
    assert day(cfg, tenant) == (1, 0, 1, 1)


def test_a_message_is_counted_when_the_stores_could_not_be_checked(app_with, monkeypatch):
    cfg, app, fake = app_with()
    guest, tenant = new_guest(app, cfg)
    monkeypatch.setattr(DemoChatSession, "_snapshot", lambda self: None)  # nothing can say what was changed
    refuse_the_minute(monkeypatch, 30.0)
    assert send(guest, MODEL_MESSAGE)[1]["kind"] == "error"
    assert day(cfg, tenant) == (1, 0, 1, 1)


def test_what_a_person_asks_for_is_counted_whatever_comes_of_it(app_with):
    cfg, app, fake = app_with()
    guest, tenant = new_guest(app, cfg)
    for text in ("help", "why " * 3000, "my email is someone@example.com"):
        assert send(guest, text)[0] == 200
    assert day(cfg, tenant) == (3, 0, 0, 0) and fake.sent == []


def test_signed_in_people_are_counted_as_before(app_with, monkeypatch):
    cfg, app, fake = app_with()
    alice = google(app, cfg)
    refuse_the_minute(monkeypatch, 30.0)
    assert send(alice, MODEL_MESSAGE)[1]["kind"] == "error"
    assert total(cfg, shared_state.APP_MESSAGES) == 1 and total(cfg, guest_module.ALL_GUESTS) == 0


# --- the accounting itself ----------------------------------------------------------------------------------------------

def counted(app_with, messages=8, reserved=2):
    cfg, app, _fake = app_with()
    _guest, tenant = new_guest(app, cfg)
    hub = app.state.chat_hub
    ledger = GuestLedger(hub.guest_ledger.database, cfg.guest.total_daily_messages, hub.ledger, refunds=3)
    for _ in range(reserved):
        assert ledger.reserve()
    write(cfg, "UPDATE pa_guests SET day = ?, messages = ? WHERE tenant_id = ?",
          (shared_state.utc_day(time.time()), messages, tenant))
    return cfg, app, ledger, tenant


def test_refunds_at_once_never_pass_the_cap_or_go_below_zero(app_with):
    cfg, _app, ledger, tenant = counted(app_with)
    given, start_line = [], threading.Barrier(12)

    def one():
        start_line.wait(30)
        given.append(ledger.refund(tenant, True))

    threads = [threading.Thread(target=one) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert sum(given) == 3 and len(given) == 12
    assert day(cfg, tenant) == (5, 3, 0, 0)  # the totals had 2: they stop at nothing


def test_nothing_is_given_back_that_was_not_counted_today(app_with):
    cfg, _app, ledger, tenant = counted(app_with, messages=0)
    assert ledger.refund(tenant, True) is False and day(cfg, tenant) == (0, 0, 2, 2)  # nothing of theirs to give back
    write(cfg, "UPDATE pa_guests SET day = '2000-01-01', messages = 4 WHERE tenant_id = ?", (tenant,))
    assert ledger.refund(tenant, True) is False and day(cfg, tenant) == (4, 0, 2, 2)  # another day's count
    assert ledger.refund("no such guest", True) is False


def test_a_refund_that_cannot_be_written_leaves_the_message_counted(app_with, monkeypatch):
    cfg, _app, ledger, tenant = counted(app_with)

    def unreachable(*_args, **_kwargs):
        raise OSError("database unreachable")

    monkeypatch.setattr(shared_state, "transaction", unreachable)
    assert ledger.refund(tenant, True) is False
    monkeypatch.undo()
    assert day(cfg, tenant) == (8, 0, 2, 2)


def test_a_new_day_starts_with_every_refund_again(app_with):
    cfg, app, ledger, tenant = counted(app_with)
    assert [ledger.refund(tenant) for _ in range(4)] == [True, True, True, False]
    write(cfg, "UPDATE pa_guests SET day = '2000-01-01' WHERE tenant_id = ?", (tenant,))
    assert app.state.guests.take(tenant, "message")
    assert day(cfg, tenant)[:2] == (1, 0)


def test_a_demo_database_from_before_refunds_gains_the_column(app_with):
    cfg, app, _fake = app_with()
    guest, tenant = new_guest(app, cfg)
    by_code(send(guest, "add before the change to my list"))
    write(cfg, "ALTER TABLE pa_guests DROP COLUMN refunds")
    guest_module._ready.clear()  # as a new process meets it
    app.state.guests.ensure_schema()
    app.state.guests.ensure_schema()  # and again: nothing more happens
    assert day(cfg, tenant)[:2] == (1, 0)
    by_code(send(guest, "add after the change to my list"))
    assert day(cfg, tenant)[:2] == (2, 0)
