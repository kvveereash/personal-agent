"""G3.4: per-person usage and cost limits (usage_controls.py), with synthetic people and a fake provider. No request
leaves this computer: the provider is a fake (litellm.completion is replaced), and nothing here is paid."""

from __future__ import annotations

import datetime
import sqlite3
import threading

import litellm
import pytest
from pgtest import fresh_schema, requires_postgres
from test_auth import GOOGLE
from test_demo import env, groq_reply, page  # noqa: F401  (fixtures: the demo's key, root and fake Groq; the page)
from test_storage_integration import ALICE, BOB, database_mode, db, session_for  # noqa: F401  (fixtures, helper)

from personal_agent import budget, decisions, usage_controls
from personal_agent import db as database
from personal_agent.demo.config import DemoConfigError, demo_provider, load_usage
from personal_agent.failures import FailureKind, classify
from personal_agent.sql_store import SqlStore, postgres_connector, sqlite_connector
from personal_agent.task_runners import BudgetRefused
from personal_agent.task_service import hosted_admission
from personal_agent.tenancy import Tenant
from personal_agent.usage_controls import (BUDGET, CAPACITY, MODEL_UNAVAILABLE, NO_SWITCH, OUTPUT_TOO_LARGE,
                                           PROVIDER_BUSY, QUOTA, SHARE_BUSY, STALE_SLOT_S, UNVERIFIED, Estimate, Price,
                                           ProviderLimits, UsageConfigError, UsageLedger, UsagePolicy, UsageRefused,
                                           UsageScope, UserLimits)

MODEL = "groq/qwen/qwen3.8-27b"
PRICE = Price(1.0, 2.0)  # synthetic: $1 per million input tokens, $2 per million output tokens
PEOPLE = [ALICE, BOB] + [Tenant.from_claims(GOOGLE, f"person-{n}") for n in range(2, 10)]
DAY0 = datetime.datetime(2026, 11, 12, 9, 0, tzinfo=datetime.timezone.utc).timestamp()


def policy(user=None, provider=None, cost=10.0, share=0.25, prices=None):
    user = user or UserLimits(daily_requests=20, daily_input_tokens=20_000, daily_output_tokens=5_000,
                              daily_cost_usd=1.0, max_concurrent=1, max_output_tokens=600)
    provider = provider or ProviderLimits(daily_requests=1_000, daily_tokens=1_000_000, max_concurrent=4)
    return UsagePolicy(user=user, providers={"groq": provider},
                       prices=prices if prices is not None else {("groq", "qwen/qwen3.8-27b"): PRICE},
                       daily_cost_usd=cost, user_share=share)


class Clock:
    def __init__(self, t=DAY0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def shared(tmp_path):
    """The shared database: the usage ledger and every person's records, as in the hosted app."""
    return tmp_path / "shared.db"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def ledger(shared, clock):
    return UsageLedger(database.Database.sqlite(shared), clock=clock)


def scope_for(person, ledger, pol, shared, record=True):
    store = SqlStore(sqlite_connector(shared), person) if record else None
    return UsageScope(person.id, "groq", ledger, pol, store.record_usage if store else None)


def params(chars=300, max_tokens=100, model=MODEL):
    return {"model": model, "messages": [{"role": "user", "content": "x" * chars}], "max_tokens": max_tokens}


def call(scope, sent, usage=(50, 20), error=None, **kw):
    """One message with one model call to a fake provider: `sent` counts what reached it."""
    close = usage_controls.enter(scope)
    try:
        with usage_controls.guarded(params(**kw)):
            sent.append(kw.get("model", MODEL))
            if error is not None:
                raise error
            if usage is not None:
                usage_controls.note_usage({"prompt_tokens": usage[0], "completion_tokens": usage[1]})
    finally:
        close()


def records(shared, person):
    return SqlStore(sqlite_connector(shared), person).usage(datetime.date.today())


def totals(shared, scope_name, key):
    with sqlite3.connect(shared) as conn:
        return conn.execute("SELECT requests, input_tokens, output_tokens, cost_usd FROM pa_usage_totals "
                            "WHERE scope = ? AND key = ?", (scope_name, key)).fetchone()


# --- settings: fair, complete, fail closed ---

def test_one_person_can_never_hold_more_than_their_share_of_a_shared_allowance():
    with pytest.raises(UsageConfigError, match="daily requests"):
        policy(user=UserLimits(daily_requests=300), provider=ProviderLimits(1_000, 1_000_000, 4))
    with pytest.raises(UsageConfigError, match="daily tokens"):
        policy(user=UserLimits(daily_input_tokens=200_000, daily_output_tokens=60_000))
    with pytest.raises(UsageConfigError, match="daily cost"):
        policy(user=UserLimits(daily_cost_usd=5.0), cost=10.0)
    with pytest.raises(UsageConfigError, match="at once"):
        policy(provider=ProviderLimits(1_000, 1_000_000, max_concurrent=1))
    with pytest.raises(UsageConfigError, match="user_share"):
        policy(share=0.75)
    with pytest.raises(UsageConfigError, match="neuron"):
        UsagePolicy(UserLimits(), {"cloudflare": ProviderLimits(1_000, 1_000_000, 4)}, {}, 10.0)


@pytest.mark.parametrize("bad", [dict(daily_requests=0), dict(max_concurrent=True), dict(daily_cost_usd=float("nan")),
                                 dict(daily_cost_usd=0), dict(max_output_tokens=-1)])
def test_user_limits_must_be_real_positive_numbers(bad):
    with pytest.raises(UsageConfigError):
        UserLimits(**bad)


def test_the_hosted_settings_are_off_by_default_and_need_a_price_when_on():
    assert load_usage({}) is None and load_usage({"PA_USAGE_CONTROLS": "off"}) is None
    with pytest.raises(DemoConfigError, match="PRICE_INPUT_PER_M"):
        load_usage({"PA_USAGE_CONTROLS": "on"})
    with pytest.raises(DemoConfigError, match="off or on"):
        load_usage({"PA_USAGE_CONTROLS": "maybe"})
    pol = load_usage({"PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3",
                      "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6"}, max_concurrent=2)
    assert set(pol.providers) == {"groq"} and pol.prices == {("groq", "qwen/qwen3.8-27b"): Price(0.3, 0.6)}
    assert pol.user.max_concurrent < pol.providers["groq"].max_concurrent


@pytest.mark.parametrize("extra,error", [
    ({"PA_USAGE_USER_DAILY_REQUESTS": "lots"}, "whole number"),
    ({"PA_USAGE_USER_DAILY_REQUESTS": "999999"}, "from 1 to"),
    ({"PA_USAGE_USER_MAX_OUTPUT_TOKENS": "100"}, "from 350"),
    ({"PA_USAGE_USER_DAILY_REQUESTS": "500"}, "at most 0.25"),  # 500 > 0.25 of the provider's 800
])
def test_unsafe_hosted_settings_stop_the_app(extra, error):
    with pytest.raises(DemoConfigError, match=error):
        load_usage({"PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3",
                    "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6", **extra})


# --- the hosted defaults against Groq's own daily limits (2026-11-13: the shared tokens were 400,000, Groq's 200,000) ---

GROQ_PRICE = {"PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.80", "PA_USAGE_PRICE_OUTPUT_PER_M": "4.00"}


def hosted_policy(**extra):
    return load_usage({**GROQ_PRICE, **{f"PA_USAGE_{k}": str(v) for k, v in extra.items()}}, max_concurrent=2)


def test_the_default_shared_limits_sit_inside_groqs_own_daily_limits():
    from personal_agent.demo.config import GROQ_DAILY_REQUESTS, GROQ_DAILY_TOKENS

    shared = hosted_policy().providers["groq"]
    assert (GROQ_DAILY_REQUESTS, GROQ_DAILY_TOKENS) == (1_000, 200_000)  # Groq's limits for qwen/qwen3.8-27b
    assert (shared.daily_requests, shared.daily_tokens) == (800, 160_000)  # 80%: room for other keys and estimates
    assert shared.daily_requests < GROQ_DAILY_REQUESTS and shared.daily_tokens < GROQ_DAILY_TOKENS


@pytest.mark.parametrize("extra,error", [
    (dict(PROVIDER_DAILY_TOKENS=400_000), "from 1 to 200000"),  # the old default: twice Groq's daily tokens
    (dict(PROVIDER_DAILY_TOKENS=200_001), "from 1 to 200000"),
    (dict(PROVIDER_DAILY_REQUESTS=1_001), "from 1 to 1000"),
])
def test_shared_limits_above_groqs_own_daily_limits_stop_the_app(extra, error):
    with pytest.raises(DemoConfigError, match=error):
        hosted_policy(**extra)


def test_shared_limits_up_to_groqs_own_are_accepted():
    shared = hosted_policy(PROVIDER_DAILY_TOKENS=200_000, PROVIDER_DAILY_REQUESTS=1_000).providers["groq"]
    assert (shared.daily_requests, shared.daily_tokens) == (1_000, 200_000)


def test_the_default_limits_are_fair_and_consistent():
    pol = hosted_policy()
    user, shared, price = pol.user, pol.providers["groq"], pol.prices[("groq", "qwen/qwen3.8-27b")]
    assert (user.daily_requests, user.daily_input_tokens, user.daily_output_tokens, user.daily_cost_usd) == (
        150, 34_000, 6_000, 0.06)
    assert pol.daily_cost_usd == 0.25 and pol.user_share == 0.25
    # fairness: one person holds at most a quarter of each shared allowance, so at least 4 people always fit
    assert user.daily_input_tokens + user.daily_output_tokens <= pol.user_share * shared.daily_tokens
    assert user.daily_requests <= pol.user_share * shared.daily_requests
    assert user.daily_cost_usd <= pol.user_share * pol.daily_cost_usd
    # consistent: a person's tokens run out before their cost limit, which is a backstop
    full_allowance = price.cost(user.daily_input_tokens, user.daily_output_tokens)
    assert full_allowance == pytest.approx(0.0512) and full_allowance < user.daily_cost_usd
    # and four full allowances (the shared tokens, used the same way) fit the app's spending budget
    assert 4 * full_allowance < pol.daily_cost_usd
    # one longest answer always fits a fresh person's output and cost allowance
    assert user.max_output_tokens <= user.daily_output_tokens
    assert price.cost(0, user.max_output_tokens) <= user.daily_cost_usd


@pytest.mark.parametrize("extra,error", [
    (dict(USER_DAILY_OUTPUT_TOKENS=500), "below one answer"),  # under USER_MAX_OUTPUT_TOKENS (600)
    (dict(USER_DAILY_COST_USD=0.001), "below the cost of one longest answer"),  # 600 x $4/M = $0.0024
])
def test_limits_that_would_refuse_every_full_answer_stop_the_app(extra, error):
    with pytest.raises(DemoConfigError, match=error):
        hosted_policy(**extra)


def test_four_people_at_their_full_allowance_fill_the_shared_tokens_and_a_fifth_is_refused(ledger):
    pol = hosted_policy()
    price = pol.prices[("groq", "qwen/qwen3.8-27b")]
    full = Estimate(34_000, 6_000, price.cost(34_000, 6_000), 0.0)
    for person in PEOPLE[:4]:
        ledger.admit(person.id, "groq", pol, full)
    shared = ledger.provider_today("groq")
    assert shared.input_tokens + shared.output_tokens == 160_000  # exactly full, never past it
    with pytest.raises(UsageRefused) as refused:  # the fifth person, with an allowance of their own untouched
        ledger.admit(PEOPLE[4].id, "groq", pol, Estimate(100, 10, price.cost(100, 10), 0.0))
    assert refused.value.code == CAPACITY and refused.value.what == "tokens"
    with pytest.raises(UsageRefused) as own:  # one of the four: their own limit first
        ledger.admit(PEOPLE[0].id, "groq", pol, Estimate(100, 10, price.cost(100, 10), 0.0))
    assert own.value.code == QUOTA and own.value.what == "input tokens"
    assert ledger.provider_today("groq").input_tokens + ledger.provider_today("groq").output_tokens == 160_000
    assert ledger.today(PEOPLE[4].id).requests == 0  # a refusal counts nothing


def test_the_default_shared_requests_hold_when_people_use_their_whole_allowance(ledger):
    pol = hosted_policy()
    nothing = Estimate(0, 0, 0.0, 0.0)
    for n in range(800):  # 5 people at their 150 requests, then 50 more: the shared 800
        ledger.admit(PEOPLE[n // 150].id, "groq", pol, nothing)
    with pytest.raises(UsageRefused) as refused:
        ledger.admit(PEOPLE[6].id, "groq", pol, nothing)
    assert refused.value.code == CAPACITY and refused.value.what == "requests"
    assert ledger.provider_today("groq").requests == 800  # below Groq's own 1,000
    assert max(ledger.today(p.id).requests for p in PEOPLE[:6]) == 150


# --- cost and token estimates ---

def test_cost_is_estimated_from_the_price_per_million_tokens():
    assert PRICE.cost(1_000_000, 0) == 1.0 and PRICE.cost(250_000, 500_000) == pytest.approx(1.25)
    cf = usage_controls.cloudflare_prices()[("cloudflare", "@cf/qwen/qwen3.8-27b")]
    assert cf.input_per_m == pytest.approx(40_909 * 0.011 / 1000)  # neurons per million x dollars per neuron


def test_a_calls_estimate_is_its_prompt_plus_all_of_its_max_tokens():
    est = usage_controls.estimate(params(chars=300, max_tokens=100), "groq", "qwen/qwen3.8-27b", PRICE, 600)
    assert (est.input_tokens, est.output_tokens) == (100, 100)  # 300 characters at 3 per token
    assert est.cost_usd == pytest.approx((100 * 1.0 + 100 * 2.0) / 1_000_000)
    no_cap = usage_controls.estimate({"model": MODEL, "messages": []}, "groq", "qwen/qwen3.8-27b", PRICE, 600)
    assert no_cap.output_tokens == 600  # no max_tokens: the person's own output limit is assumed


def test_provider_and_model_come_from_the_model_string():
    assert usage_controls.provider_of("groq/qwen/qwen3.8-27b") == ("groq", "qwen/qwen3.8-27b")
    assert usage_controls.provider_of("openai/@cf/openai/gpt-oss-120b") == ("cloudflare", "@cf/openai/gpt-oss-120b")
    assert usage_controls.provider_of(None)[0] == "unknown"


# --- token accounting ---

def test_a_call_is_settled_to_the_tokens_the_provider_reported(ledger, shared):
    scope, sent = scope_for(ALICE, ledger, policy(), shared), []
    call(scope, sent, usage=(57, 13))
    assert totals(shared, "user", ALICE.id)[:3] == (1, 57, 13)  # not the estimate (100 in, 100 out)
    assert totals(shared, "provider", "groq")[:3] == (1, 57, 13)
    (rec,) = records(shared, ALICE)
    assert (rec.provider, rec.model, rec.input_tokens, rec.output_tokens, rec.outcome) == (
        "groq", "qwen/qwen3.8-27b", 57, 13, "ok")
    assert rec.cost_usd == pytest.approx((57 * 1.0 + 13 * 2.0) / 1_000_000)


def test_a_call_that_reports_no_usage_keeps_its_whole_estimate(ledger, shared):
    scope, sent = scope_for(ALICE, ledger, policy(), shared), []
    call(scope, sent, usage=None)
    assert totals(shared, "user", ALICE.id)[:3] == (1, 100, 100)  # never less than it may have cost


def test_records_hold_numbers_only_never_the_prompt(ledger, shared):
    scope, sent = scope_for(ALICE, ledger, policy(), shared), []
    close = usage_controls.enter(scope)
    try:
        secret = "my passport number is in this prompt"
        with usage_controls.guarded({"model": MODEL, "messages": [{"role": "user", "content": secret}],
                                     "max_tokens": 50}):
            usage_controls.note_usage({"prompt_tokens": 9, "completion_tokens": 3})
    finally:
        close()
    with sqlite3.connect(shared) as conn:
        dump = "\n".join(conn.iterdump())
    assert "passport" not in dump and "prompt" not in dump.replace("pa_usage", "")


# --- each person's own limits ---

@pytest.mark.parametrize("limit,what,kw", [
    (dict(daily_requests=3), "model requests", {}),
    (dict(daily_input_tokens=250), "input tokens", dict(chars=300)),  # 100 tokens a call: the third doesn't fit
    (dict(daily_output_tokens=250), "output tokens", dict(max_tokens=100)),
    (dict(daily_cost_usd=0.0007), "estimated cost", {}),  # 0.0003 a call (estimate): the third doesn't fit
])
def test_each_daily_limit_of_a_person_refuses_before_anything_is_sent(ledger, shared, limit, what, kw):
    user = UserLimits(**{**dict(daily_requests=20, daily_input_tokens=20_000, daily_output_tokens=5_000,
                                daily_cost_usd=1.0), **limit})
    scope, sent = scope_for(ALICE, ledger, policy(user=user), shared), []
    for _ in range(2):
        call(scope, sent, usage=None, **kw)
    if what == "model requests":
        call(scope, sent, usage=None, **kw)
    reached = len(sent)
    with pytest.raises(UsageRefused) as refused:
        call(scope, sent, **kw)
    assert refused.value.code == QUOTA and refused.value.what == what
    assert len(sent) == reached  # nothing reached the provider
    assert "Nothing was sent" in str(refused.value) and "midnight UTC" in str(refused.value)


def test_a_used_up_person_is_refused_before_the_message_starts(ledger, shared):
    scope, sent = scope_for(ALICE, ledger, policy(user=UserLimits(daily_requests=1)), shared), []
    call(scope, sent)
    with pytest.raises(UsageRefused) as refused:
        usage_controls.enter(scope)  # no slot is held, no tool runs
    assert refused.value.code == QUOTA
    assert ledger.acquire(ALICE.id, "groq", scope.policy)  # the slot was not left behind


def test_a_call_asking_for_a_longer_answer_than_allowed_is_refused(ledger, shared):
    scope, sent = scope_for(ALICE, ledger, policy(), shared), []
    with pytest.raises(UsageRefused) as refused:
        call(scope, sent, max_tokens=601)
    assert refused.value.code == OUTPUT_TOO_LARGE and not sent


def test_limits_start_again_on_the_next_utc_day(ledger, shared, clock):
    scope, sent = scope_for(ALICE, ledger, policy(user=UserLimits(daily_requests=1)), shared), []
    call(scope, sent)
    with pytest.raises(UsageRefused):
        call(scope, sent)
    clock.t += 24 * 3600
    call(scope, sent)
    assert len(sent) == 2


# --- shared limits ---

def test_the_providers_daily_requests_are_shared_and_one_person_cannot_use_them_all(ledger, shared):
    pol = policy(user=UserLimits(daily_requests=2), provider=ProviderLimits(8, 1_000_000, 4))
    sent = []
    for person in PEOPLE[:4]:  # four people, two requests each, fill the provider's eight
        scope = scope_for(person, ledger, pol, shared)
        call(scope, sent)
        call(scope, sent)
        with pytest.raises(UsageRefused) as own:  # each stops at their own limit, well before the shared one
            call(scope, sent)
        assert own.value.code == QUOTA
    with pytest.raises(UsageRefused) as full:
        call(scope_for(PEOPLE[4], ledger, pol, shared), sent)
    assert full.value.code == CAPACITY and NO_SWITCH in str(full.value)
    assert len(sent) == 8 and set(sent) == {MODEL}


def test_the_providers_daily_tokens_are_shared(ledger, shared):
    pol = policy(user=UserLimits(daily_input_tokens=1_000, daily_output_tokens=500),
                 provider=ProviderLimits(1_000, 6_000, 4))
    sent = []
    for person in PEOPLE[:4]:
        call(scope_for(person, ledger, pol, shared), sent, usage=(1_000, 500))
    with pytest.raises(UsageRefused) as full:  # 6,000 used: this call's estimate (200) doesn't fit
        call(scope_for(PEOPLE[4], ledger, pol, shared), sent)
    assert full.value.code == CAPACITY and full.value.what == "tokens" and len(sent) == 4


def test_the_apps_daily_spending_budget_is_shared(ledger, shared):
    pol = policy(user=UserLimits(daily_cost_usd=0.0025), cost=0.01)
    sent = []
    for person in PEOPLE[:4]:  # 0.0025 each: 0.01 together
        call(scope_for(person, ledger, pol, shared), sent, usage=(500, 1_000))
    with pytest.raises(UsageRefused) as spent:
        call(scope_for(PEOPLE[4], ledger, pol, shared), sent)
    assert spent.value.code == BUDGET and "spending budget" in str(spent.value) and len(sent) == 4


def test_cloudflares_shared_neuron_ceiling_is_counted(shared, clock):
    led = UsageLedger(database.Database.sqlite(shared), clock=clock)
    pol = UsagePolicy(UserLimits(daily_output_tokens=600), {"cloudflare": ProviderLimits(1_000, 1_000_000, 4, 150.0)},
                      usage_controls.cloudflare_prices(), 10.0)
    scope, sent = UsageScope(ALICE.id, "cloudflare", led, pol), []
    call(scope, sent, usage=(100, 450), model="openai/@cf/qwen/qwen3.8-27b", max_tokens=450)  # ~135 neurons
    with pytest.raises(UsageRefused) as full:
        call(UsageScope(BOB.id, "cloudflare", led, pol), sent, model="openai/@cf/qwen/qwen3.8-27b",
             max_tokens=100)
    assert full.value.code == CAPACITY and full.value.what == "neurons" and len(sent) == 1


# --- requests at once ---

def test_requests_at_once_are_limited_per_person_and_per_provider(ledger, shared, clock):
    pol = policy(provider=ProviderLimits(1_000, 1_000_000, 2))
    alice = ledger.acquire(ALICE.id, "groq", pol)
    with pytest.raises(UsageRefused) as again:  # Alice's second tab
        ledger.acquire(ALICE.id, "groq", pol)
    assert again.value.code == SHARE_BUSY
    bob = ledger.acquire(BOB.id, "groq", pol)
    with pytest.raises(UsageRefused) as busy:
        ledger.acquire(PEOPLE[2].id, "groq", pol)
    assert busy.value.code == PROVIDER_BUSY and NO_SWITCH in str(busy.value)
    ledger.release_slot(alice)
    ledger.release_slot(ledger.acquire(PEOPLE[2].id, "groq", pol))  # Alice's slot is free again
    ledger.release_slot(bob)


def test_a_message_scope_holds_its_slot_until_it_closes(ledger, shared):
    pol = policy(provider=ProviderLimits(1_000, 1_000_000, 2))
    with usage_controls.active(scope_for(ALICE, ledger, pol, shared)):
        assert usage_controls.current().user_id == ALICE.id
        with pytest.raises(UsageRefused):
            ledger.acquire(ALICE.id, "groq", pol)
    assert usage_controls.current() is None
    ledger.release_slot(ledger.acquire(ALICE.id, "groq", pol))


def test_a_slot_left_by_a_dead_process_expires(ledger, shared, clock):
    pol = policy(provider=ProviderLimits(1_000, 1_000_000, 2))
    ledger.acquire(ALICE.id, "groq", pol)  # never released
    clock.t += STALE_SLOT_S + 1
    ledger.release_slot(ledger.acquire(ALICE.id, "groq", pol))


def test_a_held_slot_is_renewed_by_its_process_and_the_renewing_stops_with_it(ledger, shared, clock):
    """W8e: a long message keeps its slot (its process renews it); only a slot nobody renews lapses."""
    import time

    pol = policy(provider=ProviderLimits(1_000, 1_000_000, 2))
    ledger.renew_s = 0.05
    slot = ledger.acquire(ALICE.id, "groq", pol)
    clock.t += STALE_SLOT_S - 10
    time.sleep(0.4)  # renewed at the (injected) time now
    clock.t += 20  # past STALE_SLOT_S since it was taken, not since it was renewed
    with pytest.raises(UsageRefused):
        ledger.acquire(ALICE.id, "groq", pol)  # still held: one message at a time
    ledger.release_slot(slot)
    time.sleep(0.3)
    assert ledger._beat is None  # nothing held: no renewing thread
    ledger.release_slot(ledger.acquire(ALICE.id, "groq", pol))


def test_many_people_at_once_never_pass_the_shared_limit(ledger, shared):
    pol = policy(user=UserLimits(daily_requests=15), provider=ProviderLimits(60, 1_000_000, 16))
    sent, refused, lock = [], [], threading.Lock()

    def person(tenant):
        scope = scope_for(tenant, ledger, pol, shared)
        for _ in range(10):
            try:
                call(scope, sent)
            except UsageRefused as exc:
                with lock:
                    refused.append(exc.code)

    threads = [threading.Thread(target=person, args=(p,)) for p in PEOPLE[:8]]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(sent) == 60 and len(refused) == 20 and set(refused) == {CAPACITY}
    assert totals(shared, "provider", "groq")[0] == 60
    assert sum(len([r for r in records(shared, p) if r.outcome == "ok"]) for p in PEOPLE[:8]) == 60


def test_a_database_file_held_by_another_writer_delays_but_never_changes_the_answer(ledger, shared):
    """The same limit while another writer holds the SQLite file for longer than the 5 s a connection waits by default:
    the ledger waits its turn, so everybody still gets the model or the capacity refusal, never "unavailable", and no
    slot is left behind to read as "busy"."""
    pol = policy(user=UserLimits(daily_requests=2), provider=ProviderLimits(8, 1_000_000, 16))
    scopes = [scope_for(p, ledger, pol, shared) for p in PEOPLE[:5]]
    ledger.provider_today("groq")  # the ledger's tables exist before the file is taken
    sent, refused, lock = [], [], threading.Lock()

    def person(scope):
        for _ in range(2):
            try:
                call(scope, sent)
            except UsageRefused as exc:
                with lock:
                    refused.append(exc.code)

    writer = sqlite3.connect(shared, isolation_level=None, check_same_thread=False)
    writer.execute("BEGIN IMMEDIATE")
    release = threading.Timer(6.5, lambda: writer.execute("COMMIT"))
    release.start()
    try:
        threads = [threading.Thread(target=person, args=(s,)) for s in scopes]
        for t in threads:
            t.start()
        for t in threads:
            t.join(90)
    finally:
        release.join()
        writer.close()
    assert len(sent) == 8 and refused == [CAPACITY, CAPACITY]
    assert totals(shared, "provider", "groq")[0] == 8
    with sqlite3.connect(shared) as conn:
        assert conn.execute("SELECT COUNT(*) FROM pa_usage_running").fetchone()[0] == 0


# --- failed requests ---

class Status(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class ToolUseFailed(Status):
    """Groq's 400 as LiteLLM words it: the code in the message."""

    def __init__(self):
        Exception.__init__(self, 'GroqException - {"error":{"message":"Failed to call a function.",'
                                 '"type":"invalid_request_error","code":"tool_use_failed"}}')
        self.status_code = 400


class GroqBody(Status):
    """A 4xx whose message says nothing, with Groq's error code only in its body (as LiteLLM keeps it)."""

    def __init__(self, status_code, code):
        super().__init__(status_code)
        self.body = {"error": {"message": "Failed to call a function.", "code": code}}


@pytest.mark.parametrize("error,outcome,kept", [
    (Status(429), "refused", False),  # the provider refused it: never processed, released
    (Status(400), "refused", False),
    # Groq's tool_use_failed: the model generated a tool call Groq couldn't parse, so it was processed (2026-11-13)
    (ToolUseFailed(), "failed", True),
    (GroqBody(400, "tool_use_failed"), "failed", True),
    (GroqBody(400, "invalid_api_key"), "refused", False),  # a key Groq rejected: nothing generated
    (budget.BudgetExhausted(30.0), "budget", False),  # G0.3 refused it before sending
    (TimeoutError("timed out"), "timeout", True),  # sent: it may have been processed
    (Status(500), "failed", True),
])
def test_failed_requests_are_released_or_kept_and_recorded(ledger, shared, error, outcome, kept):
    scope, sent = scope_for(ALICE, ledger, policy(), shared), []
    with pytest.raises(type(error)):
        call(scope, sent, error=error)
    assert totals(shared, "user", ALICE.id)[:3] == ((1, 100, 100) if kept else (0, 0, 0))
    (rec,) = records(shared, ALICE)
    assert rec.outcome == outcome and (rec.input_tokens, rec.output_tokens) == ((100, 100) if kept else (0, 0))


def test_a_refusal_partway_through_a_message_says_the_rest_was_not_sent(ledger, shared):
    scope = scope_for(ALICE, ledger, policy(user=UserLimits(daily_requests=1)), shared)
    close = usage_controls.enter(scope)
    try:
        with usage_controls.guarded(params()):
            usage_controls.note_usage({"prompt_tokens": 5, "completion_tokens": 5})
        with pytest.raises(UsageRefused) as second:
            with usage_controls.guarded(params()):
                pass
    finally:
        close()
    assert second.value.partial and "rest of this answer was not sent" in str(second.value)


def test_an_unusable_ledger_refuses_everything(tmp_path):
    bad = tmp_path / "broken.db"
    bad.write_text("not a database", encoding="utf-8")
    scope = UsageScope(ALICE.id, "groq", UsageLedger(database.Database.sqlite(bad)), policy())
    with pytest.raises(UsageRefused) as refused:
        usage_controls.enter(scope)
    assert refused.value.code == UNVERIFIED


# --- no automatic fallback ---

def test_a_model_without_limits_or_a_price_is_refused_never_replaced(ledger, shared):
    scope, sent = scope_for(ALICE, ledger, policy(prices={}), shared), []
    with pytest.raises(UsageRefused) as unpriced:
        call(scope, sent)
    assert unpriced.value.code == MODEL_UNAVAILABLE and "price" in str(unpriced.value)
    with pytest.raises(UsageRefused) as unknown:
        call(scope_for(BOB, ledger, policy(), shared), sent, model="openai/gpt-4o")
    assert unknown.value.code == MODEL_UNAVAILABLE and not sent and NO_SWITCH in str(unknown.value)


def test_a_refusal_is_reported_as_the_apps_own_budget_failure():
    exc = UsageRefused(QUOTA, "model requests")
    failure = classify(RuntimeError("wrapped"), demo_provider())
    assert failure.kind is not FailureKind.BUDGET
    wrapped = RuntimeError("agent failed")
    wrapped.__cause__ = exc
    assert classify(wrapped, demo_provider()).kind is FailureKind.BUDGET
    assert decisions.budget_detail(decisions.budget_refusal(wrapped)) == "usage_quota"
    assert "usage_quota" in decisions.FAILURE_DETAILS and "refused_usage_quota" in decisions.REASONS


# --- through the real call sites (llm.py), with the G0.3 window kept ---

def test_the_real_single_request_path_is_checked_settled_and_recorded(env, ledger, shared):
    from personal_agent.llm import single_request

    scope = scope_for(ALICE, ledger, policy(), shared)
    with usage_controls.active(scope):
        single_request(demo_provider(), [{"role": "user", "content": "hello"}], 100)
    assert len(env["sent"]) == 1 and totals(shared, "user", ALICE.id)[:3] == (1, 10, 5)  # groq_reply's usage
    assert [r.outcome for r in records(shared, ALICE)] == ["ok"]


def test_the_g03_window_still_refuses_inside_and_the_reservation_is_released(env, ledger, shared, tmp_path):
    from personal_agent.llm import ProviderUnavailable, single_request

    budget.enable(budget.TokenBudget(tmp_path / "tokens.json", 50, primary_model=demo_provider().litellm_model))
    scope = scope_for(ALICE, ledger, policy(), shared)
    with usage_controls.active(scope), pytest.raises(ProviderUnavailable, match="budget"):
        single_request(demo_provider(), [{"role": "user", "content": "hello " * 50}], 100)
    assert not env["sent"] and totals(shared, "user", ALICE.id)[:3] == (0, 0, 0)
    assert [r.outcome for r in records(shared, ALICE)] == ["budget"]


def test_without_a_person_nothing_is_checked(env):
    from personal_agent.llm import single_request

    single_request(demo_provider(), [{"role": "user", "content": "hello"}], 100)  # the private app, anonymous demo
    assert len(env["sent"]) == 1 and usage_controls.current() is None


# --- the hosted chat session and its tasks ---

class FakeStream:
    def __init__(self, chunks):
        self._chunks, self._hidden_params = chunks, {}

    def __iter__(self):
        return iter(self._chunks)


def stream(text, prompt_tokens, completion_tokens):
    last = litellm.ModelResponseStream(choices=[])
    last.usage = litellm.Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                               total_tokens=prompt_tokens + completion_tokens)
    return FakeStream([litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": text}}]), last])


def hosted(env, db, person, pol, ledger):
    s = session_for(env, db, person)
    s.usage = scope_for(person, ledger, pol, db)
    return s


def test_the_hosted_session_records_each_persons_usage_separately(env, db, clock):
    led = UsageLedger(database.Database.sqlite(db), clock=clock)
    alice = hosted(env, db, ALICE, policy(), led)
    env["replies"].append(stream("Why did the cat sit on the keyboard?", 40, 12))
    alice.reply("tell me a short joke")
    assert env["sent"] and [(r.outcome, r.input_tokens, r.output_tokens) for r in records(db, ALICE)] == [
        ("ok", 40, 12)]
    assert records(db, BOB) == []  # isolation: Bob's records are his own, and empty
    assert totals(db, "user", BOB.id) is None


def test_a_used_up_person_gets_a_clear_refusal_and_nothing_is_sent(env, db, clock):
    led = UsageLedger(database.Database.sqlite(db), clock=clock)
    pol = policy(user=UserLimits(daily_requests=1))
    led.admit(ALICE.id, "groq", pol, Estimate(10, 10, 0.0, 0.0))  # Alice's one request today is used
    alice = hosted(env, db, ALICE, pol, led)
    before = alice.ledger.remaining()
    reply = alice.reply("tell me a short joke")
    assert reply.kind == "error" and "daily limit for model requests" in reply.text and "Nothing was sent" in reply.text
    assert not env["sent"] and alice.ledger.remaining() == before  # the app's daily message budget was not taken
    bob = hosted(env, db, BOB, pol, led)
    bob.reply("tell me a short joke")  # Bob is unaffected
    assert env["sent"]


def test_a_hosted_task_step_is_refused_by_the_persons_limits(env, db, clock):
    led = UsageLedger(database.Database.sqlite(db), clock=clock)
    pol = policy(user=UserLimits(daily_requests=1))
    led.admit(ALICE.id, "groq", pol, Estimate(10, 10, 0.0, 0.0))
    admit = hosted_admission(hosted(env, db, ALICE, pol, led))
    with pytest.raises(BudgetRefused) as refused:
        admit("plan")
    assert refused.value.code == "usage_quota"
    release = hosted_admission(hosted(env, db, BOB, pol, led))("plan")  # Bob's step is admitted, then released
    release()


# --- the hosted page ---

USAGE_ON = {"PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3", "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6"}


def test_usage_limits_need_database_storage(page, env, monkeypatch):
    for name, value in USAGE_ON.items():
        monkeypatch.setenv(name, value)
    at = page()
    assert any("need database storage" in e.value for e in at.error) and not at.chat_input


def test_the_page_gives_a_signed_in_person_their_usage_scope_and_drops_it_on_sign_out(page, env, db, database_mode,
                                                                                         monkeypatch):
    for name, value in USAGE_ON.items():
        monkeypatch.setenv(name, value)
    database_mode["sign_in"]("alice-123")
    at = page()
    scope = at.session_state["usage"]
    assert scope.user_id == ALICE.id and scope.provider == "groq"
    database_mode["claims"] = {"is_logged_in": False}
    at.run()
    assert "usage" not in at.session_state


# --- the same ledger on each database (PostgreSQL only with PA_TEST_DATABASE_URL, a local test database) ---

@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=requires_postgres)])
def backend(request, tmp_path, clock):
    """(ledger, connector for the people's stores) in ONE shared database, as in the hosted app."""
    if request.param == "postgres":
        schema = fresh_schema()
        url, name = schema.__enter__()
        request.addfinalizer(lambda: schema.__exit__(None, None, None))
        return (UsageLedger(database.Database.postgres(url, schema=name), clock=clock),
                postgres_connector(url, schema=name))
    path = tmp_path / "backend.db"
    return UsageLedger(database.Database.sqlite(path), clock=clock), sqlite_connector(path)


def test_limits_accounting_and_slots_on_each_database(backend):
    led, connect = backend
    pol = policy(user=UserLimits(daily_requests=3), provider=ProviderLimits(1_000, 1_000_000, 2))
    stores = {p: SqlStore(connect, p) for p in (ALICE, BOB)}
    alice = UsageScope(ALICE.id, "groq", led, pol, stores[ALICE].record_usage)
    sent = []
    call(alice, sent, usage=(57, 13))  # settled to what was reported
    with pytest.raises(Status):
        call(alice, sent, error=Status(429))  # released
    with pytest.raises(TimeoutError):
        call(alice, sent, error=TimeoutError("timed out"))  # kept
    assert led.today(ALICE.id) == usage_controls.Totals(2, 157, 113, pytest.approx(
        (57 + 26 + 100 + 200) / 1_000_000), 0.0)
    call(alice, sent)
    with pytest.raises(UsageRefused) as refused:
        call(alice, sent)
    assert refused.value.code == QUOTA and len(sent) == 4
    # the last message was refused before any model call (enter): a decision record, not a call record
    assert [r.outcome for r in stores[ALICE].usage(datetime.date.today())] == ["ok", "refused", "timeout", "ok"]
    assert stores[BOB].usage(datetime.date.today()) == [] and led.today(BOB.id) == usage_controls.Totals()
    slot = led.acquire(ALICE.id, "groq", pol)
    with pytest.raises(UsageRefused):
        led.acquire(ALICE.id, "groq", pol)
    led.release_slot(slot)
    led.forget_user(ALICE.id)
    assert led.today(ALICE.id) == usage_controls.Totals() and led.provider_today("groq").requests == 3


def test_many_people_at_once_on_each_database(backend):
    led, _connect = backend
    pol = policy(user=UserLimits(daily_requests=15), provider=ProviderLimits(60, 1_000_000, 16))
    sent, refused, lock = [], [], threading.Lock()

    def person(tenant):
        scope = UsageScope(tenant.id, "groq", led, pol)
        for _ in range(10):
            try:
                call(scope, sent)
            except UsageRefused as exc:
                with lock:
                    refused.append(exc.code)

    threads = [threading.Thread(target=person, args=(p,)) for p in PEOPLE[:8]]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert len(sent) == 60 and len(refused) == 20 and set(refused) == {CAPACITY}
    assert led.provider_today("groq").requests == 60


def test_a_hosted_session_built_with_a_usage_scope_starts_and_caps_its_answers(env, db, clock):
    """Regression (found by the G3.5 page tests): the session must start when it is given a scope at construction,
    and its agent's answers must never be longer than the person's own output limit."""
    from personal_agent.demo.config import DemoLimits
    from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
    from personal_agent.demo.session import DemoChatSession
    from personal_agent.tenant_storage import storage_for

    led = UsageLedger(database.Database.sqlite(db), clock=clock)
    scope = scope_for(ALICE, led, policy(user=UserLimits(max_output_tokens=400)), db)
    logs = env["root"] / "tenant-logs" / ALICE.id
    logs.mkdir(parents=True, exist_ok=True)
    limits = DemoLimits()
    session = DemoChatSession(logs, lambda q: False, lambda _t: None, limits, SessionQuota(5),
                              DailyLedger(env["root"] / "usage.json", 50), Concurrency(2),
                              storage=storage_for(SqlStore(sqlite_connector(db), ALICE)), usage=scope)
    assert session.usage is scope and session.assistant.llm.max_tokens == 400


def test_a_slot_keeps_its_time_to_the_millisecond_on_each_database(backend, clock):
    """W8e: the running-request slots' time is DOUBLE PRECISION (pa_usage_running). G3.4's pa_usage_active kept it as
    REAL, a 4-byte float on PostgreSQL, which rounds a timestamp by about a minute: too coarse for a 120 s lapse."""
    from contextlib import closing

    led, _connect = backend
    pol = policy(provider=ProviderLimits(1_000, 1_000_000, 2))
    clock.t = 1_795_417_442.807
    slot = led.acquire(ALICE.id, "groq", pol)
    with closing(led.database.connect()) as conn:
        [(renewed,)] = conn.execute("SELECT renewed_at FROM pa_usage_running WHERE id = ?", (slot,)).fetchall()
    assert abs(float(renewed) - 1_795_417_442.807) < 0.001
    clock.t += STALE_SLOT_S - 1
    with pytest.raises(UsageRefused):
        led.acquire(ALICE.id, "groq", pol)  # one second before it lapses: still held
    clock.t += 2
    led.release_slot(led.acquire(ALICE.id, "groq", pol))  # lapsed: free
