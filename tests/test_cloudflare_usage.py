"""G2.14.1: conservative Cloudflare usage accounting (personal_agent/cloudflare_ledger.py and scripts/cloudflare_usage.py),
offline. Analytics are fakes; the ledger lives in pytest's tmp; the token and account ID are fakes. Nothing is sent."""
import datetime
import importlib.util
import json
import threading

import pytest

from personal_agent import cloudflare_ledger as cfl
from personal_agent.config import PROJECT_ROOT

QWEN, OSS = "@cf/qwen/qwen3.8-27b", "@cf/openai/gpt-oss-120b"
UTC = datetime.timezone.utc
ACCOUNT, TOKEN, ANALYTICS = "0123456789abcdef0123456789abcdef", "cf_FAKE_INFERENCE_TOKEN_x1", "cf_FAKE_ANALYTICS_TOKEN_y2"


class Clock:
    def __init__(self, when=datetime.datetime(2026, 11, 11, 8, 30, tzinfo=UTC)):
        self.now = when

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def ledger(tmp_path, clock):
    return cfl.Ledger(tmp_path / "ledger.jsonl", clock=clock)


def readings(*values):
    """A fake analytics source: each call returns the next reading ({(hour, model): neurons})."""
    queue = list(values)
    return lambda day: queue.pop(0) if len(queue) > 1 else queue[0]


H08, H09 = "2026-11-11T08:00:00Z", "2026-11-11T09:00:00Z"


def record(ledger, model=QWEN, inp=1_000, out=100, **kw):
    return ledger.record_request(model, inp, out, source="test", **kw)


# --- the method ---------------------------------------------------------------------------------------------

def test_neurons_follow_the_published_rates():
    assert cfl.neurons(QWEN, 1_000_000, 0) == 40_909 and cfl.neurons(OSS, 0, 1_000_000) == 68_182
    with pytest.raises(cfl.UsageUnavailable):
        cfl.neurons("@cf/unknown/model", 1, 1)


def test_ledger_and_analytics_of_the_same_requests_are_not_counted_twice(ledger):
    entry = record(ledger)  # 1,000 in + 100 out on Qwen = 69.999 neurons, at 08:30
    report = cfl.gate(ledger, readings({(H08, QWEN): 70.0}))  # analytics saw the same request
    assert report["used_neurons"] == 70.0  # max per hour and model, not 70 + 70
    assert entry["neurons"] == pytest.approx(70.0, abs=0.001)


def test_a_reservation_always_covers_one_worst_case_request():
    for model in (QWEN, OSS):
        one_turn = cfl.batch_estimate("B", model, 1)
        assert one_turn >= cfl.worst_case(model, 12_000, 10, None)
        assert cfl.batch_estimate("B", model, 16) == pytest.approx(16 * cfl.neurons(model, 2_500, 800), abs=0.1)             or cfl.batch_estimate("B", model, 16) >= cfl.worst_case(model, 12_000, 10, None)


def test_stale_analytics_count_the_ledger(ledger):
    record(ledger)
    report = cfl.gate(ledger, readings({}))  # analytics not updated yet
    assert report["used_neurons"] == pytest.approx(70.0, abs=0.01) and report["analytics_peak_neurons"] == 0


def test_usage_we_did_not_make_is_counted_from_analytics(ledger):
    record(ledger)
    report = cfl.gate(ledger, readings({(H08, QWEN): 500.0, (H08, OSS): 40.0}))  # someone else used the account too
    assert report["used_neurons"] == 540.0


def test_fluctuating_readings_never_lower_the_count(ledger, clock):
    first = cfl.gate(ledger, readings({(H08, QWEN): 2_154.8}))
    second = cfl.gate(ledger, readings({(H08, QWEN): 2_047.6}))  # the 2026-11-11 pattern: a lower read later
    third = cfl.gate(ledger, readings({}))  # and then nothing at all
    assert first["used_neurons"] == second["used_neurons"] == third["used_neurons"] == 2_154.8
    observations = [e for e in ledger.entries() if e["kind"] == "observation"]
    assert [o["neurons"] for o in observations] == [2_154.8]  # only a new peak is written


def test_missing_token_usage_is_counted_at_its_worst_case(ledger):
    account = cfl.RunAccount(ledger, QWEN, "run-1", reservation=2_000, source="test", max_output=600)
    assert account.before_request(chars=3_000, tools=2) is None
    account.on_usage(None, None)  # the response reported nothing
    account.close()
    [request] = [e for e in ledger.entries() if e["kind"] == "request"]
    worst = cfl.worst_case(QWEN, 3_000, 2, 600)
    assert request["estimated"] and request["neurons"] == pytest.approx(worst, abs=0.001)
    assert request["input_tokens"] is None and request["output_tokens"] is None


def test_a_timeout_is_worst_case_and_a_refusal_is_zero(ledger):
    import httpx
    account = cfl.RunAccount(ledger, QWEN, "run-2", reservation=2_000, source="test", max_output=600)
    account.before_request(100)
    account.on_failure(httpx.ReadTimeout("read timed out"))
    account.before_request(100)
    refused = httpx.HTTPStatusError("401", request=httpx.Request("POST", "https://x"),
                                    response=httpx.Response(401))
    account.on_failure(refused)
    timeout, rejected = [e for e in ledger.entries() if e["kind"] == "request"]
    assert timeout["estimated"] and timeout["neurons"] > 0
    assert rejected["rejected"] and rejected["neurons"] == 0


def test_the_ledger_never_stores_prompts_answers_or_secrets(ledger):
    account = cfl.RunAccount(ledger, QWEN, "run-3", reservation=2_000, source="test")
    account.before_request(len("my secret prompt"))
    account.on_usage(10, 5)
    account.close()
    text = ledger.path.read_text(encoding="utf-8")
    assert "secret prompt" not in text and TOKEN not in text and ACCOUNT not in text
    assert set(json.loads(text.splitlines()[0])) == {"v", "ts", "kind", "model", "source", "run_id", "input_tokens",
                                                     "output_tokens", "neurons", "estimated", "rejected"}


# --- the ceiling and reservations ---------------------------------------------------------------------------

def test_a_batch_that_would_pass_the_ceiling_is_refused_and_nothing_is_reserved(ledger):
    report = cfl.gate(ledger, readings({(H08, QWEN): 6_000.0}), 2_500, reserve_for="run-big")
    assert report["exit"] == 1 and not report["fits"]
    assert not [e for e in ledger.entries() if e["kind"] == "reserve"]


def test_a_fitting_batch_is_reserved_and_the_reservation_counts_until_released(ledger):
    report = cfl.gate(ledger, readings({}), 3_000, reserve_for="run-a")
    assert report["exit"] == 0 and report["reserved_for"] == "run-a"
    second = cfl.gate(ledger, readings({}), 5_500, reserve_for="run-b")  # 3,000 held + 5,500 > 8,000
    assert second["exit"] == 1 and second["reserved_neurons"] == 3_000
    account = cfl.RunAccount(ledger, QWEN, "run-a", 3_000, source="test")
    account.before_request(100)
    account.on_usage(10_000, 1_000)  # 700 neurons used out of the reservation
    remaining = cfl.gate(ledger, readings({}))
    assert remaining["used_neurons"] == pytest.approx(700.0, abs=0.1)
    assert remaining["reserved_neurons"] == pytest.approx(2_300.0, abs=0.1)  # no double count of the 700
    account.close()
    assert cfl.gate(ledger, readings({}))["reserved_neurons"] == 0


def test_a_run_can_never_pass_its_reservation(ledger):
    account = cfl.RunAccount(ledger, QWEN, "run-c", reservation=200, source="test", max_output=600)
    assert account.before_request(300) is None  # worst case ~178
    account.on_usage(1_000, 100)  # 70 used
    reason = account.before_request(300)  # 70 + 178 > 200
    assert reason and "reservation" in reason
    account.close()


def test_the_ceiling_can_never_be_above_the_free_allocation(ledger):
    with pytest.raises(ValueError):
        cfl.gate(ledger, readings({}), ceiling=10_001)


# --- date rollover --------------------------------------------------------------------------------------------

def test_a_new_utc_day_starts_from_zero_but_open_reservations_carry_over(ledger, clock):
    record(ledger, inp=50_000, out=10_000)  # yesterday's usage, recorded at 08:30 on the 11th
    cfl.gate(ledger, readings({(H08, QWEN): 5_000.0}))
    cfl.gate(ledger, readings({}), 1_000, reserve_for="run-late")
    clock.now = datetime.datetime(2026, 11, 12, 0, 5, tzinfo=UTC)
    report = cfl.gate(ledger, readings({}))
    assert report["date_utc"] == "2026-11-12" and report["used_neurons"] == 0
    assert report["reserved_neurons"] == 1_000  # still held: the run may still be sending
    assert any(e["kind"] == "observation" for e in ledger.entries())  # yesterday's history is kept


def test_a_request_is_counted_on_the_utc_day_it_was_recorded(ledger, clock):
    clock.now = datetime.datetime(2026, 11, 11, 23, 59, 59, tzinfo=UTC)
    record(ledger)
    clock.now = datetime.datetime(2026, 11, 12, 0, 0, 1, tzinfo=UTC)
    record(ledger)
    report = cfl.gate(ledger, readings({}))
    assert report["used_neurons"] == pytest.approx(70.0, abs=0.01)


# --- concurrency ----------------------------------------------------------------------------------------------

def test_concurrent_runs_cannot_both_take_the_same_room(ledger):
    """Two runs gate at once for 5,000 each: the lock lets exactly one reserve."""
    results, start = [], threading.Barrier(2)

    def run(name):
        start.wait()
        results.append(cfl.gate(ledger, readings({}), 5_000, reserve_for=name)["exit"])

    threads = [threading.Thread(target=run, args=(n,)) for n in ("run-x", "run-y")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == [0, 1]
    assert len([e for e in ledger.entries() if e["kind"] == "reserve"]) == 1


def test_concurrent_recording_loses_nothing(ledger):
    accounts = [cfl.RunAccount(ledger, QWEN, f"run-{i}", 5_000, source="test") for i in range(4)]

    def work(account):
        for _ in range(25):
            account.before_request(10)
            account.on_usage(100, 10)

    threads = [threading.Thread(target=work, args=(a,)) for a in accounts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    requests = [e for e in ledger.entries() if e["kind"] == "request"]
    assert len(requests) == 100  # every line intact and parseable


# --- when usage can't be established: stop -------------------------------------------------------------------

def test_missing_analytics_credentials_stop_the_gate():
    with pytest.raises(cfl.UsageUnavailable, match="analytics token"):
        cfl.fetch_analytics({"CLOUDFLARE_ACCOUNT_ID": ACCOUNT}, datetime.date(2026, 11, 11), post=lambda *a, **k: 1 / 0)


def test_an_unauthorised_or_unreachable_analytics_api_stops_the_gate_without_secrets(ledger):
    class Response:
        def json(self):
            return {"errors": [{"message": f"not authorized for that account {ACCOUNT}"}], "data": None}

    env = {"CLOUDFLARE_ACCOUNT_ID": ACCOUNT, "CLOUDFLARE_ANALYTICS_TOKEN": ANALYTICS}
    with pytest.raises(cfl.UsageUnavailable) as err:
        cfl.fetch_analytics(env, datetime.date(2026, 11, 11), post=lambda *a, **k: Response())
    assert "Account Analytics: Read" in str(err.value) and ACCOUNT not in str(err.value)

    def unreachable(*a, **k):
        raise ConnectionError(f"failed with {ANALYTICS}")

    with pytest.raises(cfl.UsageUnavailable) as err:
        cfl.fetch_analytics(env, datetime.date(2026, 11, 11), post=unreachable)
    assert ANALYTICS not in str(err.value)
    report = cfl.gate(ledger, lambda day: cfl.fetch_analytics(env, day, post=unreachable), 100, reserve_for="r")
    assert report["exit"] == 3 and report["status"] == "cannot_check" and not ledger.entries()


def test_the_analytics_query_groups_by_hour_and_model():
    sent = []

    class Response:
        def json(self):
            return {"data": {"viewer": {"accounts": [{"aiInferenceAdaptiveGroups": [
                {"sum": {"totalNeurons": 12.5}, "dimensions": {"datetimeHour": "2026-11-11T08:00:00Z",
                                                               "modelId": QWEN}},
                {"sum": {"totalNeurons": 3.0}, "dimensions": {"datetimeHour": "2026-11-11T09:00:00Z",
                                                              "modelId": OSS}}]}]}}}

    env = {"CLOUDFLARE_ACCOUNT_ID": ACCOUNT, "CLOUDFLARE_API_TOKEN": TOKEN, "CLOUDFLARE_ANALYTICS_TOKEN": ANALYTICS}
    out = cfl.fetch_analytics(env, datetime.date(2026, 11, 11), post=lambda url, headers, json: sent.append(
        (headers, json)) or Response())
    assert out == {(H08, QWEN): 12.5, (H09, OSS): 3.0}
    assert sent[0][0]["Authorization"] == f"Bearer {ANALYTICS}"  # the read-only token, not the inference token
    assert sent[0][1]["variables"] == {"a": ACCOUNT, "day": "2026-11-11"}


def test_an_unreadable_ledger_line_stops_everything_and_nothing_is_reset(ledger):
    record(ledger)
    with ledger.path.open("a", encoding="utf-8") as f:
        f.write("{not json\n")
    before = ledger.path.read_bytes()
    report = cfl.gate(ledger, readings({}), 100, reserve_for="r")
    assert report["exit"] == 3 and "unreadable line 2" in report["reason"]
    assert ledger.path.read_bytes() == before  # never rewritten, truncated or "repaired"


def test_the_ledger_is_append_only(ledger):
    record(ledger)
    first = ledger.path.read_text(encoding="utf-8")
    cfl.gate(ledger, readings({(H08, QWEN): 99.0}), 10, reserve_for="r")
    assert ledger.path.read_text(encoding="utf-8").startswith(first)


# --- the command line ---------------------------------------------------------------------------------------

def usage_cli():
    spec = importlib.util.spec_from_file_location("cloudflare_usage", PROJECT_ROOT / "scripts" / "cloudflare_usage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_cli_reports_and_exits_by_the_gate(ledger, capsys, monkeypatch):
    cli = usage_cli()
    monkeypatch.setattr(cli, "ROOT", PROJECT_ROOT / "tests")  # no real .env
    assert cli.main(["--next", "500"], fetch=readings({(H08, QWEN): 2_000.0}), ledger=ledger) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["used_neurons"] == 2_000.0 and report["remaining_under_ceiling"] == 6_000.0
    assert cli.main(["--next", "6500"], fetch=readings({}), ledger=ledger) == 1
    capsys.readouterr()
    assert cli.main([], fetch=lambda day: (_ for _ in ()).throw(cfl.UsageUnavailable("no analytics")),
                    ledger=ledger) == 3


def test_a_reservation_is_released_only_explicitly(ledger, capsys, monkeypatch):
    cli = usage_cli()
    monkeypatch.setattr(cli, "ROOT", PROJECT_ROOT / "tests")
    cfl.gate(ledger, readings({}), 1_000, reserve_for="crashed-run")
    assert cli.main(["--release", "no-such-run"], fetch=readings({}), ledger=ledger) == 2
    capsys.readouterr()
    assert cli.main(["--release", "crashed-run"], fetch=readings({}), ledger=ledger) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["reserved_neurons"] == 0
    assert any(e.get("manual") for e in ledger.entries() if e["kind"] == "release")


def test_the_cli_refuses_a_ceiling_above_the_free_allocation(ledger):
    with pytest.raises(SystemExit):
        usage_cli().main(["--ceiling", "20000"], fetch=readings({}), ledger=ledger)


def test_an_unchanged_reading_is_never_written_twice(ledger):
    for _ in range(3):
        cfl.gate(ledger, readings({(H08, QWEN): 1591.5594}))  # more decimals than stored, as Cloudflare returns
    assert len([e for e in ledger.entries() if e["kind"] == "observation"]) == 1
