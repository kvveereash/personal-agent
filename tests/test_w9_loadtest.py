"""Stage 0 of the 10-guest load test (deploy/local-demo/loadtest/ and compose.loadtest.yaml): everything that can be checked
without starting a container. The stand-in model, the harness's budget and its safety stops, the compose override (what it
changes and what it must not), the saved output (no secrets), and a whole scaled-down run of the plan against the real app,
through the real gate, on this computer's loopback only."""

from __future__ import annotations

import contextlib
import http.client
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from test_w9_gate import DEPLOY, MODEL, ROOT, compose, model_gate

pytestmark = pytest.mark.loopback

LOADTEST = DEPLOY / "loadtest"
OVERRIDE = DEPLOY / "compose.loadtest.yaml"
GIB, MIB = 2**30, 2**20


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # a dataclass in the file looks its module up here
    wrote, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = wrote
    return module


standin = load("demo_standin", LOADTEST / "standin" / "standin.py")
ramp = load("demo_ramp", LOADTEST / "ramp.py")


# --- the stand-in model -----------------------------------------------------------------------------------------------

@contextlib.contextmanager
def running_standin(**settings):
    server = standin.StandIn(("127.0.0.1", 0), standin.Settings(**{"speed": 0.0, "seed": 7, **settings}))
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def post(port: int, body, path="/v1/chat/completions", method="POST", raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    data = raw if raw is not None else json.dumps(body).encode()
    conn.request(method, path, body=data if method == "POST" else None, headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    out = response.status, response.read()
    conn.close()
    return out


def ask(**changes) -> dict:
    body = {"model": MODEL, "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}],
            "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 300}
    body.update(changes)
    return body


def test_the_stand_in_streams_what_the_apps_own_client_reads():
    import openai

    with running_standin() as server:
        client = openai.OpenAI(base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="x", max_retries=0, timeout=20)
        chunks = list(client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}],
                                                     max_tokens=300, stream=True, stream_options={"include_usage": True}))
    words = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices).split()
    assert 100 <= len(words) <= 140
    with_choices = [c for c in chunks if c.choices]
    assert with_choices[-1].choices[0].finish_reason == "stop" and not chunks[-1].choices
    assert chunks[-1].usage.completion_tokens == len(words) and chunks[-1].usage.prompt_tokens > 0
    assert all(c.model == MODEL for c in chunks)


def test_a_request_without_streaming_gets_one_json_answer_and_tools_are_counted_not_obeyed():
    with running_standin() as server:
        status, data = post(server.server_port, ask(stream=False, tools=[{"type": "function", "function": {"name": "x"}}]))
        answer = json.loads(data)
        assert status == 200 and answer["object"] == "chat.completion"
        message = answer["choices"][0]["message"]
        assert message["role"] == "assistant" and message["content"] and "tool_calls" not in message
        assert answer["usage"]["completion_tokens"] == len(message["content"].split())
        assert server.stats["tools"] == 1 and server.stats["done"] == 1


def test_the_answer_never_runs_past_max_tokens():
    with running_standin() as server:
        _, data = post(server.server_port, ask(stream=False, max_tokens=10))
        assert len(json.loads(data)["choices"][0]["message"]["content"].split()) == 10


def test_the_stand_in_answers_nothing_but_the_one_request():
    with running_standin() as server:
        port = server.server_port
        assert post(port, None, method="GET")[0] == 405 and post(port, None, method="DELETE")[0] == 405
        assert post(port, ask(), path="/api/generate")[0] == 404 and post(port, ask(), path="/v1/models")[0] == 404
        assert post(port, None, raw=b"not json")[0] == 400 and post(port, None, raw=b"[1, 2]")[0] == 400
        assert post(port, ask(messages=[]))[0] == 400
        assert server.stats["requests"] == 0 and server.stats["rejected"] == 3


def test_it_waits_before_the_first_word_and_between_words_like_a_model():
    # the real settings are 5 s and 6-8 tokens a second; at a fiftieth of the time the shape is the same
    with running_standin(speed=0.02, seed=3) as server:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        started = time.monotonic()
        conn.request("POST", "/v1/chat/completions", body=json.dumps(ask()), headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        first = time.monotonic() - started
        response.read()
        total = time.monotonic() - started
        conn.close()
    assert 0.04 <= first < 1.5, first  # 5 s +- 30% of a fiftieth is 0.07-0.13 s, plus this computer's own delay
    assert 0.15 <= total < 4.0, total  # 100-140 tokens at 6-8 a second, a fiftieth of 12-23 s, after the first-token wait
    defaults = standin.settings_from({})
    assert (defaults.ttft_s, defaults.rate_min, defaults.rate_max, defaults.tokens_min, defaults.tokens_max, defaults.speed) == (
        5.0, 6.0, 8.0, 100, 140, 1.0)
    custom = standin.settings_from({"PA_STANDIN_TTFT_S": "2", "PA_STANDIN_RATE": "4-5", "PA_STANDIN_TOKENS": "10-20",
                                    "PA_STANDIN_SPEED": "0.5", "PA_STANDIN_SEED": "9"})
    assert (custom.ttft_s, custom.rate_min, custom.rate_max, custom.tokens_min, custom.tokens_max, custom.speed, custom.seed) == (
        2.0, 4.0, 5.0, 10, 20, 0.5, 9)


def _connect(port: int) -> socket.socket:
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    body = json.dumps(ask()).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\n\r\n" + body)
    return s


def _wait_for(condition, seconds=8.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


def test_a_client_that_leaves_is_noticed_before_the_first_word_and_during_the_stream():
    with running_standin(speed=1.0, ttft_s=3.0, ttft_jitter=0.0, rate_min=5, rate_max=5) as server:
        before_first_word = _connect(server.server_port)
        time.sleep(0.3)
        before_first_word.close()
        assert _wait_for(lambda: server.stats["disconnected"] == 1), server.stats
    with running_standin(speed=1.0, ttft_s=0.0, ttft_jitter=0.0, rate_min=5, rate_max=5) as server:
        during = _connect(server.server_port)
        assert b"200" in during.recv(4096)
        during.close()
        assert _wait_for(lambda: server.stats["disconnected"] == 1), server.stats
        assert _wait_for(lambda: server.stats["in_flight"] == 0) and server.stats["done"] == 0


def test_the_stand_in_logs_timings_and_sizes_but_never_what_it_was_asked(capsys):
    marker = "UNIQUE-PROMPT-TEXT-1f9c"
    with running_standin() as server:
        body = ask(messages=[{"role": "user", "content": marker}])
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(body),
                     headers={"Content-Type": "application/json", "Authorization": "Bearer UNIQUE-TOKEN-77", "X-Test": marker})
        conn.getresponse().read()
        conn.close()
    out = capsys.readouterr().out
    assert marker not in out and "UNIQUE-TOKEN-77" not in out and "127.0.0.1" not in out
    events = [json.loads(line) for line in out.splitlines()]
    assert [e["event"] for e in events] == ["start", "first_token", "done"]
    assert events[0]["prompt_tokens"] > 0 and events[2]["tokens"] >= 100


def test_behind_the_unchanged_gate_the_stand_in_answers_and_the_gate_still_refuses():
    import openai

    with running_standin() as server, model_gate(("127.0.0.1", server.server_port)) as gate_server:
        port = gate_server.server_port
        client = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="x", max_retries=0, timeout=20)
        text = "".join(c.choices[0].delta.content or "" for c in client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=300, stream=True) if c.choices)
        assert len(text.split()) >= 100 and server.stats["requests"] == 1
        assert post(port, ask(logit_bias={}))[0] == 400  # a field the gate does not allow
        assert post(port, ask(model="llama3:8b"))[0] == 403  # a model it does not allow
        assert post(port, ask(), path="/api/generate")[0] == 404 and post(port, None, method="GET")[0] == 405
        assert server.stats["requests"] == 1  # none of those reached the stand-in


# --- the message ceiling ----------------------------------------------------------------------------------------------

def test_the_ceiling_is_46_of_the_50_messages_and_is_never_passed():
    assert (ramp.CEILING, ramp.DAILY_MESSAGES) == (46, 50)
    budget = ramp.Budget()
    for _ in range(ramp.CEILING):
        budget.reserve("x")
        budget.settle("x", True)
    with pytest.raises(ramp.BudgetCeiling):
        budget.reserve("x")
    assert budget.snapshot()["counted"] == 46


def test_a_message_given_back_does_not_use_the_budget_but_one_in_flight_does():
    budget = ramp.Budget()
    for _ in range(200):  # busy refusals: given back, so not counted
        budget.reserve("busy_probe")
        budget.settle("busy_probe", False)
    assert budget.snapshot()["counted"] == 0 and budget.snapshot()["given_back"] == 200
    for _ in range(45):
        budget.reserve("x")
        budget.settle("x", True)
    budget.reserve("x")  # the 46th, in flight
    with pytest.raises(ramp.BudgetCeiling):
        budget.reserve("x")  # a 47th may not start beside it
    budget.settle("x", False)  # the 46th was given back: there is room again
    budget.reserve("x")


def test_threads_cannot_slip_past_the_ceiling_together():
    budget = ramp.Budget()
    refused = []

    def worker():
        for _ in range(10):
            try:
                budget.reserve("x")
            except ramp.BudgetCeiling:
                refused.append(1)
                return
            time.sleep(0.001)
            budget.settle("x", True)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert budget.snapshot()["counted"] == 46 and budget.snapshot()["in_flight"] == 0 and refused


def test_a_guest_asks_the_budget_before_it_sends_anything():
    budget = ramp.Budget(ceiling=0)
    guest = ramp.Guest("g1", "http://127.0.0.1:9", "http://localhost:9", "198.51.100.1", budget, ramp.Recorder())

    class Never:
        def open(self, *args, **kwargs):
            raise AssertionError("a request was made past the ceiling")

    guest.opener = Never()
    with pytest.raises(ramp.BudgetCeiling):
        guest.say("hello", "ramp")


class FakeReply:
    """An HTTP response for Guest.say: the server-sent lines it is read from."""

    status = 200

    def __init__(self, events):
        self.lines = [f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in events]
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def __iter__(self):
        return iter(b"".join(self.lines).splitlines(keepends=True))


def say_with(events=None, error=None, abort=False, budget=None):
    budget = budget or ramp.Budget()
    guest = ramp.Guest("g1", "http://127.0.0.1:9", "http://localhost:9", "198.51.100.1", budget, ramp.Recorder())

    class Opener:
        def open(self, request, timeout=None):
            assert request.get_header("X-forwarded-for") == "198.51.100.1"  # the simulated visitor address
            if error is not None:
                raise error
            return FakeReply(events)

    guest.opener = Opener()
    return guest.say("hello", "ramp", abort=abort), budget, guest


def done(kind, text, model=None):
    return [("start", {"chat_id": "x"}), ("delta", {"text": "a "}), ("done", {"kind": kind, "text": text, "model": model})]


def test_the_replies_the_app_gives_are_read_the_way_the_budget_needs():
    import urllib.error

    out, budget, _ = say_with(done("answer", "a b c", MODEL))
    assert out["class"] == "answer" and budget.snapshot()["counted"] == 1
    out, budget, _ = say_with(done("command", "Added #5 [ ] x"))
    assert out["class"] == "command" and budget.snapshot()["counted"] == 1
    out, budget, _ = say_with(done("error", "The demo's model is busy with another visitor right now, so your message wasn't sent."))
    assert out["class"] == "busy_provider" and budget.snapshot()["counted"] == 0  # given back by the app
    out, budget, _ = say_with(done("error", "You already have a request running. Wait for it to finish, then try again."))
    assert out["class"] == "busy_self" and budget.snapshot()["counted"] == 0
    held = "The hosted app's shared per-minute model budget is used up, so nothing was sent. Try again in about 12 s."
    out, budget, _ = say_with(done("error", held))
    assert out["class"] == "held_back" and budget.snapshot()["counted"] == 0  # the app gives these back too
    partway = ("That request became too large for the hosted app's per-minute model budget partway, so the rest of this "
               "answer was not sent. Try again in about 12 s.")
    out, budget, _ = say_with(done("error", partway))
    assert out["class"] == "error" and budget.snapshot()["counted"] == 1  # something was done: it counts
    out, budget, _ = say_with(done("error", "something else went wrong"))
    assert out["class"] == "error" and budget.snapshot()["counted"] == 1  # anything unknown counts: the safe side
    out, budget, _ = say_with(done("command", "The demo has reached today's message limit. Please try again tomorrow."))
    assert out["class"] == "limit" and budget.snapshot()["counted"] == 1
    http = lambda code: urllib.error.HTTPError("http://x", code, "x", {}, __import__("io").BytesIO(  # noqa: E731
        json.dumps({"error": {"code": "guest_limit" if code == 429 else "busy"}}).encode()))
    out, budget, _ = say_with(error=http(429))
    assert (out["class"], out["code"], budget.snapshot()["counted"]) == ("limit", "guest_limit", 0)
    out, budget, _ = say_with(error=http(409))
    assert (out["class"], budget.snapshot()["counted"]) == ("busy_self", 0)
    out, budget, _ = say_with(error=OSError("connection reset"))
    assert out["class"] == "error" and budget.snapshot() ["counted"] == 1 and budget.snapshot()["in_flight"] == 0


def test_a_message_dropped_on_purpose_is_counted_and_left_once_the_model_is_called():
    out, budget, _ = say_with(done("answer", "a b c", MODEL), abort=True)  # a streamed word
    assert out["class"] == "aborted" and budget.snapshot()["counted"] == 1
    thinking = [("start", {"chat_id": "x"}), ("status", {"stage": "Handling your request...", "model": False}),
                ("status", {"stage": "Thinking...", "model": True}), ("done", {"kind": "answer", "text": "a", "model": MODEL})]
    out, budget, _ = say_with(thinking, abort=True)  # what this app really sends: the model-started status
    assert out["class"] == "aborted" and budget.snapshot()["counted"] == 1
    out, budget, _ = say_with(thinking)  # not asked to drop it: it is read to the end
    assert out["class"] == "answer"
    instant = [("start", {"chat_id": "x"}), ("status", {"stage": "Handling your request...", "model": False}),
               ("done", {"kind": "command", "text": "Added #1"})]
    out, budget, _ = say_with(instant, abort=True)  # an instant command never reaches the model: nothing to drop
    assert out["class"] == "command"


def test_the_real_schedule_stays_far_inside_the_per_minute_budget():
    s = ramp.Schedule()
    per_message = 380 + 300  # the prompt the app sends and its answer allowance, as the rehearsal measured it
    limit = int(compose()["services"]["app"]["environment"]["PA_GUEST_TOKENS_PER_MINUTE"])
    most_in_a_minute = max(-(-60 // s.ramp_step_s), -(-60 // s.message_every_s))  # model messages in any 60 seconds
    assert most_in_a_minute == 2 and most_in_a_minute * per_message <= limit * 0.25  # busy probes are refused before tokens


def test_every_prompt_takes_the_streaming_chat_route_and_none_asks_for_data_or_tools():
    from personal_agent.routing import is_chat_request

    assert len(ramp.PROMPTS) >= 20 and len(set(ramp.PROMPTS)) == len(ramp.PROMPTS)
    for prompt in ramp.PROMPTS:
        assert is_chat_request(prompt), prompt  # a prompt this is not true for goes to the agent, which sends tools
        assert len(prompt) < 80 and not re.search(r"(list|note|todo|to-do|remind|remember|task|plan|my|day)", prompt, re.I), prompt
    assert len(ramp.ITEMS) == ramp.GUESTS and len(set(ramp.ITEMS)) == ramp.GUESTS


def test_the_planned_run_counts_40_messages_and_fits_the_ceiling():
    s = ramp.Schedule()
    persist, ramp_model = ramp.GUESTS, ramp.GUESTS
    soak_model = int(s.soak_s / s.message_every_s)
    assert (persist, ramp_model, soak_model) == (10, 10, 20) and persist + ramp_model + soak_model == 40 <= ramp.CEILING
    assert len(s.busy_steps) == 5 and len(s.cancel_at) == 3 and len(s.same_guest_at) == 3
    probes = [k for k in range(soak_model) if k % s.probe_every == 1]
    assert len(probes) == 7 and not set(probes) & set(s.same_guest_at)  # probes given back are not counted
    fast = s.scaled(0.1)
    assert (fast.ramp_step_s, fast.soak_s, fast.message_every_s, fast.cancel_at) == (6.0, 90.0, 4.5, (24.0, 48.0, 72.0))


# --- the RAM stop and the sampler -------------------------------------------------------------------------------------

def test_the_limits_are_the_agreed_ones():
    assert ramp.SAMPLE_S <= 2.0 and ramp.RAM_START_GIB == 4.0 and ramp.RAM_FLOOR_GIB == 2.0 and ramp.RAM_CONSECUTIVE == 3
    assert ramp.GUESTS == 10 and ramp.CAPS["app"] == int(1.25 * GIB) and ramp.CAPS["db"] == 256 * MIB
    assert ramp.CAPS["gate"] == 128 * MIB
    app = compose()["services"]["app"]["environment"]
    assert int(app["PA_GUEST_MAX_ACTIVE"]) == ramp.GUESTS and int(app["PA_GUEST_TOTAL_DAILY_MESSAGES"]) == ramp.DAILY_MESSAGES


def test_ram_under_2_gib_for_three_samples_in_a_row_stops_the_run_and_only_then():
    watch = ramp.RamWatch()
    assert [watch.feed(g * GIB) for g in (5, 1.9, 1.9)] == [False, False, False]
    assert watch.feed(1.9 * GIB) and "3 samples in a row" in watch.reason
    other = ramp.RamWatch()  # a good sample in between starts the count again
    assert not any(other.feed(g * GIB) for g in (1.9, 1.9, 2.5, 1.9, 1.9, 3, 1.0, 1.0))
    exact = ramp.RamWatch()  # exactly 2 GiB is not under 2 GiB
    assert not any(exact.feed(2 * GIB) for _ in range(10))
    assert not ramp.RamWatch().feed(1.99 * GIB)  # one sample alone never stops it


class Fakes:
    """A scripted computer and containers for the sampler: the last value repeats."""

    def __init__(self, available_gib, container=None, fail_windows=()):
        self.available, self.i, self.container, self.fail_windows, self.calls = list(available_gib), 0, container, set(fail_windows), 0
        self.lock = threading.Lock()

    def memory(self):
        with self.lock:
            n = self.calls
            self.calls += 1
            value = self.available[min(n, len(self.available) - 1)]
        if n in self.fail_windows:
            raise OSError("no memory reading")
        return {"available": int(value * GIB), "total": 16 * GIB, "commit_limit": 26 * GIB, "committed": 20 * GIB}

    def read(self):
        if isinstance(self.container, Exception):
            raise self.container
        return self.container or {"memory.current": 100 * MIB, "memory.peak": 120 * MIB, "memory.max": 1280 * MIB,
                                  "events": {"oom": 0, "oom_kill": 0, "max": 0}}


def sampler_for(fakes, tmp_path=None, **kw):
    abort = threading.Event()
    path = tmp_path / "samples.jsonl" if tmp_path else None
    interval = kw.pop("interval", 0.02)
    s = ramp.Sampler(path, {"app": fakes.read}, abort=abort, memory=fakes.memory, vmmem=lambda: 1 * GIB, interval=interval,
                     **kw)
    return s, abort


def run_for(sampler, ticks, timeout=10):
    sampler.start()
    end = time.monotonic() + timeout
    while sampler.ticks < ticks and time.monotonic() < end:
        time.sleep(0.01)
    sampler.stop()
    sampler.join(5)


def test_the_sampler_stops_the_load_on_three_low_samples_in_a_row_and_keeps_sampling(tmp_path):
    fakes = Fakes([5, 5, 1.9, 1.9, 1.9, 5, 5, 5])
    sampler, abort = sampler_for(fakes, tmp_path)
    run_for(sampler, 8)
    assert abort.is_set() and "3 samples in a row" in sampler.abort_reason
    assert sampler.ticks >= 8  # it went on recording after the stop
    lines = [json.loads(x) for x in (tmp_path / "samples.jsonl").read_text().splitlines()]
    assert len(lines) == sampler.ticks and lines[2]["windows"]["available"] < 2 * GIB
    assert abs(sampler.min_available - 1.9 * GIB) < 1


def test_the_sampler_does_not_stop_on_two_low_samples_or_on_a_dip_and_recovery():
    fakes = Fakes([5, 1.9, 1.9, 5, 1.9, 1.9, 5, 5, 5, 5])
    sampler, abort = sampler_for(fakes)
    run_for(sampler, 10)
    assert not abort.is_set() and sampler.abort_reason is None


def test_the_sampler_stops_the_load_on_an_out_of_memory_event():
    event = {"memory.current": 1 * GIB, "memory.peak": 1280 * MIB, "events": {"oom": 1, "oom_kill": 1, "max": 3}}
    sampler, abort = sampler_for(Fakes([5], event))
    run_for(sampler, 2)
    assert abort.is_set() and sampler.abort_reason.startswith("app: out-of-memory event")
    assert sampler.peaks["app"] == 1280 * MIB and sampler.last_events["app"]["oom_kill"] == 1


def test_the_sampler_stops_when_it_can_no_longer_take_samples_but_not_after_a_few_misses():
    sampler, abort = sampler_for(Fakes([5], OSError("docker exec failed")))
    run_for(sampler, 6)
    assert abort.is_set() and "can no longer be watched" in sampler.abort_reason
    sampler, abort = sampler_for(Fakes([5] * 12, fail_windows={1, 2, 3, 4, 6, 7}))  # four misses, a good one, two misses
    run_for(sampler, 12)
    assert not abort.is_set()


def test_the_sampler_keeps_its_two_second_beat_and_records_what_it_missed():
    # a tenth of a second stands in for the two seconds: the beat is kept to the clock, not stretched by each sample
    sampler, _ = sampler_for(Fakes([5]), interval=0.1)
    started = time.monotonic()
    run_for(sampler, 15)
    elapsed = time.monotonic() - started
    assert sampler.ticks >= 15 and 0.09 < sampler.max_gap < 0.3 and sampler.late == 0
    assert elapsed < 15 * 0.1 + 0.6  # fifteen beats took about fifteen intervals, with no drift
    slow = {"memory.current": 1, "events": {}}
    sampler, _ = sampler_for(Fakes([5], slow), interval=0.02)
    sampler.containers = {"app": lambda: time.sleep(0.15) or slow}  # a sample slower than the beat is counted as late
    run_for(sampler, 3)
    assert sampler.late >= 2 and sampler.max_gap >= 0.14


def test_the_sampler_tracks_peaks_and_writes_no_secret(tmp_path):
    secret = "hunter2-very-secret"
    sampler, _ = sampler_for(Fakes([5], OSError(f"docker exec failed with {secret}")), tmp_path, secrets=[secret],
                             failures=1000)
    run_for(sampler, 3)
    text = (tmp_path / "samples.jsonl").read_text()
    assert secret not in text and "[redacted]" in text
    good = {"memory.current": 200 * MIB, "memory.peak": 300 * MIB, "events": {"oom": 0, "oom_kill": 0}}
    sampler, _ = sampler_for(Fakes([5], good))
    run_for(sampler, 2)
    assert sampler.peaks["app"] == 300 * MIB


# --- reading a container and this computer ----------------------------------------------------------------------------

CGROUP_SAMPLE = """memory.current 654321
memory.peak 700000
memory.max 1342177280
memory.swap.current 0
pids.current 7
events
low 0
high 0
max 2
oom 0
oom_kill 0
oom_group_kill 0
stat
anon 500000
file 100000
shmem 0
kernel 4000
sock 0
cpu
usage_usec 1234567
rss
1 python VmRSS: 61000 kB
12 uvicorn VmRSS: 150000 kB
meminfo
MemTotal: 8000000 kB
MemAvailable: 6000000 kB
SwapTotal: 0 kB
"""


def test_a_containers_cgroup_text_is_read_into_numbers():
    got = ramp.parse_cgroup(CGROUP_SAMPLE)
    assert (got["memory.current"], got["memory.peak"], got["memory.max"], got["pids.current"]) == (654321, 700000, 1342177280, 7)
    assert got["events"]["max"] == 2 and got["events"]["oom_kill"] == 0 and got["stat"]["anon"] == 500000
    assert got["cpu_usec"] == 1234567 and got["rss"]["12"] == {"name": "uvicorn", "kb": 150000}
    assert got["meminfo"]["MemTotal"] == 8000000
    assert ramp.parse_cgroup("memory.max max\nmemory.peak\n")["memory.max"] == "max"


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a shell to run the script")
def test_the_script_run_in_a_container_works_on_a_made_up_cgroup_tree(tmp_path):
    cg, proc = tmp_path / "cg", tmp_path / "proc"
    (proc / "12").mkdir(parents=True)
    (proc / "self").mkdir()
    cg.mkdir()
    for name, value in {"memory.current": "654321", "memory.peak": "700000", "memory.max": "max", "memory.swap.current": "0",
                        "pids.current": "7"}.items():
        (cg / name).write_text(value + "\n")
    (cg / "memory.events").write_text("low 0\nhigh 0\nmax 1\noom 0\noom_kill 0\noom_group_kill 0\n")
    (cg / "memory.stat").write_text("anon 500000\nfile 100000\nshmem 0\nkernel 4000\nsock 0\nslab 1\n")
    (cg / "cpu.stat").write_text("usage_usec 1234567\nuser_usec 1\nsystem_usec 2\n")
    (proc / "12" / "comm").write_text("uvicorn\n")
    (proc / "12" / "status").write_text("Name:\tuvicorn\nVmRSS:\t  150000 kB\n")
    (proc / "meminfo").write_text("MemTotal:  8000000 kB\nMemAvailable:  6000000 kB\nBuffers: 1 kB\nCached: 5 kB\n")
    done = subprocess.run(["sh", "-c", ramp.CGROUP_SCRIPT], cwd=tmp_path, capture_output=True, text=True,
                          env={**os.environ, "CG": "cg", "PROC": "proc"}, timeout=30)
    got = ramp.parse_cgroup(done.stdout)
    assert done.returncode == 0, done.stderr
    assert (got["memory.current"], got["memory.peak"], got["memory.max"]) == (654321, 700000, "max")
    assert got["events"]["max"] == 1 and got["stat"]["anon"] == 500000 and "slab" not in got["stat"]
    assert got["cpu_usec"] == 1234567 and got["rss"] == {"12": {"name": "uvicorn", "kb": 150000}}
    assert got["meminfo"] == {"MemTotal": 8000000, "MemAvailable": 6000000, "Cached": 5}


def test_a_container_that_cannot_be_read_is_an_error_not_a_zero():
    class Done:
        returncode, stdout, stderr = 1, "", "no such container"

    with pytest.raises(OSError):
        ramp.read_container("x", runner=lambda *a, **k: Done())
    Done.returncode, Done.stdout = 0, "events\nlow 0\n"
    with pytest.raises(OSError):
        ramp.read_container("x", runner=lambda *a, **k: Done())


def test_the_virtual_machines_size_is_read_from_the_task_list():
    line = '"vmmemWSL.exe","9876","Services","0","1,967,452 K"\n'
    assert ramp.parse_tasklist(line) == 1967452 * 1024
    assert ramp.parse_tasklist("INFO: No tasks are running which match the specified criteria.\n") is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows memory counters")
def test_windows_memory_is_read_without_a_subprocess():
    memory = ramp.windows_memory()
    assert 0 < memory["available"] <= memory["total"] and 0 < memory["committed"] <= memory["commit_limit"]


def test_midnight_utc_is_avoided():
    import datetime

    at = lambda h, m: datetime.datetime(2026, 12, 3, h, m, tzinfo=datetime.timezone.utc)  # noqa: E731
    assert ramp.utc_midnight_soon(at(23, 30)) and ramp.utc_midnight_soon(at(23, 16))
    assert not ramp.utc_midnight_soon(at(23, 10)) and not ramp.utc_midnight_soon(at(9, 51))


# --- nothing secret is saved ------------------------------------------------------------------------------------------

def test_redaction_removes_secrets_urls_passwords_and_cookies(tmp_path):
    env = tmp_path / ".env.test"
    env.write_text("# a comment with PA_SESSION_SECRET=ignored-in-comment\nPA_SESSION_SECRET=session-secret-0123\n"
                   "PA_DB_PASSWORD=db-password-4567\nPA_MAIN_DATABASE_HOSTS=main-database.invalid\nSHORT_KEY=abc\n")
    secrets = ramp.load_secrets(env)
    assert sorted(secrets) == ["db-password-4567", "session-secret-0123"]
    text = ("url postgresql://pa:db-password-4567@db:5432/pa and again postgres://u:otherpass@h/x\n"
            "PA_SESSION_SECRET=session-secret-0123\nPA_API_TOKEN: tokenvalue\nSet-Cookie: pa_session=abc.def; Path=/\n"
            "Cookie: pa_session=zzz\nplain text stays: 15 messages\n"
            "and bare in a sentence: the secret is session-secret-0123, the password db-password-4567.\n")
    clean = ramp.redact(text, secrets)
    for leaked in ("db-password-4567", "session-secret-0123", "otherpass", "tokenvalue", "abc.def", "zzz"):
        assert leaked not in clean, (leaked, clean)
    assert "plain text stays: 15 messages" in clean and "main-database.invalid" not in "".join(secrets)
    assert "[redacted]" in clean


def test_what_the_harness_saves_is_scrubbed_and_the_scan_would_notice_a_leak(tmp_path):
    secret = "session-secret-0123"
    recorder = ramp.Recorder(tmp_path / "requests.jsonl", [secret])
    recorder.add(kind="message", guest="g1", note=f"the secret {secret} must not be written")
    recorder.close()
    log = ramp.Log(tmp_path / "run.log", [secret])
    log(f"cookie value {secret}")
    ramp.save_text(tmp_path / "x.log", f"line with {secret}", [secret])
    assert ramp.files_with_secrets(tmp_path, [secret]) == []
    (tmp_path / "leak.txt").write_text(f"oops {secret}")
    assert ramp.files_with_secrets(tmp_path, [secret]) == ["leak.txt"]
    assert ramp.load_secrets(tmp_path / "missing") == []


# --- the verdicts -----------------------------------------------------------------------------------------------------

def verdicts(peaks=None, events=None, restarts=None, counted=40, read_failures=0, errors=0, checks=None, abort=None, held=0):
    good = {"app": 700 * MIB, "db": 90 * MIB, "gate": 30 * MIB, "standin": 30 * MIB}
    load = {"budget": {"counted": counted}, "read_failures": read_failures, "model_errors": errors,
            "messages": {"held_back": held}}
    return ramp.evaluate({**good, **(peaks or {})}, events or {}, restarts or {}, load, checks or [("a", True, "")], abort)


def worst(lines):
    return "FAIL" if any(v == "FAIL" for v, _, _ in lines) else "WARN" if any(v == "WARN" for v, _, _ in lines) else "PASS"


def test_the_verdicts_follow_the_agreed_thresholds():
    assert worst(verdicts()) == "PASS"
    assert worst(verdicts({"app": 1023 * MIB})) == "PASS" and worst(verdicts({"app": 1024 * MIB})) == "WARN"
    assert worst(verdicts({"app": 1279 * MIB})) == "WARN" and worst(verdicts({"app": 1280 * MIB})) == "FAIL"
    assert worst(verdicts({"db": 199 * MIB})) == "PASS" and worst(verdicts({"db": 200 * MIB})) == "WARN"
    assert worst(verdicts({"gate": 128 * MIB})) == "FAIL"
    assert worst(verdicts(events={"app": {"oom_kill": 1}})) == "FAIL" and worst(verdicts(events={"db": {"oom": 1}})) == "FAIL"
    assert worst(verdicts(events={"app": {"max": 3}})) == "WARN" and worst(verdicts(restarts={"app": 1})) == "FAIL"
    assert worst(verdicts(counted=46)) == "PASS" and worst(verdicts(counted=47)) == "FAIL"
    assert worst(verdicts(read_failures=1)) == "FAIL" and worst(verdicts(errors=1)) == "FAIL"
    assert worst(verdicts(held=2)) == "WARN"  # held back and given back: a pacing warning, not a failure
    assert worst(verdicts(checks=[("a", True, ""), ("b", False, "")])) == "FAIL"
    assert worst(verdicts(abort="available RAM was under 2.0 GiB")) == "FAIL"
    assert worst(ramp.evaluate({}, {}, {}, {"budget": {"counted": 0}, "read_failures": 0, "model_errors": 0}, [], None)) == "FAIL"


# --- the Docker side, without Docker ----------------------------------------------------------------------------------

def test_the_project_is_made_with_both_compose_files_and_nothing_can_remove_a_volume():
    seen = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    stack = ramp.Stack("pa-ramp-0101-000000", runner=lambda args, **k: seen.append(args) or Done())
    stack.compose("up", "-d", "--no-build", "--pull", "never")
    stack.compose("down", "--timeout", "30")
    for args in seen:
        assert args[:2] == ["docker", "compose"] and args[args.index("-p") + 1] == "pa-ramp-0101-000000"
        files = [args[i + 1] for i, a in enumerate(args) if a == "-f"]
        assert [Path(f).name for f in files] == ["compose.yaml", "compose.loadtest.yaml"]
    for forbidden in (("down", "-v"), ("down", "--volumes"), ("rm", "-f"), ("volume", "rm"), ("up", "--remove-orphans"), ("prune",)):
        with pytest.raises(ValueError):
            stack.args(*forbidden)


def test_the_source_never_runs_a_container_removes_a_volume_or_prunes():
    source = (LOADTEST / "ramp.py").read_text(encoding="utf-8")
    assert not re.search(r"docker\(\s*[\"']run[\"']|\[\s*[\"']docker[\"']\s*,\s*[\"']run[\"']|[\"']docker[\"']\s*,\s*[\"']create", source)
    assert not re.search(r"volume[\"']\s*,\s*[\"'](rm|remove|prune)|system[\"']\s*,\s*[\"']prune|--volumes|\"-v\"[,)]\s*\"", source.replace(
        'FORBIDDEN = ("-v", "--volumes", "volume", "rm", "prune", "--remove-orphans")', ""))
    downs = re.findall(r'compose\("down"[^)]*\)', source)
    assert downs and all(call == 'compose("down", "--timeout", "30", ok=False)' for call in downs), downs
    for removes in ("rmtree", "unlink(", "os.remove", "shutil.move"):
        assert removes not in source, removes
    # a new project name every run, so it cannot meet a volume that is already there
    assert 'f"pa-ramp-{stamp}"' in source and "exist_ok=False" in source


def test_the_dry_run_prints_the_plan_and_touches_nothing(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("the dry run started a process")

    monkeypatch.setattr(ramp.subprocess, "run", refuse)
    monkeypatch.setattr(ramp.subprocess, "Popen", refuse)
    assert ramp.main(["--stamp", "0101-000000"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "pa-ramp-0101-000000_pgdata" in out and "compose.loadtest.yaml" in out
    assert "46 counted of the day's 50" in out and "stays" in out
    for forbidden in ("down -v", "--volumes", "prune", "docker run", "volume rm"):
        assert forbidden not in out


def test_the_gate_and_stand_in_logs_are_counted():
    gate_text = "model forwarded 200 12.0s\nmodel forwarded 200 20.0s\nmodel dropped by the app after 3.1s\nmodel failed OSError after 1.0s\n"
    got = ramp.gate_log_summary(gate_text)
    assert (got["forwarded"], got["dropped_by_app"], got["failed"], got["refused"], got["forwarded_p95_s"]) == (2, 1, 1, 0, 20.0)
    lines = [json.dumps({"event": "start", "id": 1, "tools": False, "in_flight": 1}),
             json.dumps({"event": "start", "id": 2, "tools": True, "in_flight": 2}),
             json.dumps({"event": "done", "id": 1}), json.dumps({"event": "disconnected", "id": 2}), "not json"]
    assert ramp.standin_log_summary("\n".join(lines)) == {"requests": 2, "done": 1, "disconnected": 1, "with_tools": 1,
                                                          "peak_in_flight": 2}


# --- the compose override ---------------------------------------------------------------------------------------------

def override() -> dict:
    yaml = pytest.importorskip("yaml")

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("!override", lambda loader, node: loader.construct_sequence(node))
    return yaml.load(OVERRIDE.read_text(encoding="utf-8"), Loader)


def test_the_override_changes_only_the_three_agreed_things():
    config = override()
    assert set(config) == {"services", "networks"} and set(config["services"]) == {"app", "gate", "standin"}
    assert set(config["services"]["app"]) == {"environment"}
    assert config["services"]["app"]["environment"] == {"PA_GUEST_TRUSTED_PROXIES": "172.30.1.2"}
    assert set(config["services"]["gate"]) == {"depends_on", "extra_hosts", "networks"}
    assert set(config["networks"]) == {"standin"} and "db" not in config["services"] and "volumes" not in config


def test_the_production_compose_file_keeps_its_trusted_proxy_setting_and_does_not_use_the_override():
    base = compose()
    assert base["services"]["app"]["environment"]["PA_GUEST_TRUSTED_PROXIES"] == "none"
    assert "standin" not in base["services"] and "standin" not in base["networks"]
    text = (DEPLOY / "compose.yaml").read_text(encoding="utf-8")
    assert "loadtest" not in text and "standin" not in text and "172.30.2." not in text


def test_the_gates_one_model_address_is_the_stand_in_and_its_other_address_is_unchanged():
    base, over = compose()["services"], override()["services"]
    standin_ip = over["standin"]["networks"]["standin"]["ipv4_address"]
    app_ip = base["app"]["networks"]["inner"]["ipv4_address"]
    assert over["gate"]["extra_hosts"] == [f"host.docker.internal:{standin_ip}", f"app:{app_ip}"]
    assert base["gate"]["extra_hosts"][1] == f"app:{app_ip}" and base["gate"]["extra_hosts"][0].endswith(":host-gateway")
    subnet = override()["networks"]["standin"]["ipam"]["config"][0]["subnet"]
    import ipaddress

    network = ipaddress.ip_network(subnet)
    gate_ip = over["gate"]["networks"]["standin"]["ipv4_address"]
    assert ipaddress.ip_address(standin_ip) in network and ipaddress.ip_address(gate_ip) in network and gate_ip != standin_ip
    for existing in compose()["networks"].values():  # no overlap with the demo's own networks
        for entry in (existing or {}).get("ipam", {}).get("config", []):
            assert not network.overlaps(ipaddress.ip_network(entry["subnet"]))
    env = over["standin"]["environment"]
    assert env == {"PA_STANDIN_BIND": standin_ip}
    import test_w9_gate as gate_tests

    # the gate asks for the model on its port 11434, and the stand-in listens there unless told otherwise
    assert gate_tests.gate.MODEL_PORT == 11434
    assert 'int(os.environ.get("PA_STANDIN_PORT", 11434))' in (LOADTEST / "standin" / "standin.py").read_text(encoding="utf-8")


def test_the_stand_in_has_no_published_port_no_way_out_and_nothing_extra():
    services, networks = override()["services"], override()["networks"]
    s = services["standin"]
    assert "ports" not in s and "network_mode" not in s and "extra_hosts" not in s and "dns" not in s
    assert set(s["networks"]) == {"standin"} and networks["standin"]["internal"] is True
    assert s["read_only"] is True and s["cap_drop"] == ["ALL"] and "cap_add" not in s and not s.get("privileged")
    assert s["security_opt"] == ["no-new-privileges:true"] and s["restart"] == "no"
    assert s["user"] == "10003:10003" and s["pids_limit"] == 64
    assert s["mem_limit"] == s["memswap_limit"] == "128m"
    assert s["volumes"] == ["./loadtest/standin:/standin:ro"]
    assert not any("docker.sock" in str(v) for v in s["volumes"])
    assert s["image"] == compose()["services"]["gate"]["image"]  # the image the gate runs: nothing to download
    assert s["command"] == ["python", "-E", "-s", "-B", "-u", "/standin/standin.py"]
    assert (LOADTEST / "standin" / "standin.py").is_file()


def test_the_documentation_says_what_the_simulated_visitor_addresses_do_and_do_not_test():
    for text in (OVERRIDE.read_text(encoding="utf-8"), (LOADTEST / "ramp.py").read_text(encoding="utf-8")):
        flat = " ".join(text.replace("#", " ").split())
        assert "X-Forwarded-For" in flat and "simulated" in flat and "198.51.100.0/24" in flat
        assert "rate-limit logic" in flat and "NOT test how Tailscale Funnel identifies a real visitor" in flat


def docker_json(tmp_path, *files):
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("no Docker command-line tool")
    env = tmp_path / "env"
    env.write_text("PA_SESSION_SECRET=dummy-not-a-secret-xx\nPA_DB_PASSWORD=dummy-not-a-secret\nPA_MAIN_DATABASE_HOSTS=main-db.invalid\n")
    args = [docker, "compose", "--env-file", str(env)]
    for f in files:
        args += ["-f", str(f)]
    done = subprocess.run(args + ["config", "--format", "json"], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-500:]
    return json.loads(done.stdout)


def hosts(value) -> dict:
    if isinstance(value, dict):
        return {k: (v if isinstance(v, str) else v[0]) for k, v in value.items()}
    return dict(re.split(r"[=:]", item, maxsplit=1) for item in value)


def test_rendered_the_override_changes_no_memory_limit_worker_volume_or_security_setting(tmp_path):
    base = docker_json(tmp_path, DEPLOY / "compose.yaml")
    both = docker_json(tmp_path, DEPLOY / "compose.yaml", OVERRIDE)
    b, o = base["services"], both["services"]
    assert set(o) == set(b) | {"standin"}
    assert o["db"] == b["db"]  # the database service is exactly as it was
    for name in ("app", "gate", "db"):  # memory and swap, process limits, hardening
        for key in ("mem_limit", "memswap_limit", "pids_limit", "cap_add", "cap_drop", "read_only", "security_opt", "user",
                    "restart", "image", "command", "entrypoint", "ports", "volumes", "healthcheck"):
            assert o[name].get(key) == b[name].get(key), (name, key)
    assert (o["app"]["mem_limit"], o["app"]["memswap_limit"]) == ("1342177280", "1342177280")
    assert (o["db"]["mem_limit"], o["db"]["memswap_limit"]) == ("268435456", "268435456")
    assert (o["gate"]["mem_limit"], o["gate"]["memswap_limit"]) == ("134217728", "134217728")
    assert b["app"].get("command") is None and o["app"].get("command") is None  # the image's --workers 2 stays
    env_b, env_o = dict(b["app"]["environment"]), dict(o["app"]["environment"])
    assert (env_b.pop("PA_GUEST_TRUSTED_PROXIES"), env_o.pop("PA_GUEST_TRUSTED_PROXIES")) == ("none", "172.30.1.2")
    assert env_b == env_o  # every quota and limit
    assert o["app"]["networks"] == b["app"]["networks"]
    assert hosts(o["gate"]["extra_hosts"]) == {"host.docker.internal": "172.30.2.10", "app": "172.30.1.3"}
    assert set(o["gate"]["networks"]) == set(b["gate"]["networks"]) | {"standin"}
    assert set(o["gate"]["depends_on"]) == {"app", "standin"}
    assert both["volumes"] == base["volumes"] and set(both["volumes"]) == {"pgdata"}  # no new volume
    assert set(both["networks"]) == set(base["networks"]) | {"standin"}
    for name in base["networks"]:
        assert both["networks"][name] == base["networks"][name]
    assert both["networks"]["standin"]["internal"] is True
    standin_service = o["standin"]
    assert not standin_service.get("ports") and set(standin_service["networks"]) == {"standin"}
    assert (standin_service["mem_limit"], standin_service["memswap_limit"]) == ("134217728", "134217728")


# --- a scaled-down run of the whole plan against the real app, through the real gate ----------------------------------

@contextlib.contextmanager
def rehearsal(tmp_path, monkeypatch, speed=0.05):
    import uvicorn
    from test_api_w2 import env_for
    from test_api_w3 import SESSION_SECRET

    from personal_agent.api import create_app
    from personal_agent.api.config import load_config

    with running_standin(speed=speed) as stand, model_gate(("127.0.0.1", stand.server_port)) as gate_server:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        wanted = compose()["services"]["app"]["environment"]
        keep = {k: str(v) for k, v in wanted.items() if k.startswith(("PA_GUEST_", "PA_DEMO_", "PA_USAGE_"))}
        keep["PA_GUEST_TRUSTED_PROXIES"] = "127.0.0.1"  # here the app sees the harness itself, not the gate
        env = env_for(tmp_path, PA_API_PUBLIC_URL=f"http://localhost:{port}", PA_SESSION_SECRET=SESSION_SECRET,
                      PA_MODEL_PROVIDER="ollama", PA_OLLAMA_BASE_URL=f"http://127.0.0.1:{gate_server.server_port}",
                      PA_OLLAMA_MODEL=MODEL, PA_SHARED_STATE=str(wanted["PA_SHARED_STATE"]), **keep)
        monkeypatch.setenv("PA_DEMO_ROOT", env["PA_DEMO_ROOT"])
        cfg = load_config(env)
        assert (cfg.guest.daily_messages, cfg.guest.total_daily_messages, cfg.guest.max_active) == (15, 50, 10)
        app = create_app(cfg)
        app.state.guests.ensure_schema()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", loop="asyncio",
                                               proxy_headers=False))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        assert _wait_for(lambda: server.started, 60), "the app did not start"
        try:
            yield f"http://127.0.0.1:{port}", f"http://localhost:{port}", cfg, stand, SESSION_SECRET
        finally:
            server.should_exit = True
            thread.join(30)
            app.state.chat_hub.close()
            app.state.task_hub.close()


def guest_message_total(cfg) -> tuple[int, int]:
    """(what the guests' own counters add up to, the shared day total all guests count against: the 50)."""
    from test_guest_mode import rows

    own = rows(cfg, "SELECT COALESCE(SUM(messages), 0) FROM pa_guests")[0][0]
    shared = rows(cfg, "SELECT COALESCE(SUM(requests), 0) FROM pa_usage_totals WHERE scope = 'guest_messages'")
    return own, shared[0][0] if shared else 0


# The app caps the guests' per-minute tokens at 8000 and will not take more, and a message reserves more of that than the
# stand-in's own count suggests (a ninth message inside a minute was held back). So this rehearsal cannot be squeezed faster
# than the plan sends: it keeps the real limits and sends a model message every 10 s (6 a minute; the plan sends at most 2),
# with a shorter soak of the same shape: 6 messages, 3 dropped on purpose, one probe by another guest and one by the same
# guest. The plan's own arithmetic (20 soak messages) is checked above.
REHEARSAL = ramp.Schedule(ramp_step_s=10.0, soak_s=60.0, message_every_s=10.0, read_every_s=0.5, cancel_at=(5.0, 25.0, 45.0),
                          probe_after_s=0.2, same_guest_at=(2,))


def test_the_whole_plan_runs_against_the_real_app_through_the_real_gate(tmp_path, monkeypatch, capsys):
    with rehearsal(tmp_path, monkeypatch) as (base, origin, cfg, stand, secret):
        recorder = ramp.Recorder(tmp_path / "requests.jsonl", [secret])
        budget = ramp.Budget()
        load = ramp.Load(base, origin, REHEARSAL, budget, recorder)
        load.run()
        recorder.close()
        counted_by_the_app = guest_message_total(cfg)
    failed = [c for c in load.checks if not c[1]]
    assert not failed, failed
    summary = ramp.summarize(recorder, budget)
    snapshot = budget.snapshot()
    assert len(load.guests) == 10 and snapshot["counted"] <= ramp.CEILING and snapshot["in_flight"] == 0
    own, shared = counted_by_the_app
    assert own == shared == snapshot["counted"]  # what the app counted is what the harness counted
    assert 26 <= shared <= 26 + 2  # 10 to-dos, 10 ramp messages, 6 soak messages (3 dropped ones included), a probe may land
    assert shared <= ramp.DAILY_MESSAGES - 4  # and the shared 50 a day keeps its margin
    assert summary["messages"].get("answer", 0) == 10 + 3  # the ramp's, and the soak's 6 less the 3 dropped on purpose
    assert summary["messages"].get("aborted") == 3 and summary["messages"].get("busy_self") == 1
    assert summary["messages"].get("busy_provider", 0) >= 5 + 1  # 5 in the ramp, 1 in the soak
    assert summary["messages"].get("limit", 0) == 0 and summary["model_errors"] == 0 and summary["read_failures"] == 0
    assert summary["messages"].get("held_back", 0) == 0  # at the real pace the per-minute budget never holds one back
    assert summary["reads"] > 100 and summary["read_seconds"]["p95"] is not None
    # the model was reached only by messages that routed to the streaming chat: no tool request, nothing malformed
    log = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{"t": ')]
    with_tools = [e for e in log if e.get("event") == "start" and e.get("tools")]
    assert stand.stats["tools"] == 0, with_tools
    assert stand.stats["rejected"] == 0 and stand.stats["peak_in_flight"] <= 2
    assert stand.stats["requests"] >= summary["messages"]["answer"] + 3
    # what the harness wrote holds no secret and no cookie, and names guests g1..g10 only
    assert ramp.files_with_secrets(tmp_path, [secret]) == []
    text = (tmp_path / "requests.jsonl").read_text()
    assert "pa_session" not in text and re.findall(r'"guest": "(g\d+)"', text) and \
        {g for g in re.findall(r'"guest": "(g\d+)"', text)} <= {f"g{n}" for n in range(1, 12)} | {"g99"}


def test_the_harness_stops_at_the_ceiling_even_with_the_real_app_ready_to_accept_more(tmp_path, monkeypatch):
    with rehearsal(tmp_path, monkeypatch) as (base, origin, cfg, stand, secret):
        budget = ramp.Budget(ceiling=12)
        recorder = ramp.Recorder()
        load = ramp.Load(base, origin, REHEARSAL, budget, recorder)
        load.run()
        counted_by_the_app = guest_message_total(cfg)
    assert load.stopped_by_ceiling and budget.snapshot()["counted"] == 12 and budget.snapshot()["in_flight"] == 0
    assert counted_by_the_app == (12, 12)  # the app never saw a 13th
    assert len(load.guests) < ramp.GUESTS and not any(r.get("purpose") == "soak" for r in recorder.rows)
