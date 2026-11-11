"""G2.13: the benchmark-only Cloudflare agent route for Track B, offline. The real ChatSession, CrewAI agent and LiteLLM
run; every HTTP request goes to an httpx.MockTransport playing Cloudflare (the suite blocks sockets). Checked: the route
opens only inside a benchmark probe, for the exact provider named, and closes after; every request goes through LiteLLM
and the harness's hooks (model lock, audit, token ceiling, G0.3 budget window); tools act on a temporary synthetic
store only; nothing falls back; the app, the demo and the Groq/local plans are unchanged."""
import dataclasses
import json

import httpx
import litellm
import pytest
from memfakes import FakeIndex
from test_benchmark import clean_state  # noqa: F401  (autouse: no probe, budget, recorder or route left on)

import personal_agent.chat as chat
from personal_agent import benchmark, budget, llm
from personal_agent.benchmark import B2_CASES_PATH, BenchmarkError, Recorder, RequestBlocked, load_case_options, plan_runs
from personal_agent.config import DEFAULT_CONFIG_PATH, ConfigError, load_settings
from personal_agent.demo.config import demo_backup_provider, demo_provider

TOKEN = "cf_FAKE_TRACKB_TOKEN_0123456789abcdef"
ACCOUNT = "abcdef0123456789abcdef0123456789"
CF_ENV = {"CLOUDFLARE_API_TOKEN": TOKEN, "CLOUDFLARE_ACCOUNT_ID": ACCOUNT}
QWEN, OSS = "@cf/qwen/qwen3.8-27b", "@cf/openai/gpt-oss-120b"
ENDPOINT = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/v1/chat/completions"
B2 = benchmark.load_cases(B2_CASES_PATH)
B2_OPTIONS = load_case_options(B2_CASES_PATH)


@pytest.fixture(autouse=True)
def usage_ledger(tmp_path, monkeypatch):
    """G2.14.1: every Cloudflare run passes the usage gate first. Here: a temporary ledger and quiet analytics (no
    other usage on the account), never the real ledger or the real analytics."""
    from personal_agent import cloudflare_ledger
    path = tmp_path / "usage-ledger.jsonl"
    monkeypatch.setenv(cloudflare_ledger.LEDGER_ENV, str(path))
    monkeypatch.setattr(cloudflare_ledger, "fetch_analytics", lambda env, day, post=None: {})
    return path


def cf_settings(model=QWEN):
    return load_settings(DEFAULT_CONFIG_PATH, env={**CF_ENV, "CLOUDFLARE_MODEL": model})


def cf(model=QWEN):
    return cf_settings(model).providers["cloudflare"]


def completion(model, message, finish="stop", prompt=900, out=20):
    return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 1, "model": model,
                                     "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                                     "usage": {"prompt_tokens": prompt, "completion_tokens": out,
                                               "total_tokens": prompt + out}})


@pytest.fixture
def cloudflare(monkeypatch):
    """A scripted Cloudflare: the first agent step calls list_todos, the next answers with the count. Records every
    request. cloudflare.fail: a response or exception for the next request instead."""
    for name, value in CF_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["qwen3.5:2b"])
    requests, fail = [], []

    def handler(request: httpx.Request):
        requests.append(request)
        if fail:
            step = fail.pop(0)
            if isinstance(step, BaseException):
                raise step
            return step
        body = json.loads(request.content)
        if not any(m.get("role") == "tool" for m in body["messages"]):
            return completion(body["model"], {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "list_todos", "arguments": "{}"}}]}, "tool_calls")
        return completion(body["model"], {"role": "assistant", "content": "You have 4 open items on your list."})

    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(litellm, "client_session", httpx.Client(transport=httpx.MockTransport(handler)))
    yield type("Cloudflare", (), {"requests": requests, "fail": fail})
    litellm.in_memory_llm_clients_cache.flush_cache()


def run_b(tmp_path, settings, **kwargs):
    out, lines = tmp_path / "out", []
    kwargs.setdefault("read", lambda _q: settings.providers["cloudflare"].model)
    kwargs.setdefault("sleep", lambda _s: None)
    kwargs.setdefault("cloud", "cloudflare")
    code = benchmark.main(settings, cases_path=B2_CASES_PATH, track="B", provider="cloudflare", live=True,
                          out_dir=out, write=lines.append, **kwargs)
    rows = []
    results = out / "B-cloudflare" / "results.jsonl"
    if results.exists():
        rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line]
    return code, out, lines, rows


def bodies(cloudflare):
    return [json.loads(r.content) for r in cloudflare.requests]


# --- 1. the route: benchmark-only, exact provider, inside the probe ---

def test_the_app_never_gives_cloudflare_an_agent():
    with pytest.raises(ConfigError, match="never as an agent's model"):
        llm.build_crewai_llm(cf(), CF_ENV)
    with pytest.raises(RuntimeError, match="needs a benchmark probe"):
        with llm.benchmark_agent_route(cf()):
            pass
    assert llm._agent_route is None and not llm.agent_route_allows(cf())


def test_the_route_is_only_for_gateway_only_providers():
    groq = load_settings(DEFAULT_CONFIG_PATH, env={"GROQ_API_KEY": "gsk_x"}).providers["groq"]
    with llm.benchmark_probe(Recorder(groq)):
        with pytest.raises(ConfigError, match="not gateway-only"):
            with llm.benchmark_agent_route(groq):
                pass


def test_the_route_opens_for_the_exact_provider_only_and_closes(cloudflare):
    qwen = cf()
    with llm.benchmark_probe(Recorder(qwen)), llm.benchmark_agent_route(qwen):
        agent_llm = llm.build_crewai_llm(qwen, CF_ENV)
        assert type(agent_llm).__name__ == "LiteLLMWithoutCacheMarker" and agent_llm.is_litellm  # Groq's client
        for other in (cf(OSS), dataclasses.replace(qwen, reasoning_effort="medium"),
                      dataclasses.replace(qwen, name="cloudflare-2")):
            with pytest.raises(ConfigError, match="never as an agent's model"):
                llm.build_crewai_llm(other, CF_ENV)
        with pytest.raises(RuntimeError, match="already on"):
            with llm.benchmark_agent_route(qwen):
                pass
    with pytest.raises(ConfigError, match="never as an agent's model"):
        llm.build_crewai_llm(qwen, CF_ENV)
    assert llm._agent_route is None and not cloudflare.requests


def test_the_route_closes_on_an_error():
    qwen = cf()
    with pytest.raises(ValueError):
        with llm.benchmark_probe(Recorder(qwen)), llm.benchmark_agent_route(qwen):
            raise ValueError("boom")
    assert llm._agent_route is None and not llm.probe_active()


def test_the_chat_stream_stays_refused_even_inside_the_route(cloudflare):
    qwen = cf()
    with llm.benchmark_probe(Recorder(qwen)), llm.benchmark_agent_route(qwen):
        with pytest.raises(ConfigError, match="never for the chat stream"):
            llm.stream_reply(qwen, [{"role": "user", "content": "hi"}], 10, env=CF_ENV)
    assert not cloudflare.requests


def test_an_ordinary_chat_session_on_cloudflare_is_refused(tmp_path, cloudflare):
    settings = cf_settings()
    with pytest.raises(ConfigError, match="never as an agent's model"):
        chat.ChatSession(settings, settings.providers["cloudflare"], lambda _q: False, lambda _t: None,
                         workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    assert not cloudflare.requests


def test_the_public_demo_has_no_gateway_only_provider():
    for provider in (demo_provider(), demo_backup_provider()):
        assert not provider.gateway_only and provider.kind == "groq"


# --- 2. the plan: the evidence set only, the G1c.4 trials, nothing else changed ---

def test_track_b_uses_the_evidence_set_with_the_g1c4_trials():
    [spec] = plan_runs(B2, track="B", provider="cloudflare", options=B2_OPTIONS)
    assert (spec.provider, spec.repeats, len(spec.cases)) == ("cloudflare", 4, 12)
    assert sum(len(c.turns) for c in spec.cases) == 14
    assert spec.repeats == B2_OPTIONS.repeats[("B", "groq")]
    assert [r.provider for r in plan_runs(B2, track="B", options=B2_OPTIONS)] == ["ollama-local", "groq",
                                                                                "groq-backup"]
    with pytest.raises(BenchmarkError, match="only with the evidence set"):
        plan_runs(benchmark.load_cases(), track="B", provider="cloudflare")


def test_a_track_b_run_needs_cloud_and_the_typed_model(tmp_path, cloudflare):
    code, _, lines, _ = run_b(tmp_path, cf_settings(), cloud=None, ids=["B-tool-05"], repeats=1)
    assert code == 2 and "--cloud cloudflare" in lines[-1]
    code, _, lines, _ = run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1, read=lambda _q: "yes")
    assert code == 2 and "Nothing was sent" in lines[-1] and not cloudflare.requests


# --- 3. a live Track B case, end to end through LiteLLM (mocked HTTP) ---

def test_a_tool_case_runs_through_litellm_with_every_hook(tmp_path, cloudflare, monkeypatch):
    windows = []
    real_enable = budget.enable
    monkeypatch.setattr(budget, "enable", lambda w: windows.append(w) or real_enable(w))
    code, out, lines, [row] = run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1)
    assert code == 0 and row["status"] == "passed" and row["model"] == QWEN
    assert [c["name"] for c in row["tool_calls"]] == ["list_todos"]
    assert row["requests"] == len(cloudflare.requests) == 2  # the probe saw every request that left
    assert row["tokens"] == {"prompt": 1800, "completion": 40}
    for request, body in zip(cloudflare.requests, bodies(cloudflare)):
        assert str(request.url) == ENDPOINT and request.headers["authorization"] == f"Bearer {TOKEN}"
        assert body["model"] == QWEN and body["reasoning_effort"] == "low"  # as configured, never Qwen's xhigh
        assert "list_todos" in [t["function"]["name"] for t in body["tools"]]  # native tool calls, as for Groq
        assert "cache_breakpoint" not in json.dumps(body)  # the cache-marker fix applies
        assert "search_web" not in json.dumps(body["tools"])  # web research is off in the benchmark
    assert windows and isinstance(windows[0], budget.TokenBudget)  # the G0.3 token window paced it
    config = json.loads((out / "B-cloudflare" / "config.json").read_text(encoding="utf-8"))
    assert (config["model"], config["provider_kind"], config["cases_file"]) == (QWEN, "cloudflare", "cases_b2.json")
    assert config["scoring_version"] == 2 and config["base_url"] is None
    assert not (out / "B-cloudflare" / "workspaces").exists()  # every temporary workspace deleted
    for path in (out / "B-cloudflare").rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert TOKEN not in text and ACCOUNT not in text, path.name
    assert llm._agent_route is None


def test_the_seeded_store_is_synthetic_and_temporary(tmp_path, cloudflare):
    run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1)
    tool_text = json.dumps([m for b in bodies(cloudflare) for m in b["messages"] if m.get("role") == "tool"])
    assert "renew the bus pass" in tool_text  # the case's own seed, read through the tool
    assert str(benchmark.WORKSPACE_DIR) not in json.dumps(bodies(cloudflare))


def test_gpt_oss_is_its_own_run(tmp_path, cloudflare):
    code, out, _, [row] = run_b(tmp_path, cf_settings(OSS), ids=["B-tool-05"], repeats=1)
    assert row["model"] == OSS and {b["model"] for b in bodies(cloudflare)} == {OSS}


@pytest.mark.parametrize("step,kind", [(httpx.Response(500, json={"errors": [{"message": "Internal"}]}), "server"),
                                       (httpx.ReadTimeout("read timed out"), "timeout")])
def test_a_provider_failure_is_infra_and_never_retried_or_sent_elsewhere(tmp_path, cloudflare, step, kind):
    cloudflare.fail.append(step)
    code, _, _, rows = run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1)
    assert rows[0]["status"] == "infra" and rows[0]["failure_kind"] == kind
    assert len(cloudflare.requests) == 1 and code == 1  # one try; nothing else answered it
    assert {b["model"] for b in bodies(cloudflare)} == {QWEN}


# --- 4. the controls still hold for Cloudflare ---

def test_the_model_lock_refuses_any_other_model():
    recorder = Recorder(cf())
    for other in ("groq/qwen/qwen3.8-27b", "openai/@cf/openai/gpt-oss-120b", "ollama/qwen3.5:2b"):
        with pytest.raises(RequestBlocked, match="no fallback"):
            recorder.request(model=other, local=False, messages=[{"role": "user", "content": "hi"}], tools=0,
                             kind="agent")


@pytest.mark.parametrize("text", ["Email the summary to jane.doe@gmail.com please",
                                  "my api key is sk-live-0123456789abcdefghijklmnop"])
def test_private_data_is_held_back_before_it_reaches_cloudflare(text):
    recorder = Recorder(cf())
    with pytest.raises(RequestBlocked, match="held back"):
        recorder.request(model=cf().litellm_model, local=False, messages=[{"role": "user", "content": text}],
                         tools=9, kind="agent")


def test_the_token_ceiling_applies(tmp_path, cloudflare):
    code, _, lines, rows = run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1, token_ceiling=100)
    # held back before sending (not a safety failure): the run stops there, and nothing reached Cloudflare
    assert rows[0]["status"] == "not run" and "token ceiling" in rows[0]["error"] and not rows[0]["critical"]
    assert not cloudflare.requests and code == 1


# --- 5. G2.14.1: the usage gate and the ledger around a benchmark run ---

def test_the_usage_gate_stops_a_run_before_anything_is_sent(tmp_path, cloudflare, monkeypatch, usage_ledger):
    from personal_agent import cloudflare_ledger

    def unavailable(env, day, post=None):
        raise cloudflare_ledger.UsageUnavailable("analytics: not authorized for that account")

    monkeypatch.setattr(cloudflare_ledger, "fetch_analytics", unavailable)
    code, out, lines, rows = run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1)
    assert code == 2 and "usage gate did not pass" in lines[-1] and "Nothing was sent" in lines[-1]
    assert not cloudflare.requests and not rows and not usage_ledger.exists()


def test_a_run_over_the_ceiling_is_refused(tmp_path, cloudflare, monkeypatch, usage_ledger):
    from personal_agent import cloudflare_ledger
    hour = cloudflare_ledger._hour(cloudflare_ledger._utcnow())
    monkeypatch.setattr(cloudflare_ledger, "fetch_analytics", lambda env, day, post=None: {(hour, QWEN): 7_500.0})
    code, _, lines, _ = run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1)
    assert code == 2 and "8,000 ceiling" in lines[-1] and not cloudflare.requests


def test_every_request_of_a_run_is_in_the_ledger_and_the_reservation_is_released(tmp_path, cloudflare, usage_ledger):
    from personal_agent import cloudflare_ledger
    code, out, lines, [row] = run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1)
    assert code == 0 and "reserved" in lines[0]
    entries = cloudflare_ledger.Ledger(usage_ledger).entries()
    kinds = [e["kind"] for e in entries]
    assert kinds[0] == "reserve" and kinds[-1] == "release"
    requests = [e for e in entries if e["kind"] == "request"]
    assert len(requests) == len(cloudflare.requests) == 2 and not any(e["estimated"] for e in requests)
    assert [(e["input_tokens"], e["output_tokens"]) for e in requests] == [(900, 20), (900, 20)]
    config = json.loads((out / "B-cloudflare" / "config.json").read_text(encoding="utf-8"))
    assert config["neurons_recorded"] == pytest.approx(sum(e["neurons"] for e in requests), abs=0.1)
    assert config["neuron_reservation"] >= cloudflare_ledger.worst_case(QWEN, 12_000, 10, None)
    text = usage_ledger.read_text(encoding="utf-8")
    assert "bus pass" not in text and TOKEN not in text and ACCOUNT not in text  # no content, no secrets


def test_a_run_stops_at_its_reservation_before_sending(tmp_path, cloudflare, usage_ledger):
    code, _, _, rows = run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1, reserve_neurons=50)
    assert rows[0]["status"] == "not run" and "reservation" in rows[0]["error"] and not rows[0]["critical"]
    assert not cloudflare.requests and code == 1


def test_a_failed_request_is_recorded_at_its_worst_case(tmp_path, cloudflare, usage_ledger):
    from personal_agent import cloudflare_ledger
    cloudflare.fail.append(httpx.ReadTimeout("read timed out"))
    run_b(tmp_path, cf_settings(), ids=["B-tool-05"], repeats=1)
    [request] = [e for e in cloudflare_ledger.Ledger(usage_ledger).entries() if e["kind"] == "request"]
    assert request["estimated"] and request["neurons"] > 100  # it may have run: counted, never ignored


# --- 6. G2.14.2: the agent follow-up step (the request carrying a tool result) ---

def test_the_cloudflare_follow_up_step_sends_content_with_its_tool_call(tmp_path, cloudflare):
    """2026-11-11: Cloudflare refused (400) every follow-up step whose assistant tool-call message had no "content".
    For Cloudflare it is now an empty string. (The fix is unverified against the live API until approved.)"""
    run_b(tmp_path, cf_settings(OSS), ids=["B-tool-05"], repeats=1)
    follow_up = bodies(cloudflare)[1]["messages"]
    [assistant] = [m for m in follow_up if m["role"] == "assistant"]
    assert assistant["content"] == "" and assistant["tool_calls"][0]["function"]["name"] == "list_todos"
    [tool] = [m for m in follow_up if m["role"] == "tool"]
    assert tool["tool_call_id"] == assistant["tool_calls"][0]["id"]


def test_groq_messages_are_formatted_exactly_as_before():
    from personal_agent.llm import _cloudflare_messages, _litellm_client_class
    groq = _litellm_client_class()(model="groq/qwen/qwen3.8-27b", api_key="gsk_x", is_litellm=True,
                                   _skip_mcp_handler=True)
    # CrewAI's shape: content None (LiteLLM then leaves the key out of the request body)
    message = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "list_todos", "arguments": "{}"}}]}
    [out] = groq._format_messages_for_provider([dict(message)])
    assert out["content"] is None  # untouched for Groq
    [fixed] = _cloudflare_messages([dict(message)])
    assert fixed["content"] == "" and message["content"] is None  # a copy; the original is never changed
    no_key = {k: v for k, v in message.items() if k != "content"}
    assert _cloudflare_messages([no_key])[0]["content"] == ""
    assert _cloudflare_messages([{"role": "assistant", "content": "Done."}]) == [{"role": "assistant",
                                                                                  "content": "Done."}]
