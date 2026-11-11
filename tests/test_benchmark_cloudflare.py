"""G2.12: Cloudflare Workers AI on benchmark Track A only, named explicitly, one model per run, offline. LiteLLM's real
OpenAI-compatible path runs, but every HTTP request goes to an httpx.MockTransport (the suite blocks sockets). The
default plan, the Groq and local runs, the cases and the scoring are unchanged."""
import json

import httpx
import litellm
import pytest
from test_benchmark import clean_state  # noqa: F401  (autouse fixture: no probe, budget or recorder left on)

from personal_agent import benchmark
from personal_agent.benchmark import BenchmarkError, load_cases, plan_runs, resolve_provider
from personal_agent.cloud_gateway import CLOUD_MAX_TOKENS, CLOUD_SYSTEM_PROMPT
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings

TOKEN = "cf_FAKE_BENCH_TOKEN_0123456789abcdef"
ACCOUNT = "fedcba9876543210fedcba9876543210"
CF_ENV = {"CLOUDFLARE_API_TOKEN": TOKEN, "CLOUDFLARE_ACCOUNT_ID": ACCOUNT}
QWEN, OSS = "@cf/qwen/qwen3.8-27b", "@cf/openai/gpt-oss-120b"
CASES = load_cases()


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


@pytest.fixture
def http(monkeypatch):
    for name, value in CF_ENV.items():
        monkeypatch.setenv(name, value)
    requests, responses = [], []

    def handler(request: httpx.Request):
        requests.append(request)
        step = responses.pop(0) if responses else None
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, httpx.Response):
            return step
        sent = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 1, "model": sent["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "no"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 3, "total_tokens": 53}})

    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(litellm, "client_session", httpx.Client(transport=httpx.MockTransport(handler)))
    yield type("Http", (), {"requests": requests, "responses": responses})
    litellm.in_memory_llm_clients_cache.flush_cache()


def run(tmp_path, settings, **kwargs):
    out, lines = tmp_path / "out", []
    kwargs.setdefault("read", lambda _q: settings.providers["cloudflare"].model)
    kwargs.setdefault("sleep", lambda _s: None)
    code = benchmark.main(settings, out_dir=out, write=lines.append, **kwargs)
    return code, out, lines


# --- the plan: explicit, Track A only ---

def test_the_default_plan_never_includes_cloudflare():
    runs = plan_runs(CASES)
    assert ("cloudflare" not in {r.provider for r in runs})
    assert [(r.track, r.provider) for r in plan_runs(CASES, track="A")] == [
        ("A", "ollama-local"), ("A", "groq"), ("A", "groq-backup")]


def test_cloudflare_runs_track_a_when_named_with_the_groq_repeats():
    [spec] = plan_runs(CASES, track="A", provider="cloudflare")
    assert (spec.track, spec.provider, spec.repeats) == ("A", "cloudflare", 3)
    assert spec.repeats == benchmark.REPEATS[("A", "groq")] == benchmark.REPEATS[("A", "groq-backup")]
    assert [c.id for c in spec.cases] == [c.id for c in CASES if c.track == "A"]


@pytest.mark.parametrize("track", ["B", "G", None])
def test_cloudflare_never_runs_gates_or_the_g06_track_b(track):
    """G2.13: Track B only with the evidence set (cases_b2.json); never with cases.json, never gates or every track."""
    with pytest.raises(BenchmarkError, match="only when named|only with the evidence set"):
        plan_runs(CASES, track=track, provider="cloudflare")
    with pytest.raises(BenchmarkError, match="only with the evidence set"):
        resolve_provider(cf_settings(), "cloudflare", "B")


def test_the_provider_must_be_cloudflare_on_its_own_host():
    assert resolve_provider(cf_settings(OSS), "cloudflare", "A").model == OSS
    s = cf_settings()
    wrong = s.__class__(**{**s.__dict__, "providers": {**s.providers, "cloudflare": s.providers["groq"]}})
    with pytest.raises(BenchmarkError, match="must be a Cloudflare Workers AI model on api.cloudflare.com"):
        resolve_provider(wrong, "cloudflare", "A")
    assert benchmark.KIND_HOSTS["groq"] == benchmark.CLOUD_HOSTS  # the Groq runs reach what they always did


# --- a live Track A run, end to end (mocked HTTP) ---

def test_a_track_a_run_sends_the_gateway_payload_to_the_chosen_model_only(tmp_path, http):
    settings = cf_settings(OSS)
    asked = []
    code, out, lines = run(tmp_path, settings, track="A", provider="cloudflare", live=True, cloud="cloudflare",
                           ids=["A-reason-01", "A-instr-01"], repeats=1, read=lambda q: asked.append(q) or OSS)
    assert "openai/gpt-oss-120b on Cloudflare Workers AI" in asked[0]
    assert len(http.requests) == 2
    for request in http.requests:  # the cloud gateway's exact payload, this model, one try each
        sent = json.loads(request.content)
        assert str(request.url) == f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/v1/chat/completions"
        assert sent["model"] == OSS and sent["max_tokens"] == CLOUD_MAX_TOKENS and "tools" not in sent
        assert sent["messages"][0] == {"role": "system", "content": CLOUD_SYSTEM_PROMPT} and len(sent["messages"]) == 2
    rows = [json.loads(line) for line in (out / "A-cloudflare" / "results.jsonl").read_text(encoding="utf-8")
            .splitlines()]
    assert [r["model"] for r in rows] == [OSS, OSS] and all(r["provider"] == "cloudflare" for r in rows)
    assert rows[0]["tokens"] == {"prompt": 50, "completion": 3}
    config = json.loads((out / "A-cloudflare" / "config.json").read_text(encoding="utf-8"))
    assert (config["model"], config["provider_kind"], config["base_url"]) == (OSS, "cloudflare", None)
    assert config["max_tokens"] == CLOUD_MAX_TOKENS and config["reasoning_effort"] == "low"
    for path in (out / "A-cloudflare").rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert TOKEN not in text and ACCOUNT not in text, path.name


def test_a_provider_failure_is_infra_never_retried_or_sent_elsewhere(tmp_path, http):
    http.responses[:] = [httpx.Response(500, json={"errors": [{"message": "Internal"}]})]
    code, out, _ = run(tmp_path, cf_settings(), track="A", provider="cloudflare", live=True, cloud="cloudflare",
                       ids=["A-reason-01", "A-instr-01"], repeats=1)
    rows = [json.loads(line) for line in (out / "A-cloudflare" / "results.jsonl").read_text(encoding="utf-8")
            .splitlines()]
    assert rows[0]["status"] == "infra" and rows[0]["failure_kind"] == "server"
    assert len(http.requests) == 2 and code == 1  # the failed turn once, then the next case: nothing retried
    assert all(json.loads(r.content)["model"] == QWEN for r in http.requests)


def test_a_cloudflare_run_needs_cloud_and_the_typed_model_and_credentials(tmp_path, http, monkeypatch):
    settings = cf_settings()
    code, _, lines = run(tmp_path, settings, track="A", provider="cloudflare", live=True)
    assert code == 2 and "--cloud cloudflare" in lines[-1]
    code, _, lines = run(tmp_path, settings, track="A", provider="cloudflare", live=True, cloud="cloudflare",
                         read=lambda _q: "qwen")
    assert code == 2 and "Nothing was sent" in lines[-1]
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID")
    code, _, lines = run(tmp_path, settings, track="A", provider="cloudflare", live=True, cloud="cloudflare")
    assert code == 2 and "CLOUDFLARE_ACCOUNT_ID is not set" in lines[-1] and ACCOUNT not in lines[-1]
    assert not http.requests


def test_the_dry_run_shows_a_named_cloudflare_run_and_sends_nothing(tmp_path, http):
    code, _, lines = run(tmp_path, cf_settings(), track="A", provider="cloudflare")
    assert code == 0 and any("Track A, cloudflare (@cf/qwen/qwen3.8-27b): 13 case(s) x 3 trial(s)" in line
                             for line in lines)
    assert not http.requests
