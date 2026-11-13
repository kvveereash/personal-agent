"""scripts/groq_live_check.py, offline: a fake Groq replaces litellm.completion, so no request leaves this computer
and nothing is paid. The secrets file is a synthetic one in tmp (never the project's)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import litellm
import pytest
from test_usage_controls import FakeStream, stream

from personal_agent import budget
from personal_agent.demo.config import DEMO_KEY_ENV, demo_provider

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "groq_live_check.py"
SYNTHETIC_KEY = "synthetic-test-key-0123456789abcdef"  # not a real key, and not a key format
QWEN = demo_provider().litellm_model


def load():
    spec = importlib.util.spec_from_file_location("groq_live_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up while being defined
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def glc(tmp_path, monkeypatch):
    module = load()
    secrets = tmp_path / "secrets.toml"
    monkeypatch.setattr(module, "SECRETS", secrets)  # never the project's real secrets file
    monkeypatch.delenv(DEMO_KEY_ENV, raising=False)
    for name in ("PA_USAGE_PRICE_INPUT_PER_M", "PA_USAGE_PRICE_OUTPUT_PER_M"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "completion", _never)
    module.secrets_path = secrets
    yield module
    budget.disable()


def _never(**_kwargs):
    raise AssertionError("a request reached litellm outside the check's fuse")


class FakeGroq:
    """Answers like Groq: a stream (usage in its last chunk, rate-limit headers) or a single response; 401 for the
    invalid key. Records what it was sent."""

    def __init__(self, requests_left="900", tokens_left="7000"):
        self.sent, self.headers = [], {"x-ratelimit-remaining-requests": requests_left,
                                       "x-ratelimit-remaining-tokens": tokens_left}

    def __call__(self, **kwargs):
        self.sent.append(kwargs)
        if kwargs.get("api_key") != SYNTHETIC_KEY:
            raise litellm.AuthenticationError(message="Invalid API Key", llm_provider="groq",
                                              model=kwargs.get("model"))
        if kwargs.get("stream"):
            out = stream("Paris is the capital of France.", 30, 8)
            out._hidden_params = {"additional_headers": dict(self.headers)}
            return out
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": "pong"}}],
                                     usage={"prompt_tokens": 14, "completion_tokens": 2, "total_tokens": 16})


def live(glc, *extra, fake=None, approve=None):
    approve = glc.APPROVAL if approve is None else approve
    return glc.main(["--live", "--approve", approve, *extra], completion=fake)


def priced_env(monkeypatch, key=SYNTHETIC_KEY, price=("0.80", "4.00")):
    monkeypatch.setenv(DEMO_KEY_ENV, key)
    monkeypatch.setenv("PA_USAGE_PRICE_INPUT_PER_M", price[0])
    monkeypatch.setenv("PA_USAGE_PRICE_OUTPUT_PER_M", price[1])


# --- the plan: nothing is sent ---

def test_the_plan_sends_nothing_and_stays_within_its_caps(glc, capsys):
    assert glc.main([]) == 0
    out = capsys.readouterr().out
    assert "nothing is sent" in out and "L1" in out and "X5" in out
    worst = glc.worst_case(glc.plan_steps())
    assert worst["requests"] == glc.MAX_NETWORK_CALLS == 8
    assert 0 < worst["cost_usd"] <= glc.COST_CAP_USD
    assert all(s.max_tokens <= glc.MAX_OUTPUT_TOKENS for s in glc.plan_steps() if s.network_calls)


def test_the_published_price_is_the_one_the_app_must_use(glc):
    assert (glc.OFFICIAL_INPUT_PER_M, glc.OFFICIAL_OUTPUT_PER_M) == (0.80, 4.00)
    assert glc.check_price((0.8, 4.0)) is None
    assert "differs" in glc.check_price((1.0, 4.0)) and "no configured price" in glc.check_price(None)


# --- what must be in place before anything is sent ---

def test_live_needs_the_exact_approval(glc, monkeypatch, capsys):
    priced_env(monkeypatch)
    fake = FakeGroq()
    assert glc.main(["--live"], completion=fake) == 2
    assert live(glc, fake=fake, approve="yes") == 2
    assert fake.sent == [] and "Nothing was sent" in capsys.readouterr().out


def test_live_without_a_key_sends_nothing(glc, monkeypatch):
    monkeypatch.setenv("PA_USAGE_PRICE_INPUT_PER_M", "0.80")
    monkeypatch.setenv("PA_USAGE_PRICE_OUTPUT_PER_M", "4.00")
    fake = FakeGroq()
    assert live(glc, fake=fake) == 2 and fake.sent == []
    assert live(glc, "--key-from-secrets", fake=fake) == 2 and fake.sent == []  # no secrets file either


def test_a_configured_price_unlike_groqs_sends_nothing(glc, monkeypatch, capsys):
    priced_env(monkeypatch, price=("1.00", "2.00"))
    fake = FakeGroq()
    assert live(glc, fake=fake) == 2 and fake.sent == []
    assert "differs from Groq's published" in capsys.readouterr().out


# --- the run, against a fake Groq ---

def test_the_whole_run_passes_every_check_and_sends_exactly_eight_requests_to_qwen(glc, monkeypatch, capsys,
                                                                                    tmp_path):
    priced_env(monkeypatch)
    fake = FakeGroq()
    report = tmp_path / "report.json"
    assert live(glc, "--report", str(report), fake=fake) == 0
    out = capsys.readouterr().out
    assert len(fake.sent) == 8 and {k["model"] for k in fake.sent} == {QWEN}  # no other model, ever
    assert all(k["max_tokens"] <= glc.MAX_OUTPUT_TOKENS and not k.get("num_retries") for k in fake.sent)
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["requests_sent"] == 8 and len(data["results"]) == 12
    assert [r["id"] for r in data["results"] if not r["passed"]] == []
    assert {r["id"]: r["network_calls"] for r in data["results"]} == {
        "L1": 1, "L2": 1, "L3": 1, "L4": 1, "L5": 1, "L6": 2, "L7": 1,
        "X1": 0, "X2": 0, "X3": 0, "X4": 0, "X5": 0}  # every refusal by the app sent nothing
    assert data["groq_headers"]["x-ratelimit-remaining-requests"] == "900"
    assert SYNTHETIC_KEY not in out and SYNTHETIC_KEY not in report.read_text(encoding="utf-8")
    assert budget.active() is None and litellm.completion is _never  # everything put back


def test_low_quota_stops_after_the_first_request(glc, monkeypatch, capsys):
    priced_env(monkeypatch)
    fake = FakeGroq(requests_left="12")
    assert live(glc, fake=fake) == 1
    assert len(fake.sent) == 1 and "stopping" in capsys.readouterr().out


def test_a_wrong_answer_is_reported_as_a_failure_not_hidden(glc, monkeypatch):
    priced_env(monkeypatch)

    class NoUsage(FakeGroq):  # a provider that reports no usage: the estimate stays counted, so settled() fails
        def __call__(self, **kwargs):
            out = super().__call__(**kwargs)
            if kwargs.get("stream"):
                fake = FakeStream(list(out)[:1])
                fake._hidden_params = out._hidden_params
                return fake
            return out

    fake = NoUsage()
    assert live(glc, fake=fake) == 1 and len(fake.sent) == 1  # L1 failed: the run stopped there


def test_the_key_can_come_from_the_secrets_file_and_is_never_shown(glc, monkeypatch, capsys, tmp_path):
    glc.secrets_path.write_text(
        f'{DEMO_KEY_ENV} = "{SYNTHETIC_KEY}"\nPA_USAGE_PRICE_INPUT_PER_M = "0.80"\n'
        'PA_USAGE_PRICE_OUTPUT_PER_M = "4.00"\n'
        'PA_DATABASE_URL = "postgresql://someone:pw@db.remote.invalid/app"\n', encoding="utf-8")
    monkeypatch.setenv("PA_DATABASE_URL", "postgresql://someone:pw@db.remote.invalid/app")  # never used
    fake = FakeGroq()
    report = tmp_path / "r.json"
    assert live(glc, "--key-from-secrets", "--report", str(report), fake=fake) == 0
    assert {k["api_key"] for k in fake.sent if k["api_key"] != glc.INVALID_KEY} == {SYNTHETIC_KEY}
    out = capsys.readouterr().out
    assert SYNTHETIC_KEY not in out and "remote.invalid" not in out
    assert SYNTHETIC_KEY not in report.read_text(encoding="utf-8")


# --- the fuse ---

def test_the_fuse_refuses_a_ninth_request_another_model_a_long_answer_or_a_retry(glc):
    fake = FakeGroq()
    fuse = glc.Fuse(fake, QWEN, limit=2)
    base = {"model": QWEN, "messages": [], "max_tokens": 16, "api_key": SYNTHETIC_KEY, "num_retries": 0}
    for kwargs, match in (({**base, "model": "groq/openai/gpt-oss-120b"}, "another model"),
                          ({**base, "model": "openai/@cf/qwen/qwen3.8-27b"}, "another model"),
                          ({**base, "max_tokens": glc.MAX_OUTPUT_TOKENS + 1}, "more than"),
                          ({**base, "num_retries": 2}, "retried")):
        with pytest.raises(glc.FuseBlown, match=match):
            fuse(**kwargs)
    fuse(**base)
    fuse(**base)
    with pytest.raises(glc.FuseBlown, match="at most 2"):
        fuse(**base)
    assert len(fake.sent) == 2  # every refusal came before sending


def test_the_redactor_hides_the_key_everywhere(glc):
    redact = glc.Redactor(SYNTHETIC_KEY)
    assert redact(f"error with {SYNTHETIC_KEY} inside") == "error with <redacted> inside"
    assert glc.Redactor("")("text") == "text"
