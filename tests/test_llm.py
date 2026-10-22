"""`ping` sends exactly one request, even when the provider allows retries. No network."""

import litellm
import pytest

from personal_agent import llm
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings

ENV = {"GROQ_API_KEY": "gsk_FAKE_SECRET_1234567890"}
GROQ = load_settings(DEFAULT_CONFIG_PATH, env=ENV).providers["groq"]


def fake_response(text="pong"):
    message = type("M", (), {"content": text})()
    choice = type("C", (), {"message": message})()
    usage = type("U", (), {"prompt_tokens": 7, "completion_tokens": 3})()
    return type("R", (), {"choices": [choice], "usage": usage})()


def test_groq_config_still_allows_one_retry_for_chat():
    # ping must override this; the chat agent keeps it.
    assert GROQ.max_retries == 1


def test_ping_disables_retries_and_targets_configured_model(monkeypatch):
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kw: calls.append(kw) or fake_response())
    result = llm.ping(GROQ, env=ENV)
    assert len(calls) == 1
    sent = calls[0]
    assert sent["num_retries"] == 0 and sent["max_retries"] == 0
    assert sent["model"] == "groq/openai/gpt-oss-120b"
    assert sent["max_tokens"] == llm.PING_MAX_TOKENS
    assert result.text == "pong"
    assert (result.prompt_tokens, result.completion_tokens) == (7, 3)


def test_ping_rate_limit_is_one_attempt_and_clear(monkeypatch):
    calls = []

    def limited(**kw):
        calls.append(kw)
        raise litellm.RateLimitError("429", llm_provider="groq", model=kw["model"])

    monkeypatch.setattr(litellm, "completion", limited)
    with pytest.raises(llm.ProviderUnavailable, match="Not retrying"):
        llm.ping(GROQ, env=ENV)
    assert len(calls) == 1


def test_ping_without_key_makes_no_request(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: pytest.fail("network used"))
    with pytest.raises(Exception, match="GROQ_API_KEY is not set"):
        llm.ping(GROQ, env={})
