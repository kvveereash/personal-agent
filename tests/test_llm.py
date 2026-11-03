"""`ping` sends exactly one request, even when the provider allows retries. No network."""

import litellm
import pytest

from personal_agent import llm
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings

ENV = {"GROQ_API_KEY": "gsk_FAKE_SECRET_1234567890", "OPENROUTER_API_KEY": "sk-or-FAKE"}
GROQ = load_settings(DEFAULT_CONFIG_PATH, env=ENV).providers["groq"]


def fake_response(text="pong"):
    message = type("M", (), {"content": text})()
    choice = type("C", (), {"message": message})()
    usage = type("U", (), {"prompt_tokens": 7, "completion_tokens": 3})()
    return type("R", (), {"choices": [choice], "usage": usage})()


def test_groq_config_tries_each_call_once():
    # G0.2: no retries anywhere; a failure is reported (ping also forces 0 on its own).
    assert GROQ.max_retries == 0


def test_every_configured_provider_tries_each_call_once():
    """The one-try policy across providers: OpenRouter's client (CrewAI's OpenAI-compatible one) would otherwise retry
    a failed call once after a short wait, outside CrewAI's own rate-limit retry that agent.one_try_per_call stops."""
    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    assert {name: p.max_retries for name, p in settings.providers.items()} == dict.fromkeys(settings.providers, 0)
    openrouter = llm.build_crewai_llm(settings.providers["openrouter"], env={"OPENROUTER_API_KEY": "sk-or-FAKE"})
    assert openrouter.max_retries == 0


def test_ping_disables_retries_and_targets_configured_model(monkeypatch):
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kw: calls.append(kw) or fake_response())
    result = llm.ping(GROQ, env=ENV)
    assert len(calls) == 1
    sent = calls[0]
    assert sent["num_retries"] == 0 and sent["max_retries"] == 0
    assert sent["model"] == "groq/qwen/qwen3.8-27b"
    assert sent["max_tokens"] == llm.PING_MAX_TOKENS
    assert result.text == "pong"
    assert (result.prompt_tokens, result.completion_tokens) == (7, 3)


def test_ping_rate_limit_is_one_attempt_and_clear(monkeypatch):
    calls = []

    def limited(**kw):
        calls.append(kw)
        raise litellm.RateLimitError("429", llm_provider="groq", model=kw["model"])

    monkeypatch.setattr(litellm, "completion", limited)
    with pytest.raises(llm.ProviderUnavailable, match="rate limit reached, not retried"):
        llm.ping(GROQ, env=ENV)
    assert len(calls) == 1


def test_ping_without_key_makes_no_request(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: pytest.fail("network used"))
    with pytest.raises(Exception, match="GROQ_API_KEY is not set"):
        llm.ping(GROQ, env={})


# --- CrewAI's cache_breakpoint marker (Groq rejected it with HTTP 400) ---

MARKED = [
    {"role": "system", "content": "You are an assistant.", "cache_breakpoint": True},
    {"role": "user", "content": "What is 2 + 3?", "cache_breakpoint": True},
]


class CapturedRequest(Exception):
    """Raised by the fake litellm.completion so nothing is sent."""


def capture_agent_payload(monkeypatch, provider):
    """Run the real agent flow; record what would be sent to LiteLLM instead of sending it."""
    from personal_agent.agent import Assistant

    sent = []

    def fake_completion(**kwargs):
        sent.append(kwargs)
        raise CapturedRequest()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    with pytest.raises(Exception):
        Assistant(provider, env=ENV).ask("What is 2 + 3? Answer with the number only.")
    return sent


LIST_TOOL = [{"type": "function", "function": {"name": "list_todos", "description": "List the to-dos.",
                                              "parameters": {"type": "object", "properties": {}}}}]


def test_litellm_tool_call_without_skip_still_fails():
    """Documents the dependency clash found in the live Groq tool check (2026-10-30): LiteLLM 1.106.1 imports its
    MCP gateway (needs mcp>=2.2) on any completion with tools; CrewAI pins mcp~=1.28.1. If this fails after an
    upgrade, the clash is gone: drop _skip_mcp_handler in llm.build_crewai_llm and this test. mock_response: no
    network."""
    with pytest.raises(ImportError):
        litellm.completion(model=GROQ.litellm_model, messages=[{"role": "user", "content": "hi"}], tools=LIST_TOOL,
                           mock_response="ok", api_key="not-a-real-key")
    reply = litellm.completion(model=GROQ.litellm_model, messages=[{"role": "user", "content": "hi"}],
                               tools=LIST_TOOL, mock_response="ok", api_key="not-a-real-key", _skip_mcp_handler=True)
    assert reply.choices[0].message.content == "ok"


def test_groq_agent_tool_requests_skip_the_mcp_gateway(monkeypatch, tmp_path):
    from personal_agent.agent import Assistant
    from personal_agent.todos import TodoStore
    from personal_agent.tools import ListTodosTool

    sent = []

    def fake_completion(**kwargs):
        sent.append(kwargs)
        raise CapturedRequest()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    store = TodoStore(tmp_path / "todos.db")
    with pytest.raises(Exception):
        Assistant(GROQ, env=ENV, tools_factory=lambda r: [ListTodosTool(store=store)]).ask("What is on my list?")
    [request] = sent
    assert [t["function"]["name"] for t in request["tools"]] == ["list_todos"]
    assert request["_skip_mcp_handler"] is True


def test_native_clients_get_no_litellm_flag():
    settings = load_settings(DEFAULT_CONFIG_PATH, env=ENV)
    client = llm.build_crewai_llm(settings.providers["ollama-local"], env=ENV)
    assert "_skip_mcp_handler" not in (getattr(client, "additional_params", None) or {})


def test_groq_uses_marker_stripping_client():
    client = llm.build_crewai_llm(GROQ, env=ENV)
    assert type(client).__name__ == "LiteLLMWithoutCacheMarker"
    assert client.model == "groq/qwen/qwen3.8-27b"


def test_native_clients_are_left_alone():
    settings = load_settings(DEFAULT_CONFIG_PATH, env=ENV)
    for name in ("ollama-local", "openrouter"):
        client = llm.build_crewai_llm(settings.providers[name], env=ENV)
        assert type(client).__name__ == "OpenAICompatibleCompletion", name


def test_agent_request_to_groq_has_no_cache_marker(monkeypatch):
    sent = capture_agent_payload(monkeypatch, GROQ)
    assert len(sent) == 1, "the agent must make exactly one LiteLLM call here"
    request = sent[0]
    assert request["model"] == "groq/qwen/qwen3.8-27b"
    messages = request["messages"]
    assert messages, "no messages captured"
    for m in messages:
        assert "cache_breakpoint" not in m, m
        assert set(m) <= {"role", "content"}, f"unexpected message fields: {sorted(m)}"
    assert any("What is 2 + 3?" in m["content"] for m in messages)


def test_stripping_does_not_mutate_callers_messages():
    client = llm.build_crewai_llm(GROQ, env=ENV)
    original = [dict(m) for m in MARKED]
    cleaned = client._format_messages_for_provider(original)
    assert all("cache_breakpoint" not in m for m in cleaned)
    assert all(m.get("cache_breakpoint") is True for m in original)


def test_upstream_litellm_client_still_sends_marker():
    """Documents the CrewAI bug. If this fails after an upgrade, CrewAI fixed it:
    delete _litellm_client_class in llm.py and this test."""
    from crewai import LLM

    plain = LLM(model="groq/openai/gpt-oss-120b", api_key="fake")
    assert type(plain) is LLM
    formatted = plain._format_messages_for_provider([dict(m) for m in MARKED])
    assert any("cache_breakpoint" in m for m in formatted)
