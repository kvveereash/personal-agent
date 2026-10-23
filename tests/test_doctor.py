"""The doctor report must work offline and never print secrets."""

import dataclasses
import os

import pytest

import personal_agent.doctor as doctor
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.doctor import report

FAKE_KEY = "gsk_FAKE_SECRET_1234567890"


def test_report_hides_keys():
    env = {"GROQ_API_KEY": FAKE_KEY, "OPENROUTER_API_KEY": FAKE_KEY}
    text = report(load_settings(DEFAULT_CONFIG_PATH, env=env), env=env)
    assert FAKE_KEY not in text
    assert "key set" in text
    assert "Paid providers:    blocked" in text


def test_report_marks_local_and_remote():
    text = report(load_settings(DEFAULT_CONFIG_PATH, env={}), env={})
    assert "LOCAL" in text and "REMOTE" in text


# --- local, memory and web checks, with Ollama's model list mocked ---

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]
ALL_PULLED = [LOCAL.model, "mxbai-embed-large:latest"]  # how Ollama names a model pulled without a tag


@pytest.fixture
def ollama(monkeypatch):
    """Replace the one call doctor makes to the local Ollama server; records every call."""
    state = {"models": list(ALL_PULLED), "calls": []}

    def fake(base_url, timeout_s=2.0):
        state["calls"].append(base_url)
        return None if state["models"] is None else list(state["models"])

    monkeypatch.setattr(doctor, "ollama_models", fake)
    return state


def with_web(**changes):
    return dataclasses.replace(SETTINGS, web=dataclasses.replace(SETTINGS.web, **changes))


def test_everything_ready_and_ollama_asked_once(ollama):
    text = report(with_web(contact="doctor-test@example.com", contact_source="environment"), env={})
    assert f"Chat model {LOCAL.model}: ready" in text and "-> ready: chat, to-dos, notes and memory work." in text
    assert "Embedding model mxbai-embed-large: ready (semantic search on)" in text
    assert "Search (wikipedia): ready - contact set (from PERSONAL_AGENT_WEB_CONTACT)" in text
    assert ollama["calls"] == [LOCAL.base_url]  # one request to the one local server


def test_ollama_not_running(ollama):
    ollama["models"] = None
    text = report(SETTINGS, env={})
    assert "NOT REACHABLE - start the Ollama app or run: ollama serve" in text
    assert "-> NOT ready: the local assistant cannot answer until Ollama is running." in text
    assert "Embedding model mxbai-embed-large: unknown (Ollama not reachable)." in text


def test_chat_model_not_pulled(ollama):
    ollama["models"] = ["mxbai-embed-large:latest"]
    text = report(SETTINGS, env={})
    assert f"Chat model {LOCAL.model}: not pulled - run: ollama pull {LOCAL.model}" in text
    assert "-> NOT ready: the local assistant needs this model." in text


def test_missing_embedding_model_is_not_reported_as_broken(ollama):
    ollama["models"] = [LOCAL.model]
    text = report(SETTINGS, env={})
    assert "Embedding model mxbai-embed-large: not pulled - run: ollama pull mxbai-embed-large" in text
    assert "Memory still works without it, using keyword search only." in text
    assert "-> ready: chat, to-dos, notes and memory work." in text  # the local assistant is still ready


def test_sqlite_memory_engine_needs_no_embedding_model(ollama):
    settings = dataclasses.replace(SETTINGS, memory=dataclasses.replace(SETTINGS.memory, engine="sqlite"))
    assert 'Semantic search not used ([memory] engine = "sqlite"): keyword search only.' in report(settings, env={})


def test_missing_contact_switches_off_only_web_search(ollama):
    text = report(with_web(contact="", contact_source=""), env={})
    web = text.split("Web research (optional):")[1]
    assert "Search (wikipedia): OFF - contact details missing. Set PERSONAL_AGENT_WEB_CONTACT" in web
    assert "reading a page you name still works" in web and "notes and memory are not affected" in web
    assert "-> ready: chat, to-dos, notes and memory work." in text  # the agent itself is not broken


def test_contact_from_config_is_named_but_never_shown(ollama):
    text = report(with_web(contact="private-contact@example.com", contact_source="config"), env={})
    assert "contact set (from [web] contact in providers.toml)" in text
    assert "private-contact@example.com" not in text


def test_contact_from_the_environment_is_never_shown(ollama):
    settings = load_settings(DEFAULT_CONFIG_PATH, env={"PERSONAL_AGENT_WEB_CONTACT": "env-contact@example.com"})
    text = report(settings, env={})
    assert "contact set (from PERSONAL_AGENT_WEB_CONTACT)" in text and "env-contact@example.com" not in text


def test_web_research_switched_off_or_using_marginalia(ollama):
    assert "Off ([web] enabled = false). Nothing else is affected." in report(with_web(enabled=False), env={})
    text = report(with_web(provider="marginalia", contact=""), env={})
    assert "Search (marginalia): ready - no contact details needed." in text


def test_no_key_or_contact_appears_in_any_report(ollama):
    env = {"GROQ_API_KEY": FAKE_KEY, "OPENROUTER_API_KEY": FAKE_KEY, "PERSONAL_AGENT_WEB_CONTACT": "hidden@example.com"}
    for models in (ALL_PULLED, [], None):
        ollama["models"] = models
        text = report(load_settings(DEFAULT_CONFIG_PATH, env=env), env=env)
        assert FAKE_KEY not in text and "hidden@example.com" not in text


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="set RUN_LIVE=1 to call local Ollama")
def test_local_model_answers():
    from personal_agent.llm import ping

    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    result = ping(settings.fallback)
    assert result.text
    assert result.latency_s > 0
