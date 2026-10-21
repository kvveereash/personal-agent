"""Safety and validation rules for provider configuration. No network calls."""

from pathlib import Path

import pytest

from personal_agent.config import DEFAULT_CONFIG_PATH, ConfigError, key_status, load_settings
from personal_agent.llm import connection_kwargs

FAKE_KEY = "gsk_FAKE_SECRET_1234567890"

BASE = """
[settings]
active = "groq"
fallback = "local"

[providers.groq]
kind = "groq"
model = "some-model"
hosting = "remote"
cost = "free"
api_key_env = "GROQ_API_KEY"

[providers.local]
kind = "ollama"
model = "tiny"
hosting = "local"
cost = "free"
base_url = "http://localhost:11434"
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "providers.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_real_config_file_is_valid():
    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    assert settings.allow_paid is False
    assert settings.fallback is not None and settings.fallback.is_local


def test_active_provider_from_file(tmp_path):
    settings = load_settings(write(tmp_path, BASE), env={})
    assert settings.active.name == "groq"
    assert settings.active.litellm_model == "groq/some-model"
    assert not settings.active.is_local


def test_env_overrides_active_provider(tmp_path):
    settings = load_settings(write(tmp_path, BASE), env={"AGENT_PROVIDER": "local"})
    assert settings.active.name == "local"
    assert settings.active.is_local


def test_unknown_active_provider_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="not defined"):
        load_settings(write(tmp_path, BASE), env={"AGENT_PROVIDER": "nope"})


def test_paid_provider_refused_by_default(tmp_path):
    text = BASE + """
[providers.pricey]
kind = "groq"
model = "big"
hosting = "remote"
cost = "paid"
api_key_env = "GROQ_API_KEY"
"""
    with pytest.raises(ConfigError, match="paid"):
        load_settings(write(tmp_path, text), env={})


def test_paid_provider_allowed_only_with_explicit_flag(tmp_path):
    text = BASE.replace('fallback = "local"', 'fallback = "local"\nallow_paid = true') + """
[providers.pricey]
kind = "groq"
model = "big"
hosting = "remote"
cost = "paid"
api_key_env = "GROQ_API_KEY"
"""
    settings = load_settings(write(tmp_path, text), env={})
    assert settings.providers["pricey"].cost == "paid"


def test_openrouter_free_model_must_end_in_free(tmp_path):
    text = BASE + """
[providers.or]
kind = "openrouter"
model = "meta-llama/some-model"
hosting = "remote"
cost = "free"
api_key_env = "OPENROUTER_API_KEY"
"""
    with pytest.raises(ConfigError, match=":free"):
        load_settings(write(tmp_path, text), env={})


def test_retries_are_capped(tmp_path):
    text = BASE.replace('cost = "free"\napi_key_env', 'cost = "free"\nmax_retries = 10\napi_key_env')
    with pytest.raises(ConfigError, match="max_retries"):
        load_settings(write(tmp_path, text), env={})


def test_fallback_must_be_local(tmp_path):
    text = BASE.replace('fallback = "local"', 'fallback = "groq"')
    with pytest.raises(ConfigError, match="local and free"):
        load_settings(write(tmp_path, text), env={})


def test_remote_provider_needs_key_env(tmp_path):
    text = BASE.replace('api_key_env = "GROQ_API_KEY"', "")
    with pytest.raises(ConfigError, match="api_key_env"):
        load_settings(write(tmp_path, text), env={})


def test_key_status_never_reveals_key(tmp_path):
    groq = load_settings(write(tmp_path, BASE), env={}).active
    status = key_status(groq, {"GROQ_API_KEY": FAKE_KEY})
    assert status == "set"
    assert FAKE_KEY[-4:] not in status
    assert "MISSING" in key_status(groq, {})


def test_missing_key_gives_clear_error(tmp_path):
    groq = load_settings(write(tmp_path, BASE), env={}).active
    with pytest.raises(ConfigError, match="GROQ_API_KEY is not set"):
        connection_kwargs(groq, env={})


def test_invalid_reasoning_effort_is_rejected(tmp_path):
    text = BASE.replace('base_url = "http://localhost:11434"', 'base_url = "http://localhost:11434"\nreasoning_effort = "max"')
    with pytest.raises(ConfigError, match="reasoning_effort"):
        load_settings(write(tmp_path, text), env={})


def test_real_local_fallback_disables_thinking():
    # Regression: with thinking on, qwen3.5:2b spent 80s+ and returned an empty reply.
    fallback = load_settings(DEFAULT_CONFIG_PATH, env={}).fallback
    assert connection_kwargs(fallback, env={})["reasoning_effort"] == "none"


def test_local_provider_needs_no_key(tmp_path):
    local = load_settings(write(tmp_path, BASE), env={}).providers["local"]
    kwargs = connection_kwargs(local, env={})
    assert kwargs == {"model": "ollama/tiny", "timeout": 60.0, "base_url": "http://localhost:11434"}
