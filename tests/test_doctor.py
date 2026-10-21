"""The doctor report must work offline and never print secrets."""

import os

import pytest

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


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="set RUN_LIVE=1 to call local Ollama")
def test_local_model_answers():
    from personal_agent.llm import ping

    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    result = ping(settings.fallback)
    assert result.text
    assert result.latency_s > 0
