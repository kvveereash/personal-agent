"""The CrewAI objects are wired with the configured model and safe limits. No network."""

import os

import pytest

from personal_agent.agent import MAX_ITER, TASK_DESCRIPTION, Assistant, build_crew
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings

ENV = {"GROQ_API_KEY": "gsk_FAKE_SECRET_1234567890"}
SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env=ENV)


def crew_for(name):
    return build_crew(Assistant(SETTINGS.providers[name], env=ENV).llm)


def test_local_model_config_reaches_agent():
    provider = SETTINGS.providers["ollama-local"]
    llm = crew_for("ollama-local").agents[0].llm
    assert llm.model == provider.model
    assert llm.base_url.startswith(provider.base_url)
    assert llm.timeout == provider.timeout_s
    assert llm.max_retries == provider.max_retries
    assert llm.reasoning_effort == "none"


def test_remote_model_config_reaches_agent():
    provider = SETTINGS.providers["groq"]
    llm = crew_for("groq").agents[0].llm
    assert llm.model == provider.litellm_model
    assert llm.timeout == provider.timeout_s
    assert llm.additional_params["max_retries"] == provider.max_retries


def test_agent_has_no_tools_and_bounded_iterations():
    crew = crew_for("ollama-local")
    agent = crew.agents[0]
    assert agent.tools == []
    assert agent.allow_delegation is False
    assert agent.max_iter == MAX_ITER <= 5
    assert agent.max_retry_limit == 0  # retries are configured once, per provider


def test_crew_is_single_agent_single_task_without_memory_or_tracing():
    crew = crew_for("ollama-local")
    assert len(crew.agents) == 1
    assert len(crew.tasks) == 1
    assert crew.memory is False
    assert crew.tracing is False
    task = crew.tasks[0]
    assert "{request}" in task.description
    assert task.expected_output


def test_task_template_has_exactly_the_three_inputs():
    import re

    from personal_agent.agent import TASK_INPUTS

    assert re.findall(r"\{(\w+)\}", TASK_DESCRIPTION) == list(TASK_INPUTS)
    assert TASK_DESCRIPTION.count("{") == 3


def test_telemetry_disabled_on_import():
    assert os.environ["CREWAI_DISABLE_TELEMETRY"] == "true"
    assert os.environ["OTEL_SDK_DISABLED"] == "true"


def test_ask_rejects_empty_result(monkeypatch):
    from personal_agent import agent as agent_module

    class FakeCrew:
        def kickoff(self, inputs):
            assert inputs == {"recent_conversation": "(none)", "memory_context": "(none)", "request": "hi"}
            return type("Out", (), {"raw": "   "})()

    monkeypatch.setattr(agent_module, "build_crew", lambda llm, tools=(): FakeCrew())
    with pytest.raises(agent_module.EmptyResponse):
        Assistant(SETTINGS.providers["ollama-local"], env=ENV).ask("hi")


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="set RUN_LIVE=1 to call local Ollama")
def test_local_agent_end_to_end():
    # Checks the plumbing, not model quality: 2B models get simple facts wrong
    # often enough (2 + 3 = "4" in testing) that a correctness assert would be flaky.
    assistant = Assistant(SETTINGS.providers["ollama-local"])
    first = assistant.ask("Name one primary colour. One word.")
    second = assistant.ask("Name one planet. One word.")
    assert first and second
    assert len(first) < 500 and len(second) < 500
