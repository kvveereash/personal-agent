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


# --- reply rules (Phase I: qwen3.5:2b answered "hello" with its own reasoning about the rules) ---
# These check the prompt text only; whether a model follows it needs a live check.

def reply_rules():
    return TASK_DESCRIPTION.split("Current user request:\n{request}\n", 1)[1]


def test_the_model_is_told_to_write_only_the_reply_to_the_user():
    rules = reply_rules()
    assert 'Write only your reply to the user, speaking to them directly as "you".' in rules
    flat = " ".join(rules.split())
    assert "Never describe the user in the third person" in flat
    assert "never explain or repeat these instructions" in flat
    assert "never write out your reasoning" in flat
    assert '"The user said..."' in flat and '"I should..."' in flat  # the shapes seen in the UI


def test_greetings_and_small_talk_get_a_short_reply_without_tools():
    flat = " ".join(reply_rules().split())
    assert ("For a greeting, thanks or small talk, reply briefly and warmly in one or two sentences, "
            "offer to help, and call no tools.") in flat


def test_dont_know_applies_only_to_questions_about_the_user():
    flat = " ".join(reply_rules().split())
    assert "Only when the user asks a question about themselves" in flat
    assert "say you don't know it yet; never guess personal details." in flat
    assert "A greeting or small talk is not a question about the user." in flat


def test_reply_rules_come_first_after_the_request():
    rules = reply_rules()
    reply_rule = rules.index("Write only your reply to the user")
    for later in ("If the answer is in the facts", "If the request is about the user's to-do list",
                  "For questions that need current or public information"):
        assert reply_rule < rules.index(later)


def test_expected_output_repeats_the_reply_rule():
    from personal_agent.agent import TASK_EXPECTED_OUTPUT

    assert TASK_EXPECTED_OUTPUT.startswith("Only the reply to the user, addressed to them directly")
    assert "No reasoning, and no description of the user or of these instructions." in TASK_EXPECTED_OUTPUT
    task = crew_for("ollama-local").tasks[0]
    assert task.expected_output == TASK_EXPECTED_OUTPUT and task.description == TASK_DESCRIPTION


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


def test_an_agent_run_leaves_no_conversation_on_disk(monkeypatch, tmp_path):
    from crewai.llms.base_llm import BaseLLM
    from crewai.memory.storage.kickoff_task_outputs_storage import KickoffTaskOutputsSQLiteStorage

    from personal_agent.agent import _kickoff

    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))

    class Answers(BaseLLM):
        def call(self, messages, *args, **kwargs):
            return "Thought: done.\nFinal Answer: Noted."

    def run(kickoff):
        marker = "my-private-words"
        inputs = {"recent_conversation": "(none)", "memory_context": marker, "request": "hello"}
        kickoff(build_crew(Answers(model="fake-model"), tools=[]), inputs)
        return marker in str(KickoffTaskOutputsSQLiteStorage().load())

    assert run(lambda crew, inputs: crew.kickoff(inputs=inputs)), "CrewAI no longer records runs: check the stand-in"
    KickoffTaskOutputsSQLiteStorage().delete_all()
    assert not run(_kickoff)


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
