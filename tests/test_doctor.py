"""The doctor report must work offline and never print secrets."""

import dataclasses
import os

import pytest

import personal_agent.__main__ as entry
import personal_agent.doctor as doctor
from personal_agent.config import DEFAULT_CONFIG_PATH, ConfigError, load_settings
from personal_agent.doctor import diagnose, report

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
    assert f"Chat model {LOCAL.model}: ready" in text and "-> ready: chat, to-dos and notes work." in text
    assert text.endswith("Result: ready (exit code 0).")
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


def test_missing_embedding_model_fails_the_check_and_explains_the_fallback(ollama):
    ollama["models"] = [LOCAL.model]
    result = diagnose(SETTINGS, env={})
    assert "Embedding model mxbai-embed-large: not pulled - run: ollama pull mxbai-embed-large" in result.text
    assert "Until then memory works with keyword search only." in result.text
    assert "-> ready: chat, to-dos and notes work." in result.text  # chat itself still works
    assert "Result: NOT ready (exit code 1): embedding model mxbai-embed-large is not pulled." in result.text
    assert result.exit_code == 1


def test_sqlite_memory_engine_needs_no_embedding_model(ollama):
    settings = dataclasses.replace(SETTINGS, memory=dataclasses.replace(SETTINGS.memory, engine="sqlite"))
    assert 'Semantic search not used ([memory] engine = "sqlite"): keyword search only.' in report(settings, env={})


def test_missing_contact_switches_off_only_web_search(ollama):
    text = report(with_web(contact="", contact_source=""), env={})
    web = text.split("Web research (optional):")[1]
    assert "Search (wikipedia): OFF - contact details missing. Set PERSONAL_AGENT_WEB_CONTACT" in web
    assert "reading a page you name still works" in web and "notes and memory are not affected" in web
    assert "-> ready: chat, to-dos and notes work." in text  # the agent itself is not broken
    assert text.endswith("Result: ready (exit code 0). Warning: web search is off until "
                         "PERSONAL_AGENT_WEB_CONTACT is set.")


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


# --- exit codes: 0 ready (warnings allowed), 1 a required local component missing, 2 invalid config ---

READY_WEB = {"contact": "doctor-test@example.com", "contact_source": "environment"}


@pytest.mark.parametrize("models, web, code, problem", [
    (ALL_PULLED, READY_WEB, 0, None),
    (None, READY_WEB, 1, f"Ollama is not reachable at {LOCAL.base_url}"),
    (["mxbai-embed-large:latest"], READY_WEB, 1, f"chat model {LOCAL.model} is not pulled"),
    ([LOCAL.model], READY_WEB, 1, "embedding model mxbai-embed-large is not pulled"),
    (ALL_PULLED, {"contact": "", "contact_source": ""}, 0, None),  # missing contact: a warning only
    ([], READY_WEB, 1, f"chat model {LOCAL.model} is not pulled; embedding model mxbai-embed-large is not pulled"),
], ids=["ready", "ollama-down", "chat-model-missing", "embedding-missing", "contact-missing", "both-missing"])
def test_exit_code_for_each_condition(ollama, models, web, code, problem):
    ollama["models"] = models
    result = diagnose(with_web(**web), env={})
    assert result.exit_code == code
    assert (f"Result: NOT ready (exit code 1): {problem}." in result.text) if problem else \
        ("Result: ready (exit code 0)." in result.text)


def test_a_missing_contact_is_a_warning_not_a_problem(ollama):
    result = diagnose(with_web(contact="", contact_source=""), env={})
    assert result.problems == [] and result.warnings == ["web search is off until PERSONAL_AGENT_WEB_CONTACT is set"]


def test_keyword_only_memory_needs_no_embedding_model(ollama):
    ollama["models"] = [LOCAL.model]
    settings = dataclasses.replace(with_web(**READY_WEB), memory=dataclasses.replace(SETTINGS.memory, engine="sqlite"))
    assert diagnose(settings, env={}).exit_code == 0


def run_doctor(monkeypatch, capsys, settings=None, error=None):
    def fake_load_settings(*_args, **_kwargs):
        if error:
            raise error
        return settings

    monkeypatch.setattr(entry, "load_settings", fake_load_settings)
    code = entry.main(["doctor"])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_exit_codes(monkeypatch, capsys, ollama):
    code, out, _ = run_doctor(monkeypatch, capsys, with_web(**READY_WEB))
    assert code == 0 and out.rstrip().endswith("Result: ready (exit code 0).")
    ollama["models"] = None
    code, out, _ = run_doctor(monkeypatch, capsys, with_web(**READY_WEB))
    assert code == 1 and "Result: NOT ready (exit code 1): Ollama is not reachable" in out
    ollama["models"] = list(ALL_PULLED)
    code, out, _ = run_doctor(monkeypatch, capsys, with_web(contact="", contact_source=""))
    assert code == 0 and "Warning: web search is off" in out


def test_cli_invalid_configuration_exits_2(monkeypatch, capsys, ollama, tmp_path):
    broken = tmp_path / "providers.toml"
    broken.write_text(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace("max_results = 5", "max_results = 50"),
                      encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        load_settings(broken, env={})
    code, out, err = run_doctor(monkeypatch, capsys, error=caught.value)
    assert code == 2 and out == "" and err.startswith("Config error: [web] max_results")
    assert ollama["calls"] == []  # nothing is probed with an invalid config


def test_cli_never_prints_keys_or_the_contact(monkeypatch, capsys, ollama):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PERSONAL_AGENT_WEB_CONTACT", "cli-hidden@example.com")
    for models in (ALL_PULLED, None):
        ollama["models"] = models
        code, out, err = run_doctor(monkeypatch, capsys, load_settings(DEFAULT_CONFIG_PATH))
        assert FAKE_KEY not in out + err and "cli-hidden@example.com" not in out + err


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="set RUN_LIVE=1 to call local Ollama")
def test_local_model_answers():
    from personal_agent.llm import ping

    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    result = ping(settings.fallback)
    assert result.text
    assert result.latency_s > 0
