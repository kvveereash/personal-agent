"""CLI behaviour and error handling. The model is faked, so nothing hits the network."""

import pytest

import personal_agent.chat as chat
from personal_agent.__main__ import main
from personal_agent.agent import EmptyResponse
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings

FAKE_KEY = "gsk_FAKE_SECRET_1234567890"
SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]
GROQ = SETTINGS.providers["groq"]


def run(lines, ask, provider=LOCAL, secrets=()):
    """Drive chat_loop with scripted input; return (exit code, printed output)."""
    inputs = iter(lines)
    out = []

    def read(_prompt):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    code = chat.chat_loop(ask, provider, read=read, write=out.append, secrets=secrets)
    return code, "\n".join(out)


def echo(request):
    return f"echo: {request}"


def test_shows_help_on_start():
    _, out = run(["exit"], echo)
    assert "Commands:" in out
    assert "LOCAL" in out


@pytest.mark.parametrize("word", ["exit", "quit", "EXIT", "  Quit  "])
def test_exit_words_end_session(word):
    asked = []
    code, out = run([word, "never reached"], lambda r: asked.append(r) or "x")
    assert code == 0
    assert asked == []
    assert "Goodbye." in out


def test_multiple_requests_in_one_session():
    code, out = run(["first question", "second question", "quit"], echo)
    assert code == 0
    assert "agent> echo: first question" in out
    assert "agent> echo: second question" in out


def test_blank_lines_are_ignored():
    asked = []
    run(["", "   ", "exit"], lambda r: asked.append(r) or "x")
    assert asked == []


def test_help_command():
    _, out = run(["help", "exit"], echo)
    assert out.count("Commands:") == 2


def test_commands_work_with_powershell_bom():
    # Regression: `"help" | python -m personal_agent` sent "\ufeffhelp" to the model.
    asked = []
    _, out = run(["\ufeffhelp", "\ufeffexit"], lambda r: asked.append(r) or "x")
    assert asked == []
    assert out.count("Commands:") == 2


def test_end_of_input_exits_cleanly():
    code, out = run([], echo)
    assert code == 0
    assert "Goodbye." in out


def test_ctrl_c_at_prompt_exits_cleanly():
    def read(_prompt):
        raise KeyboardInterrupt

    out = []
    assert chat.chat_loop(echo, LOCAL, read=read, write=out.append) == 0


def test_error_does_not_end_session():
    calls = []

    def flaky(request):
        calls.append(request)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return "recovered"

    code, out = run(["one", "two", "exit"], flaky)
    assert code == 0
    # the error's type, never its text (2026-11-13 hardening: an exception's text can hold a provider's raw body)
    assert "error> " in out and "(RuntimeError), so nothing was answered." in out and "boom" not in out
    assert "agent> recovered" in out


def test_empty_response_message():
    def empty(_request):
        raise EmptyResponse("empty")

    _, out = run(["hello", "exit"], empty)
    assert "empty answer" in out


def test_connection_error_hints_at_ollama():
    class APIConnectionError(Exception):
        pass

    def down(_request):
        try:
            raise APIConnectionError("refused")
        except APIConnectionError as inner:
            raise RuntimeError("wrapped by crewai") from inner

    _, out = run(["hello", "exit"], down)
    assert "ollama serve" in out


def test_timeout_message_names_the_limit():
    def slow(_request):
        # The real error CrewAI raised when local Ollama hung.
        raise ConnectionError("Failed to connect to OpenAI API: Request timed out.")

    _, out = run(["hello", "exit"], slow)
    assert f"no answer within {LOCAL.timeout_s:.0f}s" in out
    assert "OpenAI" not in out


def test_rate_limit_message_says_to_wait():
    class RateLimitError(Exception):
        pass

    def limited(_request):
        raise RateLimitError("429")

    _, out = run(["hello", "exit"], limited, provider=GROQ)
    # G0.2: every call is tried once (max_retries 0 for groq, CrewAI's retry off): the message says so and how long
    assert "groq: rate limit reached, not retried. Try again in about 60 s." in out


def test_secrets_are_redacted_from_errors():
    def leaky(_request):
        raise RuntimeError(f"bad header Authorization: Bearer {FAKE_KEY}")

    _, out = run(["hello", "exit"], leaky, secrets=[FAKE_KEY])
    # 2026-11-13: an error's own text is never shown, so the key never reaches the message at all (redaction stays
    # in describe_error as a second guard)
    assert FAKE_KEY not in out and "Bearer" not in out and "Authorization" not in out
    assert "(RuntimeError), so nothing was answered." in out


def test_long_errors_are_truncated():
    def verbose(_request):
        raise RuntimeError("x" * 5000)

    _, out = run(["hello", "exit"], verbose)
    error_line = next(line for line in out.splitlines() if line.startswith("error>"))
    assert len(error_line) < chat.MAX_ERROR_CHARS + 20


def test_overlong_request_is_rejected_without_calling_model():
    asked = []
    _, out = run(["x" * (chat.MAX_REQUEST_CHARS + 1), "exit"], lambda r: asked.append(r) or "x")
    assert asked == []
    assert "too long" in out


def test_remote_provider_warns_about_quota():
    _, out = run(["exit"], echo, provider=GROQ)
    assert "free quota" in out


# --- preflight: checks that run before any model request ---

def test_preflight_missing_key_needs_no_network(monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: pytest.fail("network used"))
    assert "GROQ_API_KEY is not set" in chat.preflight(GROQ, env={})


def test_preflight_ollama_down(monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: None)
    assert "ollama serve" in chat.preflight(LOCAL, env={})


def test_preflight_model_not_pulled(monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["other:1b"])
    assert f"ollama pull {LOCAL.model}" in chat.preflight(LOCAL, env={})


def test_preflight_local_ready(monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    assert chat.preflight(LOCAL, env={}) is None


def test_local_failure_never_switches_to_remote(monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: None)
    out = []
    code = chat.run_chat(SETTINGS, LOCAL, write=out.append,
                         assistant_factory=lambda p: pytest.fail("assistant must not be built"))
    assert code == 1
    text = "\n".join(out)
    assert "Cannot start chat" in text
    assert "groq" not in text and "openrouter" not in text
    assert "--provider" not in text  # no pointless "use local instead" when local is what failed


def test_remote_failure_offers_local_fallback(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    out = []
    code = chat.run_chat(SETTINGS, GROQ, write=out.append,
                         assistant_factory=lambda p: pytest.fail("assistant must not be built"))
    assert code == 1
    assert "--provider ollama-local" in "\n".join(out)


def test_run_chat_uses_chosen_provider(monkeypatch, tmp_path):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    built = []

    class FakeAssistant:
        def __init__(self, provider, tools_factory):
            built.append((provider, {t.name for t in tools_factory("hi")}))

        def ask(self, request, **context):
            return "ok"

    inputs = iter(["hi", "exit"])
    out = []
    code = chat.run_chat(SETTINGS, LOCAL, read=lambda _p: next(inputs), write=out.append,
                         assistant_factory=FakeAssistant, workspace=tmp_path)
    assert code == 0
    from personal_agent.tools import MEMORY_TOOL_NAMES, TOOL_NAMES
    assert built == [(LOCAL, TOOL_NAMES | MEMORY_TOOL_NAMES)]  # local model: memory tools included
    assert "agent> ok" in out
    assert (tmp_path / "todos.db").exists() and (tmp_path / "notes").is_dir()


# --- command line parsing ---

def test_unknown_provider_is_rejected(capsys):
    assert main(["chat", "--provider", "nope"]) == 2
    assert "Unknown provider" in capsys.readouterr().err


def test_default_active_provider_is_local():
    assert SETTINGS.active.name == "ollama-local"
    assert SETTINGS.active.is_local
