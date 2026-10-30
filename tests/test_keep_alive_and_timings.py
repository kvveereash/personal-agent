"""Keeping the local model loaded, and the per-request stage timings. Offline: Ollama is faked.

Regression for 2026-10-28: after more than 5 idle minutes Ollama unloads the models (its default
keep_alive), and the next answer paid 8-14 s to reload qwen3.5:2b and 1.7-4.4 s for the embedding
model. The timings log exists to explain where the rest of a slow answer goes.
"""

import dataclasses
import json
import re
import urllib.error

import pytest
from memfakes import FakeIndex

import personal_agent.chat as chat
import personal_agent.llm as llm
from personal_agent.config import DEFAULT_CONFIG_PATH, ConfigError, load_settings

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={"GROQ_API_KEY": "gsk_FAKE_KEEP_ALIVE_1234567890"})
LOCAL = SETTINGS.providers["ollama-local"]
GROQ = SETTINGS.providers["groq"]


class Assistant:
    def __init__(self, provider, tools_factory):
        pass

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        return "agent answer"

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        return "chat answer"


@pytest.fixture(autouse=True)
def ollama_running(monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])


def session(tmp_path, provider=LOCAL):
    s = chat.ChatSession(SETTINGS, provider, lambda q: False, lambda _t: None, assistant_factory=Assistant,
                         workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    s.warmed = []
    s.keep_warm = lambda p: s.warmed.append(p.name) or True
    return s


def warmed(s):
    if s._warm_thread is not None:
        s._warm_thread.join(5)
    return s.warmed


# --- the setting ----------------------------------------------------------------------------------------

def test_the_shipped_config_keeps_both_models_loaded_for_30_minutes():
    assert LOCAL.keep_alive == "30m"
    assert SETTINGS.memory.embedding_keep_alive == "30m"
    assert GROQ.keep_alive == ""


@pytest.mark.parametrize("value", ['"forever"', '"5 minutes"', "true", '"10d"'])
def test_an_invalid_keep_alive_is_rejected(tmp_path, value):
    original = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    text = re.sub(r'(?m)^keep_alive = "30m"', f"keep_alive = {value}", original, count=1)  # the provider's line
    assert text != original
    path = tmp_path / "providers.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="keep_alive"):
        load_settings(path, env={})


def test_keep_alive_is_refused_on_a_remote_provider(tmp_path):
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace(
        'api_key_env = "GROQ_API_KEY"', 'api_key_env = "GROQ_API_KEY"\nkeep_alive = "30m"', 1)
    path = tmp_path / "providers.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="keep_alive only applies to a local Ollama provider"):
        load_settings(path, env={})


# --- the request to Ollama -------------------------------------------------------------------------------

class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return b'{"done": true}'


@pytest.mark.parametrize("setting,sent", [("30m", "30m"), ("-1", -1), ("600", 600)])
def test_keep_model_loaded_asks_ollama_to_load_without_generating(monkeypatch, setting, sent):
    seen = []
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout: seen.append((req, timeout)) or FakeResponse())
    assert llm.keep_model_loaded(dataclasses.replace(LOCAL, keep_alive=setting)) is True
    [(req, timeout)] = seen
    assert req.full_url == "http://127.0.0.1:11434/api/generate" and req.get_method() == "POST"
    assert json.loads(req.data) == {"model": "qwen3.5:2b", "keep_alive": sent}  # no prompt: nothing is generated
    assert timeout == llm.KEEP_ALIVE_TIMEOUT_S


def test_keep_model_loaded_never_raises(monkeypatch):
    def down(req, timeout):
        raise urllib.error.URLError("refused")
    monkeypatch.setattr("urllib.request.urlopen", down)
    assert llm.keep_model_loaded(LOCAL) is False


def test_keep_model_loaded_sends_nothing_without_a_setting_or_for_a_remote_model(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("nothing may be sent"))
    assert llm.keep_model_loaded(dataclasses.replace(LOCAL, keep_alive="")) is False
    assert llm.keep_model_loaded(GROQ) is False


def test_the_offline_suite_cannot_reach_ollama():
    assert llm.keep_model_loaded(LOCAL) is False  # conftest blocks every connection; the error is swallowed


# --- when the chat asks for it ------------------------------------------------------------------------------

@pytest.mark.parametrize("request_text", ["hi", "summarise our plan"])
def test_after_a_local_model_answer_the_model_is_kept_loaded(tmp_path, request_text):
    s = session(tmp_path)
    s.reply(request_text)
    assert warmed(s) == ["ollama-local"]
    s.close()


@pytest.mark.parametrize("request_text", ["help", "Who are you?", "add a to-do called tea", "list my notes",
                                          "remember that I like tea"])
def test_answers_without_a_model_send_nothing(tmp_path, request_text):
    s = session(tmp_path)
    s.reply(request_text)
    assert warmed(s) == []
    s.close()


def test_remote_providers_and_an_empty_setting_send_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_FAKE_KEEP_ALIVE_1234567890")
    remote = session(tmp_path / "remote", GROQ)
    remote.reply("summarise our plan")
    assert warmed(remote) == []
    remote.close()
    off = session(tmp_path / "off", dataclasses.replace(LOCAL, keep_alive=""))
    off.reply("hi")
    assert warmed(off) == []
    off.close()


def test_the_answer_does_not_wait_for_the_keep_alive_request(tmp_path):
    import threading

    gate = threading.Event()
    s = session(tmp_path)
    s.keep_warm = lambda p: gate.wait(5)
    assert s.reply("hi").text == "chat answer"  # returned while the keep-alive request is still running
    assert s._warm_thread.is_alive()
    gate.set()
    s._warm_thread.join(5)
    s.close()


# --- stage timings ------------------------------------------------------------------------------------------

def lines(tmp_path):
    path = tmp_path / "logs" / "timings.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_request_writes_one_timing_line(tmp_path):
    s = session(tmp_path)
    # Not "hi": a greeting skips the memory lookup, and this test times one.
    for request_text in ("what is a black hole?", "summarise our plan", "add a to-do called tea"):
        s.reply(request_text)
    chat_line, agent_line, code_line = lines(tmp_path)
    assert (chat_line["route"], agent_line["route"], code_line["route"]) == ("chat", "agent", "code")
    for line in (chat_line, agent_line):
        assert line["model"] == "qwen3.5:2b" and line["ok"] is True
        assert {"context_s", "model_s", "other_s", "total_s"} <= set(line)
        assert line["total_s"] >= line["model_s"] >= 0
        assert abs(line["context_s"] + line["model_s"] + line["other_s"] - line["total_s"]) < 0.01
    assert code_line["model"] is None and "model_s" not in code_line
    s.close()


def test_timings_never_contain_the_request_or_the_answer(tmp_path):
    s = session(tmp_path)
    s.reply("summarise our secret plan about Kyoto")
    text = (tmp_path / "logs" / "timings.jsonl").read_text(encoding="utf-8")
    assert "Kyoto" not in text and "secret" not in text and "agent answer" not in text
    s.close()


def test_a_failed_request_is_logged_as_not_ok(tmp_path):
    s = session(tmp_path)
    s.assistant.chat = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("refused"))
    assert s.reply("hi").kind == "error"
    assert lines(tmp_path)[-1]["ok"] is False and lines(tmp_path)[-1]["route"] == "chat"
    s.close()


def test_the_timings_file_is_rotated_when_large(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "MAX_TIMINGS_BYTES", 200)
    s = session(tmp_path)
    for _ in range(5):
        s.reply("Who are you?")  # help and commands are answered before ask(), so they are not timed
    assert (tmp_path / "logs" / "timings.1.jsonl").exists()
    assert (tmp_path / "logs" / "timings.jsonl").stat().st_size <= 400
    s.close()


def test_a_timings_file_that_cannot_be_written_never_breaks_a_request(tmp_path):
    s = session(tmp_path)
    (tmp_path / "logs").write_text("not a folder", encoding="utf-8")  # mkdir and open both fail
    assert s.reply("add a to-do called tea").text == "Added #1 [ ] tea"
    s.close()
