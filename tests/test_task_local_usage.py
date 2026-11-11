"""G2.10a: a task step's model call on the local model is charged its measured tokens. Found by the local holdout: the
local stream asked Ollama for no usage, so every task on the private app charged 0 tokens and its budget never
accumulated. Within a task step (task_runners._model) the local stream now asks for its usage and reports it; an
ordinary chat stream is unchanged (test_decision_tokens)."""

from __future__ import annotations

from types import SimpleNamespace

from personal_agent import decisions, llm
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.task_runners import TaskServices, _model

LOCAL = load_settings(DEFAULT_CONFIG_PATH, env={}).providers["ollama-local"]


def chunk(text=None, usage=None):
    choices = [SimpleNamespace(delta=SimpleNamespace(content=text))] if text is not None else []
    return SimpleNamespace(choices=choices, usage=usage)


def fake_ollama(monkeypatch, seen):
    class Stream(list):
        def close(self):
            pass

    class Client:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            seen.append(kwargs)
            usage = SimpleNamespace(prompt_tokens=412, completion_tokens=96) if "stream_options" in kwargs else None
            return Stream([chunk("1. Repot the fern."), chunk(usage=usage)])

    import openai
    monkeypatch.setattr(openai, "OpenAI", Client)


def test_a_task_step_charges_the_local_model_s_measured_tokens(tmp_path, monkeypatch):
    seen, charged = [], []
    fake_ollama(monkeypatch, seen)
    services = TaskServices(None, None, after_model_call=charged.append)
    text, tokens = _model(services, "plan", lambda: llm.stream_reply(LOCAL, [{"role": "user", "content": "x"}], 50))
    assert text == "1. Repot the fern." and tokens == 508 and charged == [508]
    assert seen[0]["stream_options"] == {"include_usage": True}


def test_an_ordinary_chat_stream_still_asks_for_nothing(monkeypatch):
    seen = []
    fake_ollama(monkeypatch, seen)
    previous = decisions.begin_usage()
    llm.stream_reply(LOCAL, [{"role": "user", "content": "x"}], 50)
    assert decisions.end_usage(previous) == {"prompt": 0, "completion": 0, "calls": 0}
    assert "stream_options" not in seen[0]


def test_measuring_ends_with_the_step_even_when_the_call_fails(monkeypatch):
    seen = []
    fake_ollama(monkeypatch, seen)

    def failing():
        raise RuntimeError("model down")

    try:
        _model(TaskServices(None, None), "plan", failing)
    except RuntimeError:
        pass
    llm.stream_reply(LOCAL, [{"role": "user", "content": "x"}], 50)  # chat afterwards on the same thread
    assert "stream_options" not in seen[0]
