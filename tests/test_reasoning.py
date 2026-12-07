"""Reasoning markers never reach a visitor (reasoning.py and the hosted model path in llm.py). Offline; the model is a
fake. The leaked text in these tests is the shape a qwen3.5 reply really took (2026-11-27)."""

from __future__ import annotations

import litellm
import pytest

from personal_agent import llm
from personal_agent.config import OLLAMA_API_KIND, ProviderConfig
from personal_agent.reasoning import strip_reasoning, visible_so_far

PROVIDER = ProviderConfig(name="ollama-demo", kind=OLLAMA_API_KIND, model="qwen3.5:2b", hosting="remote", cost="free",
                          timeout_s=30.0, max_retries=0, base_url="http://127.0.0.1:11434/v1",
                          reasoning_effort="none")
LEAKED = ('Done! I added "return the library books" to your to-do list. Let me know if you need anything else today. '
          '</think> Done! I\'ve added "Return the library books" to your to-do list. How can I help you with that?')
ANSWER = 'Done! I\'ve added "Return the library books" to your to-do list. How can I help you with that?'


@pytest.mark.parametrize("text,expected", [
    ("A plain answer.", "A plain answer."),
    ("  spacing kept\n\n```py\nx < 3\n```\n", "  spacing kept\n\n```py\nx < 3\n```\n"),  # no marker: untouched
    ("Use a < b and c > d.", "Use a < b and c > d."),
    (LEAKED, ANSWER),  # a draft closed with a bare tag: shown once, without it
    ("<think>the user wants tea</think>Here is tea.", "Here is tea."),
    ("Sure.<think>hidden</think> Done.", "Sure. Done."),
    ("<thinking>a<think>b</think>c</thinking>answer", "answer"),
    ("answer first <think>cut off by the length limit", "answer first"),
    ("<think>only reasoning</think>", ""),
    ("only a draft </think>", ""),
    ("<THINK >x</ Think>y", "y"),
    ("The tag `</think>` ends a reasoning block.", "The tag `</think>` ends a reasoning block."),
    ("```html\n<think>kept</think>\n```", "```html\n<think>kept</think>\n```"),
    ("<think>`code` in reasoning</think>ok", "ok"),
    ("An answer <think", "An answer"),
    ("An answer </thin", "An answer"),
    ("An answer <th", "An answer"),
    ("Type a </ to close", "Type a </ to close"),  # only at the very end
    ("Is 2 <", "Is 2 <"),
    ("```\ndraft with an open fence </think> The answer.", "The answer."),  # never shielded by an unclosed fence
])
def test_what_is_removed_and_what_is_kept(text, expected):
    assert strip_reasoning(text) == expected


def test_a_marker_split_between_chunks_is_never_shown():
    whole = "<think>secret plan</think>Visible answer < 3 minutes."
    shown = [visible_so_far(whole[:i]) for i in range(1, len(whole) + 1)]
    assert all("secret" not in s and "<think" not in s and "think>" not in s for s in shown)
    assert shown[-1] == "Visible answer < 3 minutes."


def chunks(*parts):
    out = [litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": p}}]) for p in parts]

    class Stream:
        _hidden_params: dict = {}

        def __iter__(self):
            return iter(out)

    return Stream()


DRAFTS = [
    "secret draft </think> The answer, 3 < 4.",  # closed, never opened
    "<think>secret plan</think>The answer, 3 < 4.",
    "secret one </think> secret two </think> The answer, 3 < 4.",
    "secret </ THINK > The answer, 3 < 4.",
    "The answer, 3 < 4. <think>secret cut off",  # opened, never closed
    "The answer, 3 < 4. </thin",  # an incomplete tag at the very end
]


def every_split(text: str):
    """The text cut into chunks of every size from one character up, and at every single boundary."""
    for size in (1, 2, 3, 5, 8, 13, len(text)):
        yield [text[i:i + size] for i in range(0, len(text), size)]
    for cut in range(1, len(text)):
        yield [text[:cut], text[cut:]]


@pytest.mark.parametrize("whole", DRAFTS)
def test_the_local_model_shows_nothing_until_the_whole_checked_answer(monkeypatch, whole):
    for parts in every_split(whole):
        monkeypatch.setattr(litellm, "completion", lambda **kwargs: chunks(*parts))
        shown: list[str] = []
        final = llm.stream_reply(PROVIDER, [{"role": "user", "content": "x"}], 100, on_text=shown.append)
        assert shown == [final] and final.startswith("The answer, 3 < 4."), (parts, shown)
        assert "secret" not in final and "think" not in final.lower() and "</thin" not in final


def test_an_answer_that_is_all_reasoning_shows_nothing(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: chunks("<think>", "secret"))
    shown: list[str] = []
    assert llm.stream_reply(PROVIDER, [{"role": "user", "content": "x"}], 100, on_text=shown.append) == ""
    assert shown == []


def test_chat_answers_keep_temperature_two_tenths(monkeypatch):
    sent: list[dict] = []

    def completion(**kwargs):
        sent.append(kwargs)
        return chunks("Hi.")

    monkeypatch.setattr(litellm, "completion", completion)
    llm.stream_reply(PROVIDER, [{"role": "user", "content": "x"}], 100)
    assert sent[0]["temperature"] == llm.OLLAMA_TEMPERATURE == 0.2


def test_a_local_stream_that_fails_part_way_shows_nothing(monkeypatch):
    def broken(**kwargs):
        def parts():
            yield litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": "secret draft "}}])
            raise TimeoutError("cut")

        stream = parts()
        return type("S", (), {"_hidden_params": {}, "__iter__": lambda self: stream})()

    monkeypatch.setattr(litellm, "completion", broken)
    shown: list[str] = []
    with pytest.raises(TimeoutError):
        llm.stream_reply(PROVIDER, [{"role": "user", "content": "x"}], 100, on_text=shown.append)
    assert shown == []


def test_groqs_answer_still_streams_as_it_arrives_without_markers(monkeypatch):
    from personal_agent.demo.config import demo_provider

    monkeypatch.setenv("GROQ_DEMO_API_KEY", "gsk_test")
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: chunks("<th", "ink>x</think>", "One ", "two ", "three."))
    shown: list[str] = []
    final = llm.stream_reply(demo_provider({}), [{"role": "user", "content": "x"}], 100, on_text=shown.append)
    assert final == "One two three." and shown == ["One ", "One two ", "One two three."]


def test_the_agents_answers_come_back_without_it_and_the_request_is_the_ollama_one(monkeypatch):
    sent: list[dict] = []

    def completion(**kwargs):
        sent.append(kwargs)
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": LEAKED}}],
                                     usage={"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10})

    monkeypatch.setattr(litellm, "completion", completion)
    client = llm.build_crewai_llm(PROVIDER)
    assert client.call([{"role": "user", "content": "x"}]) == ANSWER
    [kwargs] = sent
    assert kwargs["model"] == "openai/qwen3.5:2b" and kwargs["api_key"] == "ollama"
    assert (kwargs.get("api_base") or kwargs.get("base_url")) == "http://127.0.0.1:11434/v1"
    assert kwargs["extra_body"] == {"reasoning_effort": "none"} and "reasoning_effort" not in kwargs
    assert kwargs["temperature"] == llm.OLLAMA_TEMPERATURE == 0.2  # tools are skipped far less often than at 1


def test_groqs_request_is_as_before(monkeypatch):
    from personal_agent.demo.config import demo_provider

    kwargs = llm.connection_kwargs(demo_provider({}), {"GROQ_DEMO_API_KEY": "gsk_test"})
    assert "temperature" not in kwargs and "extra_body" not in kwargs and kwargs["reasoning_effort"] == "none"
