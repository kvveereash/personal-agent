"""A bare greeting starts fresh on the fast chat route: no earlier messages, no saved facts. Offline.

In the web UI on 2026-10-28, "hi" got "Hi again! ... What made yesterday so overwhelming?": the fast route
had sent it the last 3 exchanges, which held an "I'm tired after a long day at work." from 21 minutes
earlier, undated. A greeting now gets no history, no saved facts and no memory lookup; any other message
keeps the context it had, and the greeting is still saved to history.
"""

import json

import pytest
from memfakes import FakeIndex

import personal_agent.chat as chat
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.routing import is_bare_greeting, is_chat_request

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]


class Recorder:
    """Records the context each fast-route request was given."""

    calls: list = []

    def __init__(self, provider, tools_factory):
        pass

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        Recorder.calls.append(("agent", request, recent_conversation, memory_context))
        return "agent answer"

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        Recorder.calls.append(("chat", request, recent_conversation, memory_context))
        return "Hi! How can I help?"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    Recorder.calls = []
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])


def session(tmp_path):
    return chat.ChatSession(SETTINGS, LOCAL, lambda q: False, lambda _t: None, assistant_factory=Recorder,
                            workspace=tmp_path, index_factory=lambda *_: FakeIndex())


@pytest.mark.parametrize("text", [
    "hi", "Hi", "hi!", "Hi!!", "hello", "Hello.", "hey", "hey there", "Hey there!", "hi again", "Hi again!",
    "hiii", "heyy", "helloo", "hiya", "howdy", "yo", "greetings", "good morning", "Good evening!",
    "good afternoon", "hello everyone", "  hi  ", "\ufeffhi",
])
def test_bare_greetings(text):
    assert is_bare_greeting(text)


@pytest.mark.parametrize("text", [
    "", "hi, what is a black hole?", "hello can you help me", "hey, I'm tired", "hi I had a long day",
    "hiking tips", "high five", "history", "hey what's up", "hello?", "hi there, remind me to call mum",
    "good morning, add milk to my to-dos", "what is a black hole?", "hi\nthere", "thanks",
])
def test_anything_more_than_a_greeting_is_not_a_bare_greeting(text):
    assert not is_bare_greeting(text)


def test_a_greeting_gets_no_earlier_messages_and_no_saved_facts(tmp_path):
    s = session(tmp_path)
    s.reply("remember that my name is Asha")  # a saved fact a lookup could find
    s.reply("I'm tired after a long day at work.")
    s.reply("hi")
    assert Recorder.calls[-1] == ("chat", "hi", "(none)", "(none)")
    s.close()


def test_a_greeting_does_no_memory_lookup(tmp_path, monkeypatch):
    s = session(tmp_path)
    s.reply("I'm tired after a long day at work.")
    looked_up = []
    monkeypatch.setattr(s.service, "recent_turns", lambda *a, **k: looked_up.append("history") or [])
    monkeypatch.setattr(s.service, "search", lambda *a, **k: looked_up.append("search") or [])
    s.reply("Hello!")
    assert looked_up == [] and Recorder.calls[-1][2:] == ("(none)", "(none)")
    timings = [json.loads(line) for line in s.timings_path.read_text(encoding="utf-8").splitlines()]
    assert timings[-1]["route"] == "chat" and "context_s" not in timings[-1]  # no lookup to time
    s.close()


def test_the_greeting_is_still_saved_to_history(tmp_path):
    s = session(tmp_path)
    s.reply("hi")
    assert [t.content for t in s.service.recent_turns(1)] == ["hi", "Hi! How can I help?"]
    s.close()


def test_other_fast_route_messages_keep_their_context(tmp_path):
    s = session(tmp_path)
    s.reply("I'm tired after a long day at work.")
    s.reply("what is a black hole?")
    route, request, history, _facts = Recorder.calls[-1]
    assert (route, request) == ("chat", "what is a black hole?")
    assert "I'm tired after a long day at work." in history  # earlier messages still reach a real question
    s.close()


def test_greetings_still_take_the_fast_route():
    assert all(is_chat_request(text) for text in ("hi", "hello", "hey there", "good morning"))
