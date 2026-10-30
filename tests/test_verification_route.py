"""Phase I.8: an explicit request to check facts or give sources goes to the read-only research route, or gets
a fixed reply saying nothing was checked. It never reaches the fast route, which has no tools and checks
nothing (on 2026-10-28 it answered "Why is the sky blue?" wrongly, and "... cite sources" took the same route).

Scripted model, fake web (webfakes.FakeWeb), fake semantic index: no network, no model endpoint.
"""

import dataclasses
import json

import pytest
from memfakes import FakeIndex
from test_research import ARTICLE, SETTINGS as WEB_SETTINGS, make_session

import personal_agent.chat as chat
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.research import (
    UNVERIFIED,
    UNVERIFIED_QUOTE,
    VERIFY,
    VERIFY_NO_TOPIC,
    is_research_request,
    verification_request,
)

BASE = load_settings(DEFAULT_CONFIG_PATH, env={})
SETTINGS = dataclasses.replace(BASE, web=WEB_SETTINGS)
WEB_OFF = dataclasses.replace(BASE, web=dataclasses.replace(WEB_SETTINGS, enabled=False))
NO_CONTACT = dataclasses.replace(WEB_SETTINGS, contact="")  # Wikipedia search is off without a contact
LOCAL = BASE.providers["ollama-local"]
GROQ = BASE.providers["groq"]
TRUE_QUOTE = "CrewAI is a framework for orchestrating AI agents"  # on the fake ARTICLE page


class Recorder:
    """Records every model call. The research step runs the real tools like a model would, with a query taken
    from the request it was given."""

    calls: list = []
    answer = f"Rayleigh scattering ({ARTICLE}); see https://made-up.example/x."

    def __init__(self, provider, tools_factory):
        pass

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        Recorder.calls.append(("agent", request))
        return "agent answer"

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        Recorder.calls.append(("chat", request))
        return "chat answer"

    def research(self, request, tools):
        Recorder.calls.append(("research", request, sorted(t.name for t in tools)))
        by_name = {t.name: t for t in tools}
        by_name["search_web"].run(query=" ".join(request.split()[:6]))
        by_name["fetch_webpage"].run(url=ARTICLE)
        return Recorder.answer


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    Recorder.calls = []
    Recorder.answer = f"Rayleigh scattering ({ARTICLE}); see https://made-up.example/x."
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    monkeypatch.setenv("GROQ_API_KEY", "gsk_FAKE_FOR_PREFLIGHT_ONLY")  # remote is faked, never called


def session(tmp_path, settings=SETTINGS, provider=LOCAL, web_settings=WEB_SETTINGS):
    research, web = make_session(settings=web_settings)
    index = FakeIndex()
    s = chat.ChatSession(settings, provider, lambda q: False, lambda _t: None, assistant_factory=Recorder,
                         workspace=tmp_path, index_factory=lambda *_: index, research_factory=lambda _w: research)
    s.keep_warm = lambda provider: False
    return s, index, web


def searches(index):
    return sum(1 for op, _uid in index.calls if op == "search")


def last_timing(s):
    return json.loads(s.timings_path.read_text(encoding="utf-8").splitlines()[-1])


# --- which messages count ------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Verify that red light has a longer wavelength than blue",
    "verify: the sky is blue because of Rayleigh scattering",
    "Please verify the boiling point of water at sea level",
    "Can you verify that the Great Wall is visible from space?",
    "fact-check: Napoleon was short",
    "Fact check the date of the first moon landing",
    "double-check the speed of light",
    "check the facts on Pluto being a planet",
    "Why is the sky blue? Cite sources.",
    "Why is the sky blue? Answer with sources.",
    "Explain photosynthesis with references",
    "Give me references for black holes",
    "list sources for the age of the universe",
    "according to Wikipedia, how tall is Everest?",
    "﻿VERIFY THE HEIGHT OF EVEREST",
    "Why is the sky blue? cite your sources!",
])
def test_explicit_verification_wordings(text):
    assert verification_request(text) == VERIFY


@pytest.mark.parametrize("text", [
    "source?", "Sources?", "sources please", "any sources?", "what's your source?", "What are your sources?",
    "cite sources", "give me references", "verify this", "Verify that.", "fact-check that", "Can you double-check that?",
    "according to Wikipedia?",
])
def test_verification_with_nothing_to_check(text):
    assert verification_request(text) == VERIFY_NO_TOPIC


@pytest.mark.parametrize("text", [
    # ordinary chat and ambiguous wordings keep their routes
    "Why is the sky blue?", "Is it true that cats purr?", "is this true?", "true or false: the sun is a star",
    "are you sure?", "how do you know that?", "What is the source of the Nile?", "show me the source code of Linux",
    "give me sources of protein", "explain it with reference to history", "I love open source", "hi",
    "verification is hard", "Research why the sky is blue",
    # the user's own information never goes to web research
    "verify my notes", "fact-check what I told you", "verify my email address", "give me references for my essay",
    "can you verify the claim I heard about tea", "double-check our history", "verify what I said about tea",
    # one line, at most 500 characters, as for "research ..."
    "verify\nthe height of Everest", "verify " + "x" * 600, "", None,
])
def test_everything_else_is_not_a_verification_request(text):
    assert verification_request(text) is None


# --- where they go -------------------------------------------------------------------------------------

def test_a_verification_request_uses_only_the_research_route(tmp_path):
    s, index, web = session(tmp_path)
    text = "Why is the sky blue? Cite sources."
    reply = s.reply(text).text
    assert Recorder.calls == [("research", text, ["fetch_webpage", "search_web"])]  # no fast route, no agent
    assert searches(index) == 0  # no saved-fact lookup
    assert f"Sources checked:\n- Test page: {ARTICLE}" in reply  # the page that was actually read
    assert f"https://made-up.example/x {UNVERIFIED}" in reply  # a link the tools never returned
    assert last_timing(s)["route"] == "research"
    assert [t.content for t in s.service.recent_turns(1)] == [text, reply]  # saved like any other answer
    s.close()


def test_quotations_are_still_checked_against_the_page(tmp_path):
    Recorder.answer = f'The page says "{TRUE_QUOTE}" ({ARTICLE}) and "it invented the internet" ({ARTICLE}).'
    s, _index, _web = session(tmp_path)
    reply = s.reply("verify what CrewAI is").text
    assert f'"it invented the internet" {UNVERIFIED_QUOTE}' in reply
    assert f'"{TRUE_QUOTE}" {UNVERIFIED_QUOTE}' not in reply
    s.close()


def test_research_never_sees_history_saved_facts_or_notes(tmp_path):
    s, index, web = session(tmp_path)
    s.reply("remember that I prefer jasmine tea")  # a saved fact
    s.reply("save a note called plans: codename Falcon")  # a note
    s.reply("my project codename is Falcon")  # history (answered by the agent)
    lookups = searches(index)
    s.reply("verify the boiling point of water")
    assert Recorder.calls[-1] == ("research", "verify the boiling point of water", ["fetch_webpage", "search_web"])
    assert searches(index) == lookups  # no memory lookup for the research request
    sent = " ".join(r["url"].lower() for r in web.requests)
    assert "boiling" in sent and not any(word in sent for word in ("jasmine", "falcon", "codename", "plans"))
    s.close()


@pytest.mark.parametrize("text", ["verify my notes", "fact-check what I told you", "verify what I said about tea"])
def test_personal_verification_wordings_never_reach_the_web(tmp_path, text):
    s, _index, web = session(tmp_path)
    s.reply(text)
    assert [c[0] for c in Recorder.calls] == ["agent"] and web.requests == []  # their usual, tool-using route
    s.close()


def test_with_web_research_switched_off_nothing_is_claimed(tmp_path):
    s, _index, web = session(tmp_path, settings=WEB_OFF)
    assert s.research is None
    reply = s.reply("Why is the sky blue? Cite sources.").text
    assert reply == chat.VERIFY_OFF_REPLY and "nothing was looked up" in reply
    assert Recorder.calls == [] and web.requests == []  # no model call, no web request, no fast-route answer
    assert last_timing(s)["route"] == "code"
    assert [t.content for t in s.service.recent_turns(1)] == ["Why is the sky blue? Cite sources.", reply]
    s.close()


def test_with_search_off_nothing_is_claimed(tmp_path):
    s, _index, web = session(tmp_path, web_settings=NO_CONTACT)
    reply = s.reply("verify the speed of light").text
    assert reply.startswith("I can't verify that right now: web search is off, so nothing was looked up.")
    assert "contact" in reply  # the reason from ResearchSession.unavailable_reason()
    assert Recorder.calls == [] and web.requests == []
    s.close()


@pytest.mark.parametrize("text", ["source?", "verify that", "cite sources", "Can you double-check that?"])
def test_nothing_to_check_gets_a_question_back(tmp_path, text):
    s, _index, web = session(tmp_path)
    s.reply("Why is the sky blue?")  # an earlier answer is not researched in its place
    calls = list(Recorder.calls)
    reply = s.reply(text).text
    assert reply == chat.VERIFY_NO_TOPIC_REPLY and "Tell me what to check" in reply
    assert Recorder.calls == calls and web.requests == []  # no model call, no web request
    assert s.service.recent_turns(1)[-1].content == reply
    s.close()


@pytest.mark.parametrize("text,route", [
    ("Why is the sky blue?", "chat"),
    ("Is it true that cats purr?", "chat"),
    ("are you sure?", "chat"),
    ("hi", "chat"),
    ("Research why the sky is blue", "research"),
    ("add a to-do called verify the invoice", None),
    ("save a note called sources: library list", None),
    ("who are you?", None),
])
def test_other_routes_are_unchanged(tmp_path, text, route):
    s, _index, _web = session(tmp_path)
    s.reply(text)
    assert [c[0] for c in Recorder.calls] == ([] if route is None else [route])
    s.close()


def test_a_remote_provider_verifies_through_research_too(tmp_path):
    s, index, _web = session(tmp_path, provider=GROQ)
    s.reply("fact-check: Napoleon was short")
    s.reply("Why is the sky blue?")
    assert [c[0] for c in Recorder.calls] == ["research", "agent"]  # remote: never the fast route
    assert searches(index) == 0
    s.close()


def test_research_requests_keep_their_own_trigger():
    assert is_research_request("Research why the sky is blue") and verification_request("Research why") is None
