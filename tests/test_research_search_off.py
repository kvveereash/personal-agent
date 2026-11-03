"""Three research problems found on staging (2026-11-02, docs/g0.3-staging-research-test.md, run 1), with web search
off because the PA_DEMO_WEB_CONTACT secret was not set:

1. `research ...` ran the research agent and spent 4 Groq calls, although the hosted help promises that research
   says search is off "instead of searching".
2. The answer told the visitor to set PERSONAL_AGENT_WEB_CONTACT, the private app's setting: the model paraphrased
   the search tool's error, which named it.
3. "Sources checked 1" listed a URL the model guessed, whose page had no readable text.

Offline: fake web, scripted fake model, every visitor folder in pytest's tmp."""
import dataclasses

import pytest
from test_demo import env, make  # noqa: F401  (env is a fixture)
from test_hosted_research import SEARCH, fetched, hosted_research, results, script, session
from test_research_route import FakeLLM
from webfakes import FakeWeb, html

from personal_agent.chat import RESEARCH_OFF_REPLY, ChatSession
from personal_agent.config import CONTACT_ENV, WebSettings
from personal_agent.demo.config import WEB_CONTACT_ENV, demo_settings
from personal_agent.demo.session import RESEARCH_OFF_HELP
from personal_agent.research import UNVERIFIED, RequestLog, ResearchSession, user_agent

GUESSED = "https://news.example.org/history-of-tea"  # a host the fake web resolves
HOSTED_OFF = ("Web search is off on this server: Wikipedia asks every app for contact details, and this server's "
              f"{WEB_CONTACT_ENV} setting is not set yet.")


@pytest.fixture
def no_contact(monkeypatch):
    monkeypatch.delenv(WEB_CONTACT_ENV, raising=False)


# --- 1. search off: research says so, with no model call ---

def test_hosted_research_with_search_off_says_so_without_a_model_call(env, no_contact):
    s = make(env)
    reply = s.reply("research the history of tea")
    assert reply.text == RESEARCH_OFF_REPLY.format(reason=HOSTED_OFF)
    assert env["sent"] == []  # staging spent 4 Groq calls here
    assert s._sources == [] and s.quota.used == 1  # a message like any other: counted, but costs no tokens
    assert "instead of searching" in RESEARCH_OFF_HELP  # what the help promises, now true
    s.close()


def test_hosted_verify_and_research_give_the_same_reason(env, no_contact):
    s = make(env)
    research = s.reply("research the history of tea").text
    verify = s.reply("verify that the Moon has no air").text
    assert research.endswith(HOSTED_OFF) and verify.endswith(HOSTED_OFF) and env["sent"] == []
    s.close()


def test_with_the_contact_set_hosted_research_still_runs(env):
    research, web = hosted_research({SEARCH: results("History of tea")})
    s = session(env, research)
    s.assistant.llm = FakeLLM(script(("search", "tea history"), ("answer", "I found only a title.")))
    reply = s.reply("research the history of tea").text
    assert not reply.startswith("I can't research that") and web.requests  # the agent searched
    s.close()


def test_the_private_app_keeps_researching_a_named_page_without_search(tmp_path):
    """The private app's research agent can still read a page the user names when search is off."""
    assert "self.research_needs_search = False" in __import__("inspect").getsource(ChatSession.__init__)


# --- 2. the hosted app never names the private app's setting ---

def test_the_hosted_search_tool_error_names_only_the_hosted_setting(no_contact):
    hosted = ResearchSession(demo_settings({}).web, client=FakeWeb().client())
    out = hosted.search("tea history", RequestLog())
    assert out == f"Error: {HOSTED_OFF}"
    assert CONTACT_ENV not in out and "providers.toml" not in out


def test_the_private_search_tool_error_is_unchanged():
    private = ResearchSession(WebSettings(), client=FakeWeb().client())
    reason = private.unavailable_reason()
    assert CONTACT_ENV in reason and "config/providers.toml" in reason


def test_a_paraphrase_naming_the_private_setting_is_replaced_for_visitors(env):
    s = make(env)
    text = s._hosted(f"If you can enable the web search (set {CONTACT_ENV}), I can re-run the research.")
    assert CONTACT_ENV not in text and f"(set {WEB_CONTACT_ENV})" in text
    s.close()


def test_a_full_agent_answer_paraphrasing_the_tool_error_reaches_the_visitor_in_hosted_words(env, no_contact):
    s = make(env)
    env["replies"].append(__import__("test_hosted_parity").stream_of(
        f"Search failed: set the {CONTACT_ENV} environment variable."))
    reply = s.reply("Tell me a fun fact about octopuses").text
    assert CONTACT_ENV not in reply and WEB_CONTACT_ENV in reply
    s.close()


# --- 3. a page with no readable text is not a source ---

def test_a_page_with_no_readable_text_is_not_a_source(env):
    research, web = hosted_research({SEARCH: results("History of tea"), GUESSED: html("<script>app()</script>")})
    s = session(env, research)
    s.assistant.llm = FakeLLM(script(("search", "tea history"), ("read", GUESSED),
                                     ("answer", f"The page did not say ({GUESSED}).")))
    reply = s.reply("research the history of tea").text
    assert fetched(web) == [] and GUESSED in [r["url"] for r in web.requests]  # it was read
    assert s._sources == []  # no source card
    assert "Sources checked: none (only search results were seen; no page was read)." in reply
    assert f"{GUESSED} {UNVERIFIED}" in reply  # a link to it is not treated as a source
    assert "Research coverage" not in reply
    s.close()


def test_the_model_is_told_the_empty_page_is_not_a_source():
    web_settings = WebSettings(contact="tester@example.com", min_seconds_between_requests=0)
    fake = FakeWeb({"https://en.wikipedia.org/robots.txt": (200, {"content-type": "text/plain"}, "User-agent: *\n"),
                    GUESSED: html("")})
    research = ResearchSession(web_settings, client=fake.client(user_agent=user_agent(web_settings.contact)))
    log = RequestLog(request="history of tea")
    out = research.fetch(GUESSED, log)
    assert out.startswith(f"Read {GUESSED}, but it has no readable text") and "not a source" in out
    assert log.pages == [] and log.fetches == 1 and GUESSED not in log.urls


def test_a_page_with_text_is_still_a_source(env):
    research, _ = hosted_research({SEARCH: results("History of tea"),
                                   GUESSED: html("<p>Tea drinking began in China.</p>")})
    s = session(env, research)
    s.assistant.llm = FakeLLM(script(("search", "tea history"), ("read", GUESSED),
                                     ("answer", f"Tea drinking began in China ({GUESSED}).")))
    reply = s.reply("research the history of tea").text
    assert [p.url for p in s._sources] == [GUESSED] and UNVERIFIED not in reply
    s.close()


def test_hosted_settings_name_the_hosted_setting():
    assert demo_settings({}).web.contact_setting == WEB_CONTACT_ENV
    assert WebSettings().contact_setting == ""
    assert dataclasses.replace(WebSettings(), contact="x").contact_setting == ""
