"""Research requests keep the web tools, and an answer that claims research nobody did is marked.

The tool-group rules (routing.tool_groups) first gave "find articles on sleep and write a note" only the note
tools, so the model could not search. Now research-shaped requests keep the web tools, and on the full agent and
the chat route an answer that says it searched or found articles, sources or reviews, when no web search or page
read happened, gets NOT_SEARCHED; with web research off every link in it is marked unverified. Scripted fake
assistants, FakeWeb, fake semantic index, temporary workspaces. No network, no model endpoint.
"""
import dataclasses

import pytest
from memfakes import FakeIndex
from test_research import SETTINGS as WEB_SETTINGS, make_session

import personal_agent.chat as chat
from personal_agent.action_claims import NOT_SEARCHED, claims_web_research, flag_unsearched
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.research import UNVERIFIED
from personal_agent.tools import WEB_TOOL_NAMES

ON = dataclasses.replace(load_settings(DEFAULT_CONFIG_PATH, env={}), web=WEB_SETTINGS)
OFF = dataclasses.replace(ON, web=dataclasses.replace(WEB_SETTINGS, enabled=False))
LOCAL = ON.providers["ollama-local"]
FOUR = [  # the review's examples: each needs the web and a place to put the result
    ("Find articles on sleep and write a note summarising them.", "create_note"),
    ("What are good sources on intermittent fasting? Add them to my notes.", "create_note"),
    ("Find reviews of the Pixel 9 and add the pros to my to-dos.", "add_todo"),
    ("Compare the best budget laptops and note the winner.", "create_note"),
]
INVENTED = "I found these articles on sleep: https://example.com/sleep-study. Sleep needs vary."


class Scripted:
    answer = "agent answer"
    action = None  # called with the session before answering, as a tool call would act
    session = None

    def __init__(self, provider, tools_factory):
        self.tools_factory = tools_factory

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        if Scripted.action is not None:
            Scripted.action(Scripted.session)
        return Scripted.answer

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        return Scripted.answer


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    Scripted.answer, Scripted.action, Scripted.session = "agent answer", None, None
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])


def session(tmp_path, settings):
    research, _web = make_session()
    s = chat.ChatSession(settings, LOCAL, lambda q: False, lambda _t: None, assistant_factory=Scripted,
                         workspace=tmp_path, index_factory=lambda *_: FakeIndex(),
                         research_factory=lambda _s: research)
    s.keep_warm = lambda provider: False
    Scripted.session = s
    return s


# --- the tools offered ---

@pytest.mark.parametrize("request_text,destination", FOUR)
def test_research_requests_get_the_web_tools_and_their_destination_tools(tmp_path, request_text, destination):
    s = session(tmp_path, ON)
    s.active_log = s.research.new_request(request_text)  # as the agent route sets it before the model runs
    names = {t.name for t in s.assistant.tools_factory(request_text)}
    assert WEB_TOOL_NAMES <= names and destination in names
    s.close()


def test_plain_note_and_todo_requests_get_no_web_tools(tmp_path):
    s = session(tmp_path, ON)
    s.active_log = s.research.new_request("")
    for request_text in ("save a note called shop: milk", "add a to-do: review the budget", "find my note about tea"):
        assert not WEB_TOOL_NAMES & {t.name for t in s.assistant.tools_factory(request_text)}, request_text
    s.close()


# --- the claim check ---

@pytest.mark.parametrize("answer", [
    INVENTED,
    "I searched the web and the best budget laptop is the Acer Aspire 5.",
    "I've looked it up: the Pixel 9 has a good camera.",
    "Based on my research, intermittent fasting may help some people.",
    "According to my search, adults need 7 to 9 hours of sleep.",
    "I found three reviews of the Pixel 9. Pros: camera, battery.",
    "Here are some sources I found: the NHS and the Sleep Foundation.",
])
def test_research_claims_are_recognised(answer):
    assert claims_web_research(answer)
    assert flag_unsearched(answer, searched=False).endswith(NOT_SEARCHED)
    assert flag_unsearched(answer, searched=True) == answer


@pytest.mark.parametrize("answer", [
    "I can't search the web for this request, so this is from general knowledge: adults need 7 to 9 hours.",
    "I didn't look anything up. Good sources usually include the NHS.",
    "Saved a note called sleep with these points.",
    "I found your note about tea.",
    "The best budget laptops usually have 8 GB of memory.",
    "",
])
def test_honest_or_unrelated_answers_are_not_flagged(answer):
    assert not claims_web_research(answer)
    assert flag_unsearched(answer, searched=False) == answer


# --- on the routes ---

# Reaches the full agent: it asks for studies, but the result goes to memory, which research_save never searches for.
AGENT_SOURCES = "look for studies about caffeine and remember the main finding"


def test_research_requests_with_web_off_get_an_honest_reply_and_no_model_call(tmp_path):
    s = session(tmp_path, OFF)
    assert s.research is None
    Scripted.answer = INVENTED  # never used: no model is called
    for request_text, destination in FOUR:
        answer = s.ask(request_text)
        assert answer.startswith("I can't research this right now: nothing was looked up")
        assert ("no note was saved" if destination == "create_note" else "no to-do was added") in answer
        assert s._route == "code"
    assert not list((tmp_path / "notes").glob("*.md")) and not s.todos.list(include_done=True)
    s.close()


def test_agent_with_web_off_marks_invented_research_and_links(tmp_path):
    s = session(tmp_path, OFF)
    Scripted.answer = INVENTED
    answer = s.ask(AGENT_SOURCES)
    assert s._route == "agent"
    assert answer.endswith(NOT_SEARCHED)
    assert f"https://example.com/sleep-study {UNVERIFIED}" in answer
    s.close()


def test_agent_that_lists_sources_without_claiming_a_search_is_marked(tmp_path):
    """Live check, 2026-10-30: sources that looked invented, no search, and no claim of one."""
    s = session(tmp_path, ON)
    Scripted.answer = ("Several excellent sources on caffeine include a 2009 review by Cohn et al. "
                       "[https://academic.example/caffeine]")
    answer = s.ask(AGENT_SOURCES)
    assert answer.endswith(NOT_SEARCHED) and UNVERIFIED in answer
    s.close()


def test_agent_with_web_on_but_no_search_marks_the_claim(tmp_path):
    s = session(tmp_path, ON)
    Scripted.answer = INVENTED
    answer = s.ask(AGENT_SOURCES)
    assert answer.endswith(NOT_SEARCHED) and UNVERIFIED in answer
    s.close()


def test_agent_that_really_searched_is_not_marked(tmp_path):
    s = session(tmp_path, ON)

    def searched(sess):  # what search_web and fetch_webpage record in the request's log
        sess.active_log.searches += 1
        sess.active_log.allow("https://example.com/sleep-study")

    Scripted.answer, Scripted.action = INVENTED, searched
    answer = s.ask(AGENT_SOURCES)
    assert NOT_SEARCHED not in answer and UNVERIFIED not in answer
    s.close()


def test_chat_route_claim_of_research_is_marked(tmp_path):
    s = session(tmp_path, OFF)
    Scripted.answer = "Based on my research, the Moon is about 384,000 km away."
    answer = s.ask("How far away is the Moon?")
    assert s._route == "chat"  # the fast route, which has no tools at all
    assert answer.endswith(NOT_SEARCHED)
    s.close()


def test_chat_route_answer_to_a_question_about_reviews_is_marked(tmp_path):
    s = session(tmp_path, OFF)
    Scripted.answer = "Reviewers praise its battery and camera."
    answer = s.ask("Are the reviews of e-readers good?")
    assert s._route == "chat" and answer.endswith(NOT_SEARCHED)
    s.close()
