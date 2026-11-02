"""Identity and capability answers, and that every other request keeps its route. Offline.

"Who are you?" and "What can you do?" get fixed answers built from what the code supports, with
no model call. The assistant here fails the test if any model route is used where none should be.
"""

import dataclasses
import time

import pytest
from memfakes import FakeIndex

import personal_agent.agent as agent
import personal_agent.chat as chat
from personal_agent.about import CANNOT, Status, about_kind, about_reply
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.tools import MEMORY_TOOL_NAMES, TOOL_NAMES, WEB_TOOL_NAMES

FAKE_KEY = "gsk_FAKE_ABOUT_SECRET_1234567890"
SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={"GROQ_API_KEY": FAKE_KEY})
WITH_CONTACT = load_settings(DEFAULT_CONFIG_PATH, env={"PERSONAL_AGENT_WEB_CONTACT": "test@example.org"})
LOCAL = SETTINGS.providers["ollama-local"]
GROQ = SETTINGS.providers["groq"]
NO_MODEL = object()


class Recorder:
    """Records which model route each request used; answers with the route name."""

    calls: list = []

    def __init__(self, provider, tools_factory):
        self.provider = provider

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        Recorder.calls.append(("agent", request))
        return "agent answer"

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        Recorder.calls.append(("chat", request))
        return "chat answer"

    def research(self, request, tools):
        Recorder.calls.append(("research", request))
        return "research answer"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    Recorder.calls = []
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])


def session(tmp_path, provider=LOCAL, settings=SETTINGS):
    return chat.ChatSession(settings, provider, lambda q: False, lambda _t: None, assistant_factory=Recorder,
                            workspace=tmp_path, index_factory=lambda *_: FakeIndex())


# --- which questions get the fixed answers --------------------------------------------------------------

@pytest.mark.parametrize("text,kind", [
    ("Who are you?", "identity"), ("who are you ?", "identity"), ("hi, who are you?", "identity"),
    ("What is your name?", "identity"), ("what\u2019s your name", "identity"), ("\ufeffWho are you?", "identity"),
    ("tell me about yourself please", "identity"),
    ("What can you help me do?", "capabilities"), ("What features do you support?", "capabilities"),
    ("what can you do", "capabilities"), ("How can you help me?", "capabilities"),
    ("What are your capabilities?", "capabilities"), ("Hello! What can you do for me?", "capabilities"),
    ("what are you doing?", None), ("who is the president?", None), ("what can you tell me about mars?", None),
    ("what can you do with my notes?", None), ("who are you and what is 2+2?", None), ("", None),
])
def test_only_the_plain_questions_get_fixed_answers(text, kind):
    assert about_kind(text) == kind


FOUR = [("Who are you?", "identity"), ("What can you help me do?", "capabilities"),
        ("What features do you support?", "capabilities"), ("What can you do?", "capabilities")]


def _variants(question):
    bare = question.rstrip("?")
    return [question, question.upper(), question.lower(), bare, bare + "?!", bare + " ??", bare + "...",
            f"  {bare.lower()}  ?  ", "hey, " + question, bare + ", please?"]


@pytest.mark.parametrize("text,kind", [(v, kind) for question, kind in FOUR for v in _variants(question)])
def test_the_four_questions_in_any_case_and_punctuation(text, kind):
    assert about_kind(text) == kind


@pytest.mark.parametrize("text", [
    "research who are you", "research what can you do", "remember that who are you is a song",
    "add a to-do: what can you do", "save a note called faq: what features do you support?",
    "forget what can you do", "who are you going to call?", "what can you do about my to-dos?",
    "what features do you support for email?", "Who are you? Also add milk to my to-dos",
    "who are\nyou?",
])
def test_requests_that_only_contain_the_questions_are_not_intercepted(text):
    assert about_kind(text) is None


@pytest.mark.parametrize("question", [q for q, _ in FOUR])
def test_each_fixed_answer_makes_no_model_call_and_is_saved_to_history(tmp_path, question):
    s = session(tmp_path)
    result = s.reply(question)
    assert result.kind == "answer" and result.text.startswith("I'm Personal Agent")
    assert Recorder.calls == []
    assert [t.content for t in s.service.recent_turns(1)] == [question, result.text]
    s.close()


def test_the_chat_line_names_the_model_that_answers(tmp_path, monkeypatch):
    s = session(tmp_path)
    assert "- **Chat:** answer general questions with the local model (qwen3.5:2b)" in s.reply("What can you do?").text
    s.close()
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    s = session(tmp_path / "remote", GROQ)
    assert f"- **Chat:** answer general questions with groq ({GROQ.model})" in s.reply("What can you do?").text
    s.close()


# --- the answers ----------------------------------------------------------------------------------------

def test_who_are_you_names_personal_agent_without_a_model_call(tmp_path):
    s = session(tmp_path)
    result = s.reply("Who are you?")
    assert result.kind == "answer" and result.text.startswith("I'm Personal Agent")
    assert "a local model on this computer (qwen3.5:2b)" in result.text
    assert Recorder.calls == []
    assert s.service.count_turns() == 2  # saved to history like any other answer
    turns = s.service.recent_turns(1)
    assert [t.content for t in turns] == ["Who are you?", result.text]
    s.close()


@pytest.mark.parametrize("question", ["What can you help me do?", "What features do you support?"])
def test_capabilities_describe_only_what_is_implemented(tmp_path, question):
    s = session(tmp_path, settings=WITH_CONTACT)
    text = s.reply(question).text
    assert Recorder.calls == []
    assert text.startswith("I'm Personal Agent. Here is what I can do:")
    for line in ("- **Chat:**", "- **To-dos:** add, list, complete and delete", "- **Notes:** create, read and list",
                 "- **Daily planning:** say \"plan my day: ...\"", "A plan changes nothing",
                 "- **Memory:** remember facts", "search, list, change and forget",
                 "- **Web research (read-only):** start a message with \"research ...\" and I search Wikipedia"):
        assert line in text
    assert "Deleting asks you to confirm first." in text and "Changing and forgetting ask you first." in text
    assert "never overwritten, and notes can't be edited or deleted" in text
    s.close()


def test_the_answer_matches_the_real_tools_and_commands(tmp_path):
    # If a tool or command is added or removed, this fails until the capability answer is updated.
    assert TOOL_NAMES | MEMORY_TOOL_NAMES | WEB_TOOL_NAMES == {
        "add_todo", "list_todos", "complete_todo", "delete_todo", "create_note", "read_note", "list_notes",
        "remember_fact", "search_memory", "list_memories", "update_memory", "forget_memory",
        "search_web", "fetch_webpage"}
    s = session(tmp_path)
    text = s.reply("what can you do?").text
    for command in s.commands:
        shown = "memory restore NAME" if command == "memory restore" else command
        assert f"`{shown}`" in text
    s.close()


@pytest.mark.parametrize("word", ["game", "email", "recipe", "calendar"])
def test_unsupported_features_appear_only_as_things_it_cannot_do(tmp_path, word):
    s = session(tmp_path)
    for question in ("Who are you?", "What can you help me do?"):
        for line in s.reply(question).text.splitlines():
            if word in line.lower():
                assert line.startswith(CANNOT)
    s.close()


def test_the_answers_never_claim_a_search_was_done(tmp_path):
    s = session(tmp_path, settings=WITH_CONTACT)
    for question in ("Who are you?", "What can you do?"):
        text = s.reply(question).text.lower()
        assert "i searched" not in text and "i looked" not in text and "according to" not in text
    s.close()


def test_the_answer_says_what_is_switched_off():
    base = Status(model="qwen3.5:2b", local=True, provider_name="ollama-local", memory=True, memory_in_chat=True,
                  keyword_only=False, research=True, search_name="wikipedia", search_off=False)
    off = about_reply("capabilities", dataclasses.replace(base, research=False))
    assert "- **Web research:** switched off in config/providers.toml." in off
    no_contact = about_reply("capabilities", dataclasses.replace(base, search_off=True))
    assert "Wikipedia search is off until PERSONAL_AGENT_WEB_CONTACT is set" in no_contact
    assert "unavailable right now" in about_reply("capabilities", dataclasses.replace(base, memory=False))
    assert "uses keywords" in about_reply("capabilities", dataclasses.replace(base, keyword_only=True))


def test_planning_is_offered_wherever_the_planner_route_runs():
    base = Status(model="qwen/qwen3.8-27b", local=False, provider_name="groq", memory=True, memory_in_chat=False,
                  keyword_only=False, research=True, search_name="wikipedia", search_off=False)
    assert "- **Daily planning:** only with the local model." in about_reply("capabilities", base)
    remote_planner = about_reply("capabilities", dataclasses.replace(base, planning=True))
    assert "say \"plan my day: ...\"" in remote_planner and "only with the local model" not in remote_planner
    local = about_reply("capabilities", dataclasses.replace(base, local=True, model="qwen3.5:2b"))
    assert "say \"plan my day: ...\"" in local


def test_a_readable_label_replaces_the_internal_provider_name():
    base = Status(model="qwen/qwen3.8-27b", local=False, provider_name="groq-demo", memory=True, memory_in_chat=False,
                  keyword_only=False, research=True, search_name="wikipedia", search_off=False,
                  label="Qwen 3.8 27B on Groq")
    for kind in ("identity", "capabilities"):
        text = about_reply(kind, base)
        assert "Qwen 3.8 27B on Groq" in text and "groq-demo" not in text and "qwen/qwen3.8-27b" not in text
    unlabelled = about_reply("identity", dataclasses.replace(base, label=""))
    assert "groq-demo, a hosted model (qwen/qwen3.8-27b)" in unlabelled  # the private app's wording is unchanged


def test_the_search_off_line_names_the_setting_this_app_uses():
    base = Status(model="qwen3.5:2b", local=True, provider_name="ollama-local", memory=True, memory_in_chat=True,
                  keyword_only=False, research=True, search_name="wikipedia", search_off=True)
    assert "off until PERSONAL_AGENT_WEB_CONTACT is set" in about_reply("capabilities", base)
    hosted = about_reply("capabilities", dataclasses.replace(base, search_setting="this server's PA_DEMO_WEB_CONTACT setting"))
    assert "off until this server's PA_DEMO_WEB_CONTACT setting is set" in hosted
    assert "PERSONAL_AGENT_WEB_CONTACT" not in hosted


def test_the_private_app_keeps_its_own_words_for_capabilities(tmp_path, monkeypatch):
    """The private app on a remote model keeps the planner local, names its provider and its own contact setting."""
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    s = session(tmp_path, GROQ)
    assert s.remote_routes is False and s.model_label == ""
    text = s.reply("what can you do?").text
    assert "- **Daily planning:** only with the local model." in text
    assert "groq (qwen/qwen3.8-27b)" in text and "PERSONAL_AGENT_WEB_CONTACT" in text
    assert Recorder.calls == []
    s.close()
    local = session(tmp_path / "local")
    status = local._status()
    assert status.local and status.search_setting == "PERSONAL_AGENT_WEB_CONTACT" and status.label == ""
    local.close()


def test_remote_models_are_described_honestly(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    s = session(tmp_path, GROQ)
    assert "groq, a hosted model" in s.reply("who are you?").text
    text = s.reply("what can you do?").text
    assert "not shared with groq, so I can't search or change them in chat" in text
    assert FAKE_KEY not in text and Recorder.calls == []
    s.close()


# --- every other request keeps its route ----------------------------------------------------------------

@pytest.mark.parametrize("request_text,route", [
    ("research what Python is used for", "research"),
    ("research what can you do", "research"),
    ("search the web for llamas", "research"),
    ("add a to-do: what can you do", NO_MODEL),  # a plain to-do request, handled by code (todo_commands.py)
    ("add milk to my to-dos", NO_MODEL),
    ("show my to-dos", NO_MODEL),
    ("complete #1", NO_MODEL),
    ("put milk on my to-do list", "agent"),
    ("delete #1", NO_MODEL),  # one to-do by number: code finds it, the human confirms (todo_commands.py)
    ("delete the milk to-do", "agent"),
    ("save a note called ideas: try tea", NO_MODEL),  # a plain note request, handled by code (note_commands.py)
    ("jot down a note called ideas: try tea", "agent"),
    ("read note ideas", NO_MODEL),
    ("what does my ideas note say?", "agent"),
    ("forget memory #1", "agent"),
    ("what do you remember about tea?", "agent"),
    ("what is a black hole?", "chat"),
    ("what can you tell me about mars?", "chat"),
    ("explain recursion simply", "chat"),
    ("remember that I like green tea", NO_MODEL),
    ("Who are you?", NO_MODEL),
    ("What features do you support?", NO_MODEL),
    ("memory status", NO_MODEL),
    ("help", NO_MODEL),
])
def test_routes(tmp_path, request_text, route):
    s = session(tmp_path)
    s.reply(request_text)
    assert [c[0] for c in Recorder.calls] == ([] if route is NO_MODEL else [route])
    s.close()


# --- the compact chat prompt carries the same contract ------------------------------------------------

def test_compact_prompt_states_the_capability_contract():
    flat = " ".join(agent.CHAT_SYSTEM_PROMPT.split())
    assert flat.startswith("You are Personal Agent")
    assert ("Personal Agent can only: chat; keep to-dos (add, list, complete, delete); keep notes (create, "
            "read, list); keep memories (remember, search, list, change, forget); and do read-only web research "
            "when a message starts with \"research\".") in flat
    assert ("It cannot send email, play games, manage recipes or calendars, run programs or open files; "
            "never claim otherwise.") in flat


def test_compact_prompt_separates_general_knowledge_from_research():
    flat = " ".join(agent.CHAT_SYSTEM_PROMPT.split())
    assert "You have no tools here and did not search the web: answer from general knowledge" in flat
    assert "never say you looked something up" in flat
    assert "for facts that may be out of date suggest \"research ...\"" in flat
    assert "If you are not sure, say so instead of guessing." in flat
    assert "Be concise" in flat


def test_compact_prompt_stays_compact():
    total = sum(len(m["content"]) for m in agent.chat_messages("hi"))
    assert total < 1600  # ~357 tokens at 4.19 characters per token (calibrated on Ollama), vs ~2,750 for the agent


# --- the UI shows the fixed answer and keeps it in the conversation --------------------------------

def test_page_shows_the_identity_answer_without_a_model_call(tmp_path, monkeypatch):
    pytest.importorskip("streamlit", reason="the web UI needs the ui extra")
    from streamlit import config as st_config
    from streamlit.testing.v1 import AppTest

    from personal_agent.ui import launch
    from personal_agent.ui import worker as backend

    st_config.set_option("server.address", "127.0.0.1")
    monkeypatch.setattr(backend, "start_worker",
                        lambda settings: backend.ChatWorker(lambda confirm, write: session(tmp_path)))
    monkeypatch.setattr(backend, "check_health", lambda settings: backend.Health(True, (), ()))
    at = AppTest.from_file(str(launch.APP), default_timeout=30)
    try:
        at.run()
        w = at.session_state["worker"]
        assert w.ready.wait(10)
        at.run()
        for question in ("Who are you?", "What can you help me do?"):
            at.chat_input[0].set_value(question).run()
            end = time.monotonic() + 10
            while w.busy and time.monotonic() < end:
                time.sleep(0.02)
            at.run()
        users = [m.markdown[0].value for m in at.chat_message if m.name == "user"]
        bots = [m.markdown[0].value for m in at.chat_message if m.name == "assistant"]
        assert users == ["Who are you?", "What can you help me do?"]
        assert bots[0].startswith("I'm Personal Agent") and "Here is what I can do:" in bots[1]
        assert Recorder.calls == []
    finally:
        at.session_state["worker"].stop()
        st_config.set_option("server.address", None)
