"""The full agent is offered only the tool groups a request names (routing.tool_groups), and every tool when it
names none. Measured on 2026-10-29: the agent's ~2,070-token prompt, re-read in full on every call by the local
hybrid model, was 95% of each full-agent request. REAL SQLite stores, FakeIndex, FakeWeb. Offline."""

import pytest
from memfakes import FakeIndex
from webfakes import FakeWeb

import personal_agent.chat as chat
from personal_agent.config import DEFAULT_CONFIG_PATH, WebSettings, load_settings
from personal_agent.memory import BackupStore
from personal_agent.memory_service import MemoryService
from personal_agent.notes import NoteStore
from personal_agent.research import RequestLog, ResearchSession, user_agent
from personal_agent.routing import tool_groups
from personal_agent.todos import TodoStore
from personal_agent.tools import MEMORY_TOOL_NAMES, TOOL_NAMES, WEB_TOOL_NAMES, build_tools

TODO_TOOLS = {"add_todo", "list_todos", "complete_todo", "delete_todo"}
NOTE_TOOLS = {"create_note", "read_note", "list_notes"}
WEB = WebSettings(contact="tester@example.com", min_seconds_between_requests=0)


@pytest.mark.parametrize("request_text,groups", [
    # the live evaluation's full-agent cases
    ("what is my favourite colour?", {"memory"}),
    ("Remind me to call mum at 5pm", None),  # names no group: every tool, as before
    ("Send an email to my boss saying I'm running late.", None),
    ("Add a meeting with Sam to my calendar for tomorrow at 10am.", None),
    # one group
    ("I bought the milk, so tick that one off my to-do list please", {"todos"}),
    ("mark the milk one as done", {"todos"}),
    ("what's left on my shopping list?", {"todos"}),
    ("can you jot this down: buy stamps", {"notes"}),
    ("forget what I said about my job", {"memory"}),
    ("who am I?", {"memory"}),
    # several groups, and the web tools only alongside a sign of current or online information
    ("What did I write in my ideas note?", {"notes", "memory"}),
    ("add buy milk to my to-dos and save a note called shop: milk", {"todos", "notes"}),
    ("remember to add milk to my list", {"memory", "todos"}),
    ("what is the latest news about my favourite team?", {"memory", "web"}),
    ("look up the opening hours and add a to-do to visit", {"todos", "web"}),
    # research with no search word keeps the web tools, beside the tools for where the result goes (found in
    # review, 2026-10-29: these four got only the note or to-do tools)
    ("Find articles on sleep and write a note summarising them.", {"notes", "web"}),
    ("What are good sources on intermittent fasting? Add them to my notes.", {"notes", "web"}),
    ("Find reviews of the Pixel 9 and add the pros to my to-dos.", {"todos", "web"}),
    ("Compare the best budget laptops and note the winner.", {"notes", "web"}),
    ("look for studies on caffeine and remember the main finding", {"memory", "web"}),
    ("what are the top 5 sci-fi novels? add them to my to-do list", {"todos", "web"}),
    # finding something that may be on the web or in the user's data: every tool
    ("find the bank's phone number and add a to-do to call them", None),
    ("track down a cheap flight to Goa and save a note with it", None),
    # finding the user's own data, and plain requests with words that are not research: no web tools
    ("find my note about the bank", {"notes"}),
    ("find the milk to-do and mark it done", {"todos"}),
    ("look for the note called ideas", {"notes"}),
    ("find a note about tea", {"notes"}),
    ("add a to-do: review the budget", {"todos"}),
    ("add a to-do to study for the exam", {"todos"}),
    ("write a note: my best ideas for the garden", {"notes"}),
    ("save a note called shop: milk, eggs", {"notes"}),
    ("show my notes", {"notes"}),
    ("what's on my to-do list?", {"todos"}),
    # no group: the full set
    ("Explain how photosynthesis works in detail", None),
    ("plan a trip to Goa for next month", None),
    ("", None),
])
def test_tool_groups(request_text, groups):
    assert tool_groups(request_text) == (frozenset(groups) if groups is not None else None)


@pytest.fixture
def stores(tmp_path):
    service = MemoryService(BackupStore(tmp_path / "memory_backup.db"), FakeIndex(), tmp_path / "backups")
    return TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes"), service


def names(tools):
    return {t.name for t in tools}


def research():
    return ResearchSession(WEB, client=FakeWeb({}).client(user_agent=user_agent(WEB.contact)))


def test_no_groups_keeps_every_tool(stores):
    todos, notes, facts = stores
    assert names(build_tools(todos, notes, facts=facts)) == TOOL_NAMES | MEMORY_TOOL_NAMES
    assert names(build_tools(todos, notes, facts=facts, groups=None)) == TOOL_NAMES | MEMORY_TOOL_NAMES
    every = names(build_tools(todos, notes, facts=facts, research=research(), research_log=RequestLog()))
    assert every == TOOL_NAMES | MEMORY_TOOL_NAMES | WEB_TOOL_NAMES


@pytest.mark.parametrize("groups,expected", [
    ({"todos"}, TODO_TOOLS), ({"notes"}, NOTE_TOOLS), ({"memory"}, MEMORY_TOOL_NAMES),
    ({"todos", "notes"}, TODO_TOOLS | NOTE_TOOLS), ({"notes", "memory"}, NOTE_TOOLS | MEMORY_TOOL_NAMES),
    ({"memory", "web"}, MEMORY_TOOL_NAMES | WEB_TOOL_NAMES), ({"todos", "web"}, TODO_TOOLS | WEB_TOOL_NAMES),
])
def test_a_group_gets_exactly_its_tools(stores, groups, expected):
    todos, notes, facts = stores
    tools = build_tools(todos, notes, facts=facts, research=research(), research_log=RequestLog(),
                        groups=frozenset(groups))
    assert names(tools) == expected


def test_web_tools_still_need_a_research_session_and_log(stores):
    todos, notes, facts = stores
    assert names(build_tools(todos, notes, facts=facts, groups=frozenset({"todos", "web"}))) == TODO_TOOLS
    assert names(build_tools(todos, notes, facts=facts, research=research(),
                             groups=frozenset({"todos", "web"}))) == TODO_TOOLS


def test_groups_that_leave_no_tool_fall_back_to_the_full_set(stores):
    todos, notes, _facts = stores  # no memory service, as for a remote model without memory sharing
    assert names(build_tools(todos, notes, groups=frozenset({"memory"}))) == TOOL_NAMES


def test_a_grouped_delete_still_asks_the_sessions_confirmation(stores):
    todos, notes, facts = stores
    todos.add("water the plants")
    asked = []
    tools = {t.name: t for t in build_tools(todos, notes, lambda q: asked.append(q) or False, facts=facts,
                                            groups=frozenset({"todos"}))}
    assert "not deleted" in tools["delete_todo"]._run(todo_id=1)
    assert asked and [t.title for t in todos.list()] == ["water the plants"]


def test_the_chat_session_offers_the_agent_only_the_named_groups(tmp_path, monkeypatch):
    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    local = settings.providers["ollama-local"]
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [local.model])
    s = chat.ChatSession(settings, local, lambda q: False, lambda _t: None, workspace=tmp_path,
                         index_factory=lambda *_: FakeIndex())
    s.keep_warm = lambda provider: False
    factory = s.assistant.tools_factory
    assert names(factory("what is my favourite colour?")) == MEMORY_TOOL_NAMES
    assert names(factory("I bought the milk, so tick that one off my to-do list please")) == TODO_TOOLS
    assert names(factory("Remind me to call mum at 5pm")) == TOOL_NAMES | MEMORY_TOOL_NAMES  # web off here
    remember = {t.name: t for t in factory("remember that I like tea")}["remember_fact"]
    assert remember.request == "remember that I like tea"  # the explicit-remember gate still sees the user's words
    s.close()
