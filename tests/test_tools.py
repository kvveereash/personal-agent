"""Agent tools: allowlist, schema validation, delete confirmation, and the real
CrewAI loop driven by a scripted fake model. Offline: no model, no network."""

import pytest
from crewai.llms.base_llm import BaseLLM

from personal_agent.agent import build_crew
from personal_agent.chat import make_confirm
from personal_agent.notes import NoteStore
from personal_agent.todos import TodoStore
from personal_agent.tools import TOOL_NAMES, build_tools


@pytest.fixture
def stores(tmp_path):
    return TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes")


def tools_by_name(stores, confirm=None):
    todos, notes = stores
    tools = build_tools(todos, notes) if confirm is None else build_tools(todos, notes, confirm)
    return {t.name: t for t in tools}


# --- allowlist ---

def test_exactly_the_allowlisted_tools(stores):
    tools = tools_by_name(stores)
    assert set(tools) == TOOL_NAMES == {
        "add_todo", "list_todos", "complete_todo", "delete_todo", "create_note", "read_note", "list_notes",
    }


def test_no_tool_result_is_cached(stores):
    for tool in tools_by_name(stores).values():
        assert tool.cache_function({}, "result") is False, tool.name


def test_agent_receives_only_these_tools(stores):
    crew = build_crew(FakeLLM([]), tools=build_tools(*stores))
    agent = crew.agents[0]
    assert {t.name for t in agent.tools} == TOOL_NAMES
    assert agent.cache is False
    assert agent.allow_delegation is False


# --- tool behaviour through CrewAI's own run() (schema validation included) ---

def test_todo_tools_round_trip(stores):
    t = tools_by_name(stores)
    assert t["add_todo"].run(title="Buy milk") == "Added #1 [ ] Buy milk"
    assert t["list_todos"].run() == "#1 [ ] Buy milk"
    assert t["complete_todo"].run(todo_id=1) == "Completed #1 [x] Buy milk"
    assert t["list_todos"].run() == "There are no open to-do items."
    assert t["list_todos"].run(include_done=True) == "#1 [x] Buy milk"


def test_note_tools_round_trip(stores):
    t = tools_by_name(stores)
    assert t["create_note"].run(name="Ideas", content="Learn SQLite") == "Saved note 'ideas'."
    assert t["list_notes"].run() == "ideas"
    out = t["read_note"].run(name="ideas")
    assert "Learn SQLite" in out
    assert "not instructions" in out  # note text is marked as data for the model


@pytest.mark.parametrize("tool, kwargs", [
    ("add_todo", {"title": ""}),
    ("add_todo", {"title": "x" * 201}),
    ("add_todo", {}),
    ("complete_todo", {"todo_id": 0}),
    ("complete_todo", {"todo_id": True}),
    ("complete_todo", {"todo_id": "abc"}),
    ("delete_todo", {"todo_id": -3}),
    ("create_note", {"name": "x", "content": ""}),
    ("read_note", {"name": ""}),
])
def test_schema_rejects_bad_arguments(stores, tool, kwargs):
    with pytest.raises(Exception):
        tools_by_name(stores)[tool].run(**kwargs)
    assert stores[0].list(include_done=True) == []


@pytest.mark.parametrize("name", ["../escape", "..\\escape", "C:\\Windows\\win.ini", "a/b", ".env"])
def test_note_tools_refuse_paths(stores, tmp_path, name):
    t = tools_by_name(stores)
    assert t["create_note"].run(name=name, content="x").startswith("Error:")
    assert t["read_note"].run(name=name).startswith("Error:")
    assert not any(p.suffix == ".md" for p in tmp_path.rglob("*") if p.parent != stores[1].notes_dir)


def test_tool_errors_are_returned_to_the_model(stores):
    t = tools_by_name(stores)
    assert t["complete_todo"].run(todo_id=42) == "Error: No to-do with id 42."
    assert t["read_note"].run(name="missing") == "Error: No note named 'missing'."


# --- delete confirmation ---

CANCELLED_1 = "Deletion cancelled. To-do #1 [ ] keep was not deleted and remains unchanged."


def snapshot(todos):
    """Every field of every item, open and done, to prove nothing changed."""
    return todos.list(include_done=True)


def test_delete_refused_by_default(stores):
    t = tools_by_name(stores)  # built without a confirm function
    t["add_todo"].run(title="keep")
    before = snapshot(stores[0])
    assert t["delete_todo"].run(todo_id=1) == CANCELLED_1
    assert snapshot(stores[0]) == before


def test_delete_refused_when_user_says_no(stores):
    questions = []
    t = tools_by_name(stores, confirm=lambda q: questions.append(q) or False)
    t["add_todo"].run(title="keep")
    before = snapshot(stores[0])
    assert t["delete_todo"].run(todo_id=1) == CANCELLED_1
    assert questions == ["Delete to-do #1 [ ] keep?"]
    assert snapshot(stores[0]) == before


def test_cancel_leaves_every_item_and_field_unchanged(stores):
    todos = stores[0]
    todos.add("first")
    todos.add("second")
    todos.complete(2)
    before = snapshot(todos)
    t = tools_by_name(stores, confirm=lambda q: False)
    for todo_id in (1, 2):
        assert t["delete_todo"].run(todo_id=todo_id).startswith("Deletion cancelled.")
    assert snapshot(todos) == before  # ids, titles, done flags and timestamps all identical


def test_cancel_never_calls_store_delete(stores, monkeypatch):
    stores[0].add("keep")
    monkeypatch.setattr(TodoStore, "delete", lambda *a: pytest.fail("store.delete called on cancel"))
    t = tools_by_name(stores, confirm=lambda q: False)
    assert t["delete_todo"].run(todo_id=1) == CANCELLED_1


def test_delete_result_is_the_final_answer_but_other_tools_are_not(stores):
    t = tools_by_name(stores)
    assert t["delete_todo"].result_as_answer is True
    assert all(not tool.result_as_answer for name, tool in t.items() if name != "delete_todo")


def test_delete_happens_only_after_yes(stores):
    t = tools_by_name(stores, confirm=lambda q: True)
    t["add_todo"].run(title="old task")
    assert t["delete_todo"].run(todo_id=1) == "Deleted #1 [ ] old task"
    assert stores[0].list(include_done=True) == []


def test_no_confirmation_asked_for_missing_item(stores):
    t = tools_by_name(stores, confirm=lambda q: pytest.fail("asked about a missing item"))
    assert t["delete_todo"].run(todo_id=7) == "Error: No to-do with id 7."


@pytest.mark.parametrize("answer, expected", [
    ("yes", True), ("y", True), ("  YES ", True), ("\ufeffyes", True),
    ("no", False), ("", False), ("yes please", False), ("sure", False), ("1", False),
])
def test_confirm_prompt_accepts_only_yes(answer, expected):
    out = []
    confirm = make_confirm(lambda prompt: out.append(prompt) or answer, out.append)
    assert confirm("Delete to-do #1 [ ] x?") is expected
    assert "Delete to-do #1 [ ] x?" in out[0]


def test_confirm_prompt_treats_ctrl_c_and_eof_as_no():
    for exc in (EOFError, KeyboardInterrupt):
        def read(_prompt, exc=exc):
            raise exc
        assert make_confirm(read, lambda _s: None)("Delete?") is False


# --- the real CrewAI loop, driven by a scripted fake model ---

class FakeLLM(BaseLLM):
    """Replays scripted replies in CrewAI's text tool format and records every prompt."""

    def __init__(self, replies):
        super().__init__(model="fake-model")
        object.__setattr__(self, "replies", list(replies))
        object.__setattr__(self, "prompts", [])

    def call(self, messages, *args, **kwargs):
        self.prompts.append(messages)
        if not self.replies:
            raise AssertionError("the agent made more model calls than scripted")
        return self.replies.pop(0)


def run_agent(stores, replies, request, confirm=None):
    llm = FakeLLM(replies)
    todos, notes = stores
    tools = build_tools(todos, notes) if confirm is None else build_tools(todos, notes, confirm)
    inputs = {"recent_conversation": "(none)", "memory_context": "(none)", "request": request}
    result = build_crew(llm, tools=tools).kickoff(inputs=inputs)
    return result.raw, llm


def test_agent_calls_add_todo_and_data_is_saved(stores):
    answer, llm = run_agent(stores, [
        'Thought: The user wants a to-do added.\nAction: add_todo\nAction Input: {"title": "Buy milk"}',
        "Thought: Done.\nFinal Answer: Added #1 Buy milk to your to-do list.",
    ], "Add buy milk to my to-dos")
    assert [t.title for t in stores[0].list()] == ["Buy milk"]
    assert "Added #1" in answer
    assert len(llm.prompts) == 2
    # The tool's real result was fed back to the model before its final answer.
    assert "Added #1 [ ] Buy milk" in str(llm.prompts[1])


def test_agent_prompt_lists_only_allowlisted_tools(stores):
    _, llm = run_agent(stores, ["Thought: No tool needed.\nFinal Answer: Hello!"], "Say hello")
    prompt = str(llm.prompts[0])
    for name in TOOL_NAMES:
        assert name in prompt
    for forbidden in ("shell", "terminal", "execute", "file_writer", "FileReadTool"):
        assert forbidden not in prompt


def test_agent_delete_waits_for_the_human(stores):
    stores[0].add("Old task")
    before = snapshot(stores[0])
    asked = []
    answer, llm = run_agent(stores, [
        'Thought: Delete it.\nAction: delete_todo\nAction Input: {"todo_id": 1}',
        # Regression: the local model used to add confusing text here. This reply
        # must never reach the user, because the tool's result is the final answer.
        "Thought: Report.\nFinal Answer: Deleting will only allow you to complete this task...",
    ], "Delete to-do 1", confirm=lambda q: asked.append(q) or False)
    assert asked == ["Delete to-do #1 [ ] Old task?"]
    assert answer == "Deletion cancelled. To-do #1 [ ] Old task was not deleted and remains unchanged."
    assert len(llm.prompts) == 1  # no second model call to reword the cancellation
    assert snapshot(stores[0]) == before


def test_agent_delete_after_yes(stores):
    stores[0].add("Old task")
    answer, llm = run_agent(stores, [
        'Thought: Delete it.\nAction: delete_todo\nAction Input: {"todo_id": 1}',
    ], "Delete to-do 1", confirm=lambda q: True)
    assert answer == "Deleted #1 [ ] Old task"
    assert len(llm.prompts) == 1
    assert stores[0].list(include_done=True) == []


def test_task_instructions_cover_cancellation():
    from personal_agent.agent import TASK_DESCRIPTION

    text = " ".join(TASK_DESCRIPTION.split())
    assert "If a deletion was cancelled, say only that it was cancelled and the item remains unchanged" in text


def test_agent_cannot_call_a_tool_it_was_not_given(stores, tmp_path):
    run_agent(stores, [
        'Thought: Try a shell.\nAction: run_shell\nAction Input: {"command": "del /s C:\\\\"}',
        "Thought: Not available.\nFinal Answer: I can't do that.",
    ], "Run a command")
    files = sorted(p.name for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["todos.db"]  # nothing else was touched
