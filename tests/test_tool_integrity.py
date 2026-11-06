"""G0.3e: tool argument integrity and action result verification. On staging (2026-11-05) "add eggs" stored the
to-do `")+eggs` and the answer said it added "eggs". The model wrote that argument (Groq's JSON -> CrewAI's
json.loads -> the argument schema -> the tool: nothing rewrites it) and the store accepted it. Now a malformed title
or note name is refused before anything is stored, and the answer is checked against what the tools themselves
reported. Synthetic tool arguments and fake models only: a fake Groq that records requests, temporary folders."""
import json
import threading

import pytest
from test_bounded_context import seed, turns
from test_demo import env, groq_reply, make  # noqa: F401  (env: fixture)
from test_groq_tool_errors import text, tool_calls

from personal_agent import bounded_context, decisions, item_text
from personal_agent.action_claims import ACTION_SAVED, ActionResult, check_action_results
from personal_agent.memory import fit_context
from personal_agent.notes import NoteStore
from personal_agent.routing import minimal_tool_groups
from personal_agent.todo_commands import UNCHANGED_NOTE
from personal_agent.todos import MAX_TITLE_CHARS, TodoStore
from personal_agent.tools import AddTodoArgs, AddTodoTool, CreateNoteArgs, CreateNoteTool, build_tools

STAGING = '")+eggs'
VALID = ["eggs", "buy milk", "C++ programming", "read chapters 2-3", "1) buy milk", "a) call mum", 'Read "Dune"',
         '6" ruler', "café crème", "買い物リスト", "🥚 eggs", "👩‍💻 code review", "call mum :)",
         "(optional) tidy desk", "email Sam (re: budget", "+44 call the office", "x" * MAX_TITLE_CHARS]
MALFORMED = [STAGING, ")eggs", ", milk", '{"title": "eggs"}', 'eggs"}', 'title="eggs"', "eggs)", "‮ggs",
             "a\x00b", "", "   ", "\n\t"]


def records(s):
    path = s.decisions.path
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def titles(s):
    return [t.title for t in s.todos.list(include_done=True)]


@pytest.fixture
def stores(tmp_path):
    return TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes")


# --- the validator: legitimate text passes untouched, malformed text is named ---

@pytest.mark.parametrize("title", VALID)
def test_legitimate_titles_pass(title):
    assert item_text.problem(title) is None


@pytest.mark.parametrize("title", MALFORMED)
def test_malformed_titles_are_named(title):
    reason = item_text.problem(title)
    assert reason and reason.startswith("it ")


def test_the_validator_never_returns_or_changes_the_text():
    assert item_text.problem(None) == "it is not text"
    assert STAGING not in item_text.rejection("to-do", item_text.problem(STAGING))  # the junk is never echoed


# --- add_todo: rejected before storage, valid text stored exactly ---

@pytest.mark.parametrize("title", VALID)
def test_add_todo_stores_valid_titles_exactly(stores, title):
    todos, _ = stores
    results = []
    reply = AddTodoTool(store=todos, actions=results)._run(title=title)
    [todo] = todos.list()
    assert todo.title == title and reply == f"Added {todo.line()}"
    assert results == [ActionResult("todo", saved=todo.line(), title=title)]


@pytest.mark.parametrize("title", MALFORMED + ["x" * (MAX_TITLE_CHARS + 1)])
def test_add_todo_refuses_malformed_titles_before_storage(stores, title):
    todos, _ = stores
    todos.add("existing item")
    before, changes = [(t.id, t.title) for t in todos.list(include_done=True)], todos.changes
    results = []
    reply = AddTodoTool(store=todos, actions=results)._run(title=title)
    assert reply.startswith("Error:") and "Nothing was changed" in reply or "too long" in reply
    assert [(t.id, t.title) for t in todos.list(include_done=True)] == before and todos.changes == changes
    [result] = results
    assert result.kind == "todo" and result.saved is None and result.rejected


def test_a_title_with_only_extra_whitespace_is_stored_as_the_store_always_did(stores):
    todos, _ = stores
    AddTodoTool(store=todos)._run(title="  buy   milk ")
    assert [t.title for t in todos.list()] == ["buy milk"]  # runs of whitespace collapsed, nothing else changed


def test_a_duplicate_is_still_refused_and_reports_nothing_saved(stores):
    todos, _ = stores
    todos.add("eggs")
    results = []
    assert AddTodoTool(store=todos, actions=results)._run(title="Eggs").startswith("Already on the list")
    assert results == [] and len(todos.list()) == 1


# --- create_note: the name is checked the same way ---

def test_create_note_refuses_a_malformed_name_before_writing(stores):
    _, notes = stores
    results = []
    reply = CreateNoteTool(store=notes, actions=results)._run(name=STAGING, content="pack the charger")
    assert reply.startswith("Error:") and notes.list() == []
    assert results[0].kind == "note" and results[0].rejected


@pytest.mark.parametrize("name", ["Trip ideas", "reading-list 2", "plan_2026"])
def test_create_note_saves_valid_names_and_reports_the_stored_name(stores, name):
    _, notes = stores
    results = []
    reply = CreateNoteTool(store=notes, actions=results)._run(name=name, content="pack the charger")
    [stem] = notes.list()
    assert reply == f"Saved note '{stem}'."
    assert results == [ActionResult("note", saved=f"note '{stem}'", title=name, alias=stem)]


def test_note_content_is_free_text_and_is_not_checked(stores):
    _, notes = stores
    assert CreateNoteTool(store=notes)._run(name="Config", content='{"title": "eggs"} ")+').startswith("Saved")


# --- schemas and tool sets unchanged ---

def test_the_argument_schemas_are_unchanged():
    title = AddTodoArgs.model_json_schema()["properties"]["title"]
    assert (title["minLength"], title["maxLength"], title["type"]) == (1, MAX_TITLE_CHARS, "string")
    assert set(CreateNoteArgs.model_json_schema()["properties"]) == {"name", "content"}


def test_the_results_sink_is_not_part_of_the_tool_definitions(stores):
    todos, notes = stores
    plain = build_tools(todos, notes, groups=frozenset({"todos", "notes"}), full_fallback=False)
    sinked = build_tools(todos, notes, groups=frozenset({"todos", "notes"}), full_fallback=False, actions=[])
    assert bounded_context.tool_schema_chars(plain) == bounded_context.tool_schema_chars(sinked)  # G0.3d sizes same
    assert [t.name for t in plain] == [t.name for t in sinked]


def test_minimal_tool_selection_is_unchanged():
    assert minimal_tool_groups("add eggs") == frozenset({"todos", "notes"})


def test_bounded_context_before_and_after_adds_no_characters():
    """G0.3d sends a tail of the same formatted history fit_context sends: whole lines, nothing new."""
    stored = turns(6)
    old = fit_context(stored, [], 3_000).recent_conversation.splitlines()
    new = bounded_context.bound("add eggs", stored, [], 2_792, bounded_context.Allowance(2_000, 600, 5_800, 600))
    lines = new.context.recent_conversation.splitlines()
    assert lines and lines == old[len(old) - len(lines):]
    assert not any(ch in new.context.recent_conversation for ch in '{}")+' if ch not in "".join(old))


# --- the answer against the tools' own results (pure) ---

REFUSED = ActionResult("todo", rejected="the to-do title was refused because it starts with stray punctuation",
                       attempted=STAGING)


def test_a_claimed_add_that_was_refused_is_replaced():
    answer, codes = check_action_results('Done - added "eggs" to your list as item #5.', [REFUSED])
    assert answer.startswith("Nothing was saved: the to-do title was refused") and "added" not in answer.lower()
    assert codes == ["action_claim_replaced"]


def test_an_honest_refusal_keeps_its_words_and_gets_the_reason():
    answer, codes = check_action_results("I couldn't add that. What should the title be?", [REFUSED])
    assert answer.startswith("I couldn't add that.") and "Note: Nothing was saved" in answer
    assert codes == ["action_rejection_noted"]


def test_a_corrected_retry_is_not_reported_as_a_refusal():
    saved = ActionResult("todo", saved="#5 [ ] eggs", title="eggs")
    assert check_action_results("Added eggs as #5.", [REFUSED, saved]) == ("Added eggs as #5.", [])


def test_a_saved_title_the_answer_misreports_gets_the_canonical_result():
    saved = ActionResult("todo", saved="#6 [ ] Buy oat milk", title="Buy oat milk")
    answer, codes = check_action_results("Added milk.", [saved])
    assert answer == "Added milk.\n\n" + ACTION_SAVED.format(items="#6 [ ] Buy oat milk")
    assert codes == ["action_result_noted"]


def test_a_partial_action_reports_both_what_was_saved_and_what_was_refused():
    bad = ActionResult("todo", rejected="the to-do title was refused because it has a closing bracket that "
                                        "nothing opened", attempted="bread)")
    saved = ActionResult("todo", saved="#5 [ ] milk", title="milk")
    answer, codes = check_action_results("Added both.", [saved, bad])
    assert "exactly what was saved: #5 [ ] milk" in answer and "Note: Nothing was saved: the to-do title" in answer
    assert answer.startswith("Added both.")  # something of that kind was saved: the answer stays, with both notes
    assert codes == ["action_result_noted", "action_rejection_noted"]


def test_no_results_leave_the_answer_alone():
    assert check_action_results("Paris is the capital.", []) == ("Paris is the capital.", [])


# --- end to end on the hosted app: the staging failure, offline ---

def test_the_staging_failure_stores_nothing_and_claims_nothing(env):
    s = make(env)
    try:
        before = titles(s)
        env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": STAGING}))),
                             text('Done — added "eggs" to your list as item #5.')]
        reply = s.reply("add eggs")
        assert titles(s) == before  # nothing stored
        assert reply.text.startswith("Nothing was saved: the to-do title was refused because it starts with stray")
        assert "added" not in reply.text.lower().split("for example")[0]
        tool_message = next(m for m in env["sent"][1]["messages"] if m.get("role") == "tool")
        assert tool_message["content"].startswith("Error: the to-do was not saved")  # what the model was told
        record = records(s)[-1]
        assert record["tools"]["calls"] == {"add_todo": 1} and record["tools"]["stores_changed"] == []
        assert "action_claim_replaced" in record["checks"]["codes"]
        assert "eggs" not in json.dumps(record)  # codes only, never the title
    finally:
        s.close()


def test_the_same_failure_with_a_long_history_behaves_the_same(env):
    s = make(env)
    try:
        seed(s, 5)
        before = titles(s)
        env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": STAGING}))), text("Added eggs.")]
        reply = s.reply("add eggs")
        assert titles(s) == before and reply.text.startswith("Nothing was saved")
    finally:
        s.close()


def test_a_model_that_corrects_itself_after_the_error_saves_the_right_title(env):
    s = make(env)
    try:
        env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": STAGING}))),
                             tool_calls(("add_todo", json.dumps({"title": "eggs"}))),
                             text("Added eggs as #5.")]
        reply = s.reply("add eggs")
        assert titles(s)[-1] == "eggs" and reply.text == "Added eggs as #5."
    finally:
        s.close()


def test_a_valid_add_is_confirmed_as_before(env):
    s = make(env)
    try:
        env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": "eggs"}))), text("Added eggs.")]
        reply = s.reply("add eggs")
        assert titles(s)[-1] == "eggs" and reply.text == "Added eggs."
        assert not {"action_claim_replaced", "action_result_noted"} & set(records(s)[-1]["checks"]["codes"])
    finally:
        s.close()


def test_a_misreported_valid_title_gets_the_canonical_line(env):
    s = make(env)
    try:
        env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": "Buy oat milk"}))), text("Added milk.")]
        reply = s.reply("add oat milk")
        [todo] = [t for t in s.todos.list() if t.title == "Buy oat milk"]
        assert reply.text.endswith(ACTION_SAVED.format(items=todo.line()))
    finally:
        s.close()


def test_a_claim_with_no_tool_call_still_gets_the_unchanged_note(env):
    s = make(env)
    try:
        env["replies"][:] = [groq_reply("Added eggs to your to-do list.")]
        reply = s.reply("add eggs")
        assert UNCHANGED_NOTE in reply.text  # G1a/G0.2 claim check, unchanged
    finally:
        s.close()


def test_a_malformed_note_name_is_refused_end_to_end(env):
    s = make(env)
    try:
        before = s.notes.list()
        env["replies"][:] = [tool_calls(("create_note", json.dumps({"name": STAGING, "content": "eggs"}))),
                             text("I've saved a note about eggs.")]
        reply = s.reply("save a note about eggs")
        assert s.notes.list() == before and reply.text.startswith("Nothing was saved: the note name was refused")
    finally:
        s.close()


@pytest.mark.parametrize("answer", [True, False])
def test_delete_confirmations_are_unchanged(env, answer):
    s = make(env, answers=[answer])
    try:
        target = s.todos.list()[0]
        env["replies"][:] = [tool_calls(("delete_todo", json.dumps({"todo_id": target.id}))), text("Done.")]
        s.reply("delete the first to-do")
        assert any(t.id == target.id for t in s.todos.list(include_done=True)) is (not answer)
        assert records(s)[-1]["confirmation"]["approved" if answer else "declined"] == 1
    finally:
        s.close()


def test_two_visitors_get_their_own_results(env, monkeypatch):
    import litellm

    def per_visitor(**kwargs):  # each visitor's own script, whatever order the threads run in
        env["sent"].append(kwargs)
        messages = kwargs["messages"]
        mine = "tulips" if any("tulips" in str(m.get("content")) for m in messages) else "violins"
        if not any(m.get("role") == "tool" for m in messages):
            title = STAGING if mine == "tulips" else "violins"
            return tool_calls(("add_todo", json.dumps({"title": title})))
        return text(f"Added {mine}.")
    monkeypatch.setattr(litellm, "completion", per_visitor)
    a, b = make(env), make(env)
    try:
        out = {}
        threads = [threading.Thread(target=lambda s=s, k=k: out.__setitem__(k, s.reply(f"add {k}")))
                   for k, s in (("tulips", a), ("violins", b))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert out["tulips"].text.startswith("Nothing was saved") and "tulips" not in titles(a)[-1]
        assert out["violins"].text == "Added violins." and titles(b)[-1] == "violins"
    finally:
        a.close()
        b.close()


def test_a_command_typed_by_the_person_is_stored_as_typed(env):
    s = make(env)
    try:
        s.reply('add "C++ (part 2)" to my to-dos')
        assert titles(s)[-1] == "C++ (part 2)"  # code route, no model: never second-guessed
        assert env["sent"] == []
    finally:
        s.close()


def test_the_new_check_codes_are_allowed_in_records():
    assert {"action_claim_replaced", "action_result_noted", "action_rejection_noted"} <= decisions.CHECK_CODES


def test_a_generic_confirmation_names_nothing_and_gets_no_note():
    saved = [ActionResult("todo", saved="#2 [ ] water the plants", title="water the plants"),
             ActionResult("todo", saved="#3 [ ] post the letter", title="post the letter")]
    assert check_action_results("Both are on your list.", saved) == ("Both are on your list.", [])
    assert check_action_results("I added it to your list.", saved[:1]) == ("I added it to your list.", [])
