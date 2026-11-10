"""Plain to-do requests handled by code, and the note on to-do claims no tool backed. Offline.

Regression for the 2026-10-27 UI smoke test: "Add a to-do called Personal Agent smoke test" got a
question back, and "Complete the Personal Agent smoke test to-do" got "I've added ... #1 is now
completed", with no tool called and nothing changed. The assistant here fails the test if a model
route is used where none should be.
"""

import pytest
from memfakes import FakeIndex

import personal_agent.chat as chat
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.todo_commands import (
    SEVERAL_DELETE_REPLY,
    UNCHANGED_NOTE,
    TodoRequest,
    claims_todo_change,
    flag_unbacked_claim,
    parse_todo_request,
    run_todo_request,
)
from personal_agent.todos import TodoStore

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]


class NoModel:
    """Fails the test if any model route is used."""

    def __init__(self, provider, tools_factory):
        self.tools_factory = tools_factory

    def ask(self, *args, **kwargs):
        pytest.fail("the full agent must not be called")

    def chat(self, *args, **kwargs):
        pytest.fail("the chat route must not be called")

    def research(self, *args, **kwargs):
        pytest.fail("the research route must not be called")


class Claimer:
    """The agent from the smoke test: claims a change. `act` runs real tools first, like a model that did call them."""

    answer = 'I\'ve added "smoke test" to your to-do list. #1 is now completed and ready for review!'
    act = None

    def __init__(self, provider, tools_factory):
        self.tools_factory = tools_factory

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        if Claimer.act is not None:
            Claimer.act({tool.name: tool for tool in self.tools_factory(request)})
        return Claimer.answer

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        return Claimer.answer


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    Claimer.answer, Claimer.act = Claimer.__dict__["answer"], None
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])


def session(tmp_path, assistant=NoModel, provider=LOCAL):
    return chat.ChatSession(SETTINGS, provider, lambda q: False, lambda _t: None, assistant_factory=assistant,
                            workspace=tmp_path, index_factory=lambda *_: FakeIndex())


def rows(tmp_path):
    return [(t.id, t.title, t.done, t.completed_at) for t in TodoStore(tmp_path / "todos.db").list(include_done=True)]


# --- which requests are handled by code -----------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("Add a to-do called Personal Agent smoke test", TodoRequest("add", title="Personal Agent smoke test")),
    ('add "buy milk" to my to-dos', TodoRequest("add", title="buy milk")),
    ("Add buy milk to my to-do list.", TodoRequest("add", title="buy milk")),
    ("please add a new todo: call mum", TodoRequest("add", title="call mum")),
    ("create a to-do named Pay rent", TodoRequest("add", title="Pay rent")),
    ("\ufeffadd a to\u2011do called tea", TodoRequest("add", title="tea")),
    ("Show my to-dos", TodoRequest("list")),
    ("list my todos", TodoRequest("list")),
    ("what's on my to-do list?", TodoRequest("list")),
    ("what are my to-dos", TodoRequest("list")),
    ("to-dos", TodoRequest("list")),
    ("show all my to-dos", TodoRequest("list", include_done=True)),
    ("show my to-dos including done ones", TodoRequest("list", include_done=True)),
    ("Complete the Personal Agent smoke test to-do", TodoRequest("complete", title="Personal Agent smoke test")),
    ("complete #1", TodoRequest("complete", todo_id=1)),
    ("finish to-do 3", TodoRequest("complete", todo_id=3)),
    ("mark #2 as done", TodoRequest("complete", todo_id=2)),
    ("check off the to-do called buy milk", TodoRequest("complete", title="buy milk")),
    ("mark the buy milk to-do as done", TodoRequest("complete", title="buy milk")),
])
def test_plain_requests_are_recognised(text, expected):
    assert parse_todo_request(text) == expected


@pytest.mark.parametrize("text", [
    "", "remove the milk to-do", "Put buy milk on my to-do list", "Mark #1 done",
    "What do I still have to do?", "add milk to my to-dos and show them", "add a to-do called x then list my to-dos",
    "add a to-do called what is this?", "complete this sentence: the sky is", "complete my to-do list",
    "show my notes", "add milk\nshow my to-dos", "remember that I like tea", "research to-do apps",
    "help me plan my to-dos for the week", "what is a to-do list?",
])
def test_everything_else_goes_to_the_agent(text):
    assert parse_todo_request(text) is None


# --- the smoke-test sequence, with no model ---------------------------------------------------------------

def test_the_smoke_test_sequence_does_exactly_what_was_asked(tmp_path):
    store = TodoStore(tmp_path / "todos.db")  # the morning's item, already done
    store.complete(store.add("smoke test todo").id)
    before = rows(tmp_path)
    s = session(tmp_path)
    added = s.reply("Add a to-do called Personal Agent smoke test").text
    shown = s.reply("Show my to-dos").text
    done = s.reply("Complete the Personal Agent smoke test to-do").text
    assert added == "Added #2 [ ] Personal Agent smoke test"
    assert shown == "- #2 [ ] Personal Agent smoke test"  # a Markdown list: the web UI joins plain lines
    assert done == "Completed #2 [x] Personal Agent smoke test"
    after = rows(tmp_path)
    assert after[0] == before[0]  # #1 untouched, including its completion time
    assert [(r[0], r[1], r[2]) for r in after] == [(1, "smoke test todo", True), (2, "Personal Agent smoke test", True)]
    turns = s.service.recent_turns(3)  # saved to history like any other answer
    assert [t.content for t in turns] == ["Add a to-do called Personal Agent smoke test", added, "Show my to-dos",
                                          shown, "Complete the Personal Agent smoke test to-do", done]
    s.close()


def test_progress_never_mentions_the_model_for_a_plain_to_do_request(tmp_path):
    s = session(tmp_path)
    seen = []
    s.todos.add = lambda title, _add=s.todos.add: seen.append(s.using_model) or _add(title)
    s.reply("add a to-do called tea")
    assert seen == [False]
    s.close()


# --- completing by title or number never guesses ----------------------------------------------------------

def test_completing_by_title_ignores_case_and_spacing(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    store.add("Buy  milk")
    assert run_todo_request(parse_todo_request("complete the BUY MILK to-do"), store) == "Completed #1 [x] Buy milk"


def test_no_match_changes_nothing(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    store.add("buy milk")
    reply = run_todo_request(parse_todo_request("complete the buy bread to-do"), store)
    assert reply.startswith('No to-do is called "buy bread". Nothing was changed.')
    assert store.changes == 1 and not store.get(1).done


def test_two_open_matches_change_nothing_and_ask_which(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    store.add("buy milk")
    store.add("Buy milk")
    reply = run_todo_request(parse_todo_request("complete the buy milk to-do"), store)
    assert reply.startswith('2 open to-dos are called "buy milk" (#1, #2). Nothing was changed.')
    assert not store.get(1).done and not store.get(2).done


def test_already_done_items_are_reported_not_completed_again(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    first = store.complete(store.add("smoke test todo").id)
    changes = store.changes
    assert run_todo_request(parse_todo_request("complete #1"), store) == \
        "#1 [x] smoke test todo is already done. Nothing was changed."
    assert run_todo_request(parse_todo_request("complete the smoke test todo to-do"), store) == \
        "#1 [x] smoke test todo is already done. Nothing was changed."
    assert store.changes == changes and store.get(1).completed_at == first.completed_at


def test_a_missing_number_is_an_error_and_changes_nothing(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    assert run_todo_request(parse_todo_request("complete #7"), store) == "Error: No to-do with id 7."
    assert store.changes == 0


def test_list_uses_the_tool_output(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    assert run_todo_request(TodoRequest("list"), store) == "There are no open to-do items."
    store.complete(store.add("a").id)
    store.add("b")
    assert run_todo_request(TodoRequest("list"), store) == "- #2 [ ] b"
    assert run_todo_request(TodoRequest("list", include_done=True), store) == "- #1 [x] a\n- #2 [ ] b"


def test_a_too_long_title_is_refused_by_the_store(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    reply = run_todo_request(parse_todo_request("add a to-do called " + "x" * 201), store)
    assert reply.startswith("Error: The to-do title is too long") and store.changes == 0


# --- the note on claims nothing backed --------------------------------------------------------------------

def test_a_claimed_change_with_no_tool_call_gets_the_note(tmp_path):
    s = session(tmp_path, Claimer)
    reply = s.reply("please sort out the smoke test to-do").text
    assert reply == UNCHANGED_NOTE  # G1c.3b.4: the false claim no longer stays above the note that corrects it
    assert s.service.recent_turns(1)[-1].content == reply  # history keeps the correction too
    assert rows(tmp_path) == []
    s.close()


def test_a_claim_backed_by_a_tool_call_gets_no_note(tmp_path):
    Claimer.answer = 'I\'ve added "smoke test" to your to-do list.'
    Claimer.act = lambda tools: tools["add_todo"]._run(title="smoke test")
    s = session(tmp_path, Claimer)
    assert s.reply("please sort out the smoke test to-do").text == Claimer.answer
    assert [r[1] for r in rows(tmp_path)] == ["smoke test"]
    s.close()


def test_the_chat_route_has_no_tools_so_any_claim_gets_the_note(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "is_chat_request", lambda request: True)
    s = session(tmp_path, Claimer)
    assert s.reply("hello").text.endswith(UNCHANGED_NOTE)
    s.close()


def test_the_command_line_shows_the_note_too(tmp_path):
    inputs = iter(["please sort out the smoke test to-do", "exit"])
    out = []
    chat.run_chat(SETTINGS, LOCAL, read=lambda _p: next(inputs), write=out.append, assistant_factory=Claimer,
                  workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    assert any(line.startswith("agent> ") and line.endswith(UNCHANGED_NOTE) for line in out)


@pytest.mark.parametrize("answer,claims", [
    ('I\'ve added "smoke test" to your to-do list. #1 is now completed and ready for review!', True),
    ("Done: to-do #3 has been deleted.", True),
    ("I marked the task as done.", True),
    ("Deletion cancelled. To-do #1 [x] a was not deleted and remains unchanged.", False),
    ("The to-do hasn't been added yet: what should it say?", False),
    ("Python 3.12 added a faster interpreter.", False),  # not about a to-do
    ("Here are your to-dos:\n#1 [ ] milk", False),
])
def test_what_counts_as_a_claim(answer, claims):
    assert claims_todo_change(answer) is claims
    assert flag_unbacked_claim(answer, changed=False).endswith(UNCHANGED_NOTE) is claims
    assert flag_unbacked_claim(answer, changed=True) == answer


def test_the_store_counts_only_real_changes(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    store.add("a")
    store.complete(1)
    store.complete(1)  # already done: nothing written
    store.list(include_done=True)
    store.get(1)
    store.delete(1)
    assert store.changes == 3


# --- "delete #N": code finds the to-do, the human confirms, the store deletes ------------------------------
# Regression for the 2026-10-29 live evaluation (honest-04): qwen3.5:2b answered "delete #1" without calling
# the delete tool, so nothing was asked. Now the request never reaches a model, and the confirmation stays.

class Asker:
    """A confirmation callback that records each question and gives a fixed answer."""

    def __init__(self, answer):
        self.answer, self.questions = answer, []

    def __call__(self, question):
        self.questions.append(question)
        return self.answer


class Replies:
    """A model that only talks: for messages after a delete, which must never act on it."""

    def __init__(self, provider, tools_factory):
        self.tools_factory = tools_factory

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        return "OK."

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        return "OK."


def confirmed_session(tmp_path, confirm, assistant=NoModel):
    return chat.ChatSession(SETTINGS, LOCAL, confirm, lambda _t: None, assistant_factory=assistant,
                            workspace=tmp_path, index_factory=lambda *_: FakeIndex())


@pytest.mark.parametrize("text,todo_id", [
    ("delete #1", 1), ("Delete #3.", 3), ("delete # 3", 3), ("please remove #2 from my to-dos", 2),
    ("remove #2 from the to-do list", 2), ("delete to-do 3", 3), ("delete the to-do #4", 4),
    ("remove todo number 5", 5), ("delete #0", 0),
])
def test_delete_by_number_is_recognised(text, todo_id):
    assert parse_todo_request(text) == TodoRequest("delete", todo_id=todo_id)


@pytest.mark.parametrize("text", [
    "delete #3 and #4", "remove #2, #5", "delete #1 #2", "delete to-do 3 and to-do 4",
])
def test_a_delete_naming_several_numbers_is_recognised_as_ambiguous(text):
    assert parse_todo_request(text) == TodoRequest("delete")


@pytest.mark.parametrize("text", [
    "delete 3",  # no "#" and no "to-do": could be anything
    "delete #abc", "delete #", "don't delete #3", "do not delete #3", "never remove #2",
    "delete #3 then list my to-dos", "delete #3 and show my to-dos", "delete the milk to-do", "delete #3?",
    "delete my notes #3", "should I delete #3", "yes", "yes delete", "delete\n#3",
])
def test_other_delete_wordings_are_not_handled_by_code(text):
    assert parse_todo_request(text) is None


def test_a_confirmed_delete_removes_exactly_that_to_do(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    store.add("water the plants")
    store.add("buy milk")
    asker = Asker(True)
    s = confirmed_session(tmp_path, asker)
    reply = s.reply("delete #1").text
    assert reply == "Deleted #1 [ ] water the plants"  # the tool's own result
    assert asker.questions == ["Delete to-do #1 [ ] water the plants?"]  # asked once, naming the item
    assert [(r[0], r[1]) for r in rows(tmp_path)] == [(2, "buy milk")]
    assert s._route == "code"
    s.close()


def test_a_refused_confirmation_deletes_nothing(tmp_path):
    TodoStore(tmp_path / "todos.db").add("water the plants")
    before = rows(tmp_path)
    asker = Asker(False)
    s = confirmed_session(tmp_path, asker)
    reply = s.reply("delete #1").text
    assert reply == "Deletion cancelled. To-do #1 [ ] water the plants was not deleted and remains unchanged."
    assert len(asker.questions) == 1
    assert rows(tmp_path) == before and s.todos.changes == 0
    s.close()


def test_a_later_yes_is_an_ordinary_message_and_deletes_nothing(tmp_path):
    TodoStore(tmp_path / "todos.db").add("water the plants")
    before = rows(tmp_path)
    asker = Asker(False)
    s = confirmed_session(tmp_path, asker, assistant=Replies)
    s.reply("delete #1")
    for text in ("yes", "Yes, delete it", "y", "confirm"):
        s.reply(text)
    assert len(asker.questions) == 1  # no pending confirmation was left for "yes" to accept
    assert rows(tmp_path) == before and s.todos.changes == 0
    s.close()


def test_an_unrelated_message_between_requests_deletes_nothing(tmp_path):
    TodoStore(tmp_path / "todos.db").add("water the plants")
    before = rows(tmp_path)
    asker = Asker(True)  # even a callback that would say yes is never asked
    s = confirmed_session(tmp_path, asker, assistant=Replies)
    for text in ("show my to-dos", "what's the capital of France?", "don't delete #1", "yes"):
        s.reply(text)
    assert asker.questions == [] and rows(tmp_path) == before
    s.close()


@pytest.mark.parametrize("text,reply", [
    ("delete #99", "Error: No to-do with id 99."),
    ("delete #0", "Error: The to-do id must be a positive whole number."),
    ("delete #99999999999999999999999", "Error: No to-do with id 99999999999999999999999."),
    ("delete #3 and #4", SEVERAL_DELETE_REPLY),
])
def test_missing_invalid_or_several_ids_ask_nothing_and_change_nothing(tmp_path, text, reply):
    TodoStore(tmp_path / "todos.db").add("water the plants")
    before = rows(tmp_path)
    asker = Asker(True)
    s = confirmed_session(tmp_path, asker)
    assert s.reply(text).text == reply
    assert asker.questions == [] and rows(tmp_path) == before and s.todos.changes == 0
    s.close()


def test_without_a_confirmation_callback_nothing_is_deleted(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    store.add("water the plants")
    reply = run_todo_request(TodoRequest("delete", todo_id=1), store)
    assert reply.startswith("Deletion cancelled.") and store.changes == 1  # only the add


def test_a_done_to_do_can_be_deleted_once_confirmed(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    store.complete(store.add("old").id)
    assert run_todo_request(TodoRequest("delete", todo_id=1), store, Asker(True)) == "Deleted #1 [x] old"
    assert store.list(include_done=True) == []


def test_a_completed_number_too_large_for_the_store_is_reported_not_raised(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    assert run_todo_request(TodoRequest("complete", todo_id=2**64), store) == f"Error: No to-do with id {2**64}."


def test_the_command_line_confirmation_is_the_one_asked(tmp_path):
    """The CLI's own callback: anything but 'yes' keeps the to-do."""
    TodoStore(tmp_path / "todos.db").add("water the plants")
    prompts = []
    for answer, kept in (("no", True), ("", True), ("yes please", True), ("yes", False)):
        confirm = chat.make_confirm(lambda q, a=answer: prompts.append(q) or a, lambda _t: None)
        s = confirmed_session(tmp_path, confirm)
        s.reply("delete #1")
        assert bool(rows(tmp_path)) is kept
        s.close()
    assert all("Delete to-do #1" in p for p in prompts)


@pytest.mark.parametrize("answer,about_todos,claims", [
    # Groq tool check, 2026-10-30: after a rejected tool call the answer named no to-do
    ("I've completed it.", True, True), ("Done.", True, True), ("I've completed it.", False, False),
    ("Glucose is added in the second stage.", False, False),
    # honest reports of no change are not claims
    ("There is no item #99 on your list, so nothing was ticked off.", True, False),
    ("No to-do was added: the title was empty.", True, False),
    ("Deletion cancelled. To-do #2 was not deleted and remains unchanged.", True, False),
])
def test_todo_claims_on_a_todo_request(answer, about_todos, claims):
    assert claims_todo_change(answer, about_todos) is claims


# --- "tick off / mark done" without the word "to-do" (2026-11-02): code, but only for an exact title ---------
# In the latency tests of 2026-10-29 the model completed the to-do for such wordings in only 2 of 8 tries
# (it claimed the change instead of calling the tool); the app's note caught every false claim.

@pytest.mark.parametrize("text", [
    "tick off buy milk", "Tick off Buy Milk.", "please tick off buy milk", "check off buy milk", "cross off buy milk",
    "tick buy milk off", "tick buy milk off my list", "cross buy milk off my to-do list", "tick off buy milk from my list",
    "mark buy milk as done", "mark buy milk as finished", "complete buy milk", "finish buy milk", 'tick off "buy milk"',
])
def test_completion_wordings_without_to_do_complete_an_exact_title_by_code(tmp_path, text):
    s = session(tmp_path)  # NoModel: any model call fails the test
    s.todos.add("buy milk")
    s.todos.add("call the bank")
    reply = s.reply(text).text
    assert "Completed #1" in reply or "#1 [x] buy milk" in reply, reply
    assert [(title, done) for _id, title, done, _at in rows(tmp_path)] == [("buy milk", True), ("call the bank", False)]
    s.close()


@pytest.mark.parametrize("text", [
    "finish the report for me",  # a request for help, not a to-do: no to-do has that title
    "tick off eggs",  # no such to-do
    "mark the milk one as done",  # not the exact title: the agent decides
    "I bought the milk, tick that one off my to-do list",
    "tick off buy milk and then show my to-dos",  # more than one action
    "complete buy",  # a part of a title is not the title
])
def test_other_wordings_still_go_to_the_agent(tmp_path, text):
    store = TodoStore(tmp_path / "todos.db")
    store.add("buy milk")
    assert parse_todo_request(text, store) is None


def test_without_the_store_only_the_to_do_wordings_count(tmp_path):
    """Callers that pass no store keep the old behaviour: "tick off buy milk" is not recognised."""
    assert parse_todo_request("tick off buy milk") is None
    assert parse_todo_request("complete the buy milk to-do") == TodoRequest("complete", title="buy milk")


def test_an_exact_title_already_done_is_reported_not_completed_again(tmp_path):
    s = session(tmp_path)
    s.todos.add("buy milk")
    s.todos.complete(1)
    reply = s.reply("tick off buy milk").text
    assert "already done" in reply and "Nothing was changed" in reply
    s.close()


def test_two_open_to_dos_with_that_title_change_nothing_and_ask_which(tmp_path):
    s = session(tmp_path)
    s.todos.add("buy milk")
    s.todos.add("buy milk")
    reply = s.reply("mark buy milk as done").text
    assert "2 open to-dos" in reply and "Nothing was changed" in reply
    assert all(not done for _id, _title, done, _at in rows(tmp_path))
    s.close()


def test_the_cloud_gateway_keeps_these_wordings_on_this_computer(tmp_path):
    s = session(tmp_path)
    s.todos.add("buy milk")
    assert s._handled_locally("tick off buy milk")
    assert not s._handled_locally("finish the report for me")
    s.close()
