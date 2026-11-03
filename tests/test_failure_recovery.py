"""G0.2b: when a model call fails partway through a request, the text already shown is kept (marked as cut off and
not checked), the actions already done are named, and sending the same message again does not do them twice.
Confirmations and privacy rules are unchanged. Offline: scripted Groq replies (test_groq_tool_errors.py), a fake
Groq stream for the hosted app, temporary workspaces (docs/g0.2-failure-handling-plan.md)."""
from types import SimpleNamespace

import litellm
import pytest
from test_demo import DEMO_KEY, env, make  # noqa: F401  (env is a fixture)
from test_groq_tool_errors import KEY, groq, text, todos, tool_calls, tool_results  # noqa: F401  (groq: fixture)

from personal_agent.failures import ALREADY_DONE, DataSnapshot, completed_actions, failure_report


def limited():
    return litellm.RateLimitError("Rate limit reached", llm_provider="groq", model="qwen/qwen3.8-27b")


TODO_REQUEST = "sort out my to-do list for me"  # goes to the agent with the to-do tools
NOTE_REQUEST = "Save something useful about the trip in my notes, please"


# --- 1. text already streamed is kept ---

def broken_stream(*parts, error):
    for part in parts:
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=part))])
    raise error


def test_a_stream_that_fails_keeps_what_was_shown_and_marks_it_cut_off(env):
    s = make(env)
    env["replies"].append(broken_stream("Octopuses have ", "three hearts", error=limited()))
    shown = []
    result = s.reply("Tell me a fun fact about octopuses", on_text=shown.append)
    assert shown[-1] == "Octopuses have three hearts"
    assert result.kind == "error"
    assert result.text.startswith("Octopuses have three hearts\n\n(Cut off: The model is busy right now")
    assert result.text.endswith("The text above is incomplete and was not checked.)")
    assert len(env["sent"]) == 1  # one try: nothing retried
    s.close()


def test_without_a_live_view_nothing_was_shown_so_only_the_failure_is_reported(env):
    s = make(env)
    env["replies"].append(broken_stream("Octopuses have ", error=limited()))
    result = s.reply("Tell me a fun fact about octopuses")  # the command line streams nothing to the person
    assert result.kind == "error" and result.text.startswith("The model is busy right now")
    assert "Octopuses" not in result.text
    s.close()


def test_kept_text_is_redacted_like_any_reply(env):
    s = make(env)
    env["replies"].append(broken_stream(f"The key is {DEMO_KEY} and ", error=limited()))
    result = s.reply("Tell me a fun fact about octopuses", on_text=lambda _t: None)
    assert DEMO_KEY not in result.text and "(Cut off:" in result.text
    s.close()


# --- 2. actions already done are named ---

def test_a_to_do_added_before_a_failure_is_named(groq):
    groq.script[:] = [tool_calls(("add_todo", '{"title": "buy milk"}')), limited()]
    result = groq.reply(TODO_REQUEST)
    assert result.kind == "error"
    assert result.text == (ALREADY_DONE.format(actions='added the to-do "buy milk"') + "\n\n"
                           "groq: rate limit reached, not retried. Try again in about 60 s.")
    assert todos(groq) == ["#1 [ ] buy stamps", "#2 [ ] buy milk"]


def test_a_to_do_completed_before_a_failure_is_named(groq):
    groq.script[:] = [tool_calls(("complete_todo", '{"todo_id": 1}')), limited()]
    result = groq.reply(TODO_REQUEST)
    assert result.text.startswith('Already done before the failure: completed the to-do "buy stamps".')


def test_a_note_saved_before_a_failure_is_named(groq):
    groq.script[:] = [tool_calls(("create_note", '{"name": "trip", "content": "Pack the charger."}')), limited()]
    result = groq.reply(NOTE_REQUEST)
    assert result.kind == "error" and groq.notes.list() == ["trip"]
    assert result.text.startswith('Already done before the failure: saved the note "trip".')


def test_a_failure_with_nothing_done_reads_as_before(groq):
    groq.script[:] = [limited()]
    result = groq.reply(TODO_REQUEST)
    assert result.text == "groq: rate limit reached, not retried. Try again in about 60 s."


# --- 3. sending the same message again does not do it twice ---

def test_sending_again_after_a_failure_does_not_add_the_to_do_twice(groq):
    groq.script[:] = [tool_calls(("add_todo", '{"title": "buy milk"}')), limited(),
                      tool_calls(("add_todo", '{"title": "Buy  milk"}')), text("It is on your list.")]
    assert groq.reply(TODO_REQUEST).kind == "error"
    result = groq.reply(TODO_REQUEST)  # the person sends the same message again
    assert result.kind == "answer"
    assert todos(groq) == ["#1 [ ] buy stamps", "#2 [ ] buy milk"]  # still one "buy milk"
    assert "Already on the list, not added again: #2 [ ] buy milk" in tool_results(groq)


def test_sending_again_after_a_failure_does_not_save_the_note_twice(groq):
    groq.script[:] = [tool_calls(("create_note", '{"name": "trip", "content": "Pack the charger."}')), limited(),
                      tool_calls(("create_note", '{"name": "trip-2", "content": "pack the  charger."}')),
                      text("Saved.")]
    groq.reply(NOTE_REQUEST)
    groq.reply(NOTE_REQUEST)
    assert groq.notes.list() == ["trip"]
    assert "A note with the same text already exists, not saved again: 'trip'." in tool_results(groq)


def test_a_finished_to_do_may_be_added_again(groq):
    groq.todos.complete(1)
    groq.script[:] = [tool_calls(("add_todo", '{"title": "buy stamps"}')), text("Added.")]
    groq.reply(TODO_REQUEST)
    assert todos(groq) == ["#1 [x] buy stamps", "#2 [ ] buy stamps"]


# --- 4. confirmations and privacy are unchanged ---

def test_a_declined_deletion_followed_by_a_failure_claims_nothing(groq):
    groq.answers[:] = ["no"]
    groq.script[:] = [tool_calls(("delete_todo", '{"todo_id": 1}')), limited()]
    result = groq.reply("Delete the stamps item from my to-do list.")
    assert todos(groq) == ["#1 [ ] buy stamps"]
    assert "Already done" not in result.text


def test_a_confirmed_deletion_followed_by_a_failure_is_named(groq):
    groq.answers[:] = ["yes"]
    groq.script[:] = [tool_calls(("delete_todo", '{"todo_id": 1}'))]
    result = groq.reply("Delete the stamps item from my to-do list.")
    # delete_todo's sentence is the final answer (no later model call), so this request does not fail
    assert result.kind == "answer" and todos(groq) == []


def test_the_failure_report_holds_no_key(groq):
    groq.script[:] = [tool_calls(("add_todo", '{"title": "call about ' + KEY + '"}')), limited()]
    result = groq.reply(TODO_REQUEST)
    assert KEY not in result.text and "Already done before the failure" in result.text


def test_an_unreadable_store_claims_nothing(groq, monkeypatch):
    monkeypatch.setattr(groq, "_snapshot", lambda: None)
    groq.script[:] = [tool_calls(("add_todo", '{"title": "buy milk"}')), limited()]
    result = groq.reply(TODO_REQUEST)
    assert result.text == "groq: rate limit reached, not retried. Try again in about 60 s."


def test_a_request_refused_before_the_model_is_unchanged(groq):
    result = groq.reply("x" * 5000)
    assert result.kind == "error" and result.text.startswith("Request is too long")


# --- the pieces ---

def snapshot(todos=None, notes=(), facts=None):
    return DataSnapshot(todos or {}, frozenset(notes), facts or {})


def test_completed_actions_in_plain_words():
    before = snapshot({1: ("a", False), 2: ("b", False)}, ["old"], {7: ("active", "likes tea"), 8: ("active", "x")})
    after = snapshot({1: ("a", True), 3: ("c", False)}, ["old", "new"],
                     {7: ("forgotten", "likes tea"), 8: ("active", "y"), 9: ("active", "lives in Pune")})
    assert completed_actions(before, after) == [
        'completed the to-do "a"', 'added the to-do "c"', 'deleted the to-do "b"', 'saved the note "new"',
        "forgot memory #7", "changed memory #8", 'remembered "lives in Pune"']
    assert completed_actions(after, after) == []


def test_the_failure_report_puts_the_kept_text_first_and_the_failure_last():
    report = failure_report("Busy.", streamed="Partial answer", done=['added the to-do "x"'])
    assert report.split("\n\n") == ["Partial answer", ALREADY_DONE.format(actions='added the to-do "x"'),
                                    "(Cut off: Busy. The text above is incomplete and was not checked.)"]
    assert failure_report("Busy.") == "Busy."
