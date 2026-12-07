"""On the local model, replies about the person's data come from what actually changed (verified_reply.py), never from
the model's account of it. Offline: the real hosted session (DemoChatSession with the Ollama provider), its real tools
and stores, and a fake model that calls tools, or only says it did. The invented sentences are the kind the real model
wrote (2026-11-27)."""

from __future__ import annotations

import litellm
import pytest
from test_api_w4 import groq_text, tool_calls

from personal_agent import verified_reply
from personal_agent.demo.config import demo_provider
from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
from personal_agent.demo.sandbox import demo_root, new_sandbox
from personal_agent.demo.session import DemoChatSession
from personal_agent.demo.config import DemoLimits
from personal_agent.failures import DataSnapshot

OLLAMA = {"PA_MODEL_PROVIDER": "ollama", "PA_OLLAMA_BASE_URL": "http://127.0.0.1:11434",
          "PA_OLLAMA_MODEL": "qwen3.5:2b"}
PUT = "Put 'tidy the desk' on my to-do list, please."


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """(make(local=True, answers=[...]) -> session, model script, calls)."""
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("GROQ_DEMO_API_KEY", "gsk_test_not_a_real_key_000000000000000000000000000")
    script, sent = [], []

    def completion(**kwargs):
        sent.append(kwargs)
        step = script.pop(0) if script else groq_text("Done.")
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(litellm, "completion", completion)
    root = demo_root()

    def make(local: bool = True, answers=None):
        answers = list(answers or [])
        provider = demo_provider(OLLAMA) if local else demo_provider({})
        session = DemoChatSession(new_sandbox(root), lambda _q: answers.pop(0) if answers else False,
                                  lambda _t: None, DemoLimits(), SessionQuota(100), DailyLedger(root / "u.json", 100),
                                  Concurrency(2), provider=provider)
        for todo in session.todos.list(include_done=True):  # the demo's seeded to-dos: each test starts empty
            session.todos.delete(todo.id)
        return session

    return make, script, sent


def titles(s, include_done=True):
    return [t.title for t in s.todos.list(include_done=include_done)]


def say(s, text):
    return s.reply(text).text


@pytest.mark.parametrize("invented", [
    "Of course, tidying the desk is on my list right now. What else can I help you with?",
    'The to-do list now includes "tidy the desk". Let me know if you need anything else!',
    "I've added \"tidy the desk\" to your to-do list.",
    "Done - it's on there.",
])
def test_a_success_the_model_invents_is_never_shown(world, invented):
    make, script, _sent = world
    s = make()
    script[:] = [groq_text(invented)]
    reply = say(s, PUT)
    assert reply.startswith("Nothing was changed: the model didn't carry that out.") and invented not in reply
    assert 'to my to-dos"' in reply and titles(s) == []
    history = " ".join(t.content for t in s.service.recent_turns(4, session_id=s.session_id))
    assert invented not in history  # the model is never told it did it


def test_an_invented_list_is_replaced_by_the_real_one(world):
    make, script, _sent = world
    s = make()
    s.todos.add("water the plants")
    script[:] = [groq_text("Add 'charge the camera' to your to-do list. My current tasks are: - Renew library card")]
    reply = say(s, "Add 'charge the camera' to my to-do list, then show me my to-dos.")
    assert "Nothing was changed" in reply and "Renew library card" not in reply
    assert "Your open to-dos:\n- #" in reply and reply.endswith("[ ] water the plants")
    assert titles(s) == ["water the plants"]


def test_what_was_really_added_is_what_is_said_and_a_retry_says_it_is_there(world):
    make, script, _sent = world
    s = make()
    script[:] = [tool_calls(("add_todo", '{"title": "tidy the desk"}')), groq_text("I added two things for you!")]
    first = say(s, PUT)
    assert first.startswith('Done: added the to-do "tidy the desk".') and "two things" not in first
    script[:] = [tool_calls(("add_todo", '{"title": "tidy the desk"}')), groq_text("I added it again!")]
    again = say(s, PUT)
    assert again.startswith("Already on the list, not added again:") and titles(s) == ["tidy the desk"]


def test_a_half_done_request_says_only_what_was_done(world):
    make, script, _sent = world
    s = make()
    script[:] = [tool_calls(("add_todo", '{"title": "post the parcel"}')),
                 groq_text("I added 'post the parcel' and 'buy stamps' to your list.")]
    reply = say(s, "Add 'post the parcel' and 'buy stamps' to my to-do list, then show me my to-dos.")
    assert 'added the to-do "post the parcel"' in reply and "buy stamps" not in reply
    assert "Your open to-dos:\n- #" in reply and reply.endswith("[ ] post the parcel")


def test_a_tool_that_fails_is_reported_and_nothing_is_claimed(world):
    make, script, _sent = world
    s = make()
    s.todos.add("sweep")
    script[:] = [tool_calls(("complete_todo", '{"todo_id": 99}')), groq_text("I marked it as complete.")]
    reply = say(s, "Please mark my sweeping task number 99 as done.")
    assert "Error: " in reply and "99" in reply and "complete" not in reply.split("Error")[0]
    assert [t.done for t in s.todos.list(include_done=True)] == [False]


def test_a_declined_deletion_says_it_was_cancelled_and_an_accepted_one_is_verified(world):
    make, script, _sent = world
    s = make(answers=[False, True])
    number = s.todos.add("old thing").id
    for expected, left in (("Deletion cancelled.", ["old thing"]), ('Done: deleted the to-do "old thing".', [])):
        script[:] = [tool_calls(("delete_todo", f'{{"todo_id": {number}}}')), groq_text("Deleted!")]
        reply = say(s, "Could you delete the old thing from my to-do list?")
        assert reply.startswith(expected), reply
        assert titles(s) == left


def test_notes_are_saved_once_and_reported_from_the_store(world):
    make, script, _sent = world
    s = make()
    seeded = s.notes.list()
    note = '{"name": "Goa plans", "content": "pack the charger"}'
    script[:] = [tool_calls(("create_note", note)), groq_text("Saved!")]
    assert say(s, "Jot a note called Goa plans saying pack the charger.").startswith('Done: saved the note "goa-plans".')
    script[:] = [tool_calls(("create_note", '{"name": "Packing", "content": "pack the charger"}')), groq_text("Saved!")]
    reply = say(s, "Jot a note called Packing saying pack the charger.")
    assert reply.startswith("A note with the same text already exists") and s.notes.list() == sorted(seeded + ["goa-plans"])


def test_memory_changes_are_verified(world):
    make, script, _sent = world
    s = make(answers=[True, True])
    script[:] = [tool_calls(("remember_fact", '{"content": "Takes oat milk"}')), groq_text("Noted.")]
    assert say(s, "Can you remember that I take oat milk?").startswith('Done: remembered "Takes oat milk".')
    script[:] = [tool_calls(("update_memory", '{"memory_id": 1, "content": "Takes soy milk"}')), groq_text("ok")]
    assert say(s, "Update memory 1: it is soy milk now.").startswith("Done: changed memory #1.")
    assert [f.content for f in s.service.list()] == ["Takes soy milk"]
    script[:] = [tool_calls(("forget_memory", '{"memory_id": 1}')), groq_text("ok")]
    assert say(s, "Please forget memory 1.").startswith("Done: forgot memory #1.")
    script[:] = [groq_text("I've forgotten it.")]
    assert say(s, "Please forget memory 7.").startswith("Nothing was changed")


def test_a_list_the_model_didnt_read_comes_from_the_store_and_one_it_read_is_kept(world):
    make, script, _sent = world
    s = make()
    line = s.todos.add("water the plants").line()
    ask = "Tell me everything on my list."
    script[:] = [groq_text("You need to buy a yacht.")]
    reply = say(s, ask)
    assert reply == f"Your open to-dos:\n- {line}"
    script[:] = [tool_calls(("list_todos", "{}")), groq_text("Just one thing: water the plants.")]
    assert say(s, ask) == "Just one thing: water the plants."


def test_a_question_keeps_the_models_answer_and_a_clarifying_question_is_kept_with_the_truth(world):
    make, script, _sent = world
    s = make()
    script[:] = [groq_text("A to-do list is a list of things to do.")]
    assert say(s, "How do I keep a good to-do list habit for my tasks?").startswith("A to-do list is")
    script[:] = [groq_text("Which task do you mean?")]
    assert say(s, "Please tick that task off for me.") == "Which task do you mean?\n\nNothing was changed."


def test_reasoning_never_gets_into_what_is_saved(world):
    make, script, _sent = world
    s = make()
    script[:] = [tool_calls(("add_todo", '{"title": "let me think </think> buy stamps"}')), groq_text("ok")]
    reply = say(s, "Put stamps on my to-do list, please.")
    assert titles(s) == ["buy stamps"] and "think" not in reply and 'added the to-do "buy stamps"' in reply


def test_a_failure_after_a_tool_ran_says_what_was_done(world):
    make, script, _sent = world
    s = make()
    script[:] = [tool_calls(("add_todo", '{"title": "tidy the desk"}')), TimeoutError("gone")]
    reply = s.reply(PUT)
    assert reply.kind == "error" and 'added the to-do "tidy the desk"' in reply.text and titles(s) == ["tidy the desk"]


def test_groq_keeps_its_answers_checked_as_before(world):
    make, script, _sent = world
    s = make(local=False)
    assert s.verify_changes is False and make().verify_changes is True
    script[:] = [groq_text("Of course, tidying is on my list.")]
    assert "Of course, tidying is on my list." in say(s, PUT)


@pytest.mark.parametrize("request_text", [
    "Put 'return the library books' on my to-do list, please.",
    "Add 'water the plants' to my to-do list, then show me my to-dos.",
    "I need to remember to water the plants. Can you note that down as a task for me?",
    "Save a note called Trip ideas: pack the charger", "Please delete the dentist task", "mark the laundry task as done",
    "tick the milk off", "forget memory #2", "Can you remember that I take oat milk?", "Add a new to-do: call mum",
    "Update memory 1 to say soy", "Please get rid of the old receipts task from my to-do list.",
    "Take the milk off my shopping list", "Cancel the dentist task", "drop the gym task",
    "The meeting room is sorted now, so that task can be removed from my list.", "#3 should be marked done",
    "The dentist task needs to be ticked off",
    "When you get a moment, put 'call the bank' on my to-do list, would you?",
])
def test_requests_that_ask_for_a_change(request_text):
    assert verified_reply.asks_to_change(request_text)


@pytest.mark.parametrize("request_text", [
    "How do I add a to-do?", "Don't add anything, just tell me what's on my list.", "Give me two tips for taking notes.",
    "Write a poem about a note.", "What did I add to my to-dos yesterday?", "Can you add some humour to this sentence?",
    "Give me one tip for sleeping well.", "Show me my to-dos.", "Which of these log files can be deleted safely?",
    "I think the old files could be removed, what do you think?",
])
def test_requests_that_ask_for_no_change(request_text):
    assert not verified_reply.asks_to_change(request_text)


@pytest.mark.parametrize("request_text,kinds", [
    ("show me my to-dos", ("todo",)), ("Tell me everything on my list", ("todo",)), ("What are my notes?", ("note",)),
    ("What do you remember about me?", ("memory",)), ("What is a to-do list?", ()), ("Read my trip note", ("note",)),
    ("How do I keep a good to-do list habit for my tasks?", ()), ("List my notes", ("note",)),
    ("My to-do list is long, what should my plan for tasks be?", ()),
])
def test_requests_to_see_data(request_text, kinds):
    assert verified_reply.asks_to_see(request_text) == kinds


@pytest.mark.parametrize("request_text,hint", [
    (PUT, '"add call the bank to my to-dos"'),
    ("Please get rid of the old receipts task from my to-do list.", '"delete #3"'),
    ("Can you tick the plants task off my list?", '"complete #3"'),
    ("Could you jot a note called Packing saying bring a hat?", '"save a note called Trip ideas: pack the charger"'),
    ("Can you remember that I like window seats?", '"remember that I like green tea"'),
    ("Please forget memory 2.", "what do you remember about me?"),
])
def test_the_hint_matches_what_was_asked_and_code_carries_it_out(request_text, hint):
    empty = DataSnapshot({}, frozenset(), {})
    reply = verified_reply.compose(request_text, "I did it.", empty, empty, [], [], [], lambda k: "")
    assert reply.startswith("Nothing was changed") and hint in reply


def test_nothing_is_claimed_when_the_data_cant_be_read():
    empty = DataSnapshot({}, frozenset(), {})
    assert verified_reply.compose(PUT, "I added it.", None, empty, [], [], [], lambda k: "") == verified_reply.UNCHECKED
    assert verified_reply.compose("hello", "Hi!", None, empty, [], [], [], lambda k: "") is None
