"""A guest's everyday requests, carried out by code (everyday_commands.py): what is taken, what is left to the agent,
what is asked back, that success is only reported after the store shows it, that no model is called, that signed-in
people are treated exactly as before, and that the demo's limits still count every message. Offline: the model is a
fake that records any call."""

from __future__ import annotations

import litellm
import pytest
from test_api_w4 import groq_text, model  # noqa: F401
from test_guest_mode import google, make, rows, send, start  # noqa: F401

from personal_agent import everyday_commands
from personal_agent.demo.config import DemoLimits, demo_provider
from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
from personal_agent.demo.sandbox import demo_root, new_sandbox
from personal_agent.demo.session import DemoChatSession

OLLAMA = {"PA_MODEL_PROVIDER": "ollama", "PA_OLLAMA_BASE_URL": "http://127.0.0.1:11434",
          "PA_OLLAMA_MODEL": "qwen3.5:2b"}


# --- what is taken ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,title", [
    ("Put 'buy stamps' on my to-do list, please.", "buy stamps"),
    ("Can you add milk to my shopping list?", "milk"),
    ("add call the bank to my list", "call the bank"),
    ("Add to my list: call mom", "call mom"),
    ("I want to add water the plants to my to-dos", "water the plants"),
    ("could you please add buy a gift for Mum to my to-do list", "buy a gift for Mum"),
    ("add a task to call the dentist", "call the dentist"),
    ("add a task to my list: call bank", "call bank"),
    ("new task: pay rent", "pay rent"),
    ("create a to-do called renew passport", "renew passport"),
    ("todo: book flights", "book flights"),
    ("add pay rent as a task", "pay rent"),
    ("remember to add milk to my list", "milk"),
])
def test_ways_of_adding(text, title):
    command = everyday_commands.parse(text)
    assert (command.area, command.action, command.text) == ("todos", "add", title)


@pytest.mark.parametrize("text", [
    "what's on my list?", "What do I need to do today?", "show me my tasks", "Tell me everything on my list.",
    "anything left to do?", "I'd like to see my to-do list", "my tasks", "what's still open?",
    "do I have anything on my list?",
])
def test_ways_of_listing(text):
    assert (everyday_commands.parse(text).action, everyday_commands.parse(text).area) == ("list", "todos")


def test_completed_ones_can_be_asked_for():
    assert everyday_commands.parse("what have I completed?").action == "done_list"
    assert everyday_commands.parse("show my completed tasks").action == "done_list"
    assert everyday_commands.parse("show my to-do list including completed").include_done is True


@pytest.mark.parametrize("text,action,ref", [
    ("tick off the milk", "complete", "milk"),
    ("tick the milk off", "complete", "milk"),
    ("mark buy milk as done", "complete", "buy milk"),
    ("check off water the plants from my list", "complete", "water the plants"),
    ("complete the milk task", "complete", "milk"),
    ("pls tick off 'call bank'", "complete", "call bank"),
    ("delete the old receipts task from my list", "delete", "old receipts"),
    ("Please get rid of the old receipts task from my to-do list.", "delete", "old receipts"),
    ("take milk off my list", "delete", "milk"),
    ("delete the task about the plumber", "delete", "plumber"),
])
def test_ways_of_completing_and_deleting(text, action, ref):
    command = everyday_commands.parse(text)
    assert (command.area, command.action, command.text) == ("todos", action, ref)


@pytest.mark.parametrize("text,action,number", [
    ("mark #2 complete", "complete", 2), ("delete todo 4", "delete", 4), ("remove task number 2", "delete", 2),
])
def test_numbers_are_read(text, action, number):
    command = everyday_commands.parse(text)
    assert (command.action, command.todo_id) == (action, number)


@pytest.mark.parametrize("text,name,content", [
    ("can you jot a note called Packing saying bring a hat?", "Packing", "bring a hat"),
    ("can you save a note called Gym: leg day Friday?", "Gym", "leg day Friday"),
    ("make a note that the wifi code is on the fridge", "", "the wifi code is on the fridge"),
    ("jot down: pick up parcel", "", "pick up parcel"),
    ("note: call the plumber", "", "call the plumber"),
    ("save a note saying meeting moved to 3pm, thanks", "", "meeting moved to 3pm"),
])
def test_ways_of_saving_a_note(text, name, content):
    command = everyday_commands.parse(text)
    assert (command.area, command.action, command.text, command.content) == ("notes", "save", name, content)


@pytest.mark.parametrize("text,fact", [
    ("can you remember I like window seats?", "I like window seats"),
    ("remember I take oat milk in my coffee", "I take oat milk in my coffee"),
    ("please remember that my favourite colour is blue", "my favourite colour is blue"),
    ("keep in mind that I'm vegetarian", "I'm vegetarian"),
    ("remember: my locker is number 12", "my locker is number 12"),
    ("remember I'm allergic to peanuts", "I'm allergic to peanuts"),
])
def test_ways_of_asking_to_remember(text, fact):
    command = everyday_commands.parse(text)
    assert (command.area, command.action, command.text) == ("memory_save", "save", fact)


@pytest.mark.parametrize("text,action,query", [
    ("show my memories", "all", ""),
    ("search my memory for coffee", "search", "coffee"),
    ("what did I tell you about coffee?", "search", "coffee"),
    ("what do you know about my diet?", "search", "my diet"),
    ("do you remember my sister's name?", "search", "my sister's name"),
    ("can you remember my sister's name?", "search", "my sister's name"),  # asked for, not told
])
def test_ways_of_asking_what_is_remembered(text, action, query):
    command = everyday_commands.parse(text)
    assert (command.area, command.action, command.text) == ("memory", action, query)


@pytest.mark.parametrize("text", ["what is my name?", "which seat do I like on the train?"])
def test_a_question_about_the_person_is_only_taken_if_a_saved_fact_answers_it(text):
    command = everyday_commands.parse(text)
    assert (command.area, command.action, command.explicit) == ("memory", "question", False)


# --- what is asked back, and what is left alone ----------------------------------------------------------------------

@pytest.mark.parametrize("text,says", [
    ("remind me to call mom", "can't send reminders"),
    ("don't forget to buy milk", "can't send reminders"),
    ("add a to-do to my list", "What should I add?"),
    ("add something to my list", "What should I add?"),
    ("add this to my list", "What should I add?"),
    ("add two things to my list", "What should I add?"),
    ("add more points to the list", "What should I add?"),
    ("mark all as done", "one to-do at a time"),
    ("complete everything", "one to-do at a time"),
    ("complete all of them", "one to-do at a time"),
    ("delete everything on my list", "one to-do at a time"),
    ("delete everything", "one to-do at a time"),
    ("clear my list", "one to-do at a time"),
    ("delete #3 and #4 from my list", "one to-do at a time"),
    ("delete the note about Goa", "Notes can't be edited or deleted"),
    ("write a note about my holiday", "What should the note say?"),
])
def test_an_unclear_request_changes_nothing_and_says_how(text, says):
    command = everyday_commands.parse(text)
    assert command.action == "reply" and says in command.text and not command.capability


@pytest.mark.parametrize("text,action,ref", [
    ("add milk to my list and then show it", "add", "milk"),
    ("Add milk to my list and then show me my to-dos.", "add", "milk"),
    ("tick off the milk, then list my tasks", "complete", "milk"),
    ("delete the milk from my list and show me the list", "delete", "milk"),
])
def test_a_change_and_then_the_list_is_one_command(text, action, ref):
    command = everyday_commands.parse(text)
    assert (command.action, command.text, command.then_list) == (action, ref, True)


@pytest.mark.parametrize("text", [
    "how do I add a task to my list?", "should I add milk to my list?", "did you add milk to my list?",
    "don't add anything to my list", "add milk to my list and then email it to Sam",
    "plan my day and then show my list", "remember I like tea and add milk to my list",
    "I watered them. Can you tick the water the plants task off my to-do list for me?",
    "I finished the report", "delete my account", "delete all my data", "what's the weather today?",
    "write me a poem about to-do lists", "how do I keep a good to-do list habit?", "write a note to my boss",
    "remember that day we went to the beach", "what do you know about the Eiffel tower?",
    "note that I like tea", "add 2 + 2", "", "can you include pros and cons in the list?", "scrap the idea",
])
def test_everything_else_is_left_to_the_usual_routes(text):
    command = everyday_commands.parse(text)
    assert command is None or command.action != "save"
    assert command is None


LONG_INPUTS = r'''
n = 2000
cases = [
    "add " + " " * n + "x", ("add" + " " * 7) * 200 + "to my list", "add " + "\n" * n + "x", "remember " + "\t " * 900 + "that",
    "add " + "please " * 280 + "to my list please", "what " + "please " * 280 + "my seat do I like?",
    "add milk to my list " + "thanks " * 280, "add milk to my list" + " ," * 900, "add " + "thank you " * 190,
    "save a note called x: " + "a " * 1000, "jot down " + "that " * 400, "add " + "to my " * 330 + "list",
    "x " + "and " * 480 + "show my list", "mark " + "a " * 900 + "as", "tick " + "off " * 480, "when you get " * 150,
    "remember " * 220, "add" + "," * 1990 + "x", "can you " * 220, "I want to " * 190 + "add x to my list",
    # short enough to be read as a command, long enough to double the old work with every word: 2 to the 80
    "add " + "please " * 80 + "to my list please", "what " + "please " * 80 + "my seat do I like?",
    "add milk to my list " + "thanks " * 80, "add milk to my list" + " ," * 280, "add " + "thank you " * 55 + "x",
    "remember that I like tea " + "please " * 80, "save a note saying hi " + "pls " * 120, "add x to my list " + "now " * 120,
    "add x to my list" + " for me" * 80, "add x to my list" + " right now" * 55,
]
import time
from personal_agent import everyday_commands, verified_reply
everyday_commands.parse("remember that I like tea")  # the chat module's one-time import is not what is timed
worst = 0.0
for text in cases:
    started = time.perf_counter()
    everyday_commands.parse(text)
    verified_reply.asks_to_change(text)
    verified_reply.asks_to_see(text)
    worst = max(worst, time.perf_counter() - started)
print(f"{worst:.3f}")
'''


def test_long_adversarial_messages_are_read_in_a_blink_not_for_minutes():
    """A few dozen "please" in a row once doubled the matcher's work each time, and "add" with thousands of spaces took
    minutes: both held a whole worker. A child process, so that a regression fails here instead of hanging the suite."""
    import subprocess
    import sys

    try:
        done = subprocess.run([sys.executable, "-c", LONG_INPUTS], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("reading long messages took over a minute: a command pattern can be made to run for ever")
    assert done.returncode == 0, done.stderr[-500:]
    assert float(done.stdout.strip().splitlines()[-1]) < 3.0, done.stdout


def test_a_message_with_a_long_gap_is_not_a_command():
    assert everyday_commands.parse("add milk" + " " * 8 + "to my list") is None
    assert everyday_commands.parse("add milk" + " " * 7 + "to my list") is not None


def test_a_very_long_message_is_not_a_command():
    assert everyday_commands.parse("add " + "very " * 200 + "long to my list") is None


# --- carried out on the person's own stores ---------------------------------------------------------------------------

@pytest.fixture()
def world(tmp_path, monkeypatch):
    """(make(everyday=True, answers=[...]) -> session, the model calls made)."""
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    sent, questions = [], []

    def completion(**kwargs):
        sent.append(kwargs)
        return groq_text("Sure, all done.")

    monkeypatch.setattr(litellm, "completion", completion)
    root = demo_root()

    def build(everyday=True, answers=None):
        answers = list(answers or [])

        def confirm(question):
            questions.append(question)
            return answers.pop(0) if answers else False

        session = DemoChatSession(new_sandbox(root), confirm, lambda _t: None, DemoLimits(), SessionQuota(100),
                                  DailyLedger(root / "u.json", 100), Concurrency(2), provider=demo_provider(OLLAMA),
                                  everyday=everyday)
        for todo in session.todos.list(include_done=True):  # the demo's seeded to-dos: each test starts empty
            session.todos.delete(todo.id)
        return session

    return build, sent, questions


def say(s, text):
    return s.reply(text).text


def titles(s, include_done=True):
    return [t.title for t in s.todos.list(include_done=include_done)]


def test_add_list_complete_delete_without_the_model(world):
    build, sent, questions = world
    s = build(answers=[True])
    assert say(s, "Put 'buy stamps' on my to-do list, please.").startswith("Added #")
    assert say(s, "add water the plants to my list").startswith("Added #")
    listed = say(s, "what's on my list?")
    assert listed.startswith("Your open to-dos:\n- #") and "buy stamps" in listed and "water the plants" in listed
    assert say(s, "mark buy stamps as done").startswith("Completed #")  # an exact title: no question
    assert questions == [] and titles(s, include_done=False) == ["water the plants"]
    assert say(s, "get rid of the water the plants task").startswith("Deleted #")  # a delete always asks
    assert questions[0].startswith("Delete to-do #") and titles(s) == ["buy stamps"]
    assert "buy stamps" in say(s, "what have I completed?")
    assert say(s, "what's on my list?") == "You have no open to-dos."
    assert sent == []


def test_a_change_then_the_list_does_both(world):
    build, sent, _questions = world
    s = build()
    reply = say(s, "Add milk to my list and then show me my to-dos.")
    assert reply.startswith("Added #") and "Your open to-dos:\n- #" in reply and reply.endswith("[ ] milk")
    assert titles(s) == ["milk"] and sent == []


def test_part_of_a_title_asks_first(world):
    build, sent, questions = world
    s = build(answers=[False, True])
    s.todos.add("Buy milk")
    refused = say(s, "tick off the milk")
    assert refused.startswith("Nothing was changed.") and titles(s, include_done=False) == ["Buy milk"]
    assert say(s, "tick off the milk").startswith("Completed #") and titles(s, include_done=False) == []
    assert [q.startswith("Mark to-do #") and "Buy milk" in q for q in questions] == [True, True]
    assert sent == []


def test_two_matches_ask_which_and_change_nothing(world):
    build, sent, questions = world
    s = build(answers=[True])
    s.todos.add("Buy milk")
    s.todos.add("Return milk bottles")
    for text in ("tick off the milk", "take milk off my list"):
        reply = say(s, text)
        assert reply.startswith('More than one to-do matches "milk". Nothing was changed.')
        assert "Buy milk" in reply and "Return milk bottles" in reply
    assert titles(s, include_done=False) == ["Buy milk", "Return milk bottles"] and questions == [] and sent == []


def test_no_match_says_so_and_shows_what_there_is(world):
    build, sent, questions = world
    s = build(answers=[True])
    s.todos.add("Buy milk")
    reply = say(s, "tick off the laundry")
    assert reply.startswith('No open to-do matches "laundry". Nothing was changed.') and "Buy milk" in reply
    assert say(s, "mark #99 complete") == "No to-do with id 99. Nothing was changed."
    assert titles(s, include_done=False) == ["Buy milk"] and questions == [] and sent == []


def test_done_twice_and_added_twice_are_said_plainly(world):
    build, _sent, _questions = world
    s = build()
    say(s, "add buy milk to my list")
    assert say(s, "add buy milk to my list").startswith("Already on the list, not added again:")
    say(s, "mark buy milk as done")
    assert say(s, "tick off buy milk").endswith("is already done. Nothing was changed.")
    assert titles(s) == ["buy milk"]


def test_a_delete_that_is_declined_changes_nothing(world):
    build, sent, questions = world
    s = build(answers=[False])
    s.todos.add("old receipts")
    reply = say(s, "delete the old receipts")  # no "from my list": the one match is still asked about
    assert reply.startswith("Deletion cancelled.") and titles(s) == ["old receipts"]
    assert len(questions) == 1 and sent == []


def test_finishing_something_that_is_not_a_to_do_goes_to_the_model(world):
    build, sent, questions = world
    s = build()
    s.todos.add("Write report summary")
    say(s, "finish the report for me")
    assert len(sent) >= 1 and questions == [] and titles(s, include_done=False) == ["Write report summary"]


def test_notes_are_saved_read_listed_and_never_overwritten(world):
    build, sent, _questions = world
    s = build()
    for name in s.notes.list():
        assert name  # the demo's seeded notes stay: only new names are checked below
    before = set(s.notes.list())
    assert say(s, "can you jot a note called Packing saying bring a hat?") == "Saved note 'packing'."
    assert s.notes.read("packing") == "bring a hat"
    unnamed = say(s, "make a note that the spare key is under the blue pot")
    assert unnamed == "Saved note 'the-spare-key-is-under'."
    again = say(s, "jot down: the spare key is under the red pot")
    assert again == "Saved note 'the-spare-key-is-under-2'."
    assert set(s.notes.list()) - before == {"packing", "the-spare-key-is-under", "the-spare-key-is-under-2"}
    refused = say(s, "jot a note called Packing saying bring boots")
    assert "already exists" in refused and "unchanged" in refused and s.notes.read("packing") == "bring a hat"
    assert say(s, "what's in my Packing note?") == "Note 'packing':\n\nbring a hat"
    assert "- packing" in say(s, "what notes do I have?")
    assert say(s, "read my note about Mars").startswith('No note matches "Mars". Your notes:')
    assert sent == []


def test_facts_are_saved_and_found(world):
    build, sent, _questions = world
    s = build()
    saved = say(s, "can you remember I take oat milk in my coffee?")
    assert saved.startswith("Remembered #") and "Saved in your hosted storage." in saved
    assert [f.content for f in s.service.list()] == ["I take oat milk in my coffee"]
    assert "- I take oat milk in my coffee" in say(s, "what did I tell you about coffee?")
    assert "- I take oat milk in my coffee" in say(s, "show my memories")
    assert say(s, "search my memory for gardening").startswith("I haven't saved anything about that.")
    assert sent == []


def test_a_question_about_a_saved_fact_is_answered_from_it_or_left_to_the_model(world):
    build, sent, _questions = world
    s = build()
    say(s, "remember that I like window seats on trains")
    assert say(s, "Which seat do I like on the train?") == "You told me you like window seats on trains."
    assert sent == []
    say(s, "what is my favourite colour?")  # nothing saved about it: the agent answers as before
    assert len(sent) >= 1


def test_a_passive_request_the_model_does_not_carry_out_is_said_to_have_changed_nothing(world):
    build, sent, _questions = world
    s = build()
    s.todos.add("Book a meeting room")
    reply = say(s, "The meeting room is sorted now, so that task can be removed from my list.")
    assert sent and reply.startswith("Nothing was changed") and titles(s) == ["Book a meeting room"]


def test_success_is_not_claimed_when_the_store_does_not_show_it(world, monkeypatch):
    build, sent, _questions = world
    s = build(answers=[True])
    real = s.todos.add("keep me")
    monkeypatch.setattr(s.todos, "add", lambda title: real.__class__(77, title, False, "now", None))  # stores nothing
    assert say(s, "add buy milk to my list") == everyday_commands.UNCONFIRMED
    monkeypatch.setattr(s.todos, "complete", lambda todo_id: real)  # returns without completing
    assert say(s, "mark keep me as done") == everyday_commands.UNCONFIRMED
    monkeypatch.setattr(s.todos, "delete", lambda todo_id: real)  # returns without deleting
    assert say(s, "delete the keep me task") == everyday_commands.UNCONFIRMED
    monkeypatch.setattr(s.notes, "create", lambda name, content: "ghost")
    assert say(s, "note: nothing really saved") == everyday_commands.UNCONFIRMED
    assert titles(s) == ["keep me"] and sent == []


def test_a_clarifying_reply_is_kept_in_the_history(world):
    build, _sent, _questions = world
    s = build()
    reply = say(s, "remind me to call mom")
    history = " ".join(t.content for t in s.service.recent_turns(2, session_id=s.session_id))
    assert "remind me to call mom" in history and reply in history and titles(s) == []


def test_without_it_the_same_words_go_to_the_model_as_before(world):
    build, sent, _questions = world
    s = build(everyday=False)
    for text in ("Put 'buy stamps' on my to-do list, please.", "can you remember I like window seats?"):
        before = len(sent)
        say(s, text)
        assert len(sent) > before, text
    assert titles(s) == [] and s.service.list() == []


def test_only_a_guest_on_the_local_model_gets_the_short_agent_wording(world, monkeypatch):
    build, sent, _questions = world
    monkeypatch.setenv("GROQ_DEMO_API_KEY", "gsk_test_not_a_real_key_000000000000000000000000000")
    for everyday, wording, other in ((True, "call the matching tool now", "Write only your reply to the user"),
                                     (False, "Write only your reply to the user", "call the matching tool now")):
        s = build(everyday=everyday)
        assert s.assistant.compact_agent is everyday
        before = len(sent)
        say(s, "Sort out my list: swap the milk for oat milk and then show me.")  # several actions: the agent's
        prompt = " ".join(str(m.get("content")) for m in sent[before]["messages"])
        assert sent[before].get("tools") and wording in " ".join(prompt.split()) and other not in " ".join(prompt.split())
        assert "data" in prompt and "never" in prompt.lower()
    root = demo_root()
    groq = DemoChatSession(new_sandbox(root), lambda _q: False, lambda _t: None, DemoLimits(), SessionQuota(5),
                           DailyLedger(root / "g.json", 100), Concurrency(2), provider=demo_provider({}), everyday=True)
    assert groq.assistant.compact_agent is False  # the long wording was never a problem on Groq


# --- through the API: guests only, and every message still counted ----------------------------------------------------

def test_a_guest_is_answered_by_code_and_a_signed_in_person_as_before(make):  # noqa: F811
    cfg, app, fake = make(PA_GUEST_DAILY_MESSAGES="10")
    guest = start(app)
    status, done = send(guest, "can you add milk to my shopping list?")
    assert status == 200 and done["text"].startswith("Added #") and done["model"] == "" and fake.sent == []
    assert "milk" in [t["title"] for t in guest.get("/api/todos").json()["todos"]]
    person = google(app, cfg)
    status, done = send(person, "can you add milk to my shopping list?")
    assert status == 200 and fake.sent, "a signed-in person's request still reaches the model"
    assert "milk" not in [t["title"] for t in person.get("/api/todos").json()["todos"]]


def test_everyday_commands_still_count_against_the_guests_day(make):  # noqa: F811
    cfg, app, fake = make(PA_GUEST_DAILY_MESSAGES="3")
    guest = start(app)
    for text in ("add one to my list", "add two to my list", "what's on my list?"):
        assert send(guest, text)[0] == 200
    status, error = send(guest, "add four to my list")
    assert status == 429 and fake.sent == []
    assert "four" not in [t["title"] for t in guest.get("/api/todos").json()["todos"]]
    assert rows(cfg, "SELECT COUNT(*) FROM pa_guests")[0][0] == 1


def test_one_guest_never_sees_or_changes_anothers(make):  # noqa: F811
    cfg, app, fake = make(PA_GUEST_DAILY_MESSAGES="10", PA_GUEST_ATTEMPTS_PER_MINUTE="600")
    first, second = start(app), start(app)
    send(first, "add the first guest's private errand to my list")
    send(first, "remember I like window seats")
    assert "first guest" not in send(second, "what's on my list?")[1]["text"]
    assert "window seats" not in send(second, "show my memories")[1]["text"]
    assert send(second, "tick off the first guest's private errand")[1]["text"].startswith("No open to-do matches")
    assert "the first guest's private errand" in [t["title"] for t in first.get("/api/todos").json()["todos"]]
    assert fake.sent == []
