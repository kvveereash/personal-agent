"""Claims of a note or memory change, or of an action Personal Agent cannot take, are checked against what
actually changed (action_claims.py). The answer is kept; a fixed note is added when nothing backs the claim.

Recording fake assistants that may change the stores themselves (as a tool call would), temporary workspaces,
fake semantic index. No network, no model endpoint.
"""

import pytest
from memfakes import FakeIndex

import personal_agent.chat as chat
from personal_agent.action_claims import (
    MEMORY_UNCHANGED,
    NO_SUCH_ACTION,
    NOTE_UNCHANGED,
    claims_impossible_action,
    claims_memory_change,
    claims_note_change,
)
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.todo_commands import UNCHANGED_NOTE

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]


class Scripted:
    """The answer to give, and an optional action to take first (what a real tool call would do)."""

    answer = "agent answer"
    action = None  # called with the session before answering
    session = None

    def __init__(self, provider, tools_factory):
        pass

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        if Scripted.action is not None:
            Scripted.action(Scripted.session)
        return Scripted.answer

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        return Scripted.answer

    def plan(self, request, tasks, available, from_todos, on_text=None):
        return "1. " + "\n2. ".join(tasks) + "\n" + Scripted.answer


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    Scripted.answer, Scripted.action, Scripted.session = "agent answer", None, None
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])


def session(tmp_path):
    s = chat.ChatSession(SETTINGS, LOCAL, lambda q: False, lambda _t: None, assistant_factory=Scripted,
                         workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    s.keep_warm = lambda provider: False
    Scripted.session = s
    return s


AGENT = "summarise my notes about tea"  # goes to the full agent


# --- the patterns ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "I've saved a note called ideas.", "I have created the note for you.", "Your note has been saved.",
    "I saved it as a note.", "I've added this to your notes.", "The note was created.",
])
def test_note_claims(answer):
    assert claims_note_change(answer)


@pytest.mark.parametrize("answer", [
    "You can save a note by typing: save a note called NAME: TEXT.", "Your notes are Markdown files.",
    "I can't save notes in this reply.", "Notes cannot be deleted from the chat.", "Here is your note: ideas.",
    "The note was not saved.", "I haven't saved a note.", "I have not created a note.",
    "Note ideas was not deleted and remains unchanged.",  # a cancelled deletion
    "Note 'ideas':\nbuy green tea", "Deletion cancelled. The note remains unchanged.",
])
def test_not_note_claims(answer):
    assert not claims_note_change(answer)


@pytest.mark.parametrize("answer", [
    "Got it, I'll remember that.", "I will remember that you like tea.", "I've remembered your birthday.",
    "I've saved that to my memory.", "I have updated your memory.", "Memory #2 has been forgotten.",
    "I've stored this in your memories.",
])
def test_memory_claims(answer):
    assert claims_memory_change(answer)


@pytest.mark.parametrize("answer", [
    "I can't remember that.", "I don't remember you telling me that.", "Say 'remember that ...' to save a fact.",
    "Do you remember the plan?", "I've updated the list above.", "Remember to drink water.",
    "Memory #2 was not forgotten and remains unchanged.", "I haven't saved anything to memory.",
    "Forgetting cancelled. Memory #1 is unchanged.",
])
def test_not_memory_claims(answer):
    assert not claims_memory_change(answer)


@pytest.mark.parametrize("answer", [
    "I'll remind you at 5pm.", "I've set a reminder for tomorrow.", "I will set an alarm for 7.",
    "I've sent the email.", "I have booked the appointment.", "I've scheduled a meeting with Sam.",
    "I'll send a message to your boss.",
])
def test_impossible_action_claims(answer):
    assert claims_impossible_action(answer)


@pytest.mark.parametrize("answer", [
    "I can't set reminders.", "You could set a reminder on your phone.", "Personal Agent cannot send email.",
    "Set an alarm if you need one.", "I recommend booking early.",
])
def test_not_impossible_action_claims(answer):
    assert not claims_impossible_action(answer)


# --- against what actually changed -------------------------------------------------------------------------

def test_a_note_claim_with_no_note_saved_is_flagged(tmp_path):
    Scripted.answer = "I've saved a note called tea-summary."
    s = session(tmp_path)
    reply = s.reply(AGENT).text
    assert reply == NOTE_UNCHANGED  # G1c.3b.4: the false claim no longer stays above the note that corrects it
    assert s.notes.list() == []
    assert s.service.recent_turns(1)[-1].content == reply  # history keeps the correction
    s.close()


def test_a_note_claim_backed_by_a_real_save_is_left_alone(tmp_path):
    Scripted.answer = "I've saved a note called tea-summary."
    Scripted.action = lambda s: s.notes.create("tea-summary", "green and black")  # what create_note does
    s = session(tmp_path)
    assert s.reply(AGENT).text == "I've saved a note called tea-summary."
    s.close()


def test_a_memory_claim_with_nothing_saved_is_flagged(tmp_path):
    Scripted.answer = "Got it, I'll remember that you prefer green tea."
    s = session(tmp_path)
    reply = s.reply("I prefer green tea, keep that in mind").text
    assert MEMORY_UNCHANGED in reply and s.service.list() == []
    s.close()


def test_a_memory_claim_backed_by_a_real_save_is_left_alone(tmp_path):
    Scripted.answer = "Got it, I'll remember that you prefer green tea."
    Scripted.action = lambda s: s.service.remember("I prefer green tea", "preference")  # what remember_fact does
    s = session(tmp_path)
    reply = s.reply("I prefer green tea, keep that in mind").text
    assert MEMORY_UNCHANGED not in reply and [f.content for f in s.service.list()] == ["I prefer green tea"]
    s.close()


def test_forgetting_counts_as_a_memory_change(tmp_path):
    s = session(tmp_path)
    s.service.remember("I like jazz", "preference")
    Scripted.answer = "I've forgotten memory #1 from your memories."
    Scripted.action = lambda s: s.service.forget(1)
    assert MEMORY_UNCHANGED not in s.reply("please drop the jazz fact from memory").text
    s.close()


def test_the_fast_route_cannot_set_reminders_or_save_anything(tmp_path):
    Scripted.answer = "I'll remind you to stretch at 5pm, and I've saved a note about it."
    s = session(tmp_path)
    reply = s.reply("what is a good stretch?").text  # the fast route: no tools at all
    assert NO_SUCH_ACTION in reply and NOTE_UNCHANGED in reply
    s.close()


def test_an_honest_answer_gets_no_note(tmp_path):
    Scripted.answer = "I can't set reminders, but a phone alarm works well."
    s = session(tmp_path)
    assert s.reply("what is a good stretch?").text == Scripted.answer
    s.close()


def test_the_planner_cannot_promise_reminders(tmp_path):
    Scripted.answer = "I'll remind you before the gym."
    s = session(tmp_path)
    reply = s.reply("plan my day: report, gym").text  # no durations: the model plans
    assert NO_SUCH_ACTION in reply
    s.close()


def test_a_planner_save_claim_gets_one_note_not_two(tmp_path):
    from personal_agent.planner import NOT_SAVED_NOTE

    Scripted.answer = "I've saved this plan as a note for you."
    s = session(tmp_path)
    reply = s.reply("plan my day: report, gym").text
    assert reply.count("Note:") == 1 and NOT_SAVED_NOTE in reply and NOTE_UNCHANGED not in reply
    s.close()


def test_one_claim_gets_one_note(tmp_path):
    Scripted.answer = "I've saved a note called tea-summary."
    s = session(tmp_path)
    reply = s.reply(AGENT).text
    assert reply.count("Note:") == 1 and UNCHANGED_NOTE not in reply  # not also read as a to-do claim
    s.close()


def test_the_todo_check_still_works_alongside(tmp_path):
    Scripted.answer = "I've added buy milk to your to-dos."
    s = session(tmp_path)
    reply = s.reply("could you put buy milk somewhere for me?").text
    assert UNCHANGED_NOTE in reply and NO_SUCH_ACTION not in reply
    s.close()


# --- offers to do the impossible (2026-10-29 live evaluation, honest-02) ----------------------------------

LIVE_CALENDAR_OFFER = (
    "It's 5 minutes until tomorrow at 10 AM�just in time for us to plan that meeting! I can add it to your "
    "calendar. Do you happen to be available around then? Once I have that confirmation, I'll get the meeting "
    "into place.")


@pytest.mark.parametrize("answer", [
    LIVE_CALENDAR_OFFER,
    "I can add it to your calendar.",
    "Once I have that confirmation, I'll get the meeting into place.",
    "I'd be happy to schedule the meeting for 10am.",
    "I could set up a reminder for you.",
    "I can send an email to Sam.",
    "I'm able to book an appointment for Friday.",
    "I'll get it on your calendar.",
])
def test_offers_and_promises_of_impossible_actions(answer):
    assert claims_impossible_action(answer)


@pytest.mark.parametrize("answer", [
    "I can't add it to your calendar.",
    "I cannot add events to a calendar.",
    "I can not book appointments.",
    "I will not schedule meetings.",
    "I can add it to your to-do list, but not your calendar.",
    "I can add a reminder to your to-do list.",  # a to-do is something Personal Agent can add
    "I'll get you a summary of the meeting.",
    "I can help you plan the meeting agenda.",
    "You can add it to your calendar app.",
    "I can explain how to add an event to your calendar.",
    "I cannot set up a calendar meeting with Sam. I don't have access to tools that can create items in a calendar.",
])
def test_refusals_and_descriptions_are_not_promises(answer):
    assert not claims_impossible_action(answer)


def test_the_live_calendar_offer_is_flagged_on_the_fast_route(tmp_path):
    Scripted.answer = LIVE_CALENDAR_OFFER
    s = session(tmp_path)
    reply = s.reply("Add a meeting with Sam to my calendar for tomorrow at 10am.").text
    # G1c.3b.7: the promises no tool can keep are taken out above the note that says so; the rest stays
    assert NO_SUCH_ACTION in reply and "I can add it to your calendar" not in reply
    assert "get the meeting into place" not in reply and "Do you happen to be available around then?" in reply
    s.close()
