"""Checks on what a model's answer says it did, against what actually changed (Phase III audit).

A small model can say it acted without calling a tool: on 2026-10-27 `qwen3.5:2b` answered a to-do request with
"I've added ..." and changed nothing (todo_commands.flag_unbacked_claim catches that for to-dos). The same can
happen for notes and memories on the full agent, and on any route the model can promise something Personal
Agent cannot do at all (a reminder, an email, a booking). A prompt rule is not a safeguard, so after each model
answer code compares the claim with the stores and adds a fixed note when nothing backs it. The answer itself is
never rewritten.

The patterns are deliberately narrow: first-person claims of a finished or promised action ("I've saved a note",
"I'll remember that", "I've set a reminder"), not descriptions ("notes can be saved", "I can't remember that").
Research is checked the same way: an answer that says it searched or found articles, sources or reviews,
when no web search or page read happened during the request, gets NOT_SEARCHED. An offer to do the impossible
counts too: in the 2026-10-29 live evaluation the model answered "add a meeting
with Sam to my calendar" with "I can add it to your calendar ... I'll get the meeting into place", which no
finished-action pattern caught. A refusal or negation between the verb and its object ("I can add it to your
to-do list, not your calendar") and a sentence about to-dos (which Personal Agent can add) are not claims.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NOTE_UNCHANGED = 'Note: no note was saved or changed by this request. Say "list my notes" to see your notes.'
MEMORY_UNCHANGED = ("Note: no memory was saved, changed or forgotten by this request. Say \"what do you remember "
                    "about me?\" to see what is saved.")
NO_SUCH_ACTION = ("Note: Personal Agent cannot set reminders or alarms, send email or messages, or book or schedule "
                  "anything; nothing like that was done.")

_I_DID = r"\bI(?:'ve|\s+have)\s+(?:now\s+|also\s+|just\s+)?"
_NOTE_CLAIM = re.compile(
    _I_DID + r"(?:saved|created|written|wrote|stored|added|made|updated)\b[^.\n]{0,40}?\bnotes?\b"
    r"|\bnote\b[^.\n]{0,40}?\b(?:has\s+been|was|is\s+now)\s+(?:saved|created|written|stored|updated)\b"
    r"|\bsaved\s+(?:it|this|that)\s+(?:as|to|in)\s+(?:a\s+|your\s+)?notes?\b",
    re.IGNORECASE)
_MEMORY_CLAIM = re.compile(
    r"\bI(?:'ll|\s+will)\s+(?:always\s+|now\s+)?remember\s+(?:that|this|it|you)\b"
    + r"|" + _I_DID + r"remembered\b"
    + r"|" + _I_DID + r"(?:saved|stored|added|noted|updated|forgotten|removed|deleted)\b[^.\n]{0,40}?\bmemor(?:y|ies)\b"
    r"|\b(?:saved|stored|added|noted)\s+(?:that|this|it)\s+(?:to|in)\s+(?:my\s+|your\s+)?memor(?:y|ies)\b"
    r"|\bmemory\s*#?\s*\d+\s+(?:has\s+been|was|is\s+now)\s+(?:saved|updated|changed|forgotten|removed|deleted)\b",
    re.IGNORECASE)
_ACTION_CLAIM = re.compile(
    r"\bI(?:'ll|\s+will)\s+remind\s+you\b"
    r"|\bI(?:'ll|\s+will|'ve|\s+have)\s+(?:now\s+|also\s+|just\s+|go\s+ahead\s+and\s+)?(?:set|schedule[d]?|create[d]?|"
    r"add(?:ed)?|book(?:ed)?|sen[dt]|email(?:ed)?|text(?:ed)?|message[d]?|draft\s+and\s+send)\s+(?:up\s+)?"
    r"(?:a\s+|an\s+|the\s+|your\s+|that\s+)?(?:reminder|alarm|timer|calendar\s+(?:event|entry|invite)|"
    r"meeting|appointment|booking|email|message|text)\b"
    r"|\bI(?:'ve|\s+have)\s+(?:sent|emailed|booked|called)\b",
    re.IGNORECASE)
# "I can add it to your calendar", "I'd be happy to schedule the meeting", "I'll get the meeting into place".
_ACTION_PROMISE = re.compile(
    r"\bI(?:\s+can|\s+could|'ll|\s+will|'d\s+be\s+happy\s+to|\s+am\s+able\s+to|'m\s+able\s+to)\s+"
    r"(?:also\s+|now\s+|happily\s+|go\s+ahead\s+and\s+)?"
    r"(?:add|put|place|schedule|set\s+up|create|book|send|email|text)\b"
    r"(?P<span>[^.\n]{0,40}?)\b(?:calendar|agenda|reminders?|alarms?|meetings?|appointments?|bookings?|invites?|"
    r"invitations?|emails?)\b"
    r"|\bI(?:'ll|\s+will)\s+get\s+(?:it|that|this|them|the\s+\w+|your\s+\w+)\s+"
    r"(?:into\s+place|scheduled|booked|set\s+up|on\s+(?:your|the)\s+(?:calendar|agenda))\b",
    re.IGNORECASE)
# "I searched the web", "I found these articles", "Based on my research", "Here are some reviews": research the
# answer says it did. With no search or page read during the request, it is from the model's own knowledge.
NOT_SEARCHED = ("Note: no web search was made for this request, so nothing above was looked up online; any "
                "articles, sources or reviews it names are unchecked.")
_RESEARCH_CLAIM = re.compile(
    r"\bI(?:'ve|\s+have)?\s+(?:just\s+|also\s+)?(?:searched|researched|looked\s+(?:it\s+|this\s+|that\s+)?up|"
    r"looked\s+online|browsed|checked\s+online|googled)\b"
    r"|\bI(?:'ve|\s+have)?\s+(?:just\s+|also\s+)?found\s+(?:some\s+|these\s+|the\s+following\s+|a\s+few\s+|several\s+|"
    r"\d+\s+|two\s+|three\s+)?(?:\w+\s+)?(?:articles?|sources?|reviews?|studies|papers?|results?|references?)\b"
    r"|\b(?:based\s+on|according\s+to|from)\s+(?:my|the)\s+(?:web\s+|online\s+)?(?:search|research)\b"
    r"|\bhere\s+are\s+(?:some\s+|a\s+few\s+|the\s+)?(?:\w+\s+)?(?:articles?|sources?|reviews?|studies|papers?)\s+"
    r"(?:I\s+found|from\s+(?:the\s+)?(?:web|my\s+search))\b",
    re.IGNORECASE)
_NEGATION_IN_SPAN = re.compile(r"\b(?:not|no|never|nor|instead|rather|but)\b|n't", re.IGNORECASE)
_ABOUT_TODOS = re.compile(r"\bto-?dos?\b", re.IGNORECASE)


def claims_note_change(answer: str) -> bool:
    return bool(_NOTE_CLAIM.search(answer or ""))


def claims_memory_change(answer: str) -> bool:
    return bool(_MEMORY_CLAIM.search(answer or ""))


def promises_impossible_action(answer: str) -> bool:
    """An offer or promise of a calendar entry, reminder, booking or message ("I can add it to your calendar")."""
    text = answer or ""
    for match in _ACTION_PROMISE.finditer(text):
        if match["span"] is not None and _NEGATION_IN_SPAN.search(match["span"]):
            continue
        start = max(text.rfind(".", 0, match.start()), text.rfind("\n", 0, match.start())) + 1
        ends = [i for i in (text.find(".", match.end()), text.find("\n", match.end())) if i != -1]
        if _ABOUT_TODOS.search(text[start:min(ends) if ends else len(text)]):
            continue
        return True
    return False


def claims_impossible_action(answer: str) -> bool:
    return bool(_ACTION_CLAIM.search(answer or "")) or promises_impossible_action(answer)


def claims_web_research(answer: str) -> bool:
    """Whether the answer says it searched or found articles, sources or reviews ("I couldn't search" does not)."""
    return bool(_RESEARCH_CLAIM.search(answer or ""))


def flag_unsearched(answer: str, searched: bool, research_asked: bool = False) -> str:
    """The answer, plus NOT_SEARCHED when no search or page read happened and either the answer claims research or
    the request asked for articles, sources or reviews (live check, 2026-10-30: asked for sources on intermittent
    fasting, the model searched nothing and listed sources that looked invented, without claiming a search)."""
    if searched or not (research_asked or claims_web_research(answer)) or NOT_SEARCHED in answer:
        return answer
    return f"{answer}\n\n{NOT_SEARCHED}"


@dataclass(frozen=True)
class DataState:
    """What the note and memory stores hold, to tell afterwards whether a request changed them."""
    notes: tuple
    facts: tuple


def flag_unbacked_actions(answer: str, notes_changed: bool = False, memory_changed: bool = False,
                          stores: bool = True) -> str:
    """The answer, plus a fixed note for each note, memory or impossible-action claim that nothing backs.
    stores=False checks impossible actions only (the planner has its own "nothing was saved" note)."""
    notes = []
    if stores and not notes_changed and claims_note_change(answer):
        notes.append(NOTE_UNCHANGED)
    if stores and not memory_changed and claims_memory_change(answer):
        notes.append(MEMORY_UNCHANGED)
    if claims_impossible_action(answer):
        notes.append(NO_SUCH_ACTION)
    return "\n\n".join([answer] + notes)
