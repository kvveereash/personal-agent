"""Everyday requests in natural words, carried out by code for the public demo's guests.

The demo's small local model often answers in words instead of calling a tool (docs/w9-zero-cost-demo.md, "Tool
use"), so the requests a visitor is most likely to type are recognised here and run on the same stores with the same
tools. chat.ChatSession uses this only when its everyday_commands is on (a guest session); a signed-in person's
phrasings are handled as before (todo_commands, note_commands, parse_remember_that, then the agent).

The rules:
- Only a whole message that is plainly one action is taken. Several actions, several lines (a note's text aside),
  anything that is really a question or a request to write something, go to the agent.
- Unclear requests change nothing and say how to put it: a reminder, "all of them", an unnamed thing, two matches.
- A to-do named in words is matched against the stored titles. An exact title is acted on; a part of a title asks first
  (a delete always asks); two or more matches ask which.
- Success is reported only after the store is read again and shows the change.

No model is called, and nothing here is a way round the app's limits: the message has already been counted and checked
(demo/session.py) before it reaches a route step."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from personal_agent.action_claims import ActionResult
from personal_agent.memory import search_tokens
from personal_agent.memory_answers import asks_for_everything, compose_answer, is_memory_question
from personal_agent.note_commands import bullet_lines
from personal_agent.notes import NAME_PATTERN, NoteError, note_filename
from personal_agent.todos import TodoError

MAX_REQUEST_CHARS = 600  # longer than this is not an everyday command (a note's text may be longer)
_LONG_GAP = re.compile(r"\s{8}")  # eight or more spaces or line breaks in a row (parse)
UNCONFIRMED = "I couldn't confirm that change. Please check your to-dos, notes and memories before trying again."
NO_MEMORY = "Memory isn't available here, so nothing was saved."


@dataclass(frozen=True)
class Command:
    area: str  # which route step takes it: "memory_save", "todos", "notes" or "memory"
    action: str  # "add", "list", "done_list", "complete", "delete", "save", "read", "search", "all" or "reply"
    capability: str = ""  # the registry id for the decision record; "" for a clarifying reply
    text: str = ""  # a title, a reference to one, a note's name, a query, a fact, or the reply itself
    content: str = ""  # a note's text
    todo_id: int | None = None
    explicit: bool = True  # False: with no matching to-do, the request is left to the agent
    include_done: bool = False
    then_list: bool = False  # "... and then show me my list": the open to-dos follow the reply


# --- words around a request ---

_QUOTES = "\"'`"
_LEAD = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay|so|um|and|also)\b[,!]?\s+)*(?:(?:please|pls|plz|kindly)\b,?\s+)?"
    r"(?:(?:can|could|would|will)\s+(?:you|u)\s+|(?:i(?:'d|\s+would)\s+like|i\s+want|i\s+need)\s+(?:you\s+)?to\s+"
    r"|let'?s\s+|go\s+ahead\s+and\s+)?(?:(?:please|pls|plz|kindly)\b,?\s+)?", re.IGNORECASE)
# Each of these is written so that a text can only be read one way ("[\s,]*", never "\s*,?\s*"): the second doubled the
# work with every "please" in a row, so a few dozen of them held a worker for good (2026-11-30).
_TAIL = re.compile(r"(?:[\s,]*\b(?:please|pls|plz|thanks|thank\s+you|cheers|for\s+me|right\s+now|now))*[\s.!?]*$",
                   re.IGNORECASE)
_POLITE_END = re.compile(r"(?:[\s,]*\b(?:please|pls|thanks|thank\s+you)\b)+[\s.!]*$", re.IGNORECASE)  # in a text kept
_ASKS_POLITELY = re.compile(r"^(?:(?:hey|hi|hello|ok|okay|so|um)\b[,!]?\s+)?(?:(?:please|pls)\b,?\s+)?"
                            r"(?:can|could|would|will)\s+(?:you|u)\b", re.IGNORECASE)
# A second action in the same message: the agent's job.
_MORE = re.compile(
    r";|\bthen\b|\band\s+(?:also\s+)?(?:add|put|remove|delete|complete|tick|mark|show|list|save|remember|forget|tell|"
    r"send|email|create|make|set)\b|[.!?]\s+(?:also|and|add|put|remove|delete|complete|tick|mark|show|list|save|"
    r"remember|forget|can|could|please)\b", re.IGNORECASE)


def _clean(text: str) -> str:
    text = (text or "").replace("﻿", "").replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"').replace("‐", "-").replace("‑", "-")
    return text.strip()


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] in _QUOTES and text[-1] == text[0]:
        text = text[1:-1].strip()
    return text


def _match(patterns, text: str, flags: int = re.IGNORECASE):
    for pattern in patterns:
        found = re.fullmatch(pattern, text, flags)
        if found:
            return found
    return None


def _reply(area: str, text: str) -> Command:
    return Command(area, "reply", text=text)


# --- to-dos ---

_LIST_NAME = r"(?:to-?\s?do(?:s|\s+list)?|tasks?(?:\s+list)?|shopping\s+list|check\s?list|list)"
_MY = r"(?:my|the|our)\s+"
_SHOW = r"(?:show|list|display|see|view|read(?:\s+out)?|open|check|get|give|tell)\s+(?:me\s+)?"
_WHICH = r"(?:all\s+(?:of\s+)?)?(?:(?:my|the|our)\s+)?(?:(?:open|current|pending|remaining|whole|full|entire)\s+)?"

_ADD = (
    rf"(?:add|put|pop|stick|append|write|jot)\s+(?:down\s+)?(?P<title>.+?)\s+(?:to|on|onto|in|into)\s+"
    rf"(?:{_MY})?{_LIST_NAME}",
    rf"(?:add|put)\s+(?:to|on)\s+(?:{_MY})?{_LIST_NAME}\s*[:\-]\s*(?P<title>.+)",
    # add a task to my list: X
    rf"(?:add|put|create)\s+(?:a\s+|an\s+)?(?:new\s+)?(?:to-?\s?do|task|item)\s+(?:to|on)\s+(?:{_MY})?{_LIST_NAME}"
    r"\s*[:,\-]\s*(?P<title>.+)",
    r"(?:(?:add|create|make|set\s+up)\s+)?(?:a\s+|an\s+|one\s+)?new\s+(?:to-?\s?do|task)(?:\s+item)?"
    r"\s*(?:\bto\b|\bcalled\b|\bnamed\b|\bsaying\b|:|\s-)\s*(?P<title>.+)",
    r"(?:add|create|make)\s+(?:a\s+|an\s+|one\s+)?(?:to-?\s?do|task)(?:\s+item)?"
    r"\s*(?:\bto\b|\bcalled\b|\bnamed\b|\bsaying\b|:|\s-)\s*(?P<title>.+)",
    r"(?:to-?\s?do|task)\s*:\s*(?P<title>.+)",
    r"add\s+(?P<title>.+?)\s+as\s+(?:a\s+|an\s+)?(?:new\s+)?(?:to-?\s?do|task)",
)
_BARE_ADD = (r"(?:add|create|make)\s+(?:a\s+|an\s+|one\s+)?(?:new\s+)?(?:to-?\s?do|task)(?:\s+item)?"
             rf"(?:\s+(?:to|on)\s+(?:{_MY})?{_LIST_NAME})?",
             rf"(?:add|put)\s+(?:something|it|this|that)\s+(?:to|on)\s+(?:{_MY})?{_LIST_NAME}")
_WRAPPED = re.compile(r"^(?:a\s+|an\s+)?(?:new\s+)?(?:task|to-?\s?do|item|reminder)\s*(?:\bto\b|\bcalled\b|\bnamed\b|:)\s*",
                      re.IGNORECASE)
_VAGUE = re.compile(
    r"(?:it|this|that|these|those|them|something|stuff|things?|one|the\s+following|(?:a\s+)?(?:new\s+)?"
    r"(?:task|to-?\s?do|item|reminder|note)|(?:two|three|four|five|some|a\s+few|several|a\s+couple\s+of)\s+"
    r"(?:things|items|tasks|to-?\s?dos)\b.*|(?:some\s+)?more(?:\s+(?:items|things|stuff|detail|details|info|information|"
    r"examples|options|points|ideas))?|another(?:\s+(?:one|item|thing|point|example))?)", re.IGNORECASE)
_REMIND = (
    r"(?:remind\s+me\s+(?:to|about)\s+|(?:set|add|create|make)\s+(?:me\s+)?a\s+reminder\s+(?:to\s+|for\s+|about\s+)?|"
    r"remember\s+to\s+|don'?t\s+forget\s+to\s+|do\s+not\s+forget\s+to\s+)(?P<title>.+)",
)
_LISTS = (
    rf"{_SHOW}{_WHICH}{_LIST_NAME}(?:\s+items?)?"
    r"(?P<done>\s+(?:including|with|and)\s+(?:the\s+)?(?:done|completed|finished)(?:\s+ones)?)?",
    rf"what(?:'s|\s+is|\s+are|\s+do\s+i\s+have)\s+(?:(?:still\s+)?(?:(?:left|open|pending)\s+)?(?:on|in)\s+)?"
    rf"(?:my|the)\s+(?:(?:open|current)\s+)?{_LIST_NAME}(?:\s+(?:for\s+)?today)?",
    r"what(?:'s|\s+is)\s+(?:still\s+)?(?:left|open|pending|outstanding)(?:\s+(?:for\s+me|on\s+my\s+plate))?"
    r"(?:\s+(?:today|to\s+do))?",
    r"what\s+(?:do\s+i\s+(?:still\s+)?(?:have|need)(?:\s+left)?\s+to\s+do|have\s+i\s+got\s+to\s+do)"
    r"(?:\s+(?:today|this\s+week|tonight|next))?",
    r"(?:do\s+i\s+have\s+(?:any|anything)|is\s+there\s+anything|anything)\s+(?:(?:left\s+)?to\s+do|to-?\s?dos?|tasks?|"
    r"(?:left\s+)?on\s+(?:my|the)\s+(?:to-?\s?do\s+)?list)(?:\s+today)?",
    rf"(?:{_SHOW})?(?:what(?:'s|\s+is)\s+)?everything\s+(?:that'?s\s+)?(?:on|in)\s+(?:my|the)\s+{_LIST_NAME}",
    rf"{_WHICH}{_LIST_NAME}",
)
_DONE_LISTS = (
    rf"{_SHOW}{_WHICH}(?:completed|done|finished)\s+(?:to-?\s?dos?|tasks?|items?)",
    r"what\s+(?:have\s+i|did\s+i)\s+(?:already\s+)?(?:done|completed?|finish(?:ed)?)(?:\s+(?:today|so\s+far))?",
)
_FROM_LIST = rf"(?:\s+(?:from|on|off|in)\s+(?:{_MY})?{_LIST_NAME})?"
# (pattern, explicit): an explicit form answers "no to-do matches"; the others leave a miss to the agent
_COMPLETE = (
    (rf"(?:tick|check|cross|strike)\s+off\s+(?P<ref>.+?){_FROM_LIST}", True),
    (rf"(?:tick|check|cross|strike)\s+(?P<ref>.+?)\s+off(?:\s+(?:{_MY})?{_LIST_NAME})?", True),
    (rf"mark\s+(?P<ref>.+?)\s+(?:as\s+)?(?:done|complete|completed|finished){_FROM_LIST}", True),
    (rf"(?:complete|finish|close)\s+(?P<ref>.+?)\s+(?:from|on|in)\s+(?:{_MY})?{_LIST_NAME}", True),
    (r"(?:complete|finish|close)\s+(?P<ref>.+?)\s+(?:to-?\s?do|task)(?:\s+item)?", True),
    (rf"(?:complete|finish|close)\s+(?:{_MY})?(?:to-?\s?do|task)\s+(?:(?:called|named|titled|about|for)\s+)?(?P<ref>.+)",
     True),
    (r"(?:complete|finish)\s+(?P<ref>.+)", False),
)
_DELETE_VERB = r"(?:delete|remove|erase|get\s+rid\s+of|scrap)"
_DELETE = (
    (rf"(?:{_DELETE_VERB}|drop|clear)\s+(?P<ref>.+?)\s+(?:from|off)\s+(?:{_MY})?{_LIST_NAME}", True),
    (rf"take\s+(?P<ref>.+?)\s+off\s+(?:{_MY})?{_LIST_NAME}", True),
    (rf"{_DELETE_VERB}\s+(?P<ref>.+?)\s+(?:to-?\s?do|task)(?:\s+item)?", True),
    (rf"{_DELETE_VERB}\s+(?:{_MY})?(?:to-?\s?do|task)(?:\s+item)?\s+(?:(?:called|named|titled|about|for)\s+)?(?P<ref>.+)",
     True),
    (r"(?:delete|remove)\s+(?P<ref>.+)", False),
)
_ALL_OF_IT = (rf"(?:everything|all(?:\s+of\s+(?:them|it))?|them\s+all)"
              rf"(?:\s+(?:on|from|in|off)\s+(?:{_MY})?{_LIST_NAME})?")
_CLEAR_ALL = (rf"(?:clear|empty|wipe|reset)\s+(?:out\s+)?(?:{_MY})?{_LIST_NAME}",
              rf"{_DELETE_VERB}\s+(?:{_MY})?(?:whole\s+|entire\s+)?{_LIST_NAME}",
              rf"{_DELETE_VERB}\s+{_ALL_OF_IT}")
_COMPLETE_ALL = (rf"(?:complete|finish|tick\s+off|check\s+off|cross\s+off)\s+{_ALL_OF_IT}",)
_ID = re.compile(r"(?:(?:to-?\s?do|task|item)\s+)?(?:#\s*|number\s+|no\.?\s*)?(\d{1,18})", re.IGNORECASE)
_EVERY = re.compile(r"(?:all\b.*|everything|them(?:\s+all)?|both(?:\s+.*)?|the\s+lot)", re.IGNORECASE)
_ORDINAL = re.compile(r"(?:the\s+)?(?:first|second|third|fourth|fifth|last|next|top|bottom|other|latest|newest|oldest)",
                      re.IGNORECASE)
ONE_AT_A_TIME = ('I only {verb} one to-do at a time. Nothing was changed. Say which one, for example "{verb} #1" (the '
                 'numbers are in "show my to-dos").')
SAY_WHICH = 'Which one? Nothing was changed. Say its number, for example "{verb} #1" ("show my to-dos" lists them).'
WHAT_TO_ADD = 'What should I add? Nothing was added. Say, for example, "add call the bank to my to-dos".'
NO_REMINDERS = ("I can't send reminders, so nothing was saved. To keep it on your to-do list, say "
                '"add {title} to my to-dos".')


def _ref(raw: str) -> str:
    ref = _unquote(raw)
    ref = re.sub(r"^(?:the|my|a|an|that)\s+", "", ref, flags=re.IGNORECASE)
    ref = re.sub(r"^(?:to-?\s?do|task|item)\s+(?:called|named|titled)\s+", "", ref, flags=re.IGNORECASE)
    ref = re.sub(r"\s+(?:to-?\s?do|task|item|one|entry)$", "", ref, flags=re.IGNORECASE)
    return _unquote(ref)


def _by_reference(action: str, verb: str, raw: str, explicit: bool) -> Command | None:
    capability = f"todos.{action}"
    if len(re.findall(r"#\s*\d+", raw)) > 1:
        return _reply("todos", ONE_AT_A_TIME.format(verb=verb))
    ref = _ref(raw)
    number = _ID.fullmatch(ref)
    if number:
        return Command("todos", action, capability, todo_id=int(number[1]))
    if _EVERY.fullmatch(raw.strip()) or _EVERY.fullmatch(ref) or re.fullmatch(_LIST_NAME, ref, re.IGNORECASE):
        return _reply("todos", ONE_AT_A_TIME.format(verb=verb)) if explicit else None
    if not ref or ref.lower() in ("it", "this", "that", "one") or _ORDINAL.fullmatch(ref):
        return _reply("todos", SAY_WHICH.format(verb=verb)) if explicit else None
    return Command("todos", action, capability, text=ref, explicit=explicit)


def _title(raw: str) -> str:
    return _unquote(_WRAPPED.sub("", _unquote(raw)))


_AND_SHOW = re.compile(
    r"(?P<first>.+?)\s*(?:,\s*)?(?:\band\s+then\b|\band\b|\bthen\b)\s+(?:show|list|read)\s+(?:me\s+)?(?:out\s+)?"
    r"(?:it|them|(?:my|the)\s+(?:open\s+)?(?:to-?\s?dos?(?:\s+list)?|list|tasks?(?:\s+list)?))", re.IGNORECASE)


def _todo_command(core: str) -> Command | None:
    # the one pair taken together: a change to one to-do, then the list
    if found := _AND_SHOW.fullmatch(core):
        first = _todo_command(found["first"].strip())
        if first is not None and first.action in ("add", "complete", "delete"):
            return replace(first, then_list=True)
        return None
    if _match(_DONE_LISTS, core):
        return Command("todos", "done_list", "todos.list")
    if found := _match(_LISTS, core):
        done = bool(found.groupdict().get("done")) or bool(re.search(r"\ball\b", core, re.IGNORECASE))
        return Command("todos", "list", "todos.list", include_done=done)
    if _MORE.search(core):
        return None
    if found := _match(_REMIND, core):
        title = found["title"].strip()
        if re.search(rf"\b(?:to|on)\s+(?:{_MY})?{_LIST_NAME}\b", title, re.IGNORECASE):
            return _todo_command(title)  # "remember to add milk to my list"
        return _reply("todos", NO_REMINDERS.format(title=title))
    if _match(_BARE_ADD, core):
        return _reply("todos", WHAT_TO_ADD)
    if found := _match(_ADD, core):
        title = _title(found["title"])
        if not title or _VAGUE.fullmatch(title):
            return _reply("todos", WHAT_TO_ADD)
        if title.endswith("?"):
            return None
        return Command("todos", "add", "todos.add", text=title)
    if _match(_CLEAR_ALL, core):
        return _reply("todos", ONE_AT_A_TIME.format(verb="delete"))
    if _match(_COMPLETE_ALL, core):
        return _reply("todos", ONE_AT_A_TIME.format(verb="complete"))
    for patterns, action, verb in ((_COMPLETE, "complete", "complete"), (_DELETE, "delete", "delete")):
        for pattern, explicit in patterns:
            found = re.fullmatch(pattern, core, re.IGNORECASE)
            if found:
                if not explicit and re.match(r"(?:(?:the|my)\s+)?(?:note|memory|memories|account|history|chat)\b",
                                             found["ref"], re.IGNORECASE):
                    return None  # not a to-do: the notes step or the agent
                return _by_reference(action, verb, found["ref"], explicit)
    return None


# --- notes ---

_NOTE_VERB = r"(?:save|create|make|write|add|jot|take|record)\s+(?:down\s+)?(?:me\s+)?"
_A_NOTE = r"(?:a\s+|an\s+)?(?:(?:new|quick|short)\s+)?note"
_NAMED = (rf"(?:{_NOTE_VERB})?{_A_NOTE}\s+(?:called|named|titled)\s+(?P<name>[^:\n]+?)"
          r"(?:\s*:\s*|\s+(?:saying|that\s+says|which\s+says|with(?:\s+the\s+(?:text|content))?|containing|reading)"
          r"\s*:?\s+)(?P<content>.+)",)
_UNNAMED = (
    rf"{_NOTE_VERB}{_A_NOTE}\s*(?:(?:saying|that\s+says|that|of)\b\s*:?|:|\s-)\s*(?P<content>.+)",
    r"(?:note|jot|write)\s+(?:(?:this|that)\s+)?down\s*[:,\-]?\s*(?:that\s+)?(?P<content>.+)",
    r"note\s*:\s*(?P<content>.+)",
)
_NOTE_ABOUT = (rf"{_NOTE_VERB}{_A_NOTE}\s+(?:about|on|regarding)\s+(?P<topic>.+)",)
_NOTE_READ = (
    r"(?:read|open|show(?:\s+me)?|display|view|what(?:'s|\s+is)\s+in)\s+(?:(?:my|the)\s+)?(?P<name>.+?)\s+note",
    r"what\s+does\s+(?:(?:my|the)\s+)?(?P<name>.+?)\s+note\s+say",
    r"(?:read|open|show(?:\s+me)?)\s+(?:(?:my|the)\s+)?note\s+(?:about|on)\s+(?P<name>.+)",
)
_NOTE_LIST = (
    r"what\s+notes\s+(?:do\s+i\s+have|have\s+i\s+(?:saved|got))",
    r"(?:show|list|display|see|view)\s+(?:me\s+)?(?:all\s+)?(?:of\s+)?(?:(?:my|the)\s+)?(?:saved\s+)?notes",
    r"do\s+i\s+have\s+any\s+notes",
    r"what(?:'s|\s+is|\s+are)\s+(?:in\s+)?my\s+notes",
)
_NOTE_CHANGE = (r"(?:delete|remove|erase|get\s+rid\s+of|edit|change|update|rename|append\s+to)\s+(?:(?:the|my|a)\s+)?"
                r"(?:.{0,60}?\s+)?notes?(?:\s+.{0,60})?",)
NOTES_ARE_FIXED = "Notes can't be edited or deleted here, so nothing was changed. You can read them or save a new one."
WHAT_SHOULD_IT_SAY = ('What should the note say? Nothing was saved. Say "save a note called {name}: your text".')


def _note_command(core: str, whole: str) -> Command | None:
    """core: the request without its polite words; whole: the same with the end kept, for a note's text."""
    if _match(_NOTE_LIST, core):
        return Command("notes", "list", "notes.list")
    flags = re.IGNORECASE | re.DOTALL
    if found := _match(_NAMED, whole, flags):
        name, content = _unquote(found["name"]), _POLITE_END.sub("", found["content"].strip()).strip()
        if _MORE.search(name):
            return None
        return Command("notes", "save", "notes.save", text=name, content=content) if content else None
    if found := _match(_UNNAMED, whole, flags):
        content = _POLITE_END.sub("", found["content"].strip()).strip()
        if re.match(rf"(?:to|on|in)\s+(?:{_MY})?{_LIST_NAME}\b", content, re.IGNORECASE):
            return None
        return Command("notes", "save", "notes.save", content=content) if content else None
    if found := _match(_NOTE_ABOUT, core):
        topic = _unquote(found["topic"])[:40].strip()
        name = re.sub(r"[^A-Za-z0-9 _-]+", " ", topic).strip() or "Ideas"
        return _reply("notes", WHAT_SHOULD_IT_SAY.format(name=name))
    if "\n" in core:
        return None
    if _match(_NOTE_CHANGE, core):
        return _reply("notes", NOTES_ARE_FIXED)
    if found := _match(_NOTE_READ, core):
        name = _unquote(found["name"])
        if not _MORE.search(name):
            return Command("notes", "read", "notes.read", text=name)
    return None


# --- memory ---

_FIRST = r"(?:i|i'm|i've|i'd|i'll|my|we|we're|our)\b"
_SAVE_FACT = (
    rf"remember\s+(?:this\s*[:,]\s*)?(?P<fact>{_FIRST}.+)",
    r"remember\s*:\s*(?P<fact>.+)",
    rf"(?:keep\s+in\s+mind|memori[sz]e|don'?t\s+forget|do\s+not\s+forget)\s+(?:that\s+|this\s*:\s*)?(?P<fact>{_FIRST}.+)",
    r"(?:add|save|store|put)\s+(?:this\s+)?(?:to|in|into)\s+(?:(?:your|my)\s+)?memory\s*(?:\bthat\b|:)\s*(?P<fact>.+)",
    rf"for\s+future\s+reference\s*[,:]?\s+(?P<fact>{_FIRST}.+)",
)
_STATES = re.compile(
    r"\b(?:is|are|am|was|were|like|likes|love|loves|prefer|prefers|hate|enjoy|have|has|had|live|lives|work|works|take|"
    r"takes|drink|drinks|eat|eats|need|needs|want|wants|can't|cannot|don't|never|always|usually|allergic)\b|"
    r"'(?:m|re|s\s+(?:a|an|the|in|on|at))\b", re.IGNORECASE)
_ALL_FACTS = (
    r"(?:show|list|display|see|view|read|tell)\s+(?:me\s+)?(?:all\s+)?(?:of\s+)?(?:(?:my|your|the)\s+)?(?:saved\s+)?"
    r"memor(?:y|ies)",
    r"what(?:'s|\s+is|\s+are)\s+(?:in\s+)?(?:my|your)\s+(?:saved\s+)?memor(?:y|ies)",
    r"what\s+(?:have\s+you|do\s+you\s+have)\s+(?:saved|remembered|stored)(?:\s+about\s+me)?",
)
_SEARCH = (
    r"(?:search|look\s+(?:in|through)|check)\s+(?:(?:my|your|the)\s+)?memor(?:y|ies)\s+(?:for|about)\s+(?P<query>.+)",
    r"what\s+did\s+i\s+(?:tell\s+you|ask\s+you\s+to\s+remember|say)\s+about\s+(?P<query>.+)",
    r"what\s+do\s+you\s+(?:know|remember)\s+about\s+(?P<query>my\s+.+)",
    r"do\s+you\s+remember\s+(?:what\s+)?(?P<query>my\s+.+)",
    r"remember\s+(?P<query>my\s+.+)",  # "can you remember my sister's name?": asked, not told
)


def _fact_command(whole: str) -> Command | None:
    from personal_agent.chat import parse_remember_that  # the strict form, once the polite words are gone

    said = _POLITE_END.sub("", whole.rstrip()).strip()
    fact = parse_remember_that(said)
    if fact is None and (found := _match(_SAVE_FACT, said)):
        fact = found["fact"].strip().rstrip(".!").strip()
        if not _STATES.search(fact) or _MORE.search(fact):
            return None  # "can you remember my sister's name?" asks for it; a second action is the agent's
    if fact is None or "\n" in fact or fact.endswith("?"):
        return None
    return Command("memory_save", "save", "memory.remember", text=fact)


def _recall_command(core: str) -> Command | None:
    if _match(_ALL_FACTS, core):
        return Command("memory", "all", "memory.answer")
    if found := _match(_SEARCH, core):
        query = found["query"].strip()
        if _MORE.search(query) or re.search(r"\b(?:to-?\s?dos?|tasks?|list|notes?)\b", query, re.IGNORECASE):
            return None
        return Command("memory", "search", "memory.answer", text=query)
    if is_memory_question(core) and not asks_for_everything(core):  # "which seat do I like on the train?"
        return Command("memory", "question", "memory.answer", text=core, explicit=False)
    return None


def parse(request: str) -> Command | None:
    """The one everyday command in a message the person typed, else None (the usual routes and the agent decide).
    Never cached: a process-wide cache would hold people's messages (test_no_cache_holds_a_persons_data)."""
    text = _clean(request)
    # No command has a long gap in it, and the patterns below take time that grows with the square or cube of a run of
    # spaces: "add" and 4,000 spaces held a worker for 7 minutes (2026-11-30). Checked before any of them runs.
    if not text or _LONG_GAP.search(text):
        return None
    whole = _LEAD.sub("", text, count=1).strip()
    if _ASKS_POLITELY.match(text):  # "can you jot ... bring a hat?": the question mark is only manners
        whole = whole.rstrip("?").rstrip()
    # only a short message can be a command; a long one (a note's text) has no polite words worth stripping
    core = (_TAIL.sub("", whole) if len(text) <= MAX_REQUEST_CHARS else whole).strip()
    if not core:
        return None
    if "\n" in text:  # only a note's text may run over lines
        note = _note_command(core, whole)
        return note if note is not None and note.action == "save" else None
    if len(text) <= MAX_REQUEST_CHARS:
        fact = _fact_command(whole)
        if fact is not None:
            return fact
        todo = _todo_command(core)
        if todo is not None:
            return todo
    note = _note_command(core, whole)
    if note is not None:
        return note
    return _recall_command(core) if len(text) <= MAX_REQUEST_CHARS else None


# --- carrying it out ---

_STOP = frozenset({"the", "a", "an", "my", "to", "of", "for", "and", "on", "in", "some", "that", "this"})


def _same(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def _words(text: str) -> frozenset[str]:
    words = (w for w in _same(text).split() if w not in _STOP)
    return frozenset(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words)


def _matching(ref: str, todos: list) -> tuple[list, bool]:
    """The to-dos a name in words means, and whether it is exactly their title."""
    exact = [t for t in todos if _same(t.title) == _same(ref)]
    if exact:
        return exact, True
    wanted = _words(ref)
    return ([t for t in todos if wanted and wanted <= _words(t.title)], False)


def _listed(todos, store_empty: str, heading: str) -> str:
    if not todos:
        return store_empty
    return f"{heading}\n{bullet_lines(chr(10).join(t.line() for t in todos))}"


def _add(command: Command, todos) -> str:
    from personal_agent.tools import AddTodoTool  # CrewAI: load only when used

    done: list[ActionResult] = []
    answer = AddTodoTool(store=todos, actions=done)._run(title=command.text)
    if done and done[0].saved and not any(_same(t.title) == _same(done[0].title) for t in todos.list()):
        return UNCONFIRMED
    return answer


def _act(command: Command, todos, confirm: Callable[[str], bool]) -> str | None:
    """Complete or delete one to-do named by number or by words."""
    from personal_agent.tools import CompleteTodoTool, DeleteTodoTool

    deleting = command.action == "delete"
    verb = "delete" if deleting else "complete"
    exact = True
    if command.todo_id is not None:
        try:
            todo = todos.get(command.todo_id)
        except TodoError as exc:
            return f"{exc} Nothing was changed."
    else:
        everything, found, exact = _find(command, todos)
        if _leaves_it(command, found, exact):
            return None
        if len(found) > 1:
            lines = bullet_lines("\n".join(t.line() for t in found))
            return (f'More than one to-do matches "{command.text}". Nothing was changed.\n{lines}\n\n'
                    f'Say which one, for example "{verb} #{found[0].id}".')
        if not found:
            finished, _ = _matching(command.text, [t for t in everything if t.done])
            if finished and not deleting:
                return f"{finished[-1].line()} is already done. Nothing was changed."
            return (f'No {"" if deleting else "open "}to-do matches "{command.text}". Nothing was changed.\n\n'
                    + _listed(todos.list(), "You have no open to-dos.", "Your open to-dos:"))
        todo = found[0]
    if deleting:
        # the tool asks first, and deletes only on yes
        answer = DeleteTodoTool(store=todos, confirm=confirm)._run(todo_id=todo.id)
        if answer.startswith("Deleted") and any(t.id == todo.id for t in todos.list(include_done=True)):
            return UNCONFIRMED
        return answer
    if todo.done:
        return f"{todo.line()} is already done. Nothing was changed."
    if not exact and not confirm(f"Mark to-do {todo.line()} as done?"):
        return f"Nothing was changed. {todo.line()} is still open."
    answer = CompleteTodoTool(store=todos)._run(todo_id=todo.id)
    if answer.startswith("Completed") and not todos.get(todo.id).done:
        return UNCONFIRMED
    return answer


def _find(command: Command, todos) -> tuple[list, list, bool]:
    """(every to-do, those the command's words mean, whether that is an exact title) for a complete or delete."""
    everything = todos.list(include_done=True)
    pool = everything if command.action == "delete" else [t for t in everything if not t.done]
    found, exact = _matching(command.text, pool)
    return everything, found, exact


def _leaves_it(command: Command, found: list, exact: bool) -> bool:
    """"finish the report for me" is not about a stored to-do unless it is one's exact title: the agent answers. A bare
    delete of one partial match is taken, because the delete asks first, naming the whole to-do."""
    return not command.explicit and not (found and (exact or command.action == "delete" and len(found) == 1))


def _note_name(content: str, taken: set[str]) -> str:
    """A short name from a note's first words, not one already in use (notes are never overwritten)."""
    words = re.sub(r"[^A-Za-z0-9 _-]+", " ", content).split()[:5]
    base = " ".join(words)[:40].strip(" _-")
    if not base or not NAME_PATTERN.fullmatch(base):
        base = "Note"
    name, number = base, 2
    while True:
        try:
            if note_filename(name)[:-3] not in taken:
                return name
        except NoteError:  # a reserved name, say
            base = "Note"
        name, number = f"{base} {number}", number + 1


def _notes(command: Command, notes) -> str | None:
    from personal_agent.tools import CreateNoteTool

    if command.action == "list":
        names = notes.list()
        return f"Your notes:\n{bullet_lines(chr(10).join(names))}" if names else "There are no notes yet."
    if command.action == "save":
        name = command.text or _note_name(command.content, set(notes.list()))
        done: list[ActionResult] = []
        answer = CreateNoteTool(store=notes, actions=done)._run(name=name, content=command.content)
        if done and done[0].saved:
            if done[0].alias not in notes.list():
                return UNCONFIRMED
        elif "already exists" in answer and "same text" not in answer:
            answer += " Notes are never overwritten, so the existing note is unchanged."
        return answer
    names = notes.list()
    wanted = _words(command.text.replace("-", " "))
    found = [n for n in names if _same(n.replace("-", " ")) == _same(command.text.replace("-", " "))] or \
        [n for n in names if wanted and wanted <= _words(n.replace("-", " "))]
    if len(found) == 1:
        try:
            return f"Note '{found[0]}':\n\n{notes.read(found[0])}"
        except NoteError as exc:
            return f"Error: {exc}"
    listed = bullet_lines("\n".join(found or names))
    if found:
        return f'More than one note matches "{command.text}". Say which one:\n{listed}'
    return f'No note matches "{command.text}".' + (f" Your notes:\n{listed}" if names else " There are no notes yet.")


def _answering(command: Command, service) -> list:
    """The saved facts that answer a question about the person: those sharing at least two of its words."""
    asked = _words(" ".join(search_tokens(command.text)))
    return [f for f in service.list(limit=200) if len(asked & _words(" ".join(search_tokens(f.content)))) >= 2]


def _memory(command: Command, service) -> str | None:
    if service is None:
        return None if command.action == "question" else NO_MEMORY
    if command.action == "save":
        outcome = service.remember(command.text, "general", source="user asked to remember")
        if outcome.fact is None:
            return outcome.message  # refused: its own words say why
        if not any(f.id == outcome.fact.id for f in service.list(limit=200)):
            return UNCONFIRMED
        return outcome.message
    if command.action == "all":
        facts = service.list(limit=10)
        if not facts:
            return 'I haven\'t saved any facts about you yet. Say "remember that ..." to save one.'
        return "Here is what you've asked me to remember:\n" + "\n".join(f"- {f.content}" for f in facts)
    if command.action == "question":  # answered from a saved fact sharing two words, plurals aside, else the agent
        facts = _answering(command, service)
        return compose_answer(command.text, facts) if facts else None
    wanted = set(search_tokens(command.text)) - {"my"}
    facts = [f for f in service.search(command.text, 5) if wanted & set(search_tokens(f.content))]
    if not facts:
        return 'I haven\'t saved anything about that. To save it, say "remember that ..." with the fact.'
    return "Here is what I have saved that matches:\n" + "\n".join(f"- {f.content}" for f in facts)


def run(command: Command, *, todos, notes, memory, confirm: Callable[[str], bool]) -> str | None:
    """Carry out one command on this person's own stores. None: it turned out to be the agent's job after all."""
    if command.action == "reply":
        return command.text
    if command.area in ("memory", "memory_save"):
        return _memory(command, memory)
    if command.area == "notes":
        return _notes(command, notes)
    if command.then_list:
        answer = run(replace(command, then_list=False), todos=todos, notes=notes, memory=memory, confirm=confirm)
        if answer is None:
            return None
        return answer + "\n\n" + _listed(todos.list(), "You have no open to-dos.", "Your open to-dos:")
    if command.action == "add":
        return _add(command, todos)
    if command.action == "list":
        everything = todos.list(include_done=command.include_done)
        return _listed(everything, "There are no to-dos." if command.include_done else "You have no open to-dos.",
                       "Your to-dos:" if command.include_done else "Your open to-dos:")
    if command.action == "done_list":
        return _listed([t for t in todos.list(include_done=True) if t.done], "No to-dos have been completed yet.",
                       "Completed to-dos:")
    return _act(command, todos, confirm)


def takes(command: Command, *, todos, memory) -> bool:
    """Whether run() will answer this command here, or leave it to the usual routes. Reads only: asked before a message
    is given a model slot, so a command that code answers takes none (demo/session.py)."""
    if command.action == "question":
        return memory is not None and bool(_answering(command, memory))
    if command.action in ("complete", "delete") and command.todo_id is None and not command.explicit:
        _everything, found, exact = _find(command, todos)
        return not _leaves_it(command, found, exact)
    return True


__all__ = ["Command", "NOTES_ARE_FIXED", "UNCONFIRMED", "parse", "run", "takes"]
