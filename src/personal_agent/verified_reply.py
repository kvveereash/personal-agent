"""On the local model, a reply about the person's data is written from what actually happened, not from the model's
account of it (chat.ChatSession.verify_changes; the hosted app turns it on for a local model).

A small model can say it did something without calling the tool, and no list of phrasings catches every way of saying it
(2026-11-27: "of course, tidying the desk is on my list right now", nothing saved). So after an agent turn, code compares
the to-dos, notes and saved memories before and after:

- anything changed: the reply says exactly what changed (and anything a tool refused or left unchanged);
- a change was asked for and nothing changed: "Nothing was changed", with what the tools themselves answered, or how to
  say it so that code does it directly;
- a list was asked for and the model never read it: the list is written from the store;
- otherwise (a question the model answered, or a list it did read): None, and the model's answer is checked as before.

The model's words are kept only in the last case. Nothing here calls a model."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from personal_agent.action_claims import ACTION_REJECTED, ActionResult
from personal_agent.failures import DataSnapshot, completed_actions

_DATA = r"(?:to-?dos?|to-?do\s+list|tasks?|checklist|shopping\s+list|my\s+list|notes?|memor(?:y|ies))"
_CHANGE = re.compile(
    r"\b(?:add|put|append|save|include)\b.{0,100}?\b(?:to|on|onto|in|as)\s+(?:my\s+|the\s+|a\s+|your\s+)?(?:new\s+)?"
    + _DATA + r"\b"
    r"|\b(?:add|create|save|write|make|take|jot)\s+(?:down\s+)?(?:a\s+|an\s+|me\s+a\s+)?(?:new\s+)?"
    r"(?:to-?do|task|note|reminder)\b"
    r"|\b(?:note|write|jot)\s+(?:that|this|it)\s+down\b"
    r"|\bremember\s+(?:that|this|my|to|i)\b|\bmemori[sz]e\b|\bkeep\s+in\s+mind\b"
    r"|\b(?:forget|delete|remove|erase|clear|update|change|edit|complete|finish|cancel|drop|get\s+rid\s+of)\b"
    r".{0,80}?(?:\b" + _DATA + r"\b|#\s*\d)"
    r"|\btake\b.{0,60}?\boff\b.{0,30}?\b" + _DATA + r"\b"
    r"|\bforget\s+(?:that\s+i|about\s+my)\b"
    r"|\b(?:tick|check|cross)\b(?:.{0,60}?\s)?off\b"
    r"|\bmark\b.{0,80}?\b(?:done|complete|completed|finished)\b",
    re.IGNORECASE | re.DOTALL)
# "that task can be removed": asked of the stored data only when the request also names it
_PASSIVE = re.compile(
    r"\b(?:can|could|should|may|must|needs?\s+to|has\s+to|have\s+to)\s+(?:now\s+)?be\s+(?:removed|deleted|cleared|"
    r"completed|finished|ticked\s+off|crossed\s+off|checked\s+off|marked|added|saved|updated|changed|forgotten)\b",
    re.IGNORECASE)
_NAMES_DATA = re.compile(r"\b" + _DATA + r"\b|#\s*\d", re.IGNORECASE)
# a request that only asks how, or says not to, asks for no change
_ONLY_ASKING = re.compile(r"^\s*(?:how|why|when(?!\s+you\s+(?:get|have|can)\b)|where|what|which|"
                          r"can\s+you\s+explain|could\s+you\s+explain)\b", re.IGNORECASE)
_HOW = re.compile(r"^\s*(?:how|why|can\s+you\s+explain|could\s+you\s+explain|explain)\b", re.IGNORECASE)
_NOT_TO = re.compile(r"\b(?:don'?t|do\s+not|without|never)\s+(?:\w+\s+){0,2}"
                     r"(?:add|adding|save|saving|delete|deleting|remove|change|update|remember|forget|complete)",
                     re.IGNORECASE)
# "list" counts only as the verb ("list my notes"), not in "to-do list", "shopping list" or "my list"
_SEE = re.compile(
    r"\b(?:show|(?<!to-do\s)(?<!todo\s)(?<!shopping\s)(?<!my\s)list|read|display|see|tell\s+me|what(?:'s|\s+is|\s+are))"
    r"\b[^.?!\n]{0,60}?\b(?:my|our)\b[^.?!\n]{0,30}?"
    r"\b(?P<kind>to-?dos?|tasks?|list|notes?|memor(?:y|ies))\b"
    r"|\bwhat\s+do\s+you\s+(?P<memory>remember|know)\s+about\s+me\b",
    re.IGNORECASE)

READ_TOOLS = {"todo": ("list_todos",), "note": ("list_notes", "read_note"), "memory": ("list_memories", "search_memory")}
# phrasings code carries out itself (todo_commands, note_commands, parse_remember_that), so no model is relied on
_HOW_TO = {"add": '"add call the bank to my to-dos"', "delete": '"delete #3" (the numbers are in "show my to-dos")',
           "complete": '"complete #3" (the numbers are in "show my to-dos")',
           "note": '"save a note called Trip ideas: pack the charger"', "remember": '"remember that I like green tea"',
           "memory": 'with the memory\'s number, as "what do you remember about me?" lists it'}
NOTHING_CHANGED = "Nothing was changed."
NOT_DONE = ('Nothing was changed: the model didn\'t carry that out. Please try again, or say it plainly, for example '
            "{example}.")
UNCHECKED = ("I couldn't check what changed, so I can't confirm it. Please look at your to-dos, notes and memories "
             "before trying again.")


def asks_to_change(request: str) -> bool:
    text = request or ""
    asked = _CHANGE.search(text) or (_PASSIVE.search(text) and _NAMES_DATA.search(text))
    return bool(asked) and not _ONLY_ASKING.match(text) and not _NOT_TO.search(text)


def asks_to_see(request: str) -> tuple[str, ...]:
    """The kinds of data ("todo", "note", "memory") the request asks to see, in the order asked."""
    if _HOW.match(request or ""):
        return ()
    kinds = []
    for match in _SEE.finditer(request or ""):
        word = (match.group("kind") or "").lower()
        kind = "memory" if match.group("memory") or word.startswith("memor") else \
            "note" if word.startswith("note") else "todo"
        if kind not in kinds:
            kinds.append(kind)
    return tuple(kinds)


def _example(request: str) -> str:
    """How to say it so that code does it (or, for changing a memory, how to try again)."""
    text = (request or "").lower()
    about_todos = re.search(r"to-?dos?|\btasks?\b|\blist\b", text)
    if re.search(r"\bnotes?\b", text) and not about_todos:
        return _HOW_TO["note"]
    if re.search(r"\b(?:remember|memor\w*|forget)", text) and not about_todos:
        return _HOW_TO["memory" if re.search(r"\b(?:forget|delete|remove|update|change)", text) else "remember"]
    if re.search(r"\b(?:delete|remove|get\s+rid)", text):
        return _HOW_TO["delete"]
    if re.search(r"\b(?:complete|finish|tick|cross|check\s+off|mark|done)", text):
        return _HOW_TO["complete"]
    return _HOW_TO["add"]


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?", ")")) else text + "."


def _only_a_question(answer: str) -> bool:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", (answer or "").strip()) if s.strip()]
    return bool(sentences) and all(s.rstrip().endswith("?") for s in sentences)


def compose(request: str, answer: str, before: DataSnapshot | None, after: DataSnapshot | None,
            outcomes: Sequence[ActionResult], tool_unchanged: Sequence[str], tools_run: Sequence[str],
            listing: Callable[[str], str]) -> str | None:
    """The reply written from the stores and the tools' own results, or None to keep the model's answer.
    listing(kind): the current "todo", "note" or "memory" list, written by code."""
    wants_change, wants_see = asks_to_change(request), asks_to_see(request)
    if before is None or after is None:  # the stores can't be read: nothing may be claimed either way
        return UNCHECKED if wants_change or outcomes or tool_unchanged else None
    changed = completed_actions(before, after)
    refused = list(dict.fromkeys(r.rejected for r in outcomes if r.rejected))
    unchanged = list(dict.fromkeys(tool_unchanged))
    parts: list[str] = []
    if changed:
        parts.append("Done: " + "; ".join(changed) + ".")
    if unchanged:
        parts.extend(_sentence(u) for u in unchanged)
    if refused and not changed:
        parts.append(ACTION_REJECTED.format(reasons="; ".join(refused), example=_example(request)))
    if not changed and wants_change and not unchanged and not refused:
        if _only_a_question(answer):  # asking which one, say: kept, and nothing has happened yet
            parts.append(f"{answer.strip()}\n\n{NOTHING_CHANGED}")
        else:
            parts.append(NOT_DONE.format(example=_example(request)))
    if wants_see:
        read = set(tools_run)
        missing = [k for k in wants_see if not parts and not read.intersection(READ_TOOLS[k])]
        # after a change, or beside one, the list is always written from the store; else only when never read
        for kind in (wants_see if parts else missing):
            parts.append(listing(kind))
    return "\n\n".join(parts) if parts else None


__all__ = ["NOTHING_CHANGED", "NOT_DONE", "READ_TOOLS", "UNCHECKED", "asks_to_change", "asks_to_see", "compose"]
