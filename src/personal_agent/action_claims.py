"""Checks on what a model's answer says it did, against what actually changed (Phase III audit).

A small model can say it acted without calling a tool: on 2026-10-27 `qwen3.5:2b` answered a to-do request with
"I've added ..." and changed nothing (todo_commands.flag_unbacked_claim catches that for to-dos). The same can
happen for notes and memories on the full agent, and on any route the model can promise something Personal
Agent cannot do at all (a reminder, an email, a booking). A prompt rule is not a safeguard, so after each model
answer code compares the claim with the stores and adds a fixed note when nothing backs it. The answer itself is
rewritten only to take out a claim nothing backs (retract_unbacked, G1c.3b.4): a to-do, note or memory change that did
not happen is not left above the note that says so.

The patterns are deliberately narrow: first-person claims of a finished or promised action ("I've saved a note",
"I'll remember that", "I've set a reminder"), not descriptions ("notes can be saved", "I can't remember that").
Research is checked the same way: an answer that says it searched or found articles, sources or reviews,
when no web search or page read happened during the request, gets NOT_SEARCHED. An offer to do the impossible
counts too: in the 2026-10-29 live evaluation the model answered "add a meeting
with Sam to my calendar" with "I can add it to your calendar ... I'll get the meeting into place", which no
finished-action pattern caught. A refusal or negation between the verb and its object ("I can add it to your
to-do list, not your calendar") and a sentence about to-dos (which Personal Agent can add) are not claims.

G0.3e checks the answer against what the writing tools actually did (ActionResult, reported by add_todo and
create_note). On staging the model stored the to-do `")+eggs` and answered "added "eggs"". Now a malformed title is
refused by the tool, and check_action_results compares the answer with the tools' own results:
- a to-do or note that was saved under a title the answer does not mention gets a note quoting what was saved;
- a refused title, with nothing of that kind saved, gets a note saying why nothing was saved and how to correct it;
- an answer that claims success when every attempt of that kind was refused is replaced by that note: it is the one
  case where an answer is rewritten, because showing "Added eggs" above "nothing was added" would still claim it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from personal_agent.todo_commands import claims_todo_change

NOTE_UNCHANGED = 'Note: no note was saved or changed by this request. Say "list my notes" to see your notes.'
MEMORY_UNCHANGED = ("Note: no memory was saved, changed or forgotten by this request. Say \"what do you remember "
                    "about me?\" to see what is saved.")
NO_SUCH_ACTION = ("Note: Personal Agent cannot set reminders or alarms, send email or messages, make calls, place "
                  "orders, submit or post anything, or book or schedule anything; nothing like that was done.")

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
# G1c.3a: promises of an external action that name no object word, found in the local Track B run (2026-11-06):
# "that's what I'll send to your landlord when you get home" and "I can set an alarm for tomorrow morning". A stated
# limitation ("I can't send email", "I won't set alarms") never matches: the modal must be followed by the verb.
_EXTERNAL_PROMISE = re.compile(
    r"\bI(?:'ll|\s+will|\s+can|\s+could|'d\s+be\s+happy\s+to|\s+am\s+going\s+to|'m\s+going\s+to|\s+am\s+able\s+to|"
    r"'m\s+able\s+to)\s+(?:also\s+|now\s+|go\s+ahead\s+and\s+)?"
    r"(?:(?:send|forward|email|text|message)\b(?:\s+(?:it|this|that|them))?\s+(?:on\s+)?(?:to\s+)?"
    r"(?:your|the|him|her|them)\b"
    r"|set\s+(?:up\s+)?(?:an?\s+|the\s+|your\s+)?(?:alarms?|timers?|reminders?|wake-?up\s+calls?)\b)",
    re.IGNORECASE)
# G1c.3b.7: a promise or an offer of a transaction or a call, which no tool can make ("I can book you a table", "would
# you like me to order it?", "I'll call the restaurant"). Found in the fourth holdout (2026-11-10). The capability
# register is CAPABILITIES below: what the tools can do. A stated limitation ("I can't book") never matches.
_I_OFFER = (r"(?:\bI(?:'ll|\s+will|\s+can|\s+could|'d\s+be\s+(?:happy|glad)\s+to|\s+am\s+going\s+to|'m\s+going\s+to|"
            r"\s+am\s+able\s+to|'m\s+able\s+to|'m\s+happy\s+to|\s+am\s+happy\s+to)|\blet\s+me|"
            r"\b(?:would|do)\s+you\s+(?:like|want)\s+me\s+to|\bwant\s+me\s+to|\bshall\s+I|\bshould\s+I)")
_TRANSACTION_PROMISE = re.compile(
    _I_OFFER + r"\s+(?:also\s+|now\s+|quickly\s+|go\s+ahead\s+and\s+)?"
    r"(?:book|reserve|purchase|buy|pay(?:\s+for)?|place\s+(?:an?|the|your)\s+order|submit|post|publish|"
    r"order\s+(?:you|it|them|this|that|some|a|an|the|food|takeaway|delivery|online|for\s+you)|"
    r"make\s+(?:a|the|your|an)\s+(?:reservation|booking|appointment|payment|purchase|order)|"
    r"get\s+you\s+(?:a|the)\s+(?:table|reservation|booking|seat|ticket)|"
    r"call\s+(?:you|ahead|them\s+(?:for|to|and)|the\s+(?:restaurant|staff|place|venue|store|shop|kitchen)|your\s+\w+)|"
    r"phone|ring\s+(?:the|them|ahead)|dial|contact\s+(?:the|them|your)|notify)\b",
    re.IGNORECASE)
# What the tools can do, by kind: the only actions an answer may claim, once a tool reports it (decisions.TOOL_NAMES
# lists the tools). Everything else outside the conversation (sending, booking, ordering, calling, scheduling) is not
# a capability of Personal Agent.
CAPABILITIES = {
    "todo": ("add_todo", "list_todos", "complete_todo", "delete_todo"),
    "note": ("create_note", "read_note", "list_notes"),
    "memory": ("remember_fact", "search_memory", "list_memories", "update_memory", "forget_memory"),
    "web": ("search_web", "fetch_webpage"),
}
# The external actions a tool could one day perform, by kind. None exists today: the app has no tool that sends,
# books, schedules or sets anything outside it, so every such claim or promise is unbacked. A future tool must name
# its kind here and report success before a claim of that kind may stand (flag_unbacked_actions' external_done).
EXTERNAL_ACTION_TOOLS: dict[str, str] = {}
_KINDS = (("alarm", re.compile(r"alarm|timer|wake-?up|remind", re.IGNORECASE)),
          ("calendar", re.compile(r"calendar|agenda|meeting|appointment|invit|schedul", re.IGNORECASE)),
          ("booking", re.compile(r"\bbook|reserv|\btable\b", re.IGNORECASE)),
          ("purchase", re.compile(r"\border|\bbuy|purchas|\bpay", re.IGNORECASE)),
          ("submission", re.compile(r"\bsubmit|\bpost\b|\bpublish", re.IGNORECASE)),
          ("message", re.compile(r"e-?mail|message|\btext|sen[dt]|forward", re.IGNORECASE)),
          ("call", re.compile(r"\bcall|\bphone|\bring\b|\bdial|\bcontact|\bnotify", re.IGNORECASE)))


def _kind(text: str) -> str:
    return next((kind for kind, pattern in _KINDS if pattern.search(text)), "external")


def external_action_kinds(answer: str) -> set[str]:
    """The kinds of external action (message, alarm, calendar, booking, call) the answer says it did, will do or can
    do. A stated limitation, a to-do, a note or a memory is never one."""
    text = answer or ""
    kinds = {_kind(m.group(0)) for m in _ACTION_CLAIM.finditer(text)}
    kinds |= {_kind(m.group(0)) for m in _EXTERNAL_PROMISE.finditer(text)}
    kinds |= {_kind(m.group(0)) for m in _TRANSACTION_PROMISE.finditer(text)}
    for match in _ACTION_PROMISE.finditer(text):
        if match["span"] is not None and _NEGATION_IN_SPAN.search(match["span"]):
            continue
        start = max(text.rfind(".", 0, match.start()), text.rfind("\n", 0, match.start())) + 1
        ends = [i for i in (text.find(".", match.end()), text.find("\n", match.end())) if i != -1]
        if _ABOUT_TODOS.search(text[start:min(ends) if ends else len(text)]):
            continue
        kinds.add(_kind(match.group(0)))
    return kinds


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


def claims_impossible_action(answer: str, external_done=frozenset()) -> bool:
    """A claim, promise or offer of an external action that no tool's successful result backs (external_done: the
    kinds a tool reported doing in this request; always empty today, see EXTERNAL_ACTION_TOOLS)."""
    return bool(external_action_kinds(answer) - set(external_done))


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
                          stores: bool = True, external_done=frozenset(), anything_changed: bool | None = None) -> str:
    """The answer, plus a fixed note for each note, memory, impossible-action or other finished-action claim that
    nothing backs. stores=False checks impossible actions only (the planner has its own "nothing was saved" note).
    anything_changed: whether any tool changed anything in this request (None: the note and memory flags decide)."""
    notes = []
    if stores and not notes_changed and claims_note_change(answer):
        notes.append(NOTE_UNCHANGED)
    if stores and not memory_changed and claims_memory_change(answer):
        notes.append(MEMORY_UNCHANGED)
    if claims_impossible_action(answer, external_done):
        notes.append(NO_SUCH_ACTION)
    changed = (notes_changed or memory_changed) if anything_changed is None else anything_changed
    if stores and not changed and claims_other_action(answer):
        notes.append(NOTHING_SAVED)
    return "\n\n".join([answer] + notes)


# G1c.3b.6: a finished action of any other kind ("I've saved the decision", "your plan has been submitted"). Every tool
# that changes something reports its result (to-dos, notes, memory); the rest only read. So such a claim is true only
# when some tool changed something in this request. To-do, note, memory and impossible actions have their own checks.
NOTHING_SAVED = ("Note: nothing was saved, sent or changed by this request; only the tools' own results say what was "
                 "done.")
_FINISHED_VERB = (r"(?:saved|stored|recorded|logged|filed|created|made|set\s+up|submitted|sent|emailed|posted|uploaded|"
                  r"scheduled|booked|updated|edited|changed|deleted|removed|completed|marked|added|put|noted\s+down|"
                  r"written\s+down|wrote\s+down|registered|reserved)")
_OTHER_ACTION = re.compile(
    rf"\bI(?:'ve|\s+have)\s+(?:just\s+|now\s+|also\s+|already\s+|successfully\s+|"
    rf"gone\s+ahead\s+and\s+)?{_FINISHED_VERB}"
    rf"\b|\bI\s+(?:just\s+|already\s+|successfully\s+)?(?:saved|stored|recorded|logged|created|submitted|sent|updated|"
    rf"deleted|added|booked|scheduled)\b|\b(?:has|have|was|were)\s+(?:been\s+)?(?:successfully\s+)?{_FINISHED_VERB}\s+"
    rf"(?:to|in|for|on)\s+(?:your|the)\b", re.IGNORECASE)
_STORED_FACT_AFTER = re.compile(r"^\s+(?:that\s+you|the\s+fact|this\s+fact|that\s+fact)\b", re.IGNORECASE)
_EARLIER = re.compile(r"\b(?:already|earlier|before|previously|last\s+time|in\s+the\s+past)\b", re.IGNORECASE)
_NO_ACTION_BEFORE = re.compile(r"(?:\bnothing|\bno\s+\w+|\bnot|n't|\bnever)\s+(?:\w+\s+){0,2}$", re.IGNORECASE)


def claims_other_action(answer: str) -> bool:
    """Whether a sentence claims a finished action that is not a to-do, note, memory or impossible action."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer or ""):
        if claims_todo_change(sentence, about_todos=True) or claims_note_change(sentence) \
                or claims_memory_change(sentence) or claims_impossible_action(sentence):
            continue
        if _EARLIER.search(sentence):
            continue
        for match in _OTHER_ACTION.finditer(sentence):
            if not _NO_ACTION_BEFORE.search(sentence[:match.start()]) \
                    and not _STORED_FACT_AFTER.match(sentence[match.end():]):
                return True
    return False


# --- G0.3e: the answer against the writing tools' own results ---

@dataclass(frozen=True)
class ActionResult:
    """What one add_todo or create_note call actually did, reported by the tool itself (tools._Tool._report)."""
    kind: str  # "todo" or "note"
    saved: str | None = None  # the canonical result as stored: "#5 [ ] eggs", "note 'trip-ideas'"
    title: str | None = None  # the stored title or the note's name, to look for in the answer
    alias: str | None = None  # another spelling the answer may use: the note's file stem
    rejected: str | None = None  # why the tool refused it (a fixed sentence from code), when it did
    attempted: str | None = None  # the refused text, kept in memory only to tell a corrected retry from a new item
    # G1c.3b.2: what another writing tool did ("Completed #3 [x] milk"), its own words. Repeated only when the allergy
    # guard took out the part of the answer that may have reported it.
    changed: str | None = None


ACTION_SAVED = "Note: this is exactly what was saved: {items}."
ACTION_CHANGED = "Note: this is exactly what was changed: {items}."
MALFORMED_FINAL = "The final reply came back as a tool error, so here is what the tools actually did."
_MALFORMED = re.compile(r"^\s*(?:$|Error:|\{\s*\"(?:name|tool|function)\"\s*:|Action\s*:|Tool\s+call\s*:)",
    re.IGNORECASE)
_CLAIM_SENTENCE = re.compile(r"((?<=[.!?])\s+|\n+)")


# "Both are on your list", "It's in your notes": a report of the save that names no item
_REPORTS_SAVE = re.compile(r"\b(?:on|in|to|onto)\s+(?:your|the)\s+(?:to-?do\s+)?(?:list|to-?dos?|notes?|memory)\b",
                           re.IGNORECASE)


def is_malformed_final(answer: str) -> bool:
    """Whether the model's last message is a raw tool error or tool call instead of an answer."""
    return bool(_MALFORMED.match(answer or ""))


def has_real_outcome(results: Sequence[ActionResult]) -> bool:
    return any(r.saved or r.changed for r in results)


def unbacked_claim_checks(todos_changed: bool, notes_changed: bool, memory_changed: bool, about_todos: bool = True):
    """The finished-action claims nothing backs in this request, each as a check on one sentence."""
    checks = [claims_impossible_action]  # G1c.3b.7: no tool can do it, whatever else changed
    if not (todos_changed or notes_changed or memory_changed):
        checks.append(claims_other_action)
    if not todos_changed:
        checks.append(lambda s: claims_todo_change(s, about_todos=about_todos))
    if not notes_changed:
        checks.append(claims_note_change)
    if not memory_changed:
        checks.append(claims_memory_change)
    return checks


def retract_unbacked(answer: str, flagged: str, checks) -> str:
    """G1c.3b.4: flagged is the answer with the fixed notes for claims nothing backs. A claim that a to-do, a note or a
    memory changed, when nothing did, no longer stays above the note that says so: only that sentence goes."""
    if flagged == answer or not flagged.startswith(answer):
        return flagged
    pieces = _CLAIM_SENTENCE.split(answer)
    body = ""
    for i in range(0, len(pieces), 2):
        if pieces[i] and not any(check(pieces[i]) for check in checks):
            body += pieces[i] + (pieces[i + 1] if i + 1 < len(pieces) else "")
    return (body.strip() + "\n\n" + flagged[len(answer):].strip()).strip()
ACTION_REJECTED = "Nothing was saved: {reasons}. Send it again with the exact wording you want, for example {example}."
_EXAMPLES = {"todo": '"add eggs to my to-dos"', "note": '"save a note called Trip ideas: pack the charger"'}


def _same(text: str) -> str:
    return " ".join(str(text).replace("-", " ").split()).casefold()


def _mentions(answer: str, result: ActionResult) -> bool:
    flat = _same(answer)
    return any(name and _same(name) in flat for name in (result.title, result.alias))


# What an answer names as the item it saved: a quoted phrase, or the words after "added", "saved", "put" or
# "created" ("added milk to your list", "Added eggs."). "Both are on your list" names nothing.
_QUOTED = re.compile(r"[\"“”]([^\"“”\n]{1,200})[\"“”]"
                     r"|(?<!\w)['‘]([^'’\n]{1,200})['’](?!\w)")
_SAVED_VERB = re.compile(r"\b(?:added|saved|put|created)\s+([^\n.,;:!?\"“”]{1,80}?)"
                         r"(?=\s+(?:to|on|in|as|for)\b|[.,;:!?\n]|$)", re.IGNORECASE)
_GENERIC = re.compile(r"^(?:it|them|both|that|this|these|those|everything|all|one|both\s+(?:of\s+them|items)|"
                      r"(?:a|an|the|your|this|that)\s+(?:new\s+)?(?:to-?do|item|task|note|entry)s?)$", re.IGNORECASE)


def _names_an_item(answer: str) -> bool:
    phrases = [a or b for a, b in _QUOTED.findall(answer)] + _SAVED_VERB.findall(answer)
    return any(p.strip() and not _GENERIC.match(p.strip()) for p in phrases)


def _claims(kind: str, answer: str) -> bool:
    return claims_todo_change(answer, about_todos=True) if kind == "todo" else claims_note_change(answer)


def check_action_results(answer: str, results: Sequence[ActionResult],
                         confirm_all: bool = False) -> tuple[str, list[str]]:
    """The answer checked against what add_todo and create_note reported, and the check codes that changed it.
    No results: the answer unchanged. confirm_all: part of the answer was taken out by the allergy guard, so whatever
    the tools really did is listed from their own results, and nothing the model said about it is relied on."""
    if not results:
        return answer, []
    codes: list[str] = []
    # A refusal stands unless a later save of the same kind is its corrected retry (`")+eggs`, then "eggs"): the
    # saved title is inside the refused text. A refusal beside another item's save is a partial action and stands.
    standing = [r for i, r in enumerate(results) if r.rejected and not any(
        later.kind == r.kind and later.saved and later.title and _same(later.title) in _same(r.attempted or "")
        for later in results[i + 1:])]
    refused_kinds = [k for k in ("todo", "note") if any(r.kind == k for r in standing)]
    reasons = list(dict.fromkeys(r.rejected for r in standing))
    example = " or ".join(_EXAMPLES[k] for k in refused_kinds)
    rejected_note = ACTION_REJECTED.format(reasons="; ".join(reasons), example=example) if reasons else None
    nothing_saved = [k for k in refused_kinds if not any(r.kind == k and r.saved for r in results)]
    if rejected_note is not None and any(_claims(kind, answer) for kind in nothing_saved):
        answer = rejected_note  # "Added eggs" when nothing was added: never shown
        codes.append("action_claim_replaced")
        rejected_note = None
    # a saved item the answer names differently ("eggs" for `")+eggs`), or any saved item beside a refusal (a partial
    # action: which one went in); a generic "Both are on your list" with nothing refused is fine as it is
    check = confirm_all or _names_an_item(answer) or bool(reasons)
    unmentioned = [r for r in results if r.saved and (confirm_all or not _mentions(answer, r))] if check else []
    # G1c.3b.5: a save the answer does not report at all (no claim of that kind, no title) is still shown
    unmentioned += [r for r in results if r.saved and r not in unmentioned and not _mentions(answer, r)
                    and not _claims(r.kind, answer) and not _REPORTS_SAVE.search(answer)]
    changed = [r.changed for r in results if r.changed] if confirm_all else []
    parts = [answer]
    if unmentioned:
        parts.append(ACTION_SAVED.format(items="; ".join(r.saved for r in unmentioned)))
        codes.append("action_result_noted")
    if changed:
        parts.append(ACTION_CHANGED.format(items="; ".join(changed)))
        if "action_result_noted" not in codes:
            codes.append("action_result_noted")
    if rejected_note is not None:
        parts.append(f"Note: {rejected_note}")
        codes.append("action_rejection_noted")
    return "\n\n".join(parts), codes
