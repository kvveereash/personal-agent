"""Plain to-do requests handled by code, and a check on the model's to-do claims.

Through the full agent, a to-do request costs a local model on a CPU ~40 s of prompt reading, and a
small model can skip the tool and only say it acted: in the 2026-10-27 UI smoke test `qwen3.5:2b`
answered "add a to-do called ..." with a question and "complete the ... to-do" with "I've added ...
#1 is now completed", with no tool called and nothing changed. So the usual phrasings of add, list and
complete are recognised here and run the same tools the agent uses: the reply is the tool's own result.

Deleting one to-do by number ("delete #3", "remove to-do 3") is handled here too, so it no longer
depends on the model choosing the tool: in the 2026-10-29 live evaluation `qwen3.5:2b` answered
"delete #1" without calling it, so nothing was asked and nothing deleted. The delete tool runs with the
session's confirmation callback, and nothing is deleted unless that one question is answered yes. No
confirmation is left pending: a later "yes" is an ordinary message. A delete request naming several
numbers is refused here, with nothing changed.

The rules are deliberately narrow. Anything else (deleting by title, edits, several actions in one
message, unusual wording) still goes to the agent, where deleting still needs the same confirmation. A title is matched exactly, ignoring case and spacing; no
match, or more than one, changes nothing and says so.

For the requests that do reach a model, `flag_unbacked_claim` adds a note when the answer says a to-do
was added, completed or deleted but the to-do store did not change during that request.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from personal_agent.note_commands import bullet_lines
from personal_agent.todos import TodoError, TodoStore

_TODO = r"to-?dos?"
_DONE = r"(?:done|complete|completed|finished)"
_VERB = r"(?:complete|finish|check\s+off|tick\s+off|cross\s+off)"
_PLEASE = r"(?:please\s+|pls\s+)?"
_ID = r"(?:#\s*|number\s+|no\.\s*)?(?P<id>\d+)"

_ADD = (
    # add a to-do called X / add a new to-do: X / create a to-do named X
    rf"{_PLEASE}(?:add|create|make)\s+(?:a\s+|an\s+|one\s+)?(?:new\s+)?{_TODO}(?:\s+item)?"
    rf"\s*(?:(?:called|named|titled|saying)\s+|:\s*|-\s+)(?P<title>.+)",
    # add X to my to-dos / add X to the to-do list
    rf"{_PLEASE}add\s+(?P<title>.+?)\s+to\s+(?:my\s+|the\s+)?{_TODO}(?:\s+list)?",
)
_LIST = (
    # show my to-dos / list all my to-dos / show me the to-do list including done ones
    rf"{_PLEASE}(?:show|list|display|view|see|get|check)\s+(?:me\s+)?(?P<all>all\s+(?:of\s+)?)?(?:my\s+|the\s+)?"
    rf"(?:open\s+)?{_TODO}(?:\s+list)?(?P<done>\s+(?:including|with|and)\s+(?:the\s+)?(?:done|completed|finished)"
    rf"(?:\s+ones)?)?",
    # what's on my to-do list / what are my to-dos
    rf"what(?:'s|\s+is|\s+are)\s+(?:on\s+)?my\s+{_TODO}(?:\s+list)?",
    # to-dos / my to-do list
    rf"(?:my\s+)?{_TODO}(?:\s+list)?",
)
_COMPLETE_ID = (
    rf"{_PLEASE}{_VERB}\s+(?:{_TODO}\s+)?{_ID}",
    rf"{_PLEASE}mark\s+(?:{_TODO}\s+)?{_ID}\s+as\s+{_DONE}",
)
_FROM_TODOS = rf"(?:\s+from\s+(?:my\s+|the\s+)?{_TODO}(?:\s+list)?)?"
_DELETE_ID = (
    # delete #3 / remove #3 from my to-dos: the "#" is required when "to-do" is not said
    rf"{_PLEASE}(?:delete|remove)\s+#\s*(?P<id>\d+){_FROM_TODOS}",
    # delete to-do 3 / delete the to-do #3 / remove to-do number 3
    rf"{_PLEASE}(?:delete|remove)\s+(?:the\s+|my\s+)?{_TODO}(?:\s+item)?\s+{_ID}",
)
# "delete #3 and #4", "remove #2, #5": more than one number in a delete request is refused, not guessed.
_DELETE_START = re.compile(rf"{_PLEASE}(?:delete|remove)\b", re.IGNORECASE)
_NUMBERS = re.compile(r"#\s*\d+|\b(?:to-?dos?|number|no\.)\s*\d+", re.IGNORECASE)
SEVERAL_DELETE_REPLY = ('Nothing was deleted: that names more than one to-do. Delete one at a time, for example '
                        '"delete #3", and confirm each.')
_MAX_ID = 2**63 - 1  # SQLite's largest integer; a larger number cannot be an id
_COMPLETE_TITLE = (
    # complete the X to-do / mark the X to-do as done
    rf"{_PLEASE}{_VERB}\s+(?:the\s+|my\s+)?(?P<title>.+?)\s+{_TODO}(?:\s+item)?",
    rf"{_PLEASE}mark\s+(?:the\s+|my\s+)?(?P<title>.+?)\s+{_TODO}(?:\s+item)?\s+as\s+{_DONE}",
    # complete the to-do called X / mark the to-do called X as done
    rf"{_PLEASE}{_VERB}\s+(?:the\s+|my\s+)?{_TODO}(?:\s+item)?\s+(?:called|named|titled)\s+(?P<title>.+)",
    rf"{_PLEASE}mark\s+(?:the\s+|my\s+)?{_TODO}(?:\s+item)?\s+(?:called|named|titled)\s+(?P<title>.+?)\s+as\s+{_DONE}",
)
# Without the word "to-do": tick off X / tick X off my list / check off X / cross X off / mark X as done /
# complete X / finish X. Taken only when X is exactly the title of a to-do (parse_todo_request's `store`);
# otherwise the agent decides, so "finish the report for me" is never answered with "no to-do is called ...".
# In the latency tests of 2026-10-29 the model completed a to-do in only 2 of 8 tries for such wordings.
_LIST_TAIL = rf"(?:\s+(?:from|on|off)\s+(?:my\s+|the\s+)?(?:{_TODO}\s+)?list)?"
_COMPLETE_EXACT = (
    rf"{_PLEASE}(?:tick|check|cross)\s+off\s+(?:the\s+|my\s+)?(?P<title>.+?){_LIST_TAIL}",
    rf"{_PLEASE}(?:tick|check|cross)\s+(?:the\s+|my\s+)?(?P<title>.+?)\s+off(?:\s+(?:my\s+|the\s+)?(?:{_TODO}\s+)?list)?",
    rf"{_PLEASE}mark\s+(?:the\s+|my\s+)?(?P<title>.+?)\s+as\s+{_DONE}",
    rf"{_PLEASE}(?:complete|finish)\s+(?:the\s+|my\s+)?(?P<title>.+)",
)
# Words that suggest more than one action: left to the agent. A new title may not mention to-dos either
# ("add a to-do called milk, show my to-dos"); a title to complete may, as it must match an existing one.
_NOT_A_TITLE = re.compile(r"\b(?:then|and\s+(?:then|also|show|list|complete|delete|remove|add))\b", re.IGNORECASE)
_TODO_WORD = re.compile(rf"\b{_TODO}\b", re.IGNORECASE)
_QUOTES = "\"'\u201c\u201d\u2018\u2019`"


@dataclass(frozen=True)
class TodoRequest:
    action: str  # "add", "list", "complete" or "delete" (a delete with no todo_id named several to-dos)
    title: str | None = None
    todo_id: int | None = None
    include_done: bool = False


def _normalise(text: str) -> str:
    text = (text or "").replace("\ufeff", "").replace("\u2019", "'").replace("\u2010", "-").replace("\u2011", "-")
    return " ".join(text.split()).rstrip(".!").strip()


def _title(raw: str) -> str | None:
    title = raw.strip()
    if len(title) >= 2 and title[0] in _QUOTES and title[-1] in _QUOTES:
        title = title[1:-1].strip()
    if not title or title.endswith("?") or _NOT_A_TITLE.search(title):
        return None
    return title


def _match(patterns, text: str):
    for pattern in patterns:
        match = re.fullmatch(pattern, text, re.IGNORECASE)
        if match:
            return match
    return None


def parse_todo_request(user_input: str, store: TodoStore | None = None) -> TodoRequest | None:
    """The add, list, complete or delete request in one plain line typed by the user, else None (the agent decides).
    With `store`, a completion that does not say "to-do" ("tick off buy milk") counts too, but only when its
    title is exactly a to-do's title."""
    if "\n" in (user_input or "") or "\r" in (user_input or ""):
        return None
    text = _normalise(user_input)
    if not text:
        return None
    if match := _match(_LIST, text.rstrip("?").strip()):
        return TodoRequest("list", include_done=bool(match.groupdict().get("all") or match.groupdict().get("done")))
    if match := _match(_COMPLETE_ID, text):
        return TodoRequest("complete", todo_id=int(match["id"]))
    if match := _match(_DELETE_ID, text):
        return TodoRequest("delete", todo_id=int(match["id"]))
    if _DELETE_START.match(text) and len(_NUMBERS.findall(text)) > 1:
        return TodoRequest("delete")
    if match := _match(_ADD, text):
        title = _title(match["title"])
        return TodoRequest("add", title=title) if title and not _TODO_WORD.search(title) else None
    if match := _match(_COMPLETE_TITLE, text):
        title = _title(match["title"])
        return TodoRequest("complete", title=title) if title else None
    if store is not None and (match := _match(_COMPLETE_EXACT, text)):
        title = _title(match["title"])
        known = {" ".join(t.title.split()).casefold() for t in store.list(include_done=True)}
        if title and " ".join(title.split()).casefold() in known:
            return TodoRequest("complete", title=title)
    return None


def run_todo_request(request: TodoRequest, store: TodoStore, confirm: Callable[[str], bool] | None = None) -> str:
    """Carry out a parsed request with the agent's own to-do tools; the reply is what the tool returned.

    A delete asks `confirm` once and deletes only on True; with no callback nothing is deleted.
    """
    from personal_agent.tools import (  # CrewAI: load only when used
        AddTodoTool,
        CompleteTodoTool,
        DeleteTodoTool,
        ListTodosTool,
        deny,
    )

    if request.todo_id is not None and request.todo_id > _MAX_ID:
        return f"Error: No to-do with id {request.todo_id}."
    if request.action == "delete":
        if request.todo_id is None:
            return SEVERAL_DELETE_REPLY
        return DeleteTodoTool(store=store, confirm=confirm or deny)._run(todo_id=request.todo_id)

    if request.action == "add":
        return AddTodoTool(store=store)._run(title=request.title)
    if request.action == "list":
        reply = ListTodosTool(store=store)._run(include_done=request.include_done)
        return bullet_lines(reply) if store.list(include_done=request.include_done) else reply
    if request.todo_id is not None:
        try:
            todo = store.get(request.todo_id)
        except TodoError as exc:
            return f"Error: {exc}"
        if todo.done:
            return f"{todo.line()} is already done. Nothing was changed."
        return CompleteTodoTool(store=store)._run(todo_id=todo.id)
    return _complete_by_title(request.title, store)


def _complete_by_title(title: str, store: TodoStore) -> str:
    from personal_agent.tools import CompleteTodoTool

    wanted = " ".join(title.split()).casefold()
    matches = [t for t in store.list(include_done=True) if t.title.casefold() == wanted]
    open_items = [t for t in matches if not t.done]
    if len(open_items) == 1:
        return CompleteTodoTool(store=store)._run(todo_id=open_items[0].id)
    if open_items:
        numbers = ", ".join(f"#{t.id}" for t in open_items)
        return (f'{len(open_items)} open to-dos are called "{title}" ({numbers}). Nothing was changed. '
                f'Say which one, for example "complete #{open_items[0].id}".')
    if matches:
        return f"{matches[-1].line()} is already done. Nothing was changed."
    return (f'No to-do is called "{title}". Nothing was changed. Say "show my to-dos" to see the list, '
            'then "complete #" with its number.')


# --- the model's claims ---

UNCHANGED_NOTE = ('Note: no to-do was added, completed or deleted by this request. Say "show my to-dos" '
                  "to see the list as it is.")
_CLAIM = re.compile(r"\b(?:added|completed|marked|deleted|removed|checked\s+off|ticked\s+off|crossed\s+off)\b",
                    re.IGNORECASE)
_NEGATED = re.compile(r"(?:\bnot|n't|\bnever|\bno\s+longer)\s+(?:been\s+|be\s+|yet\s+)?"
                      r"(?:added|completed|marked|deleted|removed)\b"
                      # "nothing was ticked off", "no to-do has been added": an honest report of no change
                      r"|\b(?:nothing|none|no\s+(?:to-?dos?|items?|tasks?))\s+(?:was|were|is|got|has\s+been|have\s+been)"
                      r"\s+(?:added|completed|marked|deleted|removed|checked\s+off|ticked\s+off|crossed\s+off)\b",
                      re.IGNORECASE)
_TODO_WORDS = re.compile(rf"\b{_TODO}\b|#\d+|\btasks?\b", re.IGNORECASE)


# "Done.", "Done - it's ticked off": a bare "done" opening an answer to a to-do request is a claim too.
_DONE_OPENING = re.compile(r"^\W*(?:all\s+)?done\b", re.IGNORECASE)


def claims_todo_change(answer: str, about_todos: bool = False) -> bool:
    """Whether an answer says a to-do was added, completed or deleted (negations like "was not deleted" aside).
    about_todos: the request was about to-dos, so "I've completed it" counts without the word "to-do" (Groq tool
    check, 2026-10-30: after a rejected tool call the answer "I've completed it." got no note)."""
    text = _NEGATED.sub(" ", answer or "")
    if about_todos:
        return bool(_CLAIM.search(text) or _DONE_OPENING.match(text))
    return bool(_TODO_WORDS.search(answer) and _CLAIM.search(text))


def flag_unbacked_claim(answer: str, changed: bool, about_todos: bool = False) -> str:
    """The answer, with UNCHANGED_NOTE added when it claims a to-do change but the store did not change."""
    if changed or not claims_todo_change(answer, about_todos):
        return answer
    return f"{answer}\n\n{UNCHANGED_NOTE}"
