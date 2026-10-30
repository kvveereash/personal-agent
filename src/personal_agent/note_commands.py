"""Plain note requests handled by code, with no model call.

In the 2026-10-27 UI smoke test, "Save a note called pa-smoke-test: ..." went to the full agent, took
69 s and saved nothing, and "Read note pa-smoke-test" took 66 s. Like todo_commands.py, the usual
phrasings of save, read and list are recognised here and run the same note tools and store the agent
uses, so the reply is the actual result. Notes keep their rules: names are checked by the store, an
existing note is never overwritten, and there is still no way to edit or delete a note.

The rules are deliberately narrow. A message that only mentions notes ("summarise my notes", "read note
ideas and tell me what to do first") still goes to the agent. A save with no name or no text changes
nothing and says what is missing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from personal_agent.notes import NAME_PATTERN, NoteError, NoteStore, note_filename

_PLEASE = r"(?:please\s+|pls\s+)?"
_SAVE = rf"{_PLEASE}(?:save|create|make|write|add)\s+(?:a\s+|an\s+)?(?:new\s+)?note"
_CALLED = r"(?:called|named|titled)"
_QUOTES = "\"'`"

# save a note called NAME: TEXT (the text may run over several lines and is kept as typed)
_CREATE = re.compile(rf"{_SAVE}\s+{_CALLED}\s+(?P<name>[^:\n]+?)\s*:(?P<content>.*)", re.IGNORECASE | re.DOTALL)
# save a note called NAME (no text)
_NO_CONTENT = re.compile(rf"{_SAVE}\s+{_CALLED}\s+(?P<name>[^:\n]+?)", re.IGNORECASE)
# save a note: TEXT / save a note called: TEXT (no name)
_NO_NAME = re.compile(rf"{_SAVE}(?:\s+{_CALLED})?\s*:(?P<content>.*)", re.IGNORECASE | re.DOTALL)
_READ = re.compile(rf"{_PLEASE}(?:read|open|show(?:\s+me)?)\s+(?:my\s+|the\s+)?note\s+(?:{_CALLED}\s+)?(?P<name>.+)",
                   re.IGNORECASE)
_LIST = (
    re.compile(rf"{_PLEASE}(?:list|show|display|view|see)\s+(?:me\s+)?(?:all\s+)?(?:of\s+)?(?:my\s+|the\s+)?notes",
               re.IGNORECASE),
    re.compile(r"what\s+notes\s+do\s+i\s+have", re.IGNORECASE),
    re.compile(r"(?:my\s+)?notes", re.IGNORECASE),
)
# A "name" with these words is a request about a note, not a note name: left to the agent.
_NOT_A_NAME = re.compile(r"\b(?:and|then|also|about|summari[sz]e|explain|tell|with|for|from)\b", re.IGNORECASE)


@dataclass(frozen=True)
class NoteRequest:
    action: str  # "create", "read", "list", "missing_name" or "missing_content"
    name: str | None = None
    content: str | None = None


def _clean_name(raw: str) -> str:
    name = raw.strip().rstrip(".!?").strip()
    if len(name) >= 2 and name[0] in _QUOTES and name[-1] == name[0]:
        name = name[1:-1].strip()
    return name


def _plain_name(name: str) -> bool:
    stem = name[:-3].rstrip() if name.lower().endswith(".md") else name
    return bool(NAME_PATTERN.fullmatch(stem)) and not _NOT_A_NAME.search(stem)


def parse_note_request(user_input: str) -> NoteRequest | None:
    """The save, read or list request in a message typed by the user, else None (the agent decides)."""
    raw = (user_input or "").replace("\ufeff", "").strip()
    if not raw:
        return None
    first_line = " ".join(raw.splitlines()[0].split())
    if match := _CREATE.fullmatch(raw):
        name, content = _clean_name(match["name"]), match["content"].strip()
        if not name:
            return NoteRequest("missing_name")
        return NoteRequest("create", name=name, content=content) if content else NoteRequest("missing_content", name)
    if "\n" in raw:  # every other form is one line
        return None
    if match := _NO_NAME.fullmatch(first_line):
        return NoteRequest("missing_name") if match["content"].strip() else None
    if match := _NO_CONTENT.fullmatch(first_line.rstrip(".!")):
        name = _clean_name(match["name"])
        return NoteRequest("missing_content", name) if name and _plain_name(name) else None
    if match := _READ.fullmatch(first_line):
        name = _clean_name(match["name"])
        return NoteRequest("read", name=name) if _plain_name(name) else None
    text = first_line.rstrip(".!?").strip()
    if any(pattern.fullmatch(text) for pattern in _LIST):
        return NoteRequest("list")
    return None


def bullet_lines(text: str) -> str:
    """One item per line, as a Markdown list: the web UI joins plain lines into one paragraph."""
    return "\n".join(f"- {line}" for line in text.splitlines())


def run_note_request(request: NoteRequest, store: NoteStore) -> str:
    """Carry out a parsed request with the agent's own note tools and store; the reply is the actual result."""
    from personal_agent.tools import CreateNoteTool, ListNotesTool  # CrewAI: load only when used

    if request.action == "missing_name":
        return ("What should the note be called? Nothing was saved. Say "
                '"save a note called NAME: your text".')
    if request.action == "missing_content":
        return (f'What should the note "{request.name}" say? Nothing was saved. Say '
                f'"save a note called {request.name}: your text".')
    if request.action == "create":
        reply = CreateNoteTool(store=store)._run(name=request.name, content=request.content)
        if "already exists" in reply:
            reply += " Notes are never overwritten, so the existing note is unchanged."
        return reply
    if request.action == "list":
        names = store.list()
        return bullet_lines(ListNotesTool(store=store)._run()) if names else ListNotesTool(store=store)._run()
    try:  # read: the note itself, exactly as saved (the agent's tool wraps it for a model instead)
        text = store.read(request.name)
    except NoteError as exc:
        return f"Error: {exc}"
    return f"Note '{Path(note_filename(request.name)).stem}':\n\n{text}"
