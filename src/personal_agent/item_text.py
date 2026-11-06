"""G0.3e: deterministic checks on a title or name the model wrote into a tool call, before anything is stored.

Staging (2026-11-05): "add eggs" stored the to-do `")+eggs`. The tool call's arguments arrive as the model wrote
them (Groq's JSON -> CrewAI's json.loads -> the argument schema -> the tool), and nothing there rewrites text, so the
fragment came from the model. The store accepted it because a title only had to be non-empty text within the length
limit. This module says whether such text is malformed. It never changes the text: a title is stored exactly as the
model gave it (runs of whitespace collapsed, as the store has always done), or rejected with a reason the model and
the person can act on.

Legitimate punctuation and any script pass: "C++ programming", "read chapters 2-3", "1) buy milk", 'Read "Dune"',
"6\" ruler", "café crème", "買い物", "call mum :)". What is rejected is what a title never starts or contains:
- closing punctuation where a title starts (`)`, `]`, `}`, `|`, `\\`, `,`, `;`), alone or after a quote: `")+eggs`;
- a closing bracket that nothing opened (an enumerator such as "1)" and emoticons such as ":)" aside);
- pieces of the tool call itself: `{"`, `"}`, `":"`, `\\"`, `title=`, `"name":`;
- control characters, hidden text-direction characters and other invisible format characters (the joiners used in
  emoji and some scripts aside).

Only text the model wrote into a tool call is checked (tools.py). A to-do the person adds with their own command
("add ... to my to-dos") is stored as they typed it.
"""

from __future__ import annotations

import re
import unicodedata

# A title starting with closing punctuation, alone or after an opening quote: `")+eggs`, `)eggs`, `, milk`.
_BAD_START = re.compile(r"""^(?:["'`\u201c\u201d\u2018\u2019]\s*)?[)\]}|\\,;]""")
# The tool call's own syntax inside the text.
_ARGUMENT_LEAK = re.compile(
    r"""\\["']|\{\s*["']|["']\s*\}|["']\s*:\s*["'{\[]|\b(?:title|name|content|todo_id)\s*["']?\s*[:=]\s*["'{\[]""",
    re.IGNORECASE)
# "1) buy milk", "a) call mum": a closing bracket that numbers a list item.
_ENUMERATOR = re.compile(r"^(?:\d{1,3}|[A-Za-z])\)\s")
# ":)", ";-)", "=]", "8)": a closing bracket that is part of an emoticon.
_EMOTICON_EYES = re.compile(r"[:;=8xX]-?$")
_CLOSERS = {")": "(", "]": "[", "}": "{"}
_BIDI = frozenset(range(0x202A, 0x202F)) | frozenset(range(0x2066, 0x206A)) | {0x200E, 0x200F, 0x061C}
_JOINERS = frozenset({0x200C, 0x200D})  # zero-width non-joiner and joiner: Persian, Indic scripts, emoji sequences


def problem(text: object) -> str | None:
    """Why this title or name looks malformed, as the end of a sentence ("it starts with stray punctuation"), or
    None when it is fine. Reads the text only; never changes it."""
    if not isinstance(text, str):
        return "it is not text"
    flat = " ".join(text.split())
    if not flat:
        return "it is empty"
    for ch in flat:
        code = ord(ch)
        category = unicodedata.category(ch)
        if code in _BIDI:
            return "it contains a hidden text-direction character"
        if category == "Cc":
            return "it contains a control character"
        if category in ("Cf", "Co", "Cs", "Cn") and code not in _JOINERS:
            return "it contains an invisible or unassigned character"
    if _BAD_START.match(flat):
        return "it starts with stray punctuation"
    if _ARGUMENT_LEAK.search(flat):
        return "it contains part of the tool call's own syntax"
    if _unmatched_closer(flat):
        return "it has a closing bracket that nothing opened"
    return None


def _unmatched_closer(text: str) -> bool:
    start = len(_ENUMERATOR.match(text).group(0)) if _ENUMERATOR.match(text) else 0
    stack: list[str] = []
    for i in range(start, len(text)):
        ch = text[i]
        if ch in "([{":
            stack.append(ch)
        elif ch in _CLOSERS:
            if stack and stack[-1] == _CLOSERS[ch]:
                stack.pop()
            elif not _EMOTICON_EYES.search(text[max(0, i - 2):i]):
                return True
    return False


def rejection(kind: str, reason: str) -> str:
    """The tool's reply for a rejected title or name: an error the model sees, saying nothing was stored."""
    return (f"Error: the {kind} was not saved because {reason}. Nothing was changed. Ask the user for the exact "
            f"{kind} they want instead of guessing.")


__all__ = ["problem", "rejection"]
