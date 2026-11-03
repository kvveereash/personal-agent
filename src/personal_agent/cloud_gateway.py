"""Hybrid inference privacy gateway (Phase 2.2): one message at a time may be answered by a cloud model.

Local is the default and stays the default. A message goes to the cloud only when the person chose the cloud for
that message, the checks below find nothing private or uncertain about it, and the person then approves the exact
text that will be sent. The cloud model gets exactly two messages: CLOUD_SYSTEM_PROMPT, a short generic
instruction, and the approved text. Never saved memories, notes, to-dos, earlier messages, profile details, files,
workspace paths or tool definitions; and it has no tools, so it cannot reach any of them.

The check does not rest on keywords alone. A message stays local when any of these holds:
- the app itself would handle it as a command or a request about the person's own data (to-do, note and memory
  commands, "remember that ...", planning, research and verification requests): decided by the same parsers that
  route it locally;
- it names the person's to-dos, notes, memories or own details, or speaks about the person (my, me, I'm ...);
- it contains personal data: an email address, phone or account number, a link, a file path or a credential;
- it depends on earlier messages ("what about the second one?"), which the cloud never gets;
- it overlaps with what is actually stored on this computer: a name or number from the person's to-dos, notes,
  saved facts or this chat, or a phrase from them; and, with semantic search on, a saved fact the local index
  finds close to it. This comparison runs locally; nothing from the stores is sent anywhere.
When in doubt it stays local, and the reply says why and that nothing was sent.

The gateway has no state and does not depend on a workspace: a separate demo can use it with synthetic data only
(PrivateContext built from that data) and never sees the real workspace.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from personal_agent.memory import STOPWORDS, looks_like_secret

CLOUD_PREFIX = "/cloud"
MAX_CLOUD_CHARS = 1000
CLOUD_MAX_TOKENS = 600
CLOUD_SYSTEM_PROMPT = ("You are a helpful general-knowledge assistant. Answer the message directly and concisely. "
                       "You have no tools, files, memory or earlier messages, so never say that you saved, "
                       "remembered, looked up, sent or scheduled anything.")


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrivateContext:
    """What is stored on this computer, for the overlap check only. Built locally; never sent anywhere.
    texts: (where, text) pairs such as ("your to-dos", "Call the bank about the new card")."""
    texts: tuple[tuple[str, str], ...] = ()
    semantic_match: str | None = None  # where a semantic search found something close, e.g. "your saved memories"


# --- what makes a message private or uncertain ---

# Speaking about the person. "How do I ...", "Can I ...", "Should I ..." are general how-to questions, and "tell
# me", "give me", "show me", "explain to me" ask for an answer ("remind me" asks for an action: it stays local).
_ABOUT_ME = re.compile(r"\b(?:my|mine|myself|our|ours|ourselves|us)\b"
                       r"|(?<!\btell )(?<!\bgive )(?<!\bshow )(?<!\bteach )(?<!\bhelp )(?<!\bto )\bme\b"
                       r"|\b(?:i|we)(?:'m|'ve|'d|'ll|\s+am|\s+was|\s+were|\s+have|\s+had|\s+feel|\s+felt|\s+live|"
                       r"\s+work|\s+got|\s+need|\s+want|\s+told|\s+said|\s+asked|\s+mentioned|\s+wrote|\s+saved)\b",
                       re.IGNORECASE)
_PERSONAL_DATA = (
    ("an email address", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("a phone or account number", re.compile(r"(?:\+?\d[\d\s().-]{6,}\d)")),
    ("a link", re.compile(r"https?://|www\.", re.IGNORECASE)),
    ("a file path", re.compile(r"\b[a-z]:\\|(?:^|\s)(?:~|/home|/users|/var|/etc)/|\\\\[\w.-]+\\", re.IGNORECASE)),
)
# Depends on earlier messages: a follow-up ("what about the second one?", "and why?") or a bare pronoun.
_FOLLOW_UP = re.compile(
    r"^(?:and|but|also|so|then|ok|okay)?\s*(?:what\s+about|how\s+about|why\??$|and\s+then|continue|go\s+on|"
    r"tell\s+me\s+more|more\s+on\s+that|as\s+(?:i|you)\s+said|like\s+(?:i|you)\s+said|the\s+(?:first|second|third|"
    r"last|other|previous|same)\s+(?:one|option|item|point)|(?:that|this|it|they|those|these)\b)",
    re.IGNORECASE)
_EARLIER = re.compile(r"\b(?:earlier|before|previous(?:ly)?|last\s+time|above|you\s+said|we\s+discussed|"
                      r"remember\s+when)\b", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")
_SENTENCE_START = re.compile(r"(?:^|[.!?:]\s+)$")


# The person's own data by name: to-dos, their lists, notes, files, memory. Narrower than routing's tool-group
# signs, which offer tools generously ("How do I ..." is a how-to question here, not a question about the person).
_OWN_DATA = re.compile(r"\bto-?\s?dos?\b|\bremember\w*\b|\bforget\w*\b|\b(?:your|the\s+app's)\s+memory\b"
                       r"|\b(?:my|our)\s+(?:lists?|tasks?|notes?|notebook|memor(?:y|ies)|schedule|calendar|files?|"
                       r"documents?|data|profile|account|history|chats?|messages?)\b", re.IGNORECASE)


def _word(text: str) -> str:
    """A word as compared: lower case, without a possessive "'s" ("Zubin's" is "zubin")."""
    word = text.lower().strip("'-")
    return word[:-2] if word.endswith("'s") else word


def _tokens(text: str) -> list[str]:
    return [_word(w) for w in _WORD.findall(text or "")]


def _content(words: list[str]) -> list[str]:
    return [w for w in words if len(w) >= 3 and w not in STOPWORDS]


def _distinctive(message: str) -> set[str]:
    """Names inside a sentence (a capital not at its start) and numbers of two digits or more: what would make a
    stored name or figure recognisable."""
    found = set()
    for match in _WORD.finditer(message or ""):
        word = match.group(0)
        if any(c.isdigit() for c in word) and sum(c.isdigit() for c in word) >= 2:
            found.add(word.lower())
        elif word[:1].isupper() and not _SENTENCE_START.search(message[:match.start()]) and len(word) >= 3:
            found.add(_word(word))
    return found


def _overlap(message: str, context: PrivateContext) -> str | None:
    """Where the message meets the stored data: a name or number from it, or a two-word phrase from it."""
    names = _distinctive(message)
    words = _content(_tokens(message))
    pairs = {f"{a} {b}" for a, b in zip(words, words[1:])}
    for where, text in context.texts:
        stored_words = _tokens(text)
        stored = set(stored_words)
        if names & stored:
            return where
        content = _content(stored_words)
        if pairs & {f"{a} {b}" for a, b in zip(content, content[1:])}:
            return where
    return None


def personal_data(text: str) -> list[str]:
    """What personal data the text holds, by kind ("an email address", "a credential"): the part of the check that
    needs no stored data, as the public demo uses it."""
    found = [label for label, pattern in _PERSONAL_DATA if pattern.search(text or "")]
    if looks_like_secret(text or ""):
        found.append("a password, key or other credential")
    return found


def check(message: str, context: PrivateContext = PrivateContext(), handled_locally: bool = False,
          about_own_data: bool = False) -> Verdict:
    """Whether this one message may be offered for the cloud (the person still approves it). handled_locally:
    the app would answer it with its own commands or local routes; about_own_data: the caller knows it is about the
    person's data (the message's own words are checked here too)."""
    text = " ".join((message or "").split())
    reasons = []
    if not text:
        return Verdict(False, ("the message is empty",))
    if len(text) > MAX_CLOUD_CHARS:
        reasons.append(f"it is longer than {MAX_CLOUD_CHARS} characters, too long to check")
    if handled_locally:
        reasons.append("it is a command or a request about your own data, which this computer handles")
    if about_own_data or _OWN_DATA.search(text):
        reasons.append("it mentions your to-dos, notes, memories or your own details")
    if _ABOUT_ME.search(text):
        reasons.append("it is about you")
    for label, pattern in _PERSONAL_DATA:
        if pattern.search(text):
            reasons.append(f"it contains {label}")
    if looks_like_secret(text):
        reasons.append("it looks like it contains a password, key or other credential")
    if _FOLLOW_UP.match(text) or _EARLIER.search(text):
        reasons.append("it depends on earlier messages, which are never sent to the cloud")
    where = _overlap(text, context)
    if where:
        reasons.append(f"it matches something in {where}")
    if context.semantic_match:
        reasons.append(f"it is close to something in {context.semantic_match}")
    return Verdict(not reasons, tuple(reasons))


# --- what is sent, and what is shown first ---

def cloud_messages(message: str) -> list[dict]:
    """The whole cloud payload's content: the generic instruction and the approved message. Nothing else."""
    return [{"role": "system", "content": CLOUD_SYSTEM_PROMPT},
            {"role": "user", "content": " ".join(message.split())}]


def approval_question(message: str, provider_name: str, model: str) -> str:
    return (f"Send this message to {provider_name} ({model}) in the cloud? Only this text and a short generic "
            "instruction are sent: no memories, notes, to-dos, earlier messages, files or tools.\n"
            f"\"{' '.join(message.split())}\"")


def kept_local_reply(reasons: tuple[str, ...]) -> str:
    because = "; ".join(reasons)
    return (f"Kept on this computer: nothing was sent to the cloud, because {because}. To answer it here, send it "
            "again in Local mode.")


NOT_APPROVED_REPLY = "Not sent: you did not approve sending it to the cloud. Nothing left this computer."
OFF_REPLY = ("Cloud mode is off: no cloud provider is set ([settings] cloud in config/providers.toml). "
             "Nothing was sent.")


def failed_reply(detail: str) -> str:
    return (f"The cloud request failed: {detail} It was not answered on this computer instead. To answer it here, "
            "send it again in Local mode.")


def answered_note(provider_name: str, model: str) -> str:
    return f"(Answered in the cloud by {provider_name}, {model}; only this message was sent.)"


def strip_prefix(request: str, prefix: str = CLOUD_PREFIX) -> str | None:
    """The message after "/cloud " (or another prefix) in the command line, or None when the line does not start
    with it."""
    text = (request or "").strip()
    if text.lower() == prefix:
        return ""
    if text.lower().startswith(prefix + " "):
        return text[len(prefix):].strip()
    return None


# --- the backup model, chosen by the person for one message (G0.4b; backup_mode = "manual") ---
# The same gateway as cloud mode: the same privacy checks, the same payload (cloud_messages: the generic instruction
# and the approved text, never memories, notes, to-dos, history, files or tools), one request, never retried, and
# never answered by another model or the local model. Only the model and the words differ.

BACKUP_PREFIX = "/backup"
BACKUP_OFF_REPLY = ('There is no backup model to choose: backup_mode is "off" or no cloud_backup is set in '
                    "config/providers.toml. Nothing was sent.")
_IMAGE_DATA = re.compile(r"data:image/[a-z0-9.+-]+;base64,", re.I)


def backup_approval_question(message: str, provider_name: str, model: str, display: str) -> str:
    """Names the backup before anything is sent, so a yes is a yes to that model and that text only."""
    return (f"Send this message to the backup model {display} ({provider_name}, {model}) in the cloud, instead of "
            "the usual cloud model? Only this text and a short generic instruction are sent: no memories, notes, "
            f"to-dos, earlier messages, files or tools.\n\"{' '.join(message.split())}\"")


def text_only_problem(message: str, display: str) -> str | None:
    """The backup reads text only (GPT-OSS takes no images): embedded image data is refused before any check or
    approval, and nothing is sent."""
    if _IMAGE_DATA.search(message or ""):
        return f"Not sent: {display} reads text only, and this message contains image data. Nothing left this computer."
    return None


def backup_failed_reply(detail: str, display: str) -> str:
    return (f"The backup model request failed: {detail} It was not answered by {display} or any other model instead: "
            "not the usual cloud model, not this computer. To answer it here, send it again in Local mode.")


def backup_answered_note(provider_name: str, model: str, display: str) -> str:
    return f"(Answered in the cloud by the backup model {display} ({provider_name}, {model}); only this message was sent.)"


def backup_hint(display: str) -> str:
    """After the usual cloud model failed in a way the backup might not (busy, slow, down, withdrawn): an offer the
    person may take, never a switch."""
    return (f" To try the backup model {display} instead, send it again with \"{BACKUP_PREFIX} \" (or choose Backup in "
            "the web UI); you will be asked first.")
