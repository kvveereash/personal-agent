"""Which requests may take the fast chat route: small talk and general questions only.

The full agent sends all its tool definitions with every request, which costs a local
model on a CPU tens of seconds before it writes a word. A request that clearly needs no
tool can skip them. The rule is deliberately cautious: anything that might concern the
user's to-dos, notes, memories or own details, or current or online information, goes to
the full agent. A wrong "no" only costs time; a wrong "yes" would answer without tools.
"""

from __future__ import annotations

import re

MAX_CHAT_CHARS = 300
CHAT_MAX_TURNS = 3  # exchanges of history the chat route sees
CHAT_MAX_CONTEXT_CHARS = 1200  # history plus saved facts, at most

_PATTERNS = (
    # the user's data and the chat's own commands
    r"to-?dos?|tasks?|notes?|remember|remind|memor(?:y|ies)|forget|forgot|history|backup|restore|reindex",
    r"add|delete|remove|complete|completed|done|save|saved|update|change|edit|list|show|clear|mark|create|write down",
    # the user's own details
    r"i|i'm|im|i've|i'd|i'll|my|mine|myself|we|we're|our|ours|us|about me",
    # current, dated or online information
    r"search|research|look(?:ed|ing)? (?:it |that |this |them )?up|google|browse|online|internet|web|website|link|url",
    r"latest|news|today|tonight|tomorrow|yesterday|current|currently|now|recent|recently|this (?:week|month|year)",
    r"time|date|day|price|prices|cost|weather|forecast|score|scores|stock|stocks|election|\d{4}",
)
_BLOCK = re.compile(r"\b(?:" + "|".join(_PATTERNS) + r")\b", re.IGNORECASE)
_LINKISH = re.compile(r"https?://|www\.|#\d|\.(?:com|org|net|io|in|ai)\b", re.IGNORECASE)


def is_chat_request(request: str) -> bool:
    """True only for one short line with no sign of tools, personal details or current information."""
    text = (request or "").replace("\ufeff", "").strip()
    if not text or "\n" in text or "\r" in text or len(text) > MAX_CHAT_CHARS:
        return False
    normalised = text.replace("\u2019", "'")
    return not (_BLOCK.search(normalised) or _LINKISH.search(normalised))
