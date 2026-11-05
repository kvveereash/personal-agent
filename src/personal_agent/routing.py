"""Which requests may take the fast chat route: small talk and general questions only.

The full agent sends all its tool definitions with every request, which costs a local
model on a CPU tens of seconds before it writes a word. A request that clearly needs no
tool can skip them. The rule is deliberately cautious: anything that might concern the
user's to-dos, notes, memories or own details, or current or online information, goes to
the full agent. A wrong "no" only costs time; a wrong "yes" would answer without tools.

One narrow exception (Phase I.3): a plain statement about how the user is or what they did,
such as "I'm tired", "I had a long day" or "I'm excited about learning Python", is small
talk. It may take the fast route if it is a statement (no question), starts with "I", and
has no sign of a task, a request, the user's data, or current or online information.
"""

from __future__ import annotations

import re

from personal_agent.style import sentence_count, sentence_ends

MAX_CHAT_CHARS = 300
CHAT_MAX_TURNS = 3  # exchanges of history the chat route sees
CHAT_MAX_CONTEXT_CHARS = 1200  # history plus saved facts, at most

_DATA = r"to-?dos?|tasks?|notes?|remember|remind|memor(?:y|ies)|forget|forgot|history|backup|restore|reindex"
_ACTIONS = r"add|delete|remove|complete|completed|done|save|saved|update|change|edit|list|show|clear|mark|create|write down"
_PERSONAL = r"i'd|i'll|my|mine|myself|we|we're|our|ours|us|about me"
_FIRST_PERSON = r"i|i'm|im|i've"
_WEB = r"search|research|look(?:ed|ing)? (?:it |that |this |them )?up|google|browse|online|internet|web|website|link|url"
_CURRENT = r"latest|news|tomorrow|yesterday|current|currently|recent|recently|this (?:month|year)"
_DATED = r"price|prices|cost|weather|forecast|score|scores|stock|stocks|election|\d{4}"
_CLOCK = r"time|date|day|today|tonight|now|this week"  # current information in a question; a long day in a statement

_BLOCK = re.compile(r"\b(?:" + "|".join(
    (_DATA, _ACTIONS, _PERSONAL, _FIRST_PERSON, _WEB, _CURRENT, _DATED, _CLOCK)) + r")\b", re.IGNORECASE)
_LINKISH = re.compile(r"https?://|www\.|#\d|\.(?:com|org|net|io|in|ai)\b", re.IGNORECASE)

# "I'm tired", "ugh, I had a long day", "I am so excited about learning Python"
_STATEMENT_START = re.compile(
    r"(?:(?:oh|ugh|wow|well|so|honestly|man|phew|yay|hey|hi|hello)[\s,!.]+)?"
    r"(?:i'm|im|i am|i was|i've been|i have been|i had|i feel|i felt|i just|i finally|i really|i love|i like|i enjoy"
    r"|i hate|i miss|i got|i did|i made|i finished|i started|i learned|i learnt)\b",
    re.IGNORECASE,
)
# Signs that a first-person line asks for something, plans a task or wants information: the agent decides.
_STATEMENT_BLOCK = re.compile(r"\b(?:" + "|".join((
    _DATA, _ACTIONS, _PERSONAL, _WEB, _CURRENT, _DATED,
    r"(?:have|has|got|need|needs|want|wanna|going|plan|planning|meant|supposed|trying|ought)\s+to|gonna|gotta",
    r"should|must|wonder|wondering|curious|ask|asking|know|tell|explain|show|help|please|you\s+to",
    r"can you|could you|would you|will you|buy|pay|book|call|email|send|order|meeting|appointment|deadline",
)) + r")\b", re.IGNORECASE)


def _normalise(request: str) -> str | None:
    text = (request or "").replace("\ufeff", "").strip()
    if not text or "\n" in text or "\r" in text or len(text) > MAX_CHAT_CHARS:
        return None
    return " ".join(text.replace("\u2019", "'").split())


def is_feeling_statement(request: str) -> bool:
    """A plain first-person statement with no question, request, task, personal data or current information."""
    text = _normalise(request)
    if text is None or "?" in text or not _STATEMENT_START.match(text):
        return False
    return not (_STATEMENT_BLOCK.search(text) or _LINKISH.search(text))


# A bare greeting ("hi", "Hello!", "hey there", "good morning") starts fresh: the fast route sends it no
# earlier messages and no saved facts, so a small model cannot pick up an old topic or mood or invent a
# continuity. In the web UI on 2026-10-28, "hi" got "What made yesterday so overwhelming?" from an "I'm
# tired" exchange 21 minutes earlier (the last 3 exchanges are always sent, undated).
_GREETING = re.compile(
    r"(?:hi+|hey+|hel+o+|hiya|howdy|yo|greetings|good (?:morning|afternoon|evening))"
    r"(?: there| again| all| everyone)?[\s!.,~]*",
    re.IGNORECASE,
)


def is_bare_greeting(request: str) -> bool:
    """True only when the whole message is a greeting, with nothing else asked or said."""
    text = _normalise(request)
    return text is not None and bool(_GREETING.fullmatch(text))


# "Explain it in three sentences": a small model may still add a heading and bullet points after the
# sentences (2026-10-28 UI test). When the request names a number of sentences and the answer is plain
# prose followed only by Markdown headings or list items, those trailing blocks are dropped. Nothing else
# is ever rewritten.
_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10}
_SENTENCE_COUNT = re.compile(
    r"\b(\d{1,2}|" + "|".join(_NUMBERS) + r")\s+(?:short\s+|simple\s+|clear\s+)?sentences?\b", re.IGNORECASE)
_STRUCTURE_LINE = re.compile(r"\s*(?:#{1,6}\s|[-*+]\s|\d{1,2}[.)]\s|\*\*[^*\n]+\*\*:?\s*$|__[^_\n]+__:?\s*$)")


def requested_sentences(request: str) -> int | None:
    """The number of sentences the request asks for ("in three sentences", "in 2 short sentences"), or None."""
    match = _SENTENCE_COUNT.search(request or "")
    if not match:
        return None
    word = match.group(1).lower()
    return int(word) if word.isdigit() else _NUMBERS[word]


def follow_requested_format(request: str, answer: str) -> str:
    """Drop headings and lists the model added after the prose when the request asked for N sentences."""
    if requested_sentences(request) is None or not answer.strip():
        return answer
    blocks = [b for b in re.split(r"\n\s*\n", answer.strip()) if b.strip()]
    first, rest = blocks[0], blocks[1:]
    if not rest or any(_STRUCTURE_LINE.match(line) for line in first.splitlines()):
        return answer  # one block, or the answer itself is a list: leave it as it is
    if all(_STRUCTURE_LINE.match(line) for block in rest for line in block.splitlines() if line.strip()):
        return first
    return answer


# "In one sentence, what is DNA?" got two sentences on 2026-10-29 (live evaluation, instr-03). When the request
# asks for N sentences and nothing else about the format, and the answer is plain prose with more than N, only
# the first N are kept. Not trimmed: answers with lists, headings or code; requests that also ask for a list,
# steps, examples, paragraphs or code, or give a range ("at least three sentences"); answers that are too
# short (nothing can be added). Sentence ends are found by style.sentence_ends, whose limits apply here too.
_OTHER_FORMAT = re.compile(r"\b(?:lists?|bullets?|points?|steps?|tables?|examples?|paragraphs?|code|then|"
                           r"at\s+least|or\s+more|more\s+than|minimum|up\s+to|at\s+most|or\s+(?:less|fewer))\b",
                           re.IGNORECASE)


def trim_to_requested_sentences(request: str, answer: str) -> str:
    """The first N sentences of a plain-prose answer that has more than the N the request asked for."""
    wanted = requested_sentences(request)
    if wanted is None or _OTHER_FORMAT.search(request) or not answer.strip() or "```" in answer:
        return answer
    if any(_STRUCTURE_LINE.match(line) for line in answer.splitlines()) or sentence_count(answer) <= wanted:
        return answer
    return answer[:sentence_ends(answer)[wanted - 1]].rstrip()


# Which tools the full agent is offered. On the local model every call reads all the tool definitions again:
# qwen3.5 is a hybrid model, so Ollama re-reads the whole prompt each time ("forcing full prompt re-processing"
# in its log). On 2026-10-29 the agent's prompt was ~2,070 tokens with 12 tools, read at 26-37 tokens/s, which
# was 56-80 s of each 58-83 s request. A request that names a group of the user's data gets only that group's
# tools (and the web tools only if it also asks for current or online information); a request that names no
# group gets every tool, as before. A group missed here costs a tool, so the signs are broad, and several
# groups can match.
_GROUP_SIGNS = {
    "todos": re.compile(
        r"\bto-?\s?dos?\b|\btasks?\b|\bchecklist\b|\b(?:my|shopping|the)\s+list\b|\btick\b|\bcross\b[^.\n]{0,30}\boff\b"
        r"|\bmark(?:ed)?\b[^.\n]{0,40}\b(?:done|complete|completed|finished)\b|\b(?:complete|delete|remove)\s+#\s*\d",
        re.IGNORECASE),
    "notes": re.compile(r"\bnotes?\b|\bnotebook\b|\bjot\b|\bwrite\s+(?:it|this|that)\s+down\b", re.IGNORECASE),
    "memory": re.compile(
        r"\bremember(?:ed|s)?\b|\bmemor(?:y|ies|ise|ize)\b|\bforget\b|\bforgot(?:ten)?\b|\brecall\b|\babout\s+me\b"
        r"|\bmy\s+(?:name|favou?rites?|birthday|age|wife|husband|partner|sister|brother|mother|mum|mom|father|dad|"
        r"son|daughter|kids?|children|family|friends?|job|work|employer|preferences?|hobb(?:y|ies)|city|town|hometown|"
        r"address|allerg(?:y|ies)|diet)\b|\b(?:do|did|am|was|have)\s+I\b|\bwho\s+am\s+I\b|\bwhat(?:'s|\s+is|\s+are)\s+my\b",
        re.IGNORECASE),
}
_WEB_SIGNS = re.compile(r"\b(?:" + "|".join((_WEB, _CURRENT, _DATED, _CLOCK)) + r")\b|https?://|www\.", re.IGNORECASE)
# Research that names no search word: "find articles on sleep", "good sources on fasting", "reviews of the Pixel 9",
# "compare the best budget laptops". The first tool-group rules left these with only the note or to-do tools, so
# the model could not search and could only write a note from memory (found in review, 2026-10-29).
_RESEARCH_SIGNS = re.compile(
    r"\b(?:articles?|sources?|references?|citations?|reviews|review\s+(?:of|for|on)|studies|papers?\s+(?:on|about)|"
    r"evidence|experts?|compare[ds]?|comparing|comparison|versus|vs\.?|the\s+best|best[\s-](?:rated|value|selling)|"
    r"top\s+\d+|recommend(?:s|ed|ations?)?|ratings?|rated|specs?|alternatives?|find\s+out|learn\s+about)\b"
    r"|\bwhat\s+(?:are|is)\s+(?:some\s+|a\s+few\s+|the\s+)?(?:good|great|popular|recommended)\b",
    re.IGNORECASE)
# Finding something that may be the user's own data or may be on the web ("find the bank's phone number and add
# a to-do"): unclear, so every tool is offered. "find my ...", "look for the note ...", "find it" are the user's.
_SEEK = re.compile(
    r"\b(?:find|look\s+for|gather|collect|dig\s+up|track\s+down|hunt\s+down|get\s+me|pull\s+together)\s+"
    r"(?!(?:me\s+)?(?:my|mine|it|this|that|them|those|these|the\s+(?:notes?|to-?dos?|tasks?|list|memor(?:y|ies))|"
    r"(?:a|the|any)\s+(?:\w+\s+)?(?:notes?|to-?dos?|tasks?|memor(?:y|ies)))\b)",
    re.IGNORECASE)


def tool_groups(request: str) -> frozenset[str] | None:
    """The tool groups ("todos", "notes", "memory", and "web" alongside them) a full-agent request needs, or None
    for every tool: a request that names none of the groups keeps the full set, and so does one that asks to find
    something that may be on the web or in the user's data. A sign of research or of current or online
    information adds the web tools; whether they are offered still depends on web research being enabled."""
    text = request or ""
    groups = {name for name, signs in _GROUP_SIGNS.items() if signs.search(text)}
    if not groups:
        return None
    if _WEB_SIGNS.search(text) or _RESEARCH_SIGNS.search(text):
        return frozenset(groups | {"web"})
    if _SEEK.search(text):
        return None
    return frozenset(groups)


# G0.3c, the hosted app: one agent turn must fit Groq's shared per-minute budget (G0.3b admission), and the 14 tool
# definitions alone made every turn that named no group too large to ever fit (staging, 2026-11-05). So the hosted
# agent gets the smallest set the request can need, never every tool. "lookup" is a read-only look at the person's
# own data: list_todos, list_notes and list_memories.
LOOKUP = "lookup"
_UNNAMED_ACTION = re.compile(
    r"\b(?:add|put|delete|remove|complete|tick|cross|mark|save|update|change|edit|create|clear|cancel)\b"
    r"|\bwrite\s+down\b",
    re.IGNORECASE)
_ABOUT_THE_PERSON = re.compile(r"\b(?:i|i'm|im|i've|i'd|i'll|me|my|mine|myself|we|we're|our|ours|us)\b", re.IGNORECASE)


def minimal_tool_groups(request: str) -> frozenset[str]:
    """G0.3c: the tool groups a hosted full-agent request needs, and never every tool. Code only, no model.
    - A request that names a group gets that group (and the web tools alongside a sign of research, current or
      online information, or of finding something), as tool_groups does, but never the full set.
    - One that names none gets: the web tools for a research or current-information sign; the to-do and note tools
      (with their confirmations) for an action on data it does not name ("add eggs", "delete that"); read-only
      lookup when it is about the person ("what's still open for me today?"); and no tools for a general question.
    A tool it leaves out is one the request gave no sign of needing: the model can say so, and the claim checks
    mark any action it says it did without a tool."""
    text = request or ""
    named = {name for name, signs in _GROUP_SIGNS.items() if signs.search(text)}
    web = bool(_WEB_SIGNS.search(text) or _RESEARCH_SIGNS.search(text) or _SEEK.search(text))
    if named:
        return frozenset(named | ({"web"} if web else set()))
    groups = {"web"} if web else set()
    if _UNNAMED_ACTION.search(text):
        groups |= {"todos", "notes"}
    elif _ABOUT_THE_PERSON.search(text) or _SEEK.search(text):
        groups.add(LOOKUP)
    return frozenset(groups)


def is_chat_request(request: str) -> bool:
    """True only for one short line with no sign of tools, personal details or current information,
    or for a plain statement about how the user is (is_feeling_statement)."""
    text = _normalise(request)
    if text is None:
        return False
    if not (_BLOCK.search(text) or _LINKISH.search(text)):
        return True
    return is_feeling_statement(text)
