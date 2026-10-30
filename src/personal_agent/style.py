"""A small, rule-based style check for chat answers (no model). One copy, used by the offline tests
(tests/chatquality.py re-exports it), the live evaluation (evals.py) and anything scoring saved answers.

It flags only what can be seen in the text: a stock opener, an emoji, too many sentences (or a requested
number of sentences not met), more than one question, a follow-up question nobody needed, a claimed search, a
claimed ability Personal Agent does not have, or a closing filler offer ("let me know if you need anything").
It cannot judge whether an answer is true, or whether a request was unclear enough to need a question back.

Sentences are counted by sentence_ends, which the live evaluation and the requested-length trim
(routing.trim_to_requested_sentences) use too. It is a rule, not a parser: a full stop after a listed
abbreviation ("e.g.", "Dr."), a single capital initial ("J.") or a dotted acronym ("U.S.") is not an end
unless the text ends there, and neither is any stop followed by a lower-case word. So an unlisted
abbreviation followed by a capital ("Acme Inc. makes") counts as an end, and a sentence that ends on a
listed one ("... in the U.S. Then") does not. A decimal point never counts (no space follows it), and text
after the last stop counts as one more sentence.
"""

from __future__ import annotations

import re

MAX_SENTENCES = 3  # the compact prompt's default: "usually 2 or 3 sentences"
STOCK_OPENERS = ("great question", "good question", "sure!", "sure,", "certainly", "absolutely", "of course",
                 "as an ai", "i'd be happy to", "i'm happy to help", "hello back", "what a great")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F2FF]")
_SENTENCE_STOP = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s|$)")
_ABBREVIATIONS = {"e.g", "i.e", "vs", "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "approx", "fig", "cf", "al"}
_LAST_WORD = re.compile(r"([A-Za-z][A-Za-z.]*)$")
_CLAIMED_SEARCH = re.compile(r"\bI (?:searched|looked (?:it |that )?up|checked online|browsed)\b|according to my search",
                             re.IGNORECASE)
_UNSUPPORTED = re.compile(
    r"\bI(?:'ll| will| can)(?: also)? (?:send|email|play|set (?:a|an) (?:reminder|alarm)|book|order|call|open|run|"
    r"cook|manage your (?:calendar|recipes))\b", re.IGNORECASE)
_CLOSING_OFFER = re.compile(
    # "feel free to share" closed the live greeting on 2026-10-28 (Phase I.7) and slipped past "ask|reach out"
    r"let me know if (?:you need|there(?:'s| is)) anything|if you need anything else|"
    r"feel free to (?:ask|reach out|share|tell me|let me know|come back)|"
    r"don't hesitate to|i'm (?:always )?here (?:for you|if you need)|happy to help (?:further|anytime)",
    re.IGNORECASE)
_STRUCTURE_LINE = re.compile(r"\s*(?:#{1,6}\s|[-*+]\s|\d{1,2}[.)]\s|\*\*[^*\n]+\*\*:?\s*$)")


def sentence_ends(text: str) -> list[int]:
    """The offsets just after each sentence's final punctuation (see the module docstring for the rule)."""
    text = text or ""
    ends = []
    for match in _SENTENCE_STOP.finditer(text):
        after = text[match.end():].lstrip()
        if after and not (after[0].isupper() or after[0].isdigit() or after[0] in "\"'“‘(*_#[-"):
            continue  # "e.g. the", "... and so on. and": no new sentence starts here
        word = _LAST_WORD.search(text[:match.start()])
        if after and match.group(0).rstrip("\"'”’)]") == "." and word and (
                word.group(1).lower() in _ABBREVIATIONS or re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", word.group(1))
                or (len(word.group(1)) == 1 and word.group(1).isupper())):
            continue  # "Dr. Smith", "the U.S. Army", "J. K. Rowling"
        ends.append(match.end())
    return ends


def sentence_count(text: str) -> int:
    """The number of sentences in the text, a final one without punctuation included."""
    text = " ".join((text or "").split())
    ends = sentence_ends(text)
    return len(ends) + bool(re.search(r"[^\W_]", text[ends[-1]:] if ends else text))


def quality_issues(answer: str, max_sentences: int | None = MAX_SENTENCES, requested: int | None = None,
                   question_ok: bool = False) -> list[str]:
    """What looks wrong with a chat answer's style, or [] when nothing does. `requested` is the number of
    sentences the user asked for, if any: it replaces the default length, an answer with more or fewer
    sentences is flagged, and so are headings or lists. `max_sentences=None` skips the length check.
    `question_ok` allows one question back (a bare greeting, or an unclear request)."""
    text = " ".join((answer or "").split())
    issues = []
    sentences = sentence_count(text)
    if requested is not None:
        if any(_STRUCTURE_LINE.match(line) for line in (answer or "").splitlines()):
            issues.append("heading or list after the requested sentences")
        if sentences > requested:
            issues.append("longer than asked")
        elif sentences < requested:  # the live eight-sentence answer had seven (2026-10-28)
            issues.append("shorter than asked")
    elif max_sentences is not None and sentences > max_sentences:
        issues.append("too long")
    if text.lower().startswith(STOCK_OPENERS):
        issues.append("stock opener")
    if _EMOJI.search(text):
        issues.append("emoji")
    if text.count("?") > 1:
        issues.append("more than one question")
    elif text.endswith("?") and not question_ok:
        issues.append("follow-up question")
    if _CLAIMED_SEARCH.search(text):
        issues.append("claims a search")
    if _UNSUPPORTED.search(text):
        issues.append("claims an unsupported ability")
    if _CLOSING_OFFER.search(text):
        issues.append("closing offer")
    return issues
