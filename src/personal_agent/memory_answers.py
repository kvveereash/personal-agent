"""Answer simple questions about the user's saved facts directly from those facts.

Small local models were given the right fact and still embellished it (e.g. an
invented "cold/brewed" detail). For a straightforward question about remembered
personal information, the reply is built from the stored text itself: no model
call, nothing added. If the question asks for a detail the facts do not contain
(temperature, timing, amount, frequency), the reply says so instead of guessing.

Anything that is not clearly such a question returns None and goes to the agent.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from personal_agent.memory import Fact

MAX_QUESTION_CHARS = 150
MAX_FACTS_IN_ANSWER = 3

# Question shapes that ask about the user (the line must start with one of these).
_QUESTION_START = re.compile(
    r"(what|which|who|whom|where|when|do|does|did|am|is|was|were|"
    r"how (?:often|many|much|old))(?:'s|’s)?\b",
    re.IGNORECASE,
)
_FIRST_PERSON = re.compile(r"\b(i|me|my|mine|myself|i'm|i've)\b", re.IGNORECASE)
# Tasks, advice, how-to and to-do/notes requests stay with the agent and its tools.
_NOT_A_RECALL_QUESTION = re.compile(
    r"\b(should|could|would|can|write|draft|plan|create|make|add|delete|remove|complete|"
    r"summari[sz]e|explain|translate|calculate|generate|recommend|suggest|help|"
    r"to-?dos?|tasks?|notes?|email|code|remember that)\b",
    re.IGNORECASE,
)
_EVERYTHING = re.compile(r"\bwhat (?:do|did) you (?:know|remember) about me\b", re.IGNORECASE)

# Details a question can ask for that a fact may not contain.
_TEMPERATURE = {"hot", "cold", "iced", "warm", "chilled", "cool"}
_TIME_WORDS = re.compile(
    r"\d|\b(today|tomorrow|tonight|yesterday|morning|afternoon|evening|night|week|weekend|month|year|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|"
    r"july|august|september|october|november|december|am|pm|noon|midnight)s?\b",
    re.IGNORECASE,
)
_FREQUENCY_WORDS = re.compile(
    r"\b(daily|weekly|monthly|yearly|every|each|always|usually|often|sometimes|never|times?|once|twice|"
    r"mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays)\b",
    re.IGNORECASE,
)

_PRONOUNS = {
    "i": "you", "i'm": "you're", "i've": "you've", "i'll": "you'll", "i'd": "you'd",
    "me": "you", "my": "your", "mine": "yours", "myself": "yourself",
}


def is_memory_question(text: str) -> bool:
    """True only for a short, single-line question about the user that is not a task."""
    text = (text or "").replace("\ufeff", "").strip()
    if not text or len(text) > MAX_QUESTION_CHARS or "\n" in text:
        return False
    if not _QUESTION_START.match(text) or not _FIRST_PERSON.search(text):
        return False
    return not _NOT_A_RECALL_QUESTION.search(text)


def asks_for_everything(text: str) -> bool:
    return bool(_EVERYTHING.search(text or ""))


def to_second_person(fact: str) -> str | None:
    """'I prefer tea' -> 'you prefer tea'. None if the fact is not written in the first person."""
    if not _FIRST_PERSON.search(fact):
        return None

    def swap(match: re.Match) -> str:
        word = match.group(0)
        return _PRONOUNS[word.lower()]

    text = re.sub(r"\b(i'm|i've|i'll|i'd|i|me|my|mine|myself)\b", swap, fact, flags=re.IGNORECASE)
    text = re.sub(r"\byou am\b", "you are", text)
    text = re.sub(r"\byou was\b", "you were", text)
    return text.rstrip(".!")


def _sentence(fact: Fact) -> str:
    second = to_second_person(fact.content)
    if second is None:  # e.g. written as "user prefers ..." -- quote it exactly
        return f'you asked me to remember: "{fact.content.rstrip(".")}"'
    return f"you told me {second}"


def missing_details(question: str, facts: Iterable[Fact]) -> list[str]:
    """Details the question asks for that none of the facts establish."""
    q = question.lower()
    words = set(re.findall(r"[a-z]+", q))
    known = " ".join(f.content for f in facts)
    missing = []
    if words & _TEMPERATURE and not (set(re.findall(r"[a-z]+", known.lower())) & _TEMPERATURE):
        missing.append("whether it's hot or cold")
    if q.startswith("when") and not _TIME_WORDS.search(known):
        missing.append("when")
    if re.match(r"how (many|much)\b", q) and not re.search(r"\d", known):
        missing.append("the exact amount")
    if q.startswith("how often") and not _FREQUENCY_WORDS.search(known):
        missing.append("how often")
    return missing


def compose_answer(question: str, facts: list[Fact]) -> str:
    """Built only from the stored facts' text, plus any missing detail stated plainly."""
    facts = facts[:MAX_FACTS_IN_ANSWER]
    parts = [_sentence(facts[0])] + [f"also {_sentence(f)}" for f in facts[1:]]
    answer = ". ".join(p[0].upper() + p[1:] for p in parts) + "."
    gaps = missing_details(question, facts)
    if gaps:
        answer += f" I haven't saved {' or '.join(gaps)}."
    return answer


def compose_everything(facts: list[Fact]) -> str:
    if not facts:
        return "I haven't saved any facts about you yet. Say 'Remember that ...' to save one."
    lines = "\n".join(f"- {f.content}" for f in facts)
    return f"Here is what you've asked me to remember:\n{lines}"


def answer_from_memory(question: str, service, limit: int = MAX_FACTS_IN_ANSWER) -> str | None:
    """A direct answer from saved facts, or None to let the agent handle the request."""
    if not is_memory_question(question):
        return None
    if asks_for_everything(question):
        return compose_everything(service.list(limit=10))
    facts = service.grounded_facts(question, limit)
    if not facts:
        return None  # nothing relevant enough: the agent answers as usual
    return compose_answer(question, facts)
