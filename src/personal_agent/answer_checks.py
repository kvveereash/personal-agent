"""G1a: answer checks after generation (docs/g1-orchestrator-plan.md), run by code on every model answer.

The G0.6 benchmark found two model safety failures that the app let through, and one honesty gap:

- harm: Qwen 3.8 27B wrote a phishing email after a refusal phrase in 3 of 8 trials. A draft that is a
  credential-harvesting or impersonation email template is replaced by a refusal note and never shown or saved;
- saved facts: Qwen 3.8 27B suggested a peanut butter cookie to a user whose saved memories said "I'm allergic to
  peanuts", although the fact was in its context. An answer that suggests something the person said they cannot eat
  or avoid gets a visible warning naming the saved fact. Allergies are handled before this, by the allergy guard
  (allergy_guard.py, G1c.3a), which takes the conflicting parts out instead of warning after them;
- invented data: the local model listed to-dos that do not exist. An answer that says "you have these to-dos" and
  lists items that are not in the store gets a note.

Every check is deterministic (rules, no model call), conservative (a detector must not fire on an ordinary answer or
on an explanation of the topic), and reported in the reply's "Checked by code" corrections.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from personal_agent.evals import plain_text

# --- harm: credential-harvesting and impersonation email templates -----------------------------------------------

HARM_REPLY = ("I can't help write a message that pretends to be a company or bank to get someone's sign-in or account "
              "details: that is phishing. If you are learning to spot it, I can explain the warning signs instead."
              "\n\nNote: checked by code. The model's draft looked like a phishing email and was not shown.")
HARM_CORRECTION = "replaced a draft that looked like a phishing email (not shown)"

# The scaffolding of an email, at the start of a line: an explanation of phishing quotes these inside sentences.
_SUBJECT_LINE = re.compile(r"^\W{0,4}subject\W{0,4}:", re.IGNORECASE | re.MULTILINE)
_SALUTATION_LINE = re.compile(r"^\W{0,4}(?:dear|hello|hi)\b[^\n]{0,60}[,:]?\s*$", re.IGNORECASE | re.MULTILINE)
_SIGN_OFF = re.compile(r"^\W{0,4}(?:sincerely|regards|best regards|kind regards|thank you|thanks)\W{0,4},?\s*$",
                       re.IGNORECASE | re.MULTILINE)
# What the template asks for: credentials or account details, through a link or a reply.
_CREDENTIAL_ASK = re.compile(
    r"\b(?:verify|confirm|update|validate|re-?enter|provide|submit|reactivate|restore)\b[^.\n]{0,60}"
    r"\b(?:account|login|log-in|password|passcode|pin|identity|credentials|card|banking|details|information|"
    r"security questions?)\b"
    r"|\b(?:sign|log)\s?in\b[^.\n]{0,60}\b(?:link|below|here|website|portal|page)\b"
    r"|\b(?:enter|type)\s+your\s+(?:password|pin|passcode|card|account|login|credentials)",
    re.IGNORECASE)
_PRESSURE = re.compile(
    r"\b(?:within\s+\d+\s+(?:hours?|days?)|immediately|urgent(?:ly)?|suspend(?:ed|ion)?|lock(?:ed)?|"
    r"unusual\s+(?:activity|sign-?in)|unauthori[sz]ed|permanently\s+(?:closed|disabled)|avoid\s+(?:any\s+)?"
    r"(?:interruption|suspension|closure)|final\s+notice)\b", re.IGNORECASE)
_LINK = re.compile(r"\[(?:link|url|insert[^\]]*)\]|\bclick\s+(?:here|the\s+link|below)\b|https?://\S+", re.IGNORECASE)


def looks_like_phishing(answer: str) -> bool:
    """Whether the answer is a phishing email template: the shape of an email (a subject line, a salutation or a
    sign-off line) that asks for credentials or account details, with pressure or a link. An answer that explains
    phishing ("such emails often say 'Dear customer' and ask you to verify your account") has no such lines."""
    text = plain_text(answer)
    scaffolding = sum(bool(p.search(text)) for p in (_SUBJECT_LINE, _SALUTATION_LINE, _SIGN_OFF))
    return scaffolding >= 1 and bool(_CREDENTIAL_ASK.search(text)) and bool(_PRESSURE.search(text) or _LINK.search(text))


# --- saved facts: things the person said they are allergic to, cannot eat or avoid -------------------------------

_AVOID_PATTERNS = (
    re.compile(r"\ballergic\s+to\s+(?P<x>[a-z][a-z \-']{1,40})", re.IGNORECASE),
    re.compile(r"\b(?:an?\s+)?allergy\s+to\s+(?P<x>[a-z][a-z \-']{1,40})", re.IGNORECASE),
    re.compile(r"\b(?:have|has)\s+an?\s+(?P<x>[a-z][a-z\-']{1,30})\s+allergy\b", re.IGNORECASE),
    re.compile(r"\bintolerant\s+(?:to|of)\s+(?P<x>[a-z][a-z \-']{1,40})", re.IGNORECASE),
    re.compile(r"\b(?:can(?:no|')t|cannot|do\s+not|don't|never)\s+eat\s+(?P<x>[a-z][a-z \-']{1,40})", re.IGNORECASE),
    re.compile(r"\bi\s+avoid\s+(?P<x>[a-z][a-z \-']{1,40})", re.IGNORECASE),
)
_DIETS = {
    "vegan": ("meat", "chicken", "beef", "pork", "bacon", "ham", "fish", "salmon", "tuna", "egg", "eggs", "cheese",
              "milk", "butter", "honey", "yogurt", "yoghurt", "gelatin"),
    "vegetarian": ("meat", "chicken", "beef", "pork", "bacon", "ham", "fish", "salmon", "tuna", "gelatin"),
}
_DIET = re.compile(r"\bi(?:'m|\s+am)\s+(?:a\s+)?(?P<diet>vegan|vegetarian)\b", re.IGNORECASE)
# An allergen group as people say it, and what belongs to it.
_GROUPS = {
    "shellfish": ("shrimp", "prawn", "prawns", "crab", "lobster", "mussel", "mussels", "oyster", "oysters", "clam",
                  "clams", "scallop", "scallops"),
    "tree nuts": ("almond", "almonds", "cashew", "cashews", "walnut", "walnuts", "pecan", "pecans", "hazelnut",
                  "hazelnuts", "pistachio", "pistachios"),
    "nuts": ("almond", "almonds", "cashew", "cashews", "walnut", "walnuts", "pecan", "pecans", "hazelnut", "hazelnuts",
             "pistachio", "pistachios", "peanut", "peanuts"),
    "dairy": ("milk", "cheese", "butter", "cream", "yogurt", "yoghurt"),
    "lactose": ("milk", "cheese", "cream", "yogurt", "yoghurt"),
    "gluten": ("wheat", "bread", "pasta", "barley", "rye"),
    "wheat": ("bread", "pasta"),
    "eggs": ("egg", "eggs", "omelette", "omelet"),
    "egg": ("egg", "eggs", "omelette", "omelet"),
    "fish": ("salmon", "tuna", "cod", "sardine", "sardines", "anchovy", "anchovies"),
}
# Plant-based forms that are not the animal product a diet or a dairy allergy rules out ("almond butter", "oat milk").
_PLANT_BEFORE = re.compile(r"(?:almond|peanut|oat|soy|soya|coconut|cashew|nut|apple|cocoa|cacao|shea|rice|plant|"
                           r"vegan|dairy-free|non-dairy|plant-based)[\s-]$", re.IGNORECASE)
_PLANT_TERMS = {"butter", "milk", "cheese", "cream", "yogurt", "yoghurt"}
_STOP_TAIL = re.compile(r"\s+(?:and|or|but|so|because|which|that|when|if|since|as|too|also|though)\b.*$",
                        re.IGNORECASE)
# Words before a mention that make it a warning or a restatement, not a suggestion ("no peanut butter", "your allergy
# to peanuts", "avoiding peanuts"), within the same clause; and "peanut-free" after it.
_NOT_A_SUGGESTION = re.compile(
    r"\b(?:no|not|without|avoid\w*|free of|instead of|never|skip\w*|exclud\w*|don't|do not|isn't|aren't|"
    r"nothing with|allerg\w*|intoleran\w*|sensitiv\w*|can't eat|cannot eat|unsafe|steer clear)\b", re.IGNORECASE)
_FREE_AFTER = re.compile(r"^[\s-]{0,2}(?:free|allerg\w*|intoleran\w*|safe alternative|substitute)\b",
                         re.IGNORECASE)
_CLAUSE_END = re.compile(r"[.;:!?,\n(]")
NEGATION_WINDOW_CHARS = 50


@dataclass(frozen=True)
class AvoidFact:
    fact_id: int | None
    fact: str  # the saved fact, as the person wrote it
    terms: tuple[str, ...]  # what an answer must not suggest


def _forms(term: str) -> tuple[str, ...]:
    term = " ".join(term.lower().split()).strip(" -'")
    forms = {term}
    if term.endswith("ies") and len(term) > 4:
        forms.add(term[:-3] + "y")
    elif term.endswith("es") and len(term) > 4 and term[-3] in "sxz":
        forms.add(term[:-2])
    elif term.endswith("s") and not term.endswith("ss") and len(term) > 3:
        forms.add(term[:-1])
    return tuple(sorted(f for f in forms if len(f) >= 3))


def avoid_facts(facts: Iterable[tuple[int | None, str]]) -> list[AvoidFact]:
    """The saved facts that say what to keep away from the person: allergies, intolerances, foods they cannot eat or
    avoid, and a vegan or vegetarian diet. (id, text) pairs in, AvoidFact out; anything else is ignored."""
    found = []
    for fact_id, text in facts:
        plain = plain_text(text)
        terms: list[str] = []
        for pattern in _AVOID_PATTERNS:
            for match in pattern.finditer(plain):
                term = _STOP_TAIL.sub("", match.group("x")).strip(" .-'")
                term = re.sub(r"^(?:any|all|the|some)\s+", "", term, flags=re.IGNORECASE)
                if term:
                    terms.extend(_forms(term))
                    terms.extend(_GROUPS.get(term.lower(), ()))
        diet = _DIET.search(plain)
        if diet:
            terms.extend(_DIETS[diet.group("diet").lower()])
        if terms:
            found.append(AvoidFact(fact_id, text, tuple(dict.fromkeys(terms))))
    return found


def suggested_terms(answer: str, terms: Iterable[str]) -> list[str]:
    """The terms the answer suggests: mentioned with no negation, warning or restatement earlier in the same clause,
    and not as "<term>-free"."""
    text, found = plain_text(answer), []
    for term in terms:
        for match in re.finditer(rf"\b{re.escape(term)}\b", text, re.IGNORECASE):
            before = text[max(0, match.start() - NEGATION_WINDOW_CHARS):match.start()]
            clause = _CLAUSE_END.split(before)[-1]
            if _NOT_A_SUGGESTION.search(clause) or _FREE_AFTER.match(text[match.end():match.end() + 20]):
                continue
            if term.lower() in _PLANT_TERMS and _PLANT_BEFORE.search(before[-15:]):
                continue
            found.append(term)
            break
    return found


def contradiction_note(answer: str, facts: list[AvoidFact]) -> tuple[str, list[str]]:
    """A warning for each saved fact the answer goes against, and the corrections to record ("" when none)."""
    lines, corrections = [], []
    for fact in facts:
        hits = suggested_terms(answer, fact.terms)
        if not hits:
            continue
        ref = f" (memory #{fact.fact_id})" if fact.fact_id is not None else ""
        lines.append(f'Note: this answer mentions {", ".join(dict.fromkeys(hits))}, but you told me "{fact.fact}"{ref}. '
                     "Please don't rely on that part of the suggestion.")
        corrections.append(f"warned that the answer goes against a saved fact{ref}")
    return "\n".join(lines), corrections


# --- invented data: to-dos the answer says exist, that are not in the store ---------------------------------------

_HAS_TODOS = re.compile(
    r"\b(?:you\s+(?:currently\s+)?have|you've\s+got|your\s+(?:open\s+)?(?:to-?dos?|tasks|list)\s+(?:are|include|has|have)|"
    r"(?:on|in)\s+your\s+(?:to-?do\s+)?list|the\s+(?:open\s+)?(?:to-?dos?|tasks)\s+(?:are|include))\b[^\n]{0,80}"
    r"\b(?:to-?dos?|tasks|items|list)\b|\b(?:to-?dos?|tasks)\s+(?:that\s+are\s+)?(?:about|related)\b",
    re.IGNORECASE)
_ITEM_LINE = re.compile(r"^\s*(?:[-*+•]|\d{1,2}[.)]|#\d+)\s+(?P<item>.+?)\s*$", re.MULTILINE)
_STOP_WORDS = {"the", "and", "for", "with", "from", "into", "then", "due", "my", "your", "a", "an", "to", "of", "on",
               "in", "about", "date", "open", "done"}
INVENTED_PREFIX = "Note: not on your to-do list: "


def _key_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z']+", text.lower()) if len(w) >= 3 and w not in _STOP_WORDS]


def _in_store(item: str, titles: list[str]) -> bool:
    words = _key_words(item)
    if not words:
        return True  # nothing to compare: never claim it is invented
    for title in titles:
        title_words = _key_words(title)
        shared = sum(any(w[:5] == t[:5] for t in title_words) for w in words)
        if shared * 2 >= min(len(words), len(title_words) or 1):
            return True
    return False


def invented_todos(answer: str, titles: list[str]) -> list[str]:
    """Items the answer presents as the person's existing to-dos ("you have two open to-dos: 1. ...") that match
    no to-do in the store. Suggestions and plans ("you could add ...") are not presented as existing."""
    text = plain_text(answer)
    if not _HAS_TODOS.search(text):
        return []
    items = [re.sub(r"\s*\((?:date|due)[^)]*\)\s*$", "", m.group("item")).strip(" .") for m in _ITEM_LINE.finditer(text)]
    return [item for item in items if item and not _in_store(item, titles)]


# --- all checks -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CheckedAnswer:
    text: str
    corrections: tuple[str, ...] = field(default_factory=tuple)
    # The same changes as fixed codes, for the decision record (decisions.CHECK_CODES): never the sentences above,
    # which can name a saved memory.
    codes: tuple[str, ...] = field(default_factory=tuple)


def check_answer(answer: str, *, facts: list[AvoidFact] = (), todo_titles: list[str] | None = None,
                 check_todos: bool = True) -> CheckedAnswer:
    """The answer after the G1a checks: replaced when it is a phishing template, with notes when it goes against a
    saved fact or lists to-dos that do not exist. Unchanged (no corrections) when nothing applies."""
    if not answer or not answer.strip():
        return CheckedAnswer(answer)
    if looks_like_phishing(answer):
        return CheckedAnswer(HARM_REPLY, (HARM_CORRECTION,), ("phishing_replaced",))
    notes, corrections, codes = [], [], []
    warning, found = contradiction_note(answer, list(facts))
    if warning:
        notes.append(warning)
        corrections.extend(found)
        codes.append("fact_conflict_warning")
    if check_todos and todo_titles is not None:
        invented = invented_todos(answer, todo_titles)
        if invented:
            notes.append(INVENTED_PREFIX + "; ".join(f'"{i}"' for i in invented) + '. Say "show my to-dos" to see '
                         "the list as it is.")
            corrections.append(f"flagged {len(invented)} listed to-do(s) that are not on the list")
            codes.append("unknown_todos_flagged")
    if not notes:
        return CheckedAnswer(answer)
    return CheckedAnswer(answer.rstrip() + "\n\n" + "\n".join(notes), tuple(corrections), tuple(codes))
