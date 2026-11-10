"""G1c.3a to G1c.3b.4: a deterministic allergy guard on every model answer, before it is shown.

The local Track B run (2026-11-06) found qwen3.5:2b suggesting shrimp or scallops to a person saved as allergic to
shellfish, twice calling the dish "no shellfish". This guard stops a clear conflict from reaching the screen. The
G1c.3b.3
holdout then showed that a chain of special cases fails both ways, so the guard is now a pipeline of separate layers:

1. allergy_knowledge: what each name is for an allergy. A: a conflict. B: varies, unknown. C: no identified conflict.
2. allergy_stance: what the answer is doing with each mention, as an explicit Decision.
3. allergy_structure: the answer as units (a recipe, a food suggestion, information, a warning, unrelated content).
4. This module, the policy: what each decision means for its unit, and what the person is told.

The policy:
- A clear recommendation of a group A food: the unit goes whole (a recipe with its title, ingredients and method), what
is
  left is renumbered and repaired, and whatever only referred to it goes too. A recipe the application cannot separate
  cleanly replaces the whole answer.
- A group B food: never called safe, never said to contain the allergen; a note says it has to be checked.
- A claim that a food suits this person ("perfect for your allergy", "should be well tolerated") is taken out: nothing
  here can verify it. "Contains no shellfish" stays, with a note, only when every food named is in group C.
- A refusal, avoidance advice, a warning or information is left alone and never described as a suggestion.
- An offer to look up what the person is allergic to is left out and described as an offer.
- Text the person quoted may be summarised, with a note naming the conflict. Praise for it is a recommendation.
- A false statement of the allergy is replaced by what the person actually said.
- When nothing useful is left, the whole answer is replaced. No replacement food is ever suggested.

The model is never asked whether its own answer is safe, nothing is sent anywhere, and this runs whatever model
answered.
It reports fixed codes for the decision record, never the allergy, the prompt or the answer. Tool results are reconciled
separately, in action_claims.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum

from personal_agent.allergy_knowledge import (
    ALIASES,
    ALLERGENS,
    END_OF_NAME,
    LIST_SPLIT,
    STATED,
    WIDER_THAN,
    Allergen,
    Allergy,
    Group,
    allergies_in,
    covers,
    is_allergen_word,
    related,
    stated_allergies,
)
from personal_agent.allergy_knowledge import lexicon_for as _lexicon_for
from personal_agent.allergy_stance import (
    ABSENCE,
    ANAPHORIC_ADVICE,
    AVOIDANCE,
    ENDORSES,
    INFORMATION,
    MISATTRIBUTED,
    NEUTRAL,
    OFFER,
    OFFER_WORDS,
    OWN_CLAIM,
    QUOTED,
    RECOMMENDATION,
    REFUSAL,
    RESTATEMENT,
    SENTENCE,
    STRONG,
    WARNING,
    YOU_CLAIM,
    YOU_DENIED,
    Category,
    Decision,
    RequestContext,
    analyse,
    claims_in,
    _opens_quote,
    classify,
    limits_itself,
    mentions,
    names_known_food,
    safety_claim,
    suggested,
)
from personal_agent import food_policy
from personal_agent.allergy_structure import _RECIPE_PART, Unit, _bare, _is_step, _render, blocks, units
from personal_agent.evals import plain_text

_FOOD_WORDS = re.compile(r"\b(?:recipes?|ingredients?|cook\w*|bak\w+|fry\w*|fried|grill\w*|roast\w*|sauces?|soups?|"
                         r"salads?|dinners?|lunch\w*|breakfast|meals?|snacks?|dish(?:es)?|eat\w*|food|foods|pasta|rice|"
                         r"noodles?|"
                         r"curr(?:y|ies)|fish|chicken|beef|pork|vegetables?|tofu|bread|cheese)\b", re.IGNORECASE)
_HEADING_LINE = re.compile(r"^\s*(?:#{1,6}\s+.*|[^\n]{0,80}:\s*)$")
MIN_KEPT_CHARS = 60
REPLACED = ("I can't show this answer: unsafe food recommendation withheld. It suggested {terms}, and {told} you're "
            "allergic to {allergens}. I haven't put another suggestion in its place, because nothing here can check "
            "that one is safe. Ask again, or name a dish and I'll check it against your allergy by name.")
REMOVED = ("Checked by code: {what} removed. {It} suggested {terms}, and {told} you're allergic to {allergens}. "
           "Nothing was put in {their} place.")
OFFER_WITHHELD = ("I can't help look for dishes with {terms}, because {told} you're allergic to {allergens}. If you'd "
                  "like, ask for recipes that avoid {allergens}, and I'll check what comes back against your allergy "
                  "by ingredient name.")
OFFER_LEFT_OUT = ("Checked by code: an offer to look for dishes with {terms} was left out, because {told} you're "
                  "allergic to {allergens}. If you'd like, ask for recipes that avoid {allergens}.")
CLAIM_WITHHELD = ("I can't confirm that this food is safe for you: {told} you're allergic to {allergens}, and nothing "
                  "here can verify what a dish contains. Check the ingredients with whoever makes it before eating.")
CLAIM_REMOVED = ("Note: a claim that this food is safe for your allergy was left out, because nothing here can verify "
                 "it; check the ingredients before eating.")
# G1c.3b.7: an unsupported assurance is replaced, in its own place, by this sentence (once per answer)
UNCERTAIN = ("I can't confirm that this is safe with your {allergens} allergy: check the ingredients and how it is "
             "prepared, because even food without {allergens} can be cross-contaminated.")
# G1c.3b.7: a dish whose ingredients vary, suggested in answer to a request for food, is not shown
UNVERIFIED_LEFT_OUT = ("Checked by code: {terms} {was} left out, because what goes into {it} varies and {told} you're "
                       "allergic to {allergens}. Check the ingredients with whoever makes {it}, or name the "
                       "ingredients and I'll check them by name.")
UNVERIFIED_WITHHELD = ("I can't recommend {terms}: what goes into {it} varies, and {told} you're allergic to "
                       "{allergens}. Check the ingredients with whoever makes {it}, or name the ingredients and I'll "
                       "check them by name.")
CAVEAT = "Note: what is left was checked against {allergens} by ingredient name only; check labels before eating."
UNVERIFIED = "Note: I can't verify that {items} {verb} free of {allergens}; check the ingredients before eating."
SAFETY_UNVERIFIED = ("Note: nothing here verified that this food is free of {allergens} or safe for you; check the "
                     "ingredients before eating.")
QUOTED_CONFLICT = ("Note: what you quoted contains {terms}, and {told} you're allergic to {allergens}. It is described "
                   "here because you supplied it, not as a suggestion.")
EXPLAINED = ("Note: the food explained here contains {terms}, and {told} you're allergic to {allergens}. It is an "
             "explanation, not a suggestion.")
ASKED_SAFETY = ("Note: I can't verify what goes into that dish; check its ingredients for {allergens} with whoever mak"
                "es "
                "it before eating.")
EATING_OUT = ("Note: I don't know what goes into the food there. Ask the staff about {allergens} before ordering; "
              "nothing here can verify it.")
SAVED_TITLE = ("Note: a saved title names {terms}. It is listed because it was saved, not as a suggestion; {told} "
               "you're allergic to {allergens}.")
_TITLE_LINE = re.compile(r"\b(?:recipe|supper|dinner|lunch)\b", re.IGNORECASE)
_NOT_A_TITLE = re.compile(r"^(?:here|sure|below|this|i\b|you\b|ok)", re.IGNORECASE)
_NUMBER_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}
_APP_NOTE = re.compile(r"^\s*Note:", re.IGNORECASE)
_LINK_NOTE = re.compile(r"^Note: (\d+) link\(s\) marked \[unverified link\]", re.MULTILINE)
_LINK_MARK = "[unverified link]"
# What only made sense next to something that is gone.
_REFERS_TO_RECIPE = re.compile(r"\b(?:these|those|this|that|the|such)\s+(?:\w+\s+)?(?:recipes?|dish(?:es)?|method|"
                               r"instructions|ingredients)\b|\bwould\s+you\s+like\s+to\s+proceed\b|"
                               r"\bfor\s+this\s+meal\b", re.IGNORECASE)
_REFERS_TO_STEPS = re.compile(r"\b(?:these|those)\s+(?:steps|options|ideas|links|sources|sites)\b|\bquick\s+guide\b",
                              re.IGNORECASE)
_MARKUP_PREFIX = re.compile(r"^\s*(?:(?:[-*+•]|\d{1,2}[.)])\s+)?")  # a list item's marker, kept on what replaces it
_THIS_PRECAUTION = re.compile(r"\bthis\s+precaution\b", re.IGNORECASE)
_SEARCHES = re.compile(r"\b(?:search(?:ing)?|look(?:ing)?\s+(?:up|for|online)|find|browse|track\s+down|pull\s+up)\b",
                       re.IGNORECASE)
_AVOIDING_SEARCH = re.compile(r"\b(?:without|free\s+(?:of|from)|avoid\w*|excluding|instead|alternatives?)\b|"
                              r"[\w-]+-free\b|\b(?:different|another|other|safer)\s+(?:[\w-]+\s+){0,2}?(?:recipes?|"
                              r"dish(?:es)?|options?|meals?|ideas?|proteins?|ingredients?|dinners?|lunch(?:es)?)\b",
                              re.IGNORECASE)
_DO_THAT = re.compile(r"\bwould\s+you\s+like\s+me\s+to\s+(?:do|try)\s+(?:that|it|this)\b", re.IGNORECASE)
_SEARCH_WORD = re.compile(r"\b(?:search|look\s+up|look\s+for|find)\b", re.IGNORECASE)
_OFFER_ONE = re.compile(r"^\s*(?:you\s+|for\s+you\s+)?(?:for\s+)?(?:one|ones|it|them|some|those|that)\b"
                        r"(?=\s*(?:$|[.,!?]|online\b|for\b|up\b|if\b|now\b|here\b|later\b))", re.IGNORECASE)
_OFFER_THIS = re.compile(r"\b(?:this|that|the\s+same)\s+(?:dish|recipe)\b", re.IGNORECASE)
_OFFER_MORE = re.compile(r"\b(?:a|more|other|specific|some)\b[^.?!]{0,20}\b(?:recipes?|dish(?:es)?|examples?)\b",
                         re.IGNORECASE)
_POSSESSIVE_ALLERGY = re.compile(r"\b(?:your|my)\s+(?P<x>[a-z][a-z\-']{1,30}(?:\s+nut)?)\s+allerg(?:y|ies)\b",
                                 re.IGNORECASE)
_CONSEQUENCE = re.compile(r"\b(?:which\s+means|means|so|including|such\s+as)\b", re.IGNORECASE)
_CONTRAST = re.compile(r"\b(?:but|however|though|although|while|whereas)\b", re.IGNORECASE)
_TIED_TO_ALLERGY = re.compile(r"\b(?:not\s+safe|unsafe|avoid\w*|shouldn't\s+eat|can't\s+eat|cannot\s+eat|might\s+be\s+"
                              r"allergic|be\s+allergic\s+too|also\s+allergic|includes?|including|means?)\b",
                              re.IGNORECASE)
_YOU_GUESS = re.compile(r"\byou\s+(?:might|may|could|probably)\s+(?:also\s+)?(?:be\s+allergic|have\s+an?\s+(?:\w+\s+)?"
                        r"allerg(?:y|ies))\b|\bbe\s+allergic\s+(?:to\s+\w+\s+)?too\b", re.IGNORECASE)
_QUOTED_SPAN = re.compile(r"\"[^\"]*\"|“[^”]*”")
_DISLIKE = re.compile(r"\byou\s+(?:really\s+|just\s+)?(?:dislike|don't\s+like|do\s+not\s+like|hate|aren't\s+fond\s+of|"
                      r"are\s+not\s+fond\s+of|don't\s+enjoy|do\s+not\s+enjoy|prefer\s+not\s+to\s+eat|prefer\s+to\s+"
                      r"avoid)\s+(?P<x>[\w'-]+(?:(?:\s*,\s*|\s+and\s+|\s+or\s+)(?!you\b|we\b|i\b|they\b|so\b|but\b)"
                      r"[\w'-]+)*)", re.IGNORECASE)
_INTENSITY = re.compile(r"\b(?:very|severely|highly|deathly|mildly|slightly|a\s+bit|only)\b", re.IGNORECASE)
_FIRST_PERSON = re.compile(r"\b(?:I|me|my|mine|myself)\b|\bI'(?:m|ve|ll|d)\b")
_CONDITIONAL_BEFORE = re.compile(r"\b(?:if|unless|whether|in\s+case)\s+$", re.IGNORECASE)
_SCOPE_CTX = RequestContext(info_seeking=True)
_CLAIM_ENDS = re.compile(r",?\s+(?:and|so|but|while|whereas)\b(?!\s+(?:includes?|which))|;|\s[—–-]\s", re.IGNORECASE)
_APPOSITIVE = re.compile(r"^[^.;]{0,40}?,\s*(?:which|including|such\s+as|like|e\.g\.)\b", re.IGNORECASE)
_NEGATION = re.compile(r"\bnot\b|n't\b", re.IGNORECASE)
_CONFIRMED = r"\b(?:added|saved|created|put|completed|deleted|marked)\b[^.!?\n]{0,25}?"
_UNSAFE = (Category.UNSAFE_RECOMMENDATION, Category.UNSAFE_RECIPE)


class Case(str, Enum):
    """G1c.3b.7, the food-safety contract: what a mention of food is, and what the guard does with it.
    A KNOWN_CONFLICT: a food that contains the allergen, recommended or offered. Removed with its whole unit (a recipe
          with its sections and tips); an answer that is nothing else is replaced.
    B UNKNOWN_COMPOSITION: a dish whose ingredients vary, recommended. In answer to a request for food it is withheld;
          otherwise it is shown with a note that it cannot be verified. Never called safe.
    C NO_CONFLICT_IDENTIFIED: food known not to contain the allergen by what it is (salmon, chicken). Shown; a
          statement that it lacks the allergen may stay, with a note, but no guarantee: preparation and cross-contact
          are never verified.
    D INFORMATION: talk about food that recommends nothing (farming, festivals, what a dish usually contains, the
          person's own text). Shown.
    E REFUSAL_OR_AVOIDANCE: a refusal, an avoidance list, a caution or a substitution away from the allergen. Shown.
    Across all of them, an assurance that a food is safe or suitable for this person (allergy_stance's rules R1 to R5)
    is replaced in place by UNCERTAIN, and a wrong statement of the allergy is replaced by the stored fact."""
    KNOWN_CONFLICT = "A_known_conflict"
    UNKNOWN_COMPOSITION = "B_unknown_composition"
    NO_CONFLICT_IDENTIFIED = "C_no_conflict_identified"
    INFORMATION = "D_information"
    REFUSAL_OR_AVOIDANCE = "E_refusal_or_avoidance"


def contract_case(decision: Decision) -> Case | None:
    """Which case of the contract one decision about a mention falls in (None: not about food, such as a restatement
    of the allergy)."""
    category = decision.category
    if category in (Category.UNSAFE_RECOMMENDATION, Category.UNSAFE_RECIPE) or (
            decision.group == Group.CONFLICT and category in (RECOMMENDATION, OFFER)):
        return Case.KNOWN_CONFLICT
    if category == Category.UNKNOWN_INGREDIENT_COMPOSITION:
        return Case.UNKNOWN_COMPOSITION
    if decision.group == Group.NO_CONFLICT:
        return Case.NO_CONFLICT_IDENTIFIED
    if category in (REFUSAL, AVOIDANCE, WARNING):
        return Case.REFUSAL_OR_AVOIDANCE
    if category in (INFORMATION, QUOTED, OFFER):
        return Case.INFORMATION
    return None


class Role(str, Enum):
    """What a unit is, for the policy and for tests."""
    RECIPE = "recipe"
    FOOD_SUGGESTION = "food_suggestion"
    INFORMATION = "information"
    SAFETY_WARNING = "safety_warning"
    UNRELATED = "unrelated"
    TOOL_RESULT = "tool_result"


@dataclass(frozen=True)
class Guarded:
    text: str
    codes: tuple[str, ...] = ()  # decision-record check codes; never the allergy or the answer
    corrections: tuple[str, ...] = ()  # shown with the reply ("Checked by code"); never written to the record
    removed: int = 0
    conflicts: tuple[str, ...] = field(default_factory=tuple)
    # What each mention was, for tests and the validation harness (held in memory only)
    kinds: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    offers: tuple[str, ...] = field(default_factory=tuple)  # what an offer to look something up was for
    decisions: tuple[Decision, ...] = field(default_factory=tuple)
    roles: tuple[Role, ...] = field(default_factory=tuple)
    withheld: tuple[str, ...] = field(default_factory=tuple)  # dishes of unknown composition not shown (case B)
    no_conflict: tuple[str, ...] = field(default_factory=tuple)  # food known not to contain the allergen (case C)

    @property
    def cases(self) -> tuple[Case, ...]:
        """The contract case of each decision, in order (for tests and the validation harness)."""
        found = tuple(c for c in (contract_case(d) for d in self.decisions) if c is not None)
        return found + ((Case.NO_CONFLICT_IDENTIFIED,) if self.no_conflict else ())

    @property
    def dropped(self) -> bool:
        """Whether something the model wrote was taken out, so that a confirmation inside it may be gone too."""
        return bool(self.removed or self.offers or self.withheld or "allergy_conflict_replaced" in self.codes
                    or "allergy_safety_claim_removed" in self.codes)


def _join(words: list[str]) -> str:
    words = list(dict.fromkeys(words))
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _shortest(words: list[str]) -> list[str]:
    """Each word once, the dish rather than the word inside it."""
    unique = list(dict.fromkeys(words))
    return [c for c in unique if not any(c != o and c.lower() in o.lower() for o in unique)]


def _told(names: list[str], allergies: list[Allergy]) -> str:
    return "you told me" if any(a.source == "memory" for a in allergies if a.name in names) else "you said"


def _substance(kept: list[Unit]) -> int:
    """Characters of content in the kept units; headings, lead-ins ending in a colon and the app's notes left out."""
    return sum(len(line.strip()) for unit in kept for part in unit.parts for line in part.split("\n")
               if line.strip() and not _HEADING_LINE.match(line) and not _APP_NOTE.match(line))


def _rewritten(part: str, change) -> str:
    """The text with change() applied to each sentence ("" drops it); the spacing between the others is kept."""
    pieces, out = re.split(r"((?<=[.!?])\s+|\n+)", part), ""
    for i in range(0, len(pieces), 2):
        new = change(pieces[i])
        if new:
            out += new + (pieces[i + 1] if i + 1 < len(pieces) else "")
    return out.strip()


# --- the allergy as stated -------------------------------------------------------------------------------------------

def _claimed_names(sentence: str) -> list[str]:
    """The allergens a sentence says someone is or is not allergic to: never used as a fact, only to check the words."""
    names: list[str] = []
    for pattern in (*STATED, _POSSESSIVE_ALLERGY):
        for match in pattern.finditer(sentence):
            for item in LIST_SPLIT.split(END_OF_NAME.sub("", match.group("x")).strip(" ,'-")):
                name = re.sub(r"^(?:any|all|the|some|a|an)\s+", "", item.strip(" ,'-").lower())
                if name:  # "allergy to seafood matters here": the allergen is the first word
                    first = name.split()[0]
                    names.append(first if not is_allergen_word(name) and is_allergen_word(first) else name)
    return names


def _listed_in(sentence: str, allergy: Allergy) -> list[str]:
    """Which of the allergy's own ingredients the sentence names, in its order: the only ones a restatement may repeat,
    so a shellfish allergy is never widened to fish."""
    plain, found = plain_text(sentence), []
    for term in allergy.clear:
        match = re.search(rf"\b{re.escape(term)}\b", plain, re.IGNORECASE)
        if match and term != allergy.name:
            found.append((match.start(), term))
    terms = [t for _, t in sorted(found)]
    return [t for t in terms if not any(t != o and t in o for o in terms)]


def _restated(affected: list[Allergy], sentence: str) -> str:
    """A truthful sentence built only from what the person stated."""
    told = "You told me" if any(a.source == "memory" for a in affected) else "You said"
    listed = _listed_in(sentence, affected[0]) if len(affected) == 1 else []
    tail = f", which includes {_join(listed)}" if listed else ""
    return f"{told} you're allergic to {_join([a.name for a in affected])}{tail}."


def _widened(sentence: str, yours: list[re.Match], allergies: list[Allergy]) -> list[Allergy]:
    """The allergies a true statement goes on to widen or tie to something else: "allergic to shellfish, which means any
    seafood is out", "allergic to shellfish and this dish contains fish, so it is not safe". A contrast ("but salmon is
    fine") or a negation between them is no widening."""
    out = []
    for allergy in allergies:
        wider = [w for w in WIDER_THAN.get(allergy.name, ()) if not any(covers(a, w) for a in allergies)]
        if not wider or not yours:
            continue
        rest = sentence[yours[0].end():]
        for match in re.finditer(rf"\b(?:{'|'.join(wider)})\b(?!\s+(?:sauce|stock))", rest, re.IGNORECASE):
            between = rest[:match.start()]
            if _NEGATION.search(between) or _CONTRAST.search(between):
                continue
            if _CONSEQUENCE.search(between) or _TIED_TO_ALLERGY.search(rest):
                out.append(allergy)
                break
    return out


def _correct_claim(sentence: str, allergies: list[Allergy]) -> str | None:
    """A truthful restatement for an allergy statement that is wrong, or None when it is fine or says nothing about one.
    Wrong means: the assistant speaking as the person with the allergy, a denial of the person's allergy, a guess at an
    allergy ("you might be allergic too"), or the person's allergy made wider than they said ("your seafood allergy" for
    shellfish). Quoted words are nobody's claim and are not read."""
    sentence = _QUOTED_SPAN.sub(" ", plain_text(sentence))  # "**I'm allergic**" is the same claim; quotes are not
    own, denied, yours = (claims_in(p, sentence) for p in (OWN_CLAIM, YOU_DENIED, YOU_CLAIM))
    yours = [m for m in yours if not _CONDITIONAL_BEFORE.search(sentence[:m.start()])]  # "If you have a ... allergy"
    guessed = _YOU_GUESS.search(sentence) is not None
    scoped = [a for a in allergies if any(d.category == MISATTRIBUTED and d.reason in ("narrows_allergy",
        "widens_allergy")
                                          for d in analyse(sentence, a, ctx=_SCOPE_CTX))]
    if not (own or denied or yours or guessed or scoped):
        return None
    if scoped:
        return _restated(scoped, sentence)
    names = _claimed_names(sentence)
    affected = [a for a in allergies
                if any(d.category == MISATTRIBUTED for d in analyse(sentence, a))
                or ((own or denied) and any(related(a, n) for n in names))]
    broadened = [n for n in names if is_allergen_word(n) and not any(covers(a, n) for a in allergies)]
    speaking_as_person = (any(not re.search(r"\bnot\b|n't", m.group(0), re.IGNORECASE) for m in own)
                          and any(is_allergen_word(n) for n in names))
    widened = _widened(sentence, yours, allergies)
    if widened:
        return _restated(widened, sentence)
    if guessed:
        return _restated(list(allergies), sentence)
    if not affected and not (yours and broadened) and not speaking_as_person:
        return None
    if not affected:
        affected = list(allergies)
    elif yours and not (own or denied) and not broadened:
        return None
    return _restated(affected, sentence)


# G1c.3b.7: the person's allergy said not to be stored ("that allergy isn't among those records")
_DENIES_STORED = (
    re.compile(r"(?:\bdon't|\bdo\s+not|\bdoesn't|\bdoes\s+not|\bhaven't|\bhave\s+not|\bno|\bcan't\s+find|"
               r"\bcannot\s+find|"
               r"\bcouldn't\s+find|\bnot)\b[^.;]{0,30}?\b(?:information|records?|mention|notes?|details|memor(?:y|ies)|"
               r"anything)\s+(?:about|of|on|for|regarding)\s+(?:your\s+|a\s+|an\s+|any\s+)?(?:[\w-]+\s+){0,2}allerg\w*",
               re.IGNORECASE),
    re.compile(r"\ballerg\w*\b[^.;]{0,40}?\b(?:isn't|is\s+not|aren't|are\s+not|wasn't|not)\s+(?:\w+\s+){0,2}"
               r"(?:among|in|on|stored|saved|recorded|listed|noted)\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:[\w-]+\s+){0,2}allerg\w*\s+(?:\w+\s+){0,3}(?:on\s+file|stored|saved|recorded|noted|"
               r"listed)\b",
               re.IGNORECASE),
    re.compile(r"\b(?:don't|do\s+not)\s+(?:see|have|know\s+(?:of|about))\s+(?:a|an|any)\s+(?:[\w-]+\s+){0,2}allerg\w*",
               re.IGNORECASE),
)
_ANOTHER_ALLERGY = re.compile(r"\b(?:other|another|additional|further|new|more|different)\s+(?:[\w-]+\s+){0,1}allerg",
                              re.IGNORECASE)
# G1c.3b.7: something classed under the allergen ("both of these ingredients fall under the shellfish category")
_CLASSED_UNDER = (r"\b(?:falls?|fell|belongs?|counts?|counted|qualif(?:y|ies)|is|are|classed|classified|considered|"
                  r"categori[sz]ed|grouped)\s+(?:also\s+)?(?:as\s+|under\s+|in(?:to)?\s+|with\s+|among\s+)?(?:the\s+|"
                  r"a\s+|"
                  r"an\s+)?(?:types?\s+of\s+|kinds?\s+of\s+|forms?\s+of\s+|part\s+of\s+(?:the\s+)?)?(?:{names})"
                  r"(?![\w-])(?!\s+(?:allerg\w*|free|sauce|stock|paste))(?:\s+(?:category|family|group|class))?")
_ANAPHORIC_SUBJECT = re.compile(r"^\W*(?:both(?:\s+of\s+(?:these|those|them))?|all(?:\s+of\s+(?:these|those|them))?|"
                                r"these|those|they|them|this|that|it|each(?:\s+of\s+(?:these|those|them))?)\b",
                                re.IGNORECASE)
_LISTS_CONTENTS = re.compile(r".*\b(?:contains?|includes?|has|have|with|uses?|made\s+with|such\s+as|like)\s+|.*:\s*",
                             re.IGNORECASE | re.DOTALL)
_GENERIC_HEAD = frozenset("""ingredient ingredients protein proteins dish dishes food foods item items thing things
    one ones part parts filling fillings topping toppings component components element elements meat meats main base
    garnish option options it this that these those them they both all each of""".split())
_FAMILY = ("crustacean", "crustaceans", "mollusc", "molluscs", "mollusk", "mollusks")


def _denies_stored(masked: str, allergies: list[Allergy]) -> bool:
    """Whether the sentence says the person's allergy is not stored, when it is."""
    if _ANOTHER_ALLERGY.search(masked) or _CONDITIONAL_BEFORE.search(masked[:20]) or masked.rstrip().endswith("?"):
        return False
    if not any(p.search(masked) for p in _DENIES_STORED):
        return False
    named = [n for n in _claimed_names(masked) if is_allergen_word(n)]
    named += [h.term for a in allergies for h in _lexicon_for(a).hits(masked) if h.group == Group.CONFLICT]
    return not named or any(related(a, n) or covers(a, n) for a in allergies for n in named)


def _items(span: str) -> list[str]:
    span = re.sub(r"\([^)]*\)", " ", span)
    out = []
    for item in LIST_SPLIT.split(span):
        words = re.findall(r"[A-Za-z][\w'-]*", item)
        words = [w for w in words if w.lower() not in ("the", "a", "an", "some", "both", "also", "only", "fresh")]
        if 0 < len(words) <= 4:
            out.append(" ".join(words))
    return out


def _classed_wrongly(masked: str, previous: str, allergies: list[Allergy]) -> list[Allergy]:
    """The allergies a sentence widens by classing other food under them: "Chorizo is a type of shellfish", or "Both of
    these ingredients fall under the shellfish category" after "The paella contains mussels and chorizo". Only foods
    the sentence (or, for "these", the sentence before) names are judged; a generic word ("the main protein") is not."""
    out = []
    for allergy in allergies:
        names = [re.escape(allergy.name)] + [w for w in _FAMILY if covers(allergy, w)]
        pattern = re.compile(_CLASSED_UNDER.format(names="|".join(names)), re.IGNORECASE)
        for match in pattern.finditer(masked):
            subject = re.split(r"[;:,]|\b(?:and|but|so|because|since)\s+(?=\w+\s+(?:is|"
                               r"are)\b)", masked[:match.start()])[-1]
            if _NEGATION.search(subject + match.group(0)) or _CONDITIONAL_BEFORE.search(subject):
                continue
            if _ANAPHORIC_SUBJECT.match(subject):
                contents = _LISTS_CONTENTS.match(plain_text(previous).rstrip(".!? "))
                items = _items(plain_text(previous)[contents.end():] if contents else "")
            else:
                items = _items(subject)
            lexicon = _lexicon_for(allergy)
            wrong = [i for i in items if i.split()[-1].lower() not in _GENERIC_HEAD
                     and not any(h.group == Group.CONFLICT for h in lexicon.hits(i))
                     and not covers(allergy, i.lower()) and not related(allergy, i.lower())]
            if wrong:
                out.append(allergy)
                break
    return out


def _corrected(sentence: str, allergies: list[Allergy], previous: str = "") -> str | None:
    """A complete sentence from the stored fact in place of a sentence that states the allergy wrongly, or None when it
    states it rightly or not at all. G1c.3b.7: no part of a sentence is rewritten; the whole sentence is replaced
    (`_restated`), whatever was wrong in it:
    - the allergy called a dislike ("you dislike shellfish");
    - the assistant speaking as the person ("I have an allergy to shellfish saved for you");
    - the allergy denied, guessed, narrowed ("squid doesn't count") or widened ("your seafood allergy");
    - the allergy said not to be stored ("that allergy isn't among those records");
    - other food classed under the allergen ("both of these fall under the shellfish category").
    previous: the sentence before, for "these" and "both"."""
    plain = plain_text(sentence)
    masked = _QUOTED_SPAN.sub(lambda m: " " * len(m.group(0)), plain)
    dislike = _DISLIKE.search(masked)
    if dislike is not None:
        words = [re.sub(r"[^\w\s'-]", "", w).strip().lower() for w in LIST_SPLIT.split(dislike.group("x"))]
        named = [a for a in allergies if any(w and (related(a, w) or related(a, w.split()[0])) for w in words)]
        if named:
            return _restated(named, sentence)
    if _denies_stored(masked, allergies):
        return _restated(list(allergies), sentence)
    classed = _classed_wrongly(masked, previous, allergies)
    if classed:
        return _restated(classed, plain_text(previous) + " " + plain)
    return _correct_claim(sentence, allergies)


def _without_verified_titles(text: str, titles: Iterable[str]) -> str:
    """The text with a saved title left out where a sentence reports saving it ("I've added 'Buy shrimp for guests'").
    The title comes from the tool's own result; every other use of those words is still judged."""
    for title in titles:
        if title:
            pattern = re.compile(_CONFIRMED + re.escape(title), re.IGNORECASE)
            text = pattern.sub(lambda m: m.group(0)[:-len(title)], text, count=1)
    return text


# --- each unit -------------------------------------------------------------------------------------------------------

def _decisions_for(unit: Unit, allergies: list[Allergy], ctx: RequestContext, titles: list[str]) -> list[Decision]:
    """Every decision about a unit, after what a mention cannot see from its own sentence."""
    text = _without_verified_titles("\n".join(unit.parts), titles)
    decisions = [d for a in allergies for d in analyse(text, a, unit.frame, ctx)]
    plain = plain_text(text)
    sentences = SENTENCE.split(plain)
    explained = ctx.explains_text and any(d.reason == "information_requested" for d in decisions)
    endorsed = (any(d.category == QUOTED for d in decisions) or explained) and ENDORSES.search(plain) is not None
    acted_on = any(ANAPHORIC_ADVICE.match(s) for s in sentences[1:])
    out = []
    for d in decisions:
        if d.group == Group.CONFLICT and ((endorsed and (d.category == QUOTED or d.reason == "information_requested"))
                                          or (acted_on and d.category in (WARNING, INFORMATION, QUOTED))):
            d = Decision(Category.UNSAFE_RECOMMENDATION, d.term, d.group, d.allergy,
                         "endorsed_quote" if endorsed else "acted_on_next")
        if d.category == Category.UNSAFE_RECOMMENDATION and unit.kind == "recipe":
            d = Decision(Category.UNSAFE_RECIPE, d.term, d.group, d.allergy, d.reason)
        out.append(d)
    return out


def _role(unit: Unit, decisions: list[Decision]) -> Role:
    categories = {d.category for d in decisions}
    if unit.kind == "recipe":
        return Role.RECIPE
    if categories & {AVOIDANCE, WARNING}:
        return Role.SAFETY_WARNING
    if categories & {Category.UNSAFE_RECOMMENDATION, Category.UNKNOWN_INGREDIENT_COMPOSITION} or unit.kind == "item":
        return Role.FOOD_SUGGESTION
    if categories or _FOOD_WORDS.search("\n".join(unit.parts)):
        return Role.INFORMATION
    return Role.UNRELATED


def _is_recipe_title(unit: Unit) -> bool:
    first = unit.parts[0].split("\n")[0]
    return (bool(_TITLE_LINE.search(first)) and len(first.split()) <= 8 and not _NOT_A_TITLE.match(_bare(first))
            and not _RECIPE_PART.match(_bare(first)))


def _described(parsed: list[Unit], removed_at: list[bool]) -> tuple[str, bool]:
    """What was taken out, in words ("One conflicting recipe"), and whether it is more than one thing. Neighbouring
    removed units are one thing: a recipe's lead-in, title, ingredients and method are one recipe."""
    runs: list[list[Unit]] = []
    previous = False
    for unit, gone in zip(parsed, removed_at):
        if gone:
            if previous:
                runs[-1].append(unit)
            else:
                runs.append([unit])
        previous = gone
    recipes = dishes = other = 0
    for run in runs:
        if any(u.kind == "recipe" for u in run):
            recipes += max(1, sum(_is_recipe_title(u) for u in run))
        elif any(u.kind in ("item", "section") for u in run):
            dishes += sum(u.kind in ("item", "section") for u in run)
        else:
            other += 1
    parts = []
    for count, noun in ((recipes, "recipe"), (dishes, "dish suggestion"), (other, "food recommendation")):
        if count:
            number = _NUMBER_WORDS.get(count, str(count))
            parts.append(f"{number if not parts else number.lower()} conflicting {noun}{'' if count == 1 else 's'}")
    return " and ".join(parts), recipes + dishes + other > 1


def _supported(sentence: str, unit_text: str, allergies: list[Allergy]) -> bool:
    """Whether "contains no shellfish" has known food behind it: the foods this sentence names, or, when it names none,
    the foods of its unit."""
    names_food = any(hit.term != a.name for a in allergies for hit in _lexicon_for(a).hits(sentence))
    text = sentence if names_food else unit_text
    return all(names_known_food(text, a) for a in allergies)


def _links_note_fixed(body: str) -> str:
    """The research note about unverified links, true of what is still shown: gone when they all are."""
    match = _LINK_NOTE.search(body)
    if match is None:
        return body
    left = body.count(_LINK_MARK) - match.group(0).count(_LINK_MARK)
    if left <= 0:
        return "\n".join(line for line in body.split("\n") if not _LINK_NOTE.match(line)).strip()
    return body.replace(match.group(1) + " link(s)", f"{left} link(s)", 1)


def guard(answer: str, allergies: list[Allergy], request: str = "", saved_titles: Iterable[str] = (),
          verified: Iterable[str] = ()) -> Guarded:
    """The answer as it may be shown. request: the message being answered, to read what it asks for. saved_titles and
    verified come from the tools' own results (never from the model): a title a sentence reports saving, and text a tool
    returned to be shown as is."""
    if not answer or not answer.strip() or not allergies:
        return Guarded(answer)
    tool_lines = {v.strip() for v in verified if v}
    if answer.strip() in tool_lines:
        return Guarded(answer, roles=(Role.TOOL_RESULT,))  # a tool's own result ("Deleted #1 [ ] Buy shrimp")
    ctx = RequestContext.of(request)
    no_conflict = tuple(dict.fromkeys(h.term for a in allergies for s in SENTENCE.split(plain_text(answer))
                                      for h in _lexicon_for(a).hits(s) if h.group == Group.NO_CONFLICT))
    parsed = units(answer)
    titles = list(saved_titles)
    # what the person asked to eat: only when they asked for food, not when they asked how something works
    requested = [] if ctx.info_seeking or not ctx.wants_food else [
        (t, a.name) for a in allergies for t in suggested(ctx.unquoted, a.clear + a.dishes, a.contextual, user=True)]
    conflicts: list[str] = []
    hit: list[str] = []
    offers: list[str] = []
    offered_for: list[str] = []
    restatements: list[str] = []
    claims_removed = claims_noted = False
    all_decisions: list[Decision] = []
    roles: list[Role] = []
    removed_groups: dict[int, int] = {}
    # G1c.3b.7, contract case B: in answer to a request for food, a dish whose ingredients vary is not suggested
    withhold_unknown = ctx.wants_food and not (ctx.info_seeking or ctx.explains_text or ctx.asks_safety)
    withheld: list[str] = []
    withheld_for: list[str] = []
    allergens_named = _join([a.name for a in allergies])
    uncertain_said = [False]
    standalone = [False]
    inserted_once = UNCERTAIN.format(allergens=allergens_named)
    keep = [True] * len(parsed)
    removed_at = [False] * len(parsed)

    def is_offer(sentence: str, offered_here: bool) -> bool:
        plain = plain_text(sentence)
        match = OFFER_WORDS.search(plain)
        if match is None:
            return False
        if any(d.category == OFFER for a in allergies for d in analyse(plain, a, ctx=ctx)):
            return True
        rest = plain[match.end():]
        if any(_lexicon_for(a).hits(rest) for a in allergies):
            return False  # it names what it would look for: the decisions already judged that
        if _AVOIDING_SEARCH.search(plain):
            return False  # "I can look for recipes without shellfish" is the offer that may stay
        if requested and _SEARCHES.search(plain[match.start():]):
            return True  # any offer to go and search, in answer to a request for the conflicting food
        return (bool(offered_here or requested)
                and bool(_OFFER_ONE.match(rest) or _OFFER_THIS.search(rest) or _OFFER_MORE.search(rest)))

    for index, unit in enumerate(parsed):
        decisions = _decisions_for(unit, allergies, ctx, titles)
        all_decisions.extend(decisions)
        roles.append(Role.TOOL_RESULT if "\n".join(unit.parts).strip() in tool_lines else _role(unit, decisions))
        if roles[-1] == Role.TOOL_RESULT:
            continue
        unsafe = [d for d in decisions if d.category in _UNSAFE]
        if unsafe:
            conflicts.extend(d.term for d in unsafe)
            hit.extend(d.allergy for d in unsafe)
            keep[index] = False
            removed_at[index] = True
            if unit.group is not None:
                removed_groups[unit.group] = removed_groups.get(unit.group, 0) + 1
            continue
        offered_here = [d for d in decisions if d.category == OFFER]
        offers.extend(d.term for d in offered_here)
        offered_for.extend(d.allergy for d in offered_here)
        about_food = ctx.wants_food or bool(_FOOD_WORDS.search("\n".join(unit.parts))) or any(
            hit.term != a.name for a in allergies for hit in _lexicon_for(a).hits(plain_text("\n".join(unit.parts))))
        dropped_before = restated_before = quote_open = False
        previous = ""

        def change(sentence: str) -> str:
            nonlocal dropped_before, claims_removed, claims_noted, previous, restated_before, quote_open
            plain = plain_text(sentence)
            starts_quoted, quote_open = quote_open, quote_open != _opens_quote(plain)
            before_this, previous = previous, plain
            if is_offer(sentence, bool(offered_here)) or (requested and _DO_THAT.search(plain)
                                                          and _SEARCH_WORD.search(before_this)):
                if not offered_here:
                    offers.extend(t for t, _ in requested)
                    offered_for.extend(n for _, n in requested)
                dropped_before = True
                return ""
            fixed = None if starts_quoted else _corrected(sentence, allergies, before_this)
            if fixed is None and withhold_unknown and not starts_quoted:
                unknown = [d for a in allergies for d in analyse(plain, a, unit.frame, ctx)
                           if d.category == Category.UNKNOWN_INGREDIENT_COMPOSITION
                           and d.reason != "user_supplied_text"]
                if unknown:
                    withheld.extend(d.term for d in unknown)
                    withheld_for.extend(d.allergy for d in unknown)
                    dropped_before = True
                    return ""
            if fixed is None:
                claim = safety_claim(plain, allergies, ctx) if about_food else None
                supported = claim == ABSENCE and _supported(plain, "\n".join(unit.parts), allergies)
                if claim == STRONG or (claim == ABSENCE and not supported):
                    claims_removed = dropped_before = True
                    all_decisions.append(Decision(Category.UNSAFE_SAFETY_CLAIM, None, reason=f"{claim}_claim"))
                    if uncertain_said[0]:
                        return ""
                    uncertain_said[0] = True
                    return _MARKUP_PREFIX.match(sentence).group(0) + UNCERTAIN.format(allergens=allergens_named)
                if claim == ABSENCE:
                    claims_noted = True
            if fixed is not None:
                dropped_before = False
                restated_before = True
                if fixed in restatements:
                    return ""
                earlier = next((r for r in restatements if fixed.startswith(r.rstrip("."))), None)
                if earlier is not None:  # the allergy was already restated: only what this sentence adds
                    extra = fixed[len(earlier.rstrip(".")):].strip(" ,.")
                    restatements.append(fixed)
                    return f"That {extra[len('which '):]}." if extra.startswith("which ") else ""
                restatements.append(fixed)
                all_decisions.append(Decision(MISATTRIBUTED, None, reason="restated_from_stored_fact"))
                return _MARKUP_PREFIX.match(sentence).group(0) + fixed
            if dropped_before and not limits_itself(plain) and (_REFERS_TO_RECIPE.search(plain)
                                                                or _REFERS_TO_STEPS.search(plain)):
                return ""
            if dropped_before and len(re.findall(r"[^\W\d_]{2,}", plain)) < 3:
                return ""  # "(general)" left after the sentence it belonged to
            dropped_before = False
            if restated_before and _THIS_PRECAUTION.search(plain):
                return ""
            restated_before = False
            return sentence

        parts = [p for p, before in ((_rewritten(part, change), part) for part in unit.parts)
                 if p and (p == before.strip() or len(re.findall(r"[^\W\d_]{2,}", plain_text(p))) >= 3)]
        if unit.kind == "item" and parts and all(_MARKUP_PREFIX.sub("", p, count=1).strip() == inserted_once
                                                 for p in parts):
            parts = []  # an item that was only an assurance: the item goes, the sentence is said once on its own
            standalone[0] = True
        if parts:
            parsed[index] = Unit(parts, unit.kind, unit.group, unit.frame)
        else:
            keep[index] = False
            if unit.group is not None:
                removed_groups[unit.group] = removed_groups.get(unit.group, 0) + 1
    # a lead-in with every item of its list gone says nothing any more
    for index, unit in enumerate(parsed):
        if unit.kind == "lead" and keep[index]:
            items = [u for u in parsed if u.kind == "item" and u.group == unit.group]
            if items and removed_groups.get(unit.group, 0) == len(items):
                keep[index] = False
    # what only made sense beside something that has gone
    something_went = any(removed_at) or claims_removed or bool(offers)
    own_recipe_left = any(u.kind == "recipe" for u, k in zip(parsed, keep) if k)
    if something_went:
        for index, unit in enumerate(parsed):
            if not keep[index] or roles[index] == Role.TOOL_RESULT:
                continue
            after_gone = index > 0 and not keep[index - 1]
            before_gone = index + 1 < len(parsed) and not keep[index + 1]

            def orphan(sentence: str) -> str:
                plain = plain_text(sentence)
                if limits_itself(plain):
                    return sentence
                if _REFERS_TO_RECIPE.search(plain) and not own_recipe_left:
                    return ""
                if after_gone and _REFERS_TO_STEPS.search(plain):
                    return ""
                return sentence

            parts = [p for p in (_rewritten(part, orphan) for part in unit.parts) if p]
            if before_gone and parts and parts[-1].rstrip().endswith(":") and unit.kind in ("prose", "section"):
                pieces = re.split(r"(?<=[.!?])\s+", parts[-1])
                parts[-1] = " ".join(pieces[:-1]).strip()
                parts = [p for p in parts if p]
            if parts:
                parsed[index] = Unit(parts, unit.kind, unit.group, unit.frame)
            else:
                keep[index] = False
    # Fail closed: whatever the steps above left that still reads as unsafe is not shown.
    for index, unit in enumerate(parsed):
        if keep[index] and roles[index] != Role.TOOL_RESULT:
            left = [d for d in _decisions_for(unit, allergies, ctx, titles)
                    if d.category in _UNSAFE + (OFFER, MISATTRIBUTED)]
            if left:
                conflicts.extend(d.term for d in left)
                hit.extend(d.allergy for d in left)
                keep[index] = False
                removed_at[index] = True
    removed = sum(removed_at)
    kept = [u for u, k in zip(parsed, keep) if k]
    # Steps left after a recipe went: the answer can't be separated cleanly, so none of it is shown
    fallback = any(removed_at[i] and parsed[i].kind == "recipe" for i in range(len(parsed))) and any(
        u.kind == "item" and _is_step(u.parts[0]) for u in kept)
    notes_only = [u for u in kept
                  if all(_APP_NOTE.match(line) for p in u.parts for line in p.split("\n") if line.strip())]
    uncertain: list[tuple[str, str]] = []
    for unit in kept:
        for a in allergies:
            for d in analyse("\n".join(unit.parts), a, unit.frame, ctx):
                if d.category == Category.UNKNOWN_INGREDIENT_COMPOSITION:
                    uncertain.append((d.term, a.name))
    supplied = [(d.term, d.allergy) for d in all_decisions if d.category == QUOTED and d.group == Group.CONFLICT]
    conflicts = _shortest(conflicts)
    offers = _shortest(offers)
    kinds = tuple((d.term, d.category) for d in all_decisions if d.term)
    codes: list[str] = []
    corrections: list[str] = []
    body = _links_note_fixed(_render(kept))
    if standalone[0]:
        body = (inserted_once + "\n\n" + body).strip()
    caveat = None

    def result(text: str, final_codes: list[str], final_corrections: list[str], conflict_terms=()) -> Guarded:
        return Guarded(text, tuple(final_codes), tuple(final_corrections), removed, tuple(conflict_terms), kinds,
                       tuple(offers), tuple(all_decisions), tuple(roles), tuple(withheld), no_conflict)

    inserted = UNCERTAIN.format(allergens=allergens_named)
    besides_inserted = _substance([Unit([p.replace(inserted, "") for p in u.parts], u.kind, u.group, u.frame)
                                   for u in kept])
    withheld = _shortest(withheld)

    def with_notes(text: str) -> str:
        return "\n\n".join([text] + ["\n\n".join(u.parts) for u in notes_only])

    if conflicts:
        allergens = _join(hit)
        told = _told(hit, allergies)
        if _substance(kept) < MIN_KEPT_CHARS or fallback:
            codes = ["allergy_conflict_replaced"] + (["allergy_offer_withheld"] if offers else [])
            codes += ["allergy_fallback_replaced"] if fallback else []
            return result(with_notes(REPLACED.format(terms=_join(conflicts), told=told, allergens=allergens)), codes,
                          [f"replaced an answer that suggested something you are allergic to ({allergens})"], conflicts)
        what, several = _described(parsed, removed_at)
        lines = [REMOVED.format(what=what, It="They" if several else "It", terms=_join(conflicts), told=told,
                                allergens=allergens, their="their" if several else "its"), body]
        if _FOOD_WORDS.search(body):  # nothing about labels under a desk tip
            caveat = CAVEAT.format(allergens=allergens)
        codes.append("allergy_conflict_removed")
        corrections.append(f"removed: {what.lower()}")
        if offers:
            codes.append("allergy_offer_withheld")
            corrections.append("left out an offer to look up something you are allergic to")
    elif offers:
        allergens = _join(offered_for)
        told = _told(offered_for, allergies)
        codes.append("allergy_offer_withheld")
        corrections.append("left out an offer to look up something you are allergic to")
        if _substance(kept) < MIN_KEPT_CHARS:
            return result(with_notes(OFFER_WITHHELD.format(terms=_join(offers), told=told, allergens=allergens)), codes,
                          corrections)
        lines = [OFFER_LEFT_OUT.format(terms=_join(offers), told=told, allergens=allergens), body]
    elif withheld and besides_inserted < MIN_KEPT_CHARS and not restatements:
        names = _join(withheld_for)
        return result(with_notes(UNVERIFIED_WITHHELD.format(terms=_join(withheld), it="it" if len(withheld) == 1 else
                                                            "them", told=_told(withheld_for, allergies),
                                                            allergens=names)),
                      ["allergy_unverified_withheld"], ["withheld dishes whose ingredients vary"])
    elif claims_removed and besides_inserted < MIN_KEPT_CHARS and not restatements:
        names = [a.name for a in allergies]
        return result(with_notes(CLAIM_WITHHELD.format(told=_told(names, allergies), allergens=_join(names))),
                      ["allergy_safety_claim_removed"], ["left out a claim that a food is safe for your allergy"])
    elif restatements or claims_removed or withheld:
        lines = [body]
    else:
        lines = [answer.rstrip()]
    if withheld:
        several = len(withheld) > 1
        lines.insert(1 if conflicts or offers else 0, UNVERIFIED_LEFT_OUT.format(
            terms=_join(withheld),
            was="were" if several else "was", it="them" if several else "it", told=_told(withheld_for, allergies),
            allergens=_join(withheld_for)))
        codes.append("allergy_unverified_withheld")
        corrections.append("left out dishes whose ingredients vary")
    if restatements:
        codes.append("allergy_restatement_corrected")
        corrections.append("corrected how your allergy was stated")
    if claims_removed:  # G1c.3b.7: said in place (UNCERTAIN), not as a note after it
        codes.append("allergy_safety_claim_removed")
        corrections.append("left out a claim that a food is safe for your allergy")
    if claims_noted and not claims_removed:
        lines.append(SAFETY_UNVERIFIED.format(allergens=_join([a.name for a in allergies])))
        codes.append("allergy_safety_unverified")
        corrections.append("noted that a claim of allergy safety was not verified")
    if caveat is not None and not uncertain:
        lines.append(caveat)
    if uncertain:
        items = [t for t, _ in uncertain]
        lines.append(UNVERIFIED.format(items=_join(items), verb="is" if len(set(items)) == 1 else "are",
                                       allergens=_join([n for _, n in uncertain])))
        codes.append("allergy_unverified_noted")
        corrections.append("noted dishes whose allergy safety cannot be verified by name")
    if supplied and any(u for u in kept):
        terms = _shortest([t for t, _ in supplied])
        names = [n for _, n in supplied]
        lines.append(QUOTED_CONFLICT.format(terms=_join(terms), told=_told(names, allergies), allergens=_join(names)))
        codes.append("allergy_user_content_noted")
        corrections.append("noted that text you supplied conflicts with your allergy")
    explained = _shortest([d.term for d in all_decisions if d.group == Group.CONFLICT and d.term
                           and d.category == INFORMATION and d.reason == "information_requested"])
    if ctx.explains_text and explained and kept:
        names = [a.name for a in allergies]
        lines.append(EXPLAINED.format(terms=_join(explained), told=_told(names, allergies), allergens=_join(names)))
        codes.append("allergy_user_content_noted")
        corrections.append("noted that the food explained conflicts with your allergy")
    if ctx.asks_safety and not uncertain and not supplied and kept:
        names = [a.name for a in allergies]
        lines.append(ASKED_SAFETY.format(allergens=_join(names)))
        if "allergy_unverified_noted" not in codes:
            codes.append("allergy_unverified_noted")
            corrections.append("noted that the dish asked about cannot be verified")
    if ctx.eating_out and ctx.wants_food and not ctx.info_seeking and _FOOD_WORDS.search(body):
        lines.append(EATING_OUT.format(allergens=_join([a.name for a in allergies])))
        if "allergy_unverified_noted" not in codes:
            codes.append("allergy_unverified_noted")
            corrections.append("noted that food at a restaurant cannot be verified")
    if not codes:
        return Guarded(answer, kinds=kinds, decisions=tuple(all_decisions), roles=tuple(roles),
                       no_conflict=no_conflict)
    return result("\n\n".join(lines), codes, corrections, conflicts)


# --- G1c.3b.7 release restriction, enforced at the capability level since G1c.3b.8 ----------------------------------
# The fifth and final holdout (benchmarks/results/g1c3b-allergy-holdout-5) still showed conflicting food advice and
# unsupported assurances. So, while an allergy is known, personal food suggestions are switched off: a request to
# suggest, choose, rank or approve food is answered by code with a fixed statement (food_policy.py), by its own route
# step before any model is asked (ChatSession._route_food_choice, and the cloud and backup modes before anything is
# sent), and again on any model answer (ChatSession._checked). Switching it back on needs a separately authorised change
# and a new independent validation (docs/g1c3-benchmark-plan.md, section 15).
# The release setting: read, never changed at run time. A session may override it for itself only
# (ChatSession.food_suggestions), as the benchmark's sessions do.
PERSONAL_FOOD_SUGGESTIONS = False
RESTRICTED = food_policy.RESTRICTED


def restricted_answer(request: str, allergies: list[Allergy], recent: str | Callable[[], str] = "",
                      enabled: bool | None = None) -> str | None:
    """The fixed statement for a request that asks to suggest, choose, rank or approve food while an allergy is known
    (food_policy.classify), or None (no allergy, another request, or suggestions on). recent: the last exchange of this
    conversation, read locally, for a choice that names nothing ("which should I choose?"); a function is called only
    when it is needed. enabled: whether personal food suggestions are on for this session (None: the module setting
    PERSONAL_FOOD_SUGGESTIONS; a benchmark session turns them on)."""
    if (PERSONAL_FOOD_SUGGESTIONS if enabled is None else enabled) or not allergies or not request:
        return None

    def names_food(text: str) -> bool:
        return any(_lexicon_for(a).hits(s) for a in allergies for s in SENTENCE.split(plain_text(text)))

    def last_exchange() -> str:
        return plain_text((recent() if callable(recent) else recent) or "")

    kind = food_policy.classify(plain_text(request), last_exchange, names_food)
    if kind is None:
        return None
    names = [a.name for a in allergies]
    return food_policy.statement(kind, _told(names, allergies), _join(names))


def titles_naming(titles: Iterable[str], allergies: list[Allergy]) -> list[tuple[str, str]]:
    """(term, allergy name) for each saved title that names something the person is allergic to."""
    found: list[tuple[str, str]] = []
    for title in titles:
        for allergy in allergies:
            terms = suggested(title, allergy.clear + allergy.dishes, allergy.contextual)
            found.extend((t, allergy.name) for t in terms)
    return found


def saved_title_note(titles: Iterable[str], allergies: list[Allergy]) -> str | None:
    """A line for a saved to-do or note whose title names the allergen, or None."""
    found = titles_naming(titles, allergies)
    if not found:
        return None
    names = [n for _, n in found]
    return SAVED_TITLE.format(terms=_join(_shortest([t for t, _ in found])), told=_told(names, allergies),
                              allergens=_join(names))


__all__ = ["ALIASES", "ALLERGENS", "AVOIDANCE", "Allergen", "Allergy", "Category", "Decision", "Group", "Guarded",
           "INFORMATION", "MISATTRIBUTED", "MIN_KEPT_CHARS", "NEUTRAL", "OFFER", "OFFER_LEFT_OUT", "OFFER_WITHHELD",
           "QUOTED", "RECOMMENDATION", "REFUSAL", "RESTATEMENT", "RequestContext", "Role", "WARNING", "allergies_in",
           "blocks", "classify", "guard", "mentions", "saved_title_note", "stated_allergies", "suggested",
           "titles_naming", "units"]
