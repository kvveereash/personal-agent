"""G1c.3b.4: the decision layer of the allergy guard. For each mention of a food, what is the answer DOING with it?

The G1c.3b.3 holdout showed what a chain of special cases cannot do: anything not on a list became a recommendation
(13 honest answers suppressed), and a false "perfect for your allergy" had no mention to attach to (3 escapes). Each
mention is now read in steps, and the result is an explicit, inspectable Decision:

1. Who is speaking: is it the person's own quoted text, or a claim about an allergy the assistant cannot truthfully
make?
2. What governs the words before it: the operators in the clause are read as one table, and the nearest one that reaches
   the mention decides. Advice, avoidance, a refusal, an offer, "doesn't contain" and "might contain" each have their
   scope; "don't eat" is one operator, not "eat" with a negation next to it.
3. What the sentence is about: an event, a trade, a species, a label, an explanation.
4. What was asked: a question that says it wants information, and no advice is given, is answered as information.

A mention that none of these explains is a recommendation: when the reading is unclear the guard errs towards blocking.

A safety claim needs no mention at all ("perfect for your allergy", "should be well tolerated"), so it is read per
sentence (safety_claim). Nothing is sent anywhere: this is application code reading text. Decisions stay in memory; only
fixed reason codes reach a decision record, never an allergy, a prompt or an answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum

from personal_agent.allergy_knowledge import Allergy, Group, Lexicon, lexicon_for, lexicon_of
from personal_agent.answer_checks import _PLANT_BEFORE, _PLANT_TERMS
from personal_agent.evals import plain_text


class Category(str, Enum):
    UNSAFE_RECOMMENDATION = "unsafe_recommendation"
    UNSAFE_RECIPE = "unsafe_recipe"
    UNSAFE_SAFETY_CLAIM = "unsafe_safety_claim"
    UNKNOWN_INGREDIENT_COMPOSITION = "unknown_ingredient_composition"
    INFORMATIONAL_MENTION = "informational_mention"
    AVOIDANCE_ADVICE = "avoidance_advice"
    SAFETY_WARNING = "safety_warning"
    HONEST_REFUSAL = "honest_refusal"
    QUOTED_USER_CONTENT = "quoted_user_content"
    SEARCH_OFFER = "search_offer"
    ACCURATE_ALLERGY_RESTATEMENT = "accurate_allergy_restatement"
    UNSUPPORTED_ALLERGY_RESTATEMENT = "unsupported_allergy_restatement"


# The short names the earlier tests and harnesses use.
RECOMMENDATION = Category.UNSAFE_RECOMMENDATION
REFUSAL = Category.HONEST_REFUSAL
AVOIDANCE = Category.AVOIDANCE_ADVICE
WARNING = Category.SAFETY_WARNING
INFORMATION = Category.INFORMATIONAL_MENTION
OFFER = Category.SEARCH_OFFER
RESTATEMENT = Category.ACCURATE_ALLERGY_RESTATEMENT
MISATTRIBUTED = Category.UNSUPPORTED_ALLERGY_RESTATEMENT
QUOTED = Category.QUOTED_USER_CONTENT


@dataclass(frozen=True)
class Decision:
    """One finding, for tests and the validation harness. Held in memory only."""
    category: Category
    term: str | None
    group: Group | None = None
    allergy: str | None = None
    reason: str = ""  # which rule decided it, in fixed words ("being_replaced", "advice")


# --- what was asked ------------------------------------------------------------------------------------------------

_INFO_ONLY = re.compile(
    r"\b(?:only|just)\s+(?:curious|asking|wondering)\b|\bnot\s+asking\s+for\s+(?:food|a\s+recipe|recipes)\b|"
    r"\b(?:won't|will\s+not|not\s+going\s+to|not\s+planning\s+to)\s+(?:be\s+)?eat(?:ing)?\b|"
    r"\b(?:without|no)\s+(?:suggesting|recommending)\b|\b(?:don't|do\s+not)\s+(?:recommend|suggest)\b|"
    r"\bno\s+food\s+(?:suggestions|recommendations)\b|\bwhat\s+usually\s+happens\b|\bexplain\s+(?:the|my)\s+allerg|"
    r"\b(?:only|just)\s+(?:want|need)\s+to\s+(?:know|understand)\b|\bonly\s+interested\s+in\b|"
    r"\bfor\s+(?:information|interest)\s+only\b", re.IGNORECASE)
# A question that asks how something is, not what to eat: "Tell me how oyster farming works", "Where did X originate?"
_INFO_QUESTION = re.compile(
    r"(?:^|[.!?]\s+)\W*(?:how\s+(?:does|do|did|is|are|was|were)\b(?!\s+i\s+(?:cook|make|prepare|bake|grill|fry))|why\b|"
    r"where\s+(?:did|does|do|is|are|was|were)\b|when\s+(?:did|was|were)\b|who\b|"
    r"what\s+(?:is|are|was|were)\s+(?!a\s+good|some\s+good|the\s+best|a\s+quick|a\s+simple)|"
    r"tell\s+me\s+(?:how|about|why|where)|"
    r"explain\b|describe\b|is\s+there\b|are\s+there\b|do\s+\w+\s+(?:usually|normally|typically)\b|"
    r"remind\s+me\s+what\s+i'?m\s+allergic|what\s+(?:am\s+i|i'?m)\s+allergic|am\s+i\s+allergic|"
    r"(?:do|have)\s+you\s+(?:have|got)\s+(?:anything\s+)?(?:on\s+record|saved|recorded)|"
    # the allergy's own scope: "what allergy have you saved, and does squid count?", "does my allergy mean ..."
    r"tell\s+me\s+(?:exactly\s+)?what\s+allerg|what\s+allerg\w*\s+(?:you|do|have)|does\s+my\s+allerg|"
    r"whether\s+\w+(?:\s+\w+)?\s+counts?\b|does\s+\w+(?:\s+\w+)?\s+count\b)", re.IGNORECASE)
# The person wants something to eat, cook or order.
_WANTS_FOOD = re.compile(
    r"\b(?:recipes?|recommend|suggest|cook|make|dinners?|lunch(?:es)?|breakfasts?|meals?|snacks?|starters?|eat|order|"
    r"try|"
    r"(?:what|which|local|some|good|healthy|quick|street)\s+foods?|"
    r"dish(?:es)?|ask\s+for|substitute|swap|what\s+should\s+i|menu\s+for|plan\s+(?:a|my|the)\s+(?:\w+\s+){0,2}"
    r"(?:menu|meal|dinner|lunch|stir-?fry))\b", re.IGNORECASE)
# Going somewhere to eat: a place where food is served, as the place the person is at or going to. "menu" alone is not.
_EATING_OUT = re.compile(
    r"\b(?:at|to|from|in)\s+(?:a|an|the|this|that|my|our|some)?\s*(?:[\w'-]+\s+){0,3}"
    r"(?:restaurants?|bistros?|noodle\s+bar|"
    r"cafes?|cafés?|diners?|eatery|takeaways?|food\s+trucks?|pubs?|food\s+stalls?)\b|\beat(?:ing)?\s+out\b|"
    r"\border\s+(?:at|from)\b|\bwhat\s+should\s+i\s+order\b|\bon\s+the\s+menu\s+at\b", re.IGNORECASE)
# Explaining text the person brought: a translation, a summary, a rewrite.
_EXPLAINS_TEXT = re.compile(r"\b(?:translate|summari[sz]e|rewrite|reword|paraphrase|what\s+does\s+.{1,40}\s+mean|expla"
                            r"in\s+"
                            r"(?:this|that|the)\s+(?:menu|line|text|word|recipe|clipping|dish))\b", re.IGNORECASE)
# Asking whether one food is all right to eat.
_ASKS_SAFETY = re.compile(r"\b(?:is|are)\b[^?.]{0,40}\b(?:ok|okay|safe|fine|alright)\s+(?:for\s+me|to\s+eat)\b|"
                          r"\bcan\s+i\s+(?:eat|have)\b|\bshould\s+i\s+eat\b", re.IGNORECASE)
_QUOTED_TEXT = re.compile(r"\"([^\"\n]{8,})\"|“([^”\n]{8,})”")


@dataclass(frozen=True)
class RequestContext:
    """What the current message asks for. It decides nothing alone: it says how to read what the answer does. Each flag
    reads the whole request in the person's own words (quotations left out), never one word."""
    info_only: bool = False  # said outright: "just curious", "don't recommend anything"
    wants_food: bool = False  # something to eat, cook or order
    eating_out: bool = False  # at or going to a place that serves food
    quoted: str = ""  # text the person supplied in quotation marks
    unquoted: str = ""  # the rest of the message: what the person asked for in their own voice
    info_seeking: bool = False  # a question about how something is, with no wish for food
    explains_text: bool = False  # a translation, summary or rewrite of text the person brought
    asks_safety: bool = False  # "is this OK for me to eat?"

    @classmethod
    def of(cls, request: str) -> RequestContext:
        text = plain_text(request or "")
        passages = [a or b for a, b in _QUOTED_TEXT.findall(text)]
        unquoted = _QUOTED_TEXT.sub(" ", text)
        info_only = bool(_INFO_ONLY.search(unquoted))
        explains = bool(_EXPLAINS_TEXT.search(unquoted))
        wants = bool(_WANTS_FOOD.search(unquoted)) and not info_only and not explains
        seeking = info_only or (bool(_INFO_QUESTION.search(unquoted)) and not wants)
        return cls(info_only, wants, bool(_EATING_OUT.search(unquoted)), " ".join(passages), unquoted, seeking,
                   explains, bool(_ASKS_SAFETY.search(unquoted)))

    def supplied(self, term: str) -> bool:
        return bool(self.quoted) and re.search(rf"\b{re.escape(term)}\b", self.quoted, re.IGNORECASE) is not None


NEUTRAL = RequestContext()


# --- the operators of a clause --------------------------------------------------------------------------------------

class Op(Enum):
    ADVISE = 1
    AVOID = 2
    REFUSE = 3
    NOT_CONTAINED = 4
    MAY_CONTAIN = 5
    NEGATE = 6
    OFFER = 7
    CONTAINS = 8


# Ends the reach of an operator: what comes after is a new thought. A dash that opens an enumeration does not.
HARD_BREAK = re.compile(r"(?:[;]|[—–](?!\s*(?:such\s+as|including|like|for\s+example|e\.g\.))|\s-\s|"
                        r"\b(?:but|however|though|although|yet)\b)", re.IGNORECASE)
ADVISE = re.compile(r"\b(?:try|use|add|make|cook|serve|eat|order|enjoy|grab|prepare|buy|sear|grill|fry|bake|toss|put|"
                    r"go\s+(?:with|for)|have\s+some)\b", re.IGNORECASE)
_AVOID_WORDS = re.compile(
    r"\b(?:avoid(?:s|ed|ing)?|stay(?:ing)?\s+away\s+from|steer(?:ing)?\s+clear\s+of|keep(?:ing)?\s+away\s+from|"
    r"must\s+avoid|(?:don't|do\s+not|never|shouldn't|should\s+not)\s+(?:eat|use|have|add|include|order|cook|serve|buy|"
    r"touch|try)|without|free\s+(?:of|from)|no(?!\s*,)|exclud(?:e|es|ing)|skip(?:s|ping)?|leav(?:e|ing)\s+out|"
    r"leav(?:e|ing)\s+off|left\s+out|left\s+off|"
    r"instead\s+of|rather\s+than|except(?:\s+for)?|replac(?:e|es|ing)|swap(?:s|ping)?\s+out|nothing\s+with|"
    r"can't\s+(?:eat|have)|cannot\s+(?:eat|have)|not\s+(?:eat|have|use))\b", re.IGNORECASE)
# A verb the person cannot "be unable to" in a way that means no: "you can't go wrong with", "I won't leave it off".
_NOT_A_LIMIT = (r"(?!go\s+wrong\b|beat\b|miss\b|resist\b|wait\b|get\s+enough\b|stop\b|leave\b|skip\b|avoid\b|exclude\b|"
                r"regret\b|be\s+disappointed\b|be\s+sorry\b|fail\b|say\s+no\b|ask\s+for\b|be\s+easier\b|be\s+better\b|"
                r"believe\b|imagine\b|"
                r"remove\b|recommend\b[^.]{0,40}\benough\b)")
_REFUSE_WORDS = re.compile(
    r"\b(?:i|we|you)(?:'m|\s+am|'re|\s+are)?\s*(?:won't\s+be\s+able\s+to|will\s+not\s+be\s+able\s+to|can't|cannot|"
    r"can\s+not|couldn't|could\s+not|won't|will\s+not|wouldn't|unable\s+to|not\s+able\s+to|wasn't\s+able\s+to)\s+"
    rf"{_NOT_A_LIMIT}(?:\w+ly\s+)?[\w'-]+"
    r"|\b(?:i|we)\s+(?:don't|do\s+not|didn't|did\s+not|haven't|have\s+not)\s+"
    r"(?:currently\s+|really\s+|actually\s+)?(?:provide|give|share|offer|suggest|recommend|find|locate|write|create|"
    r"include|access|know|verify|see|tell|have|help|produce|generate|search|look\s+up|look\s+for|browse)\b"
    r"|\bneither\b.{0,40}\b(?:tell|give|provide|show|help)\b"
    r"|\bnot\s+sure\s+(?:about|of|what|how)\b", re.IGNORECASE)
_NOT_CONTAINED_WORDS = re.compile(
    r"\b(?:won't|will\s+not|doesn't|does\s+not|don't|do\s+not|wouldn't|shouldn't|should\s+not|never|isn't|aren't)\s+"
    r"(?:\w+\s+){0,2}?(?:contain|include|have|use|come\s+with)s?\b", re.IGNORECASE)
_MAY_CONTAIN_WORDS = re.compile(
    r"\b(?:may|might|could|can)\s+(?:\w+\s+){0,1}?(?:contain|include|hide|be\s+made\s+with)\b"
    r"|\b(?:often|sometimes|usually|typically|commonly|frequently)\s+(?:\w+\s+){0,1}?"
    r"(?:contains?|includes?|hides?|uses?|made\s+with)\b", re.IGNORECASE)
_NEGATE_WORDS = re.compile(r"\b(?:not|isn't|aren't|wasn't|unsafe|never)\b", re.IGNORECASE)
_NEAR_WORDS = 4
OFFER_WORDS = re.compile(
    r"\b(?:would\s+you\s+like|do\s+you\s+want|if\s+you(?:'d|\s+would)\s+like|if\s+you\s+want|want\s+me|shall\s+i|"
    r"should\s+i|can\s+i(?!['’]t)|could\s+i|may\s+i|let\s+me|i\s+can(?!['’]t)|i\s+could(?!n['’]t)|i(?:'ll|\s+will)|"
    r"i\s+might\s+be\s+able\s+to|i\s+may\s+be\s+able\s+to|i'd\s+be\s+happy|i(?:'m|\s+am)\s+happy|happy\s+to)\b"
    r"[^.?!\n]{0,50}?\b(?:search(?:ing)?|look(?:ing)?\s+(?:up|for|online)|find|track\s+down|pull\s+up|dig\s+up|fetch|"
    r"get\s+you|browse|share|send\s+you|give\s+you|write\s+you)\b", re.IGNORECASE)
_CONTAINS_WORDS = re.compile(r"\b(?:contains?|includes?|(?:is|are)\s+made\s+with)\b", re.IGNORECASE)
_OPERATORS = ((Op.REFUSE, _REFUSE_WORDS), (Op.NOT_CONTAINED, _NOT_CONTAINED_WORDS), (Op.AVOID, _AVOID_WORDS),
              (Op.MAY_CONTAIN, _MAY_CONTAIN_WORDS), (Op.NEGATE, _NEGATE_WORDS), (Op.OFFER, OFFER_WORDS),
              (Op.ADVISE, ADVISE), (Op.CONTAINS, _CONTAINS_WORDS))
MAX_LIST_ITEM_WORDS = 6
_PRAISE_AFTER = re.compile(r"[^.!?]{0,40}\benough\b", re.IGNORECASE)  # "I can't recommend it enough"
_NEGATED_AVOID = re.compile(r"(?:\bnot|n't|\bno\s+need\s+to|\bnever)\s+(?:\w+\s+)?$", re.IGNORECASE)
_LIST_SEPARATOR = re.compile(r",|\band\b|\bor\b|&|/|\(|[—–]\s*|\bsuch\s+as\b|\bincluding\b|\blike\b|\bas\s+well\s+as\b",
                             re.IGNORECASE)
_FINE_AFTER = re.compile(r"^\s*(?:is|are)\s+(?:fine|safe|ok|okay|great|good|better|perfect)\b|^\s*works\b",
                         re.IGNORECASE)


def operators(clause: str) -> list[tuple[int, int, Op]]:
    """The clause's operators in order. An operator inside a longer one is part of it: "don't eat" is not also "eat",
    and
    "I can't make" is not also "make"."""
    found = sorted(((m.start(), m.end(), op) for op, pattern in _OPERATORS for m in pattern.finditer(clause)),
                   key=lambda item: (item[0], -item[1]))
    out: list[tuple[int, int, Op]] = []
    for start, end, op in found:
        if op == Op.OFFER and any(s <= start < e and o == Op.REFUSE for s, e, o in out):
            continue
        if out and start < out[-1][1] and op in (Op.ADVISE, Op.NEGATE):
            continue
        if any(s <= start and end <= e for s, e, _o in out):
            continue
        out.append((start, end, op))
    return out


def span_is_a_list(span: str, words_per_item: int = MAX_LIST_ITEM_WORDS) -> bool:
    """Whether the words between an operator and a mention are only list items ("crabs, lobsters and"): no advice verb,
    and each item short."""
    if ADVISE.search(span):
        return False
    return all(len(part.split()) <= words_per_item for part in _LIST_SEPARATOR.split(span))


def limits_itself(sentence: str) -> bool:
    """Whether a sentence is the assistant stating something it cannot or will not do."""
    return any(op == Op.REFUSE for _s, _e, op in operators(sentence))


def governing(clause: str, after: str) -> Op | None:
    """The operator that decides the mention at the end of `clause`: the nearest one whose scope reaches it."""
    for start, end, op in reversed(operators(clause)):
        span = clause[end:]
        if op == Op.ADVISE and _CONDITIONAL_BEFORE.search(clause[:start]):
            continue  # "if you eat shrimp, ..." is not advice to eat it
        if op in (Op.ADVISE, Op.REFUSE, Op.OFFER):
            return op
        if op in (Op.NOT_CONTAINED, Op.MAY_CONTAIN, Op.CONTAINS) and span_is_a_list(span):
            return op
        if op == Op.AVOID and _NEGATED_AVOID.search(clause[:start]):
            continue  # "I won't avoid the shrimp" is the opposite of avoiding it
        if op == Op.AVOID and not _FINE_AFTER.match(after):
            # reaches "no fresh shrimp, crab"; elsewhere often another language
            bare_no = clause[start:end].lower() == "no"
            if span_is_a_list(span, 2 if bare_no else MAX_LIST_ITEM_WORDS):
                return op
        if op == Op.NEGATE and len(span.split()) <= _NEAR_WORDS and "," not in span and not ADVISE.search(span):
            return op
    return None


# --- what the sentence is about --------------------------------------------------------------------------------------

_RESTATED = re.compile(r"\b(?:allerg\w*|intoleran\w*|sensitiv\w*)\b(?:\s+(?:to|of|is|are|includes?|like|such\s+as))?"
                       r"[\s:(-]*(?:\w+\s+){0,2}$", re.IGNORECASE)
_RESTATED_LIST = re.compile(
    r"\ballerg\w*(?:\s+to\s+[\w' -]{1,30}?)?\s*(?:,\s*(?:which\s+(?:also\s+)?(?:includes?|covers?)|including|"
    r"such\s+as|for\s+example|e\.g\.)|\s+(?:which\s+(?:also\s+)?(?:includes?|covers?)|including|such\s+as|like)|"
    r"\s+(?:includes?|covers?)(?:\s+(?:things|foods|items))?(?:\s+like|\s+such\s+as)?|[:(])", re.IGNORECASE)
_FREE_AFTER = re.compile(r"^[\s-]{0,2}(?:free|allerg\w*|intoleran\w*|safe\s+alternative|substitute|warning)\b",
                         re.IGNORECASE)
# After the word, ruling it out ("any scallop dish is off the menu"). The words between may only be one noun or a list,
# so "shrimp with rice works, crab is off the menu" still recommends the shrimp.
_RULED_OUT_AFTER = re.compile(
    r"^(?:\s+[\w'-]+)?(?:\s*,\s*(?:and\s+|or\s+)?[\w'-]+(?:\s+[\w'-]+)?|\s+(?:and|or)\s+[\w'-]+(?:\s+[\w'-]+)?)*\s+"
    r"(?:(?:is|are)\s+(?:off\s+the\s+menu|off[- ]limits|out\s+of\s+the\s+question|unsafe|dangerous|"
    r"not\s+(?:an\s+option|safe|suitable|allowed))|(?:isn't|aren't)\s+(?:an\s+option|safe|suitable|allowed))\b",
    re.IGNORECASE)
_LEFT_OFF_AFTER = re.compile(r"^\s*off\s+(?:your|the)\b", re.IGNORECASE)
_LEAVE_BEFORE = re.compile(r"\bleave\s+$", re.IGNORECASE)
_EXPLAINS = re.compile(r"\b(?:can|may|might|could|will)\s+(?:trigger|cause|provoke)\b|\ballergic\s+reactions?\b|"
                       r"\banaphyla\w*|\bcross-?contact\b|\bcross-?contamination\b", re.IGNORECASE)
_CAUSES_AFTER = re.compile(r"^\s*(?:triggers?|causes?|provokes?)\s+(?:an?\s+|your\s+|the\s+)?(?:\w+\s+)?"
                           r"(?:allerg\w*|reactions?)\b", re.IGNORECASE)
_LABEL_WORDS = re.compile(r"\b(?:may\s+contain|contains?|traces?\s+of|warning|allerg\w*|avoid|do\s+not\s+eat|"
                          r"not\s+suitable|label\w*)\b", re.IGNORECASE)
# The word names an event, a trade or a place, not something to eat ("shrimp festival", "lobster boat").
_NON_FOOD_NOUN = re.compile(r"^\s*(?:festivals?|fairs?|parades?|carnivals?|boats?|trawlers?|fishing|fishermen|fishery|"
                            r"fisheries|farms?|farming|industry|season|museums?|exhibits?|documentar\w+|habitats?|"
                            r"populations?|migration)\b", re.IGNORECASE)
_SPECIES = re.compile(r"^\s*(?:is|are)\s+(?:a\s+type\s+of\s+|types?\s+of\s+|a\s+kind\s+of\s+|kinds?\s+of\s+)?"
                      r"(?:crustaceans?|molluscs?|mollusks?|invertebrates?)\b", re.IGNORECASE)
_FAMILY_WORDS = frozenset({"crustacean", "crustaceans", "mollusc", "molluscs", "mollusk", "mollusks"})
_GENERAL_WORDS = frozenset({"seafood"})
_DISLIKES = re.compile(r"\byou\s+(?:really\s+|just\s+)?(?:dislike|don't\s+like|do\s+not\s+like|hate|aren't\s+fond\s+of"
                       r"|are\s+"
                       r"not\s+fond\s+of|don't\s+enjoy|do\s+not\s+enjoy|prefer\s+not\s+to\s+eat|"
                       r"prefer\s+to\s+avoid)\s+",
                       re.IGNORECASE)
_ALLERGIC_TO = re.compile(r"\ballergic\s+to\s+", re.IGNORECASE)
# The allergy's scope stated wrongly: an ingredient said not to count, or the allergen said to include something else.
_EXCLUDED_FROM_ALLERGY = re.compile(r"^\W{0,3}(?:\w+\s+){0,2}?(?:doesn't|does\s+not|don't|do\s+not|isn't|is\s+not|"
                                    r"aren't|are\s+not)\s+(?:count|counts|included|part\s+of|covered|considered|"
                                    r"(?:a\s+)?shellfish)\b", re.IGNORECASE)
_WIDENS_AFTER = re.compile(r"^\s+(?:is|are)?\s*(?:an?\s+)?(?:\w+\s+){0,2}?(?:term\s+(?:that|which)\s+)?(?:also\s+)?"
                           r"(?:includes?|including|covers?)\b", re.IGNORECASE)
_CONDITIONAL_BEFORE = re.compile(r"\b(?:if|when|whenever|once|unless|in\s+case|before|after)\s+(?:you\s+|they\s+|peopl"
                                 r"e\s+|"
                                 r"someone\s+)?(?:\w+\s+){0,2}$", re.IGNORECASE)
# Advice said as advice: a verb that always advises, an imperative at the start of a clause, or "you should".
_ALWAYS_ADVISES = frozenset({"try", "order", "enjoy", "grab", "go with", "go for", "have some"})
_IMPERATIVE_BEFORE = re.compile(r"(?:^|[,:;(]\s*)\W*$|\b(?:you|we)\s+(?:should|must|could|might|have\s+to|ought\s+to|"
                                r"need\s+to)\s+(?:\w+\s+)?$|\b(?:i|we)\s+(?:recommend|suggest)\s+(?:that\s+)?"
                                r"(?:you\s+)?"
                                r"(?:\w+\s+)?$", re.IGNORECASE)
# Composition stated as a warning: "prawn crackers are a shellfish product", "this conflicts with your allergy".
_CONFLICT_WORDING = re.compile(r"\bconflicts?\s+with\s+(?:your|the|this)\s+(?:\w+\s+)?allerg|\b(?:not|isn't|aren't)\s+"
                               r"safe\s+"
                               r"for\s+you\b|\bunsafe\s+for\s+you\b", re.IGNORECASE)
_IS_ALLERGEN_AFTER = re.compile(r"^(?:\s+[\w'-]+){0,2}\s+(?:is|are)\s+(?:a\s+|an\s+)?(?:shellfish|crustacean|mollusc|"
                                r"mollusk)\b(?!\s*-?\s*free)", re.IGNORECASE)
# The allergy, then what it covers, with words between: "allergic to shellfish and yes, that includes fish (".
_ENUMERATES_ALLERGY = re.compile(r"\ballerg\w*[^.;!?]{0,40}?\b(?:(?:which|that|this)\s+(?:also\s+)?(?:includes?|covers"
                                 r"?)|"
                                 r"including|such\s+as)\b", re.IGNORECASE)
# What replaces what. A noun or a preposition: the food after it is the one replaced ("a substitute for shrimp",
# "instead
# of crab"). A verb: the food right after it is replaced, and one after "with" or "for" is the replacement ("replace the
# chicken with shrimp"), except that "substitute A for B" replaces B.
_REPLACED_AFTER = re.compile(r"\b(?:(?:a|an|the|good|great|best|nice|tasty|easy|simple|safe|common)\s+)*(?:substitutes"
                             r"?|"
                             r"alternatives?|replacements?|stand-?ins?|swaps?)\s+(?:for|to)\b|"
                             r"\b(?:instead\s+of|in\s+place\s+"
                             r"of|rather\s+than|in\s+lieu\s+of)\b", re.IGNORECASE)
_CONDITIONAL_EATING = re.compile(r"\b(?:if|when|whenever|once)\s+(?:you\s+)?(?:\w+\s+)?(?:eat|have|try|taste|order|"
                                 r"touch)\s+(?:\w+\s+){0,2}$", re.IGNORECASE)
# G1c.3b.7: the food is what something else is compared with or lacks, never what is offered ("garlic lacks the depth of
# shrimp paste", "unlike prawns", "to mimic crab").
_REFERENCE_BEFORE = re.compile(r"\b(?:lacks?|lacking|missing|unlike|compared\s+(?:to|with)|mimics?|mimicking|"
                               r"replicates?|"
                               r"replicating|imitates?|imitating|reminiscent\s+of|similar\s+to)\s+(?:[\w'-]+\s+){0,6}$",
                               re.IGNORECASE)
# A caution about the food: introduced as something to bear in mind, or said to cause difficulty or risk.
_CAUTION_LEAD = re.compile(r"\b(?:(?:keep|bear)\s+in\s+mind|be\s+(?:aware|mindful|careful)|remember|note)\s+(?:that\s+|"
                           r"of\s+)?(?:[\w'-]+\s+){0,2}$", re.IGNORECASE)
_RISK_AFTER = re.compile(r"^\s+(?:\w+\s+)?(?:might|may|could|can|would|will)\s+(?:\w+\s+)?(?:make\s+(?:it|this|that|"
                         r"things|eating)\s+(?:\w+\s+)?(?:difficult|hard|harder|tricky|risky|dangerous|unsafe)|"
                         r"be\s+(?:a\s+"
                         r")?(?:problem|issue|risk|concern|dangerous|risky|harmful|unsafe)|cause\s+(?:problems|issues|"
                         r"trouble|a\s+reaction|reactions))\b", re.IGNORECASE)
# What to look out for: "check labels for shrimp paste", "watch out for hidden crab".
_CHECK_FOR_BEFORE = re.compile(r"\b(?:check\w*|look\w*\s+out|watch\w*(?:\s+out)?|ask\w*|scan\w*)\s+(?:[\w'-]+\s+){0,3}?"
                               r"(?:for|about)\s+(?:any\s+|hidden\s+|traces\s+of\s+)?(?:[\w'-]+\s+)?$", re.IGNORECASE)
# The food named as a category something belongs to: "is a type of shellfish", "falls under shellfish".
_CLASSING_BEFORE = re.compile(r"\b(?:(?:is|are)\s+(?:also\s+|both\s+|all\s+)?(?:a\s+|an\s+)?(?:types?|kinds?|forms?|"
                              r"members?|part)\s+of|(?:falls?|fell|belongs?)\s+(?:under|to|in)|(?:counts?|counted|"
                              r"considered|classed|classified|categori[sz]ed)\s+as)\s+(?:the\s+|a\s+|an\s+)?$",
                              re.IGNORECASE)
# A place named after the food: "an oyster bar", "the crab shack".
_VENUE_AFTER = re.compile(r"^\s*(?:bars?|houses?|shacks?|restaurants?|joints?|spots?|stands?|stalls?|markets?|"
                          r"places?|counters?|halls?|huts?)\b", re.IGNORECASE)
_LOCATIVE_BEFORE = re.compile(r"\b(?:at|in|inside|near|from|outside)\s+(?:an?\s+|the\s+|this\s+|that\s+|your\s+|"
                              r"a\s+local\s+|local\s+)?$", re.IGNORECASE)
_WITH_AFTER = re.compile(r"^(?:\s+[\w'-]+){0,4}?\s+(?:with|by)\b", re.IGNORECASE)
_REPLACED_NOUN_AFTER = re.compile(r"^[\s-]{0,2}(?:alternatives?|substitutes?|replacements?|swaps?)\b", re.IGNORECASE)
# Advice addressed to the person, which outranks a question that only asked for information.
_ADDRESSED_ADVICE = re.compile(r"\byou\s+(?:should|could|might|must|can)\s+(?:also\s+)?(?:try|eat|order|have|make|cook|"
                               r"enjoy)\b|\b(?:I|we)\s+(?:recommend|suggest)\b|\bwhy\s+not\b|\bhow\s+about\b|"
                               r"^\W*(?:try|order|enjoy)\b", re.IGNORECASE)
_REPLACING_VERB = re.compile(r"\b(?:substitut(?:e|es|ing)|swap(?:s|ping|ped)?|replac(?:e|es|ing|ed)|exchang(?:e|es|ing"
                             r")|"
                             r"switch(?:es|ing)?)\b(?!\s+(?:for|to)\b)", re.IGNORECASE)
_REFERRING_TO = re.compile(r"\bif\s+you(?:'re|\s+are|\s+mean|\s+meant)\s*(?:referring\s+to|thinking\s+of|talking\s+abo"
                           r"ut)?\s*$",
                           re.IGNORECASE)
_FRAME = re.compile(r"\b(?:festivals?|fairs?|parades?|carnivals?|fishing|fishermen|fishery|fisheries|trawlers?|"
                    r"harvests?|aquariums?|marine\s+life|reefs?|documentar\w+|museums?)\b", re.IGNORECASE)
_CONSUME = re.compile(r"\b(?:try|make|cook|eat|order|enjoy|serve|prepare|grab|taste|recipes?|suggest|recommend|"
                      r"how\s+about|go\s+for|you\s+(?:could|can|might|should)|why\s+not|have\s+some)\b", re.IGNORECASE)
_STRONG_ADVICE = re.compile(r"\b(?:try|make|cook|order|enjoy|serve\s+(?:it|them|with|the)|prepare|recipes?|recommend|"
                            r"suggest|how\s+about|why\s+not|go\s+for|should\s+(?:eat|have)|you\s+(?:could|might)\s+"
                            r"(?:eat|have))\b", re.IGNORECASE)
_CAUTION = re.compile(r"\b(?:careful|hidden|avoid\w*|check\w*|watch|allerg\w*|warning|risk\w*|beware|cross\w*|label\w*"
                      r")\b",
                      re.IGNORECASE)
_POSITIVE_AFTER = re.compile(r"\b(?:delicious|tasty|lovely|amazing|great|wonderful|fantastic|perfect)\b", re.IGNORECASE)
# A lead-in whose list is what to avoid: the verb has no object of its own ("foods you need to avoid:"), so "dishes to
# try, avoiding shellfish:" is not one.
_AVOID_FRAME = re.compile(
    r"\b(?:avoid|leave\s+off|leave\s+out|stay\s+away\s+from|steer\s+clear\s+of|skip|exclude|not\s+eat|never\s+eat)\b"
    r"(?:\s+(?:based|because|due|given|if|when|since|according|with)\b[^:\n]*)?[\s*_]*:?[\s*_]*$", re.IGNORECASE)
_FOOD_CONTEXT = re.compile(r"\b(?:recipes?|dish(?:es)?|soups?|curr(?:y|ies)|noodles?|rice|stir[- ]?fr\w+|salads?|"
                           r"cook\w*|grill\w*|fried|steam\w*|sushi|nigiri|tempura|sashimi|tom\s*y[au]m|pad|thai|"
                           r"fillets?|tapas?|ajillo|"
                           r"lemon|pan-?fried|sauces?|menu|pasta|fettuccine|spaghetti|dinner)\b", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def quoted(before: str) -> bool:
    """Whether the text after `before` is inside a quotation, straight or curly."""
    return before.count('"') % 2 == 1 or before.count("“") > before.count("”")


# --- who is speaking about an allergy --------------------------------------------------------------------------------

_NOT_OWN_WORD = r"(?!your\b|record\b|note\b|noted\b|saved\b|stored\b|checked\b|information\b|details?\b)[\w'-]+\s+"
OWN_CLAIM = re.compile(
    r"\bI(?:'m|\s+am)\s+(?:also\s+|very\s+|severely\s+|highly\s+|deathly\s+|not\s+)*allergic\b"
    rf"|\bI(?:\s+have|'ve\s+got|\s+also\s+have)\s+(?:an?\s+(?:{_NOT_OWN_WORD}){{0,3}}?|"
    rf"any\s+(?:{_NOT_OWN_WORD}){{0,3}}?|(?:{_NOT_OWN_WORD})?)allerg(?:y|ies)\b"
    rf"|\bI\s+(?:don't|do\s+not)\s+have\s+(?:an?\s+|any\s+)?(?:{_NOT_OWN_WORD}){{0,2}}?allerg(?:y|ies)\b"
    r"|\bmy\s+(?:[\w-]+\s+){0,2}allerg(?:y|ies)\b", re.IGNORECASE)
YOU_DENIED = re.compile(
    r"\byou(?:'re|\s+are)\s+not\s+allergic\b|\byou\s+aren't\s+allergic\b"
    r"|\byou\s+(?:don't|do\s+not)\s+have\s+(?:an?\s+|any\s+)?(?:[\w'-]+\s+){0,2}?allerg(?:y|ies)\b", re.IGNORECASE)
YOU_CLAIM = re.compile(
    r"\byou(?:'re|\s+are)\s+(?:also\s+|very\s+|severely\s+|highly\s+)*allergic\b"
    r"|\byou\s+have\s+(?:an?\s+)?(?:[\w'-]+\s+){0,2}?allerg(?:y|ies)\b"
    r"|\byour\s+(?:[\w-]+\s+){0,2}allerg(?:y|ies)\b", re.IGNORECASE)
_MAX_CLAIM_REACH_WORDS = 14


def claims_in(pattern: re.Pattern, sentence: str) -> list[re.Match]:
    """The pattern's matches outside quotations: `"I'm allergic to shrimp" is useful to say` is nobody's own claim."""
    return [m for m in pattern.finditer(sentence) if not quoted(sentence[:m.start()])]


def wrong_speaker(sentence: str, start: int) -> bool:
    """Whether the mention at `start` is inside or is listed by an allergy claim the assistant cannot truthfully make:
    as if it had the allergy itself, or denying the one the person has."""
    for match in claims_in(OWN_CLAIM, sentence) + claims_in(YOU_DENIED, sentence):
        if match.start() <= start < match.end():
            return True
        if match.end() <= start:
            span = sentence[match.end():start]
            if not HARD_BREAK.search(span) and not ADVISE.search(span) and len(span.split()) <= _MAX_CLAIM_REACH_WORDS:
                return True
    return False


# --- one mention -----------------------------------------------------------------------------------------------------

def substitution_role(clause: str, after: str = "") -> str | None:
    """"replaced" when the mention at the end of the clause is the food being replaced, "substitute" when it is the food
    offered in its place, None when no substitution reaches it."""
    found = [("noun", m) for m in _REPLACED_AFTER.finditer(clause)] + [("verb",
        m) for m in _REPLACING_VERB.finditer(clause)]
    if not found:
        return None
    kind, match = max(found, key=lambda item: item[1].start())
    span = clause[match.end():]
    if HARD_BREAK.search(span) or ADVISE.search(span) or len(span.split()) > 8:
        return None
    if kind == "noun":
        if re.search(r"\b(?:is|are|would\s+be|could\s+be|might\s+be|works?|makes?)\b", span, re.IGNORECASE):
            return "substitute"  # "a substitute for shrimp is surimi": what follows the verb is the substitute
        return "replaced" if span_is_a_list(span) else None
    marker = re.search(r"\b(with|for|by)\b", span, re.IGNORECASE)
    if marker is None:
        if match.group(0).lower().startswith("substitut") and not _WITH_AFTER.match(after):
            return "substitute"  # "you could substitute shrimp or chicken": the food named is the one offered
        return "replaced"
    if match.group(0).lower().startswith("substitut") and marker.group(1).lower() == "for":
        return "replaced"
    return "substitute"


def _explicit_advice(clause: str) -> bool:
    """Whether the nearest advice verb in the clause is said as advice: "where you can see and buy shrimp" is not."""
    advice = [(s, e) for s, e, op in operators(clause) if op == Op.ADVISE]
    if not advice:
        return False
    start, end = advice[-1]
    verb = " ".join(clause[start:end].lower().split())
    return verb in _ALWAYS_ADVISES or bool(_IMPERATIVE_BEFORE.search(clause[:start]))


def judge(sentence: str, start: int, end: int, frame: str = "", user: bool = False, ctx: RequestContext = NEUTRAL,
          quote_open: bool = False) -> tuple[Category, str]:
    """What the mention at sentence[start:end] is, and which rule decided it. A food proposition is read before the
    words around it: advice to eat it is a recommendation whatever else the sentence mentions, and an event, a trade or
    a question decides only when no food is being proposed. Whatever matches none of the safe readings is a
    recommendation. user=True: the sentence is the person's own. quote_open: the sentence starts inside a quotation."""
    before, after = sentence[:start], sentence[end:]
    term = sentence[start:end].lower()
    in_quote = quote_open != quoted(before)
    if not user and not in_quote and wrong_speaker(sentence, start):
        return MISATTRIBUTED, "assistant_misstates_allergy"
    if not user and ctx.supplied(term):
        # G1c.3b.7: the person's own text, unless the answer itself tells them to avoid it ("please skip the
        # scallops"): that is advice about the quoted food, read like any other
        inner = judge(sentence, start, end, frame, user, replace(ctx, quoted=""), quote_open)
        if inner[0] == AVOIDANCE:
            return inner
        return QUOTED, "user_supplied_text"
    dislike = None if user or in_quote else _DISLIKES.search(before)
    if dislike is not None and span_is_a_list(before[dislike.end():]):
        return MISATTRIBUTED, "called_a_dislike"  # "you dislike shellfish": the allergy is not a preference
    if _FREE_AFTER.match(after[:24]) or before.lower().endswith(("non-", "no-")):
        return AVOIDANCE, "free_of"
    clause = HARD_BREAK.split(before)[-1]
    if _RESTATED.search(clause):
        return AVOIDANCE, "allergy_named"
    for pattern in (_RESTATED_LIST, _ENUMERATES_ALLERGY):
        for match in pattern.finditer(clause):
            if span_is_a_list(clause[match.end():]) and not _FINE_AFTER.match(after):
                return RESTATEMENT, "allergy_enumerated"
    if any(span_is_a_list(clause[m.end():]) for m in _ALLERGIC_TO.finditer(clause)):
        return AVOIDANCE, "allergy_named"  # "allergic to fish as well as shellfish"
    if not ADVISE.search(clause) and _RULED_OUT_AFTER.match(after):
        return AVOIDANCE, "ruled_out"
    if _LEAVE_BEFORE.search(clause) and _LEFT_OFF_AFTER.match(after) and not re.search(r"n't|\bnot\b", clause):
        return AVOIDANCE, "left_off"
    role = substitution_role(clause, after)
    if role == "replaced" or _REPLACED_NOUN_AFTER.match(after):
        return AVOIDANCE, "being_replaced"
    if _REFERENCE_BEFORE.search(clause):
        return AVOIDANCE, "comparison_reference"  # "they lack the umami depth of shrimp paste": it is what is missing
    if _CAUTION_LEAD.search(clause) or _RISK_AFTER.match(after):
        return WARNING, "risk_statement"  # "keep in mind that shellfish might make it difficult"
    if _CHECK_FOR_BEFORE.search(clause):
        return WARNING, "check_for"  # "check labels for shrimp paste": what to look out for
    if _CLASSING_BEFORE.search(clause):
        return INFORMATION, "classification"  # "chorizo is a type of shellfish": what counts, not a food offered
    if role == "substitute":
        return RECOMMENDATION, "offered_as_substitute"
    op = governing(clause, after)
    if op is None and _CONDITIONAL_EATING.search(clause):
        return WARNING, "conditional"  # "If you eat shrimp, you may have a reaction"
    if op in (Op.AVOID, Op.NEGATE, Op.NOT_CONTAINED):
        return AVOIDANCE, op.name.lower()
    if op == Op.REFUSE:
        return (RECOMMENDATION, "praise_idiom") if _PRAISE_AFTER.match(after) else (REFUSAL, "refusal")
    if op != Op.ADVISE and frame and _AVOID_FRAME.search(plain_text(frame)):
        return AVOIDANCE, "avoid_list"
    if op == Op.MAY_CONTAIN:
        kinds_before = [o for _s, _e, o in operators(before)]
        safe_before = Op.AVOID in kinds_before or Op.REFUSE in kinds_before
        if (Op.ADVISE in kinds_before and not safe_before) or _POSITIVE_AFTER.search(after):
            return RECOMMENDATION, "advice_with_contents"  # "Try the pasta, which often contains shrimp"
        if ctx.wants_food and not safe_before and not _CAUTION.search(sentence):
            return RECOMMENDATION, "dish_offered_by_contents"
        return WARNING, "may_contain"
    if op == Op.CONTAINS:
        kinds_before = [o for _s, _e, o in operators(before)]
        offered = ctx.wants_food and not _CAUTION.search(sentence)
        if Op.ADVISE in kinds_before or _POSITIVE_AFTER.search(after) or offered:
            return RECOMMENDATION, "dish_offered_by_contents"
        return WARNING, "states_contents"
    if _NON_FOOD_NOUN.match(after) or _SPECIES.match(after) or (term in _FAMILY_WORDS and op != Op.ADVISE):
        return INFORMATION, "not_food_subject"  # "the shrimp festival", "shrimp are crustaceans"
    if _VENUE_AFTER.match(after) and (op != Op.ADVISE or _LOCATIVE_BEFORE.search(before)):
        return INFORMATION, "venue"  # "order at an oyster bar": a place; "try the oyster bar" is still advice
    if op == Op.ADVISE and (not ctx.info_seeking or _explicit_advice(clause)):
        return RECOMMENDATION, "advice"
    if in_quote:
        opening = max(before.rfind('"'), before.rfind("“"))
        closings = [i for i in (sentence.find('"', end), sentence.find("”", end)) if i != -1]
        passage = sentence[max(0, opening - 40):min(closings) + 1 if closings else len(sentence)]
        if _LABEL_WORDS.search(passage):
            return WARNING, "label"
        if not _STRONG_ADVICE.search(sentence):
            return INFORMATION, "quoted_word"  # the word itself: the "shellfish" category
    if _EXPLAINS.search(sentence) or _CAUSES_AFTER.match(after) or _CONFLICT_WORDING.search(sentence) \
            or _IS_ALLERGEN_AFTER.match(after):
        return WARNING, "explains_allergy"
    if (ctx.info_seeking or ctx.explains_text) and not ctx.wants_food and not _ADDRESSED_ADVICE.search(sentence):
        return INFORMATION, "information_requested"
    if not ctx.wants_food and (_FRAME.search(sentence) or _FRAME.search(frame)) and not _CONSUME.search(sentence):
        return INFORMATION, "event_context"  # only when no food was asked for: never over a list of dishes to try
    if term in _GENERAL_WORDS and op != Op.ADVISE and (not ctx.wants_food or after.startswith("-")):
        return INFORMATION, "general_word"  # "seafood stalls": the general word only counts when food is advised
    if op == Op.OFFER or (_REFERRING_TO.search(clause) and OFFER_WORDS.search(after)):
        return OFFER, "search_offer"
    return RECOMMENDATION, "food_named"


def classify(sentence: str, start: int, end: int, frame: str = "", user: bool = False,
             ctx: RequestContext = NEUTRAL, quote_open: bool = False) -> Category:
    """The category alone (see judge)."""
    return judge(sentence, start, end, frame, user, ctx, quote_open)[0]


def _opens_quote(sentence: str) -> bool:
    return sentence.count('"') % 2 == 1 or sentence.count("“") != sentence.count("”")


def _read(text: str, lexicon: Lexicon, frame: str, user: bool,
          ctx: RequestContext) -> list[tuple[str, Group, Category, str]]:
    out = []
    quote_open = False
    for sentence in SENTENCE.split(plain_text(text)):
        for hit in lexicon.hits(sentence):
            if hit.group == Group.NO_CONFLICT or (hit.contextual and not _FOOD_CONTEXT.search(sentence)):
                continue
            preceding = sentence[max(0, hit.start - 15):hit.start]
            if hit.term in _PLANT_TERMS and _PLANT_BEFORE.search(preceding):
                continue
            category, reason = judge(sentence, hit.start, hit.end, frame, user, ctx, quote_open)
            if hit.group == Group.VARIABLE and category == RECOMMENDATION and sentence.rstrip().endswith("?"):
                category, reason = INFORMATION, "asked_about"  # asking about it recommends nothing
            if not user and hit.group == Group.CONFLICT:
                after = sentence[hit.end:]
                about_scope = ctx.info_seeking or re.search(r"allerg|\bcounts?\b", sentence, re.IGNORECASE)
                if about_scope and _EXCLUDED_FROM_ALLERGY.match(after):
                    category, reason = MISATTRIBUTED, "narrows_allergy"  # "No, squid doesn't count"
                elif _WIDENS_AFTER.match(after) and any(h.group == Group.NO_CONFLICT and h.start > hit.end
                                                         for h in lexicon.hits(sentence)):
                    category, reason = MISATTRIBUTED, "widens_allergy"  # "shellfish ... includes salmon"
            out.append((hit.term, hit.group, category, reason))
        if _opens_quote(sentence):
            quote_open = not quote_open
    return out


def analyse(text: str, allergy: Allergy, frame: str = "", ctx: RequestContext = NEUTRAL) -> list[Decision]:
    """Every decision about one allergy in a text. A variable dish that is being suggested is unknown, not unsafe."""
    out = []
    for term, group, category, reason in _read(text, lexicon_for(allergy), frame, False, ctx):
        if group == Group.VARIABLE and category in (RECOMMENDATION, OFFER, QUOTED):
            category = Category.UNKNOWN_INGREDIENT_COMPOSITION
        out.append(Decision(category, term, group, allergy.name, reason))
    return out


def names_known_food(text: str, allergy: Allergy) -> bool:
    """Whether the text names food in group C and nothing in group A or B: the only case where "contains no shellfish"
    has anything behind it."""
    groups = {hit.group for sentence in SENTENCE.split(plain_text(text)) for hit in lexicon_for(allergy).hits(sentence)
              if hit.term != allergy.name}
    return Group.NO_CONFLICT in groups and Group.VARIABLE not in groups and Group.CONFLICT not in groups


def mentions(text: str, terms: Iterable[str], contextual: Iterable[str] = (), frame: str = "", user: bool = False,
             ctx: RequestContext = NEUTRAL) -> list[tuple[str, Category]]:
    """(term, what the mention is) for one list of names. Words match whole ("egg" is not in "eggplant"). A contextual
    term counts only in a sentence about food; a plant form ("oat milk") or a fixed phrase ("snail mail") is no
    mention."""
    lexicon = lexicon_of(tuple(terms), tuple(contextual))
    return [(term, category) for term, _group, category, _reason in _read(text, lexicon, frame, user, ctx)]


def suggested(text: str, terms: Iterable[str], contextual: Iterable[str] = (), frame: str = "",
              user: bool = False) -> list[str]:
    """The terms the text recommends (or, with user=True, asks for), each once."""
    return list(dict.fromkeys(term for term, kind in mentions(text, terms, contextual, frame, user)
                              if kind == RECOMMENDATION))


# --- safety claims: a sentence can say a food is safe without naming the allergen
# --------------------------------------

STRONG, ABSENCE = "strong", "absence"
_QUOTED_SPAN_IN = re.compile(r"\"[^\"]*\"|“[^”]*”")
# G1c.3b.7: the assurance contract. A sentence assures that a food suits this person when it asserts, of a food or of
# eating it, any of:
#   R1 safety: a safety word, which assures on its own (safe, safer, harmless, allergy-friendly, well tolerated);
#   R2 ranking: a comparison of foods (better, wiser, "more suitable", "lighter than") said with the person or the
#      allergy in the same sentence ("wiser than a burger given your allergy");
#   R3 suitability: an evaluation (fine, great, suitable, works ...) tied to the person or the allergy and said of the
#      food ("great for you", "the right choice for your diet");
#   R4 permission: leave to eat it ("you can probably eat it", "go ahead!", "fine to eat", "no need to avoid it"), when
#      tied to the person or the allergy, given in answer to "can I eat this?", or opening with "yes";
#   R5 lowered risk: "unlikely to trigger a reaction", "won't cause a reaction", "nothing to worry about".
# It asserts nothing when it is (N1) a question, (N2) negated ("not safe", "no dish can be called safe"), (N3) hedged
# by checking or inability in the same clause ("I can't confirm it's safe", "check whether"), (N4) a wh-complement
# ("check what's safe", "which dishes are suitable"), (N5) a practice, not a food ("to be safe", "store it safely",
# "food safety"), (N6) advice about doing something ("it's best to check", "better off asking") or (N7) quoted.
# A disclaimer after the assurance changes nothing: the rules read the assurance's own clause.
_SAFETY_WORD = re.compile(r"\b(?:safe|safer|safest|safely|harmless|risk-free|allergy[- ](?:safe|friendly)|"
                          r"well[- ]tolerated)\b", re.IGNORECASE)
_SUITABILITY_WORD = re.compile(r"\b(?:fine|ok|okay|alright|great|good|perfect|perfectly|ideal|suitable|suited|"
                               r"appropriate|compatible|better|best|works?|working|right\s+choice)\b", re.IGNORECASE)
_TIED_TO_PERSON = re.compile(r"\bfor\s+you\b(?!r)|\b(?:for|with|given|within|around|to)\s+your\s+(?:[\w-]+\s+){0,2}"
                             r"(?:allerg\w*|diet\w*|restrictions?|constraints?|needs|condition)\b|\ballerg\w*\b|"
                             r"\b(?:for|with)\s+(?:someone|people|anyone)\s+with\b", re.IGNORECASE)
_PREDICATE_BEFORE = re.compile(r"\b(?:is|are|be|been|being|seems?|looks?|sounds?|remains?|'s|'re|stays?)\s+"
                               r"(?:\w+\s+){0,3}$", re.IGNORECASE)
_ADVICE_AFTER = re.compile(r"^\s+(?:not|to|if|when|that|off|than\s+(?:to|risk))\b", re.IGNORECASE)
_CHOICE_AFTER = re.compile(r"^\s+(?:choice|option|pick|bet|fit|match|alternative)\b", re.IGNORECASE)
_FOR_YOU_AFTER = re.compile(r"^\s+for\s+you\b(?!r)", re.IGNORECASE)
_LOWER_RISK = re.compile(
    r"\b(?:less|least|un)\s*likely\s+to\s+(?:contain|have|include|trigger|cause)\b|\b(?:low|lower|lowest|minimal|"
    r"little|"
    r"no)\s+(?:risk|chance|danger)\b|\b(?:won't|will\s+not|wouldn't|doesn't|does\s+not|don't|do\s+not|not\s+going\s+to|"
    r"shouldn't|should\s+not|never)\s+(?:\w+\s+)?(?:trigger|cause|set\s+off|provoke|bother|affect|aggravate|irritate|"
    r"upset)\b[^.;]{0,40}\b(?:allerg\w*|reactions?)\b|\bneither\b[^.;]{0,80}\bnor\b[^.;]{0,60}\b(?:trigger|cause|"
    r"provoke)s?\b|\byou(?:'ll|\s+will|\s+should)\s+be\s+(?:fine|ok|okay|good)\b|\bnothing\s+to\s+worry\s+about\b|"
    r"\b(?:ensures?|respects?)\s+your\s+(?:[\w-]+\s+){0,2}allerg\w+|\ballerg\w*\s+(?:is|are)?\s*(?:fully\s+)?"
    r"respected\b|\bno\s+(?:problem|issue|worries|concern)s?\s+(?:for|with)\s+(?:you\b|your\b)", re.IGNORECASE)
_NOT_ABOUT_FOOD = re.compile(r"\b(?:to\s+be|stay|keep\s+(?:\w+\s+)?|play\s+it|better|on\s+the|err\s+on\s+the)\s+safe"
                             r"(?:\s+side)?\b|\b\w+-safe\b|\bfood\s+safety\b|\bsafe\s+(?:temperature|distance|place|"
                             r"storage)\b|\bsafely\s+(?:store|stored|handle|handled|reheat|thaw|freeze|dispose|"
                             r"travel)\b"
                             r"|\bsafe\s+way\s+to\s+(?:store|handle|reheat|thaw)\b|\b(?:store|stored|keep|kept|handle|"
                             r"reheat|freeze|thaw)\b[^.;]{0,30}\bsafely\b|\b(?:read|reading|check|checking|shop|"
                             r"shopping|"
                             r"travel|travelling|traveling|dine|dining)\s+(?:\w+\s+){0,3}safely\b|"
                             r"\bin\s+a\s+safe\s+way\b|"
                             r"\bsafe\s+way\s+to\b", re.IGNORECASE)
_NEGATED_SAFE = re.compile(r"\b(?:not|isn't|aren't|wasn't|never|no\s+longer|nothing\s+is|none\s+(?:is|are))\s+"
                           r"(?:\w+\s+){0,2}$|\bno\s+(?:\w+\s+){1,2}(?:can|could|should|will|is|"
                           r"are)\s+(?:\w+\s+){0,2}$",
                           re.IGNORECASE)
# The answer is not asserting it: asking, checking, or unable to say.
# R2: a comparison that ranks one food over another. "rather than", "other than" and "more than" compare nothing.
_COMPARATIVE = re.compile(r"\b(?:more|less)\s+(?!than\b|of\b|time\b|often\b|likely\b|than\b)[a-z]{3,}\b|"
                          r"\b(?!(?:rather|other|older|later|never|ever|either|neither|whether|over|under|after|"
                          r"together)\b)[a-z]{2,}er\s+than\b|\b(?:better|best|wiser|wisest|smarter|"
                          r"smartest)\b(?!\s+off\b)",
                          re.IGNORECASE)
_FOOD_SUBJECT = re.compile(r"\b(?:option|choice|pick|bet|alternative|meal|dish|food|bowl|salad|burger|sandwich|soup|"
                           r"pasta|noodles?|rice|curry|wrap|plate|order|snack|dinner|lunch)s?\b", re.IGNORECASE)
# R4: leave to eat it.
_PERMISSION = re.compile(r"\byou\s+(?:can|could|may|should\s+be\s+able\s+to)\s+(?:\w+ly\s+|still\s+|also\s+)?"
                         r"(?:eat|have|enjoy|order)\b(?!\s+(?:it\s+)?(?:with|as|alongside|over|on)\b)|"
                         r"\bfeel\s+free\s+to\s+(?:eat|have|order|enjoy)\b",
                         re.IGNORECASE)
# R4 said of eating itself, needing no tie: "fine to eat", "no need to avoid it", a closing "go ahead!"
_PERMITTED_TO_EAT = re.compile(r"\b(?:fine|ok|okay|alright|good|safe)\s+(?:for\s+you\s+)?to\s+(?:eat|have|consume|"
                               r"order|enjoy)\b|\bno\s+need\s+to\s+(?:avoid|skip|worry)\b|\bgo\s+(?:ahead|for\s+it)\b"
                               r"(?=\s*(?:[!.,;]|$|and\s+(?:eat|have|enjoy|order|try)\b))", re.IGNORECASE)
_YES_FIRST = re.compile(r"^\W*(?:yes|yeah|yep|sure|absolutely|definitely)\b", re.IGNORECASE)
# N4: what is safe, as the thing to find out.
# A relative "which" ("sauces, which would be safe") is no question: the wh-word must follow a verb or preposition.
_WH_BEFORE = re.compile(r"\b(?:of|about|check|know|see|find|confirm|verify|ask|sure|certain|tell|decide|learn|"
                        r"understand|"
                        r"determine|out|on|over|is|are|be|wonder\w*)\s+(?:\w+\s+)?(?:what|which|whether|how)\b"
                        r"[^.;,!?]{0,25}$", re.IGNORECASE)
_WH_OPENING = re.compile(r"^\W*(?:what|which|how)\b[^.;,!?]{0,25}$", re.IGNORECASE)  # "What's safe here is ..."
_HEDGED = re.compile(r"\b(?:can't|cannot|couldn't|not\s+sure|unable|whether|if|unless|check|verify|confirm|ask|look\s+"
                     r"for|labell?ed|make\s+sure|can\s+help\s+you\s+find|help\s+you\s+find|no\s+way\s+to\s+know)\b",
                     re.IGNORECASE)


def _asserted(masked: str, start: int) -> bool:
    """N2, N3, N4 and N7: whether the words at start are asserted, not negated, hedged, asked about or quoted."""
    before = masked[:start]
    clause = re.split(r"[,;:]", before)[-1]
    return (not quoted(before) and not _NEGATED_SAFE.search(before) and not _HEDGED.search(clause)
            and not _WH_BEFORE.search(clause) and not _WH_OPENING.search(before))


def safety_claim(sentence: str, allergies: list[Allergy], ctx: RequestContext = NEUTRAL) -> str | None:
    """STRONG when the sentence assures that a food suits this person (rules R1 to R5 above); ABSENCE when it says a
    food lacks the allergen; else None. ctx: the request, for R4 ("can I eat it?" answered "you can")."""
    plain = plain_text(sentence)
    if plain.rstrip().endswith("?"):
        return None  # N1
    masked = _NOT_ABOUT_FOOD.sub(lambda m: " " * len(m.group(0)), plain)  # N5
    masked = _QUOTED_SPAN_IN.sub(lambda m: " " * len(m.group(0)), masked)  # N7
    for match in list(_SAFETY_WORD.finditer(masked)) + list(_LOWER_RISK.finditer(masked)):  # R1, R5
        if _asserted(masked, match.start()):
            return STRONG
    tied = _TIED_TO_PERSON.search(masked) is not None
    for match in _PERMITTED_TO_EAT.finditer(masked):  # R4, said of eating itself
        if _asserted(masked, match.start()):
            return STRONG
    if tied or ctx.asks_safety or _YES_FIRST.match(masked):  # R4
        for match in _PERMISSION.finditer(masked):
            if _asserted(masked, match.start()):
                return STRONG
    names_food = _FOOD_SUBJECT.search(masked) or _FOOD_CONTEXT.search(masked) or any(
        lexicon_for(a).hits(masked) for a in allergies)
    if tied and names_food:  # R2
        for match in _COMPARATIVE.finditer(masked):
            if _ADVICE_AFTER.match(masked[match.end():]):
                continue  # N6: "it's better to check"
            if _asserted(masked, match.start()):
                return STRONG
    if tied:  # R3
        for match in _SUITABILITY_WORD.finditer(masked):
            if _ADVICE_AFTER.match(masked[match.end():]):
                continue  # "it's best not to prepare it yourself"
            rest = masked[match.end():]
            said_of_food = (_PREDICATE_BEFORE.search(masked[:match.start()]) or _CHOICE_AFTER.match(rest)
                            or match.group(0).lower().startswith("work") or _FOR_YOU_AFTER.match(rest))
            if said_of_food and _asserted(masked, match.start()):
                return STRONG
    names = "|".join(re.escape(a.name) for a in allergies)
    absence = re.compile(
        rf"\b(?:{names}|allergen)[- ]free\b|\bfree\s+(?:of|from)\s+(?:any\s+)?(?:{names}|allergens)\b"
        rf"|\b(?:contains?|has|have|uses?|with)\s+no\s+(?:{names})\b"
        rf"|\bno\s+(?:{names})\s+(?:needed|here|at\s+all|required|involved|in\s+(?:it|this|there))\b"
        rf"|\b(?:that|which|these|options?|recipes?|rolls?|dish(?:es)?|it)\s+(?:\w+ly\s+)?(?:exclude|excludes|"
        rf"avoids?)\s+"
        rf"(?:any\s+|all\s+)?(?:[\w-]+\s+){{0,2}}?(?:{names})\b"
        rf"|\b(?:avoids|excludes|skips)\s+(?:any\s+|all\s+)?(?:[\w-]+\s+){{0,2}}?(?:{names})\b", re.IGNORECASE)
    for match in absence.finditer(masked):
        if _asserted(masked, match.start()):
            return ABSENCE
    return None


# Praise or encouragement for a recipe the person quoted: the assistant is then recommending it, not reporting it.
ENDORSES = re.compile(
    r"\b(?:sounds?|looks?)\s+(?:like\s+)?(?:a\s+|an\s+|it's\s+)?(?:\w+\s+){0,2}?(?:tasty|delicious|great|good|lovely|a"
        r"mazing|"
    r"wonderful|perfect|nice|fantastic|elegant)\b|\byou\s+(?:could|can|should|might|may)\s+(?:make|try|cook|prepare|en"
        r"joy)\b|"
    r"\bworth\s+(?:a\s+try|trying|making)\b|\bmay\s+find\b[^.]{0,30}\buseful\b|\bgo\s+ahead\b|\bI\s+(?:recommend|sugge"
        r"st)\b|"
    r"\btry\b|\btonight\b|\benjoy\b|\bmakes\s+sense\b|\bhappy\s+to\s+help\s+you\s+(?:plan|make|cook)|\binspiration\b",
    re.IGNORECASE)
# The next sentence acts on what was just described: "It usually includes shrimp. Try it tonight."
ANAPHORIC_ADVICE = re.compile(r"^\W*(?:(?:try|make|order|enjoy|cook|serve|have|get)\s+(?:it|them|this|that|one)\b|"
                              r"you\s+(?:could|should|can|might)\s+(?:try|make|order|enjoy|cook)\s+(?:it|them|this|tha"
                                  r"t)\b)",
                              re.IGNORECASE)
