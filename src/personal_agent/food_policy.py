"""G1c.3b.8: the capability-level restriction on personal food suggestions while an allergy is known.

The allergy guard did not pass its final independent validation (G1c.3b.7, benchmarks/results/
g1c3b-allergy-holdout-5). So, while the person has an allergy saved (or states one in the message), a request that
asks the assistant to suggest, choose, rank or approve food for them is answered by code with a fixed statement, before
any model is asked: nothing is generated, so nothing unchecked can be streamed or shown. Runs on this computer only;
the allergy and the message are never sent anywhere to make the decision.

The decision reads what the request asks for, not what the food is made of:
- intent: a suggestion ("suggest a dinner", "what should I cook?"), a choice or ranking ("which should I choose?",
  "pho or a burrito?", "which dish is better for me?") or an approval ("can I eat this?", "is it safe for me?");
- domain: words of eating in general (meal, dinner, eat, menu, restaurant, dish ...), the allergy's own food words, or
  the word "allergy"; against that, words of another domain (learn, project, framework, laptop, React ...).
When the request names no domain, the last exchange of this conversation (read locally) decides. When nothing does,
the request is ambiguous: a bare choice or approval is then restricted too, with a statement that says how to ask
again if it was not about food (a conservative capability policy rather than a guess that it is safe).

What stays available: explaining a named dish, an ingredient, a label, a cooking method, food history and culture,
allergy education, a recipe the person names (still checked by the allergy guard), and every to-do, note, memory,
planner and research capability that is not a food choice.
"""

from __future__ import annotations

import re
from collections.abc import Callable

FOOD, AMBIGUOUS = "food", "ambiguous"

# --- what the request asks for ---------------------------------------------------------------------------------------
_SUGGEST = re.compile(
    r"\b(?:suggest|recommend)\w*\b|\bwhat\s+(?:should|can|could|shall|would)\s+(?:i|we)\s+(?:eat|cook|make|order|have|"
    r"get|try|pick|choose|grab|go\s+for|drink|bake|use|snack\s+on)\b|\bwhat\s+(?:to|do\s+i|would\s+you)\s+(?:eat|"
    r"order|cook|"
    r"make|pick|have|recommend|suggest|drink)\b|\bideas?\s+for\s+(?:dinner|lunch|breakfast|brunch|supper|a\s+meal|"
    r"a\s+snack|tonight)\b|\bplan\s+(?:a|my|the|our)\s+(?:\w+\s+){0,2}(?:menu|meals?|dinners?|lunch(?:es)?|"
    r"breakfasts?)\b|"
    r"\bworth\s+(?:ordering|trying|getting|eating)\b", re.IGNORECASE)
_CHOOSE = re.compile(
    r"\bwhich\s+(?:one|of\s+(?:these|those|them|the\s+two)|should|would|(?:\w+\s+){0,3}(?:is|are|would\s+be)\s+"
    r"(?:the\s+)?(?:better|best|healthier|healthiest|safer|safest|smarter|smartest|wiser|wisest))\b"
    r"|\b(?:choose|pick|go\s+for)\b|\bbetween\s+[^?.!]{1,60}\band\b"
    r"|\b(?:suits?|suitable|better|best|smarter|smartest|wiser|wisest|safer|safest|healthier|healthiest|right)\b"
    r"[^?.!]{0,40}\b(?:for\s+)?(?:me|us|my)\b",
    re.IGNORECASE)
_ALTERNATIVES = re.compile(r"\b(?:or|vs\.?|versus)\b", re.IGNORECASE)
_MAX_BARE_WORDS = 8  # "pho or a burrito?": a choice with nothing else in it
_APPROVE = re.compile(
    r"\b(?:can|could|should|may)\s+(?:i|we)\s+(?:eat|drink|consume)\b|\bam\s+i\s+(?:ok|okay|alright|all\s+right|fine|"
    r"safe)\b|\b(?:ok|okay|alright|all\s+right|fine|safe|suitable|good)\s+(?:for\s+(?:me|us)|to\s+(?:eat|drink|have))\b"
    r"|\b(?:safe|ok|okay|fine|suitable)\s+(?:for|with)\s+(?:my|someone|people|those|anyone)\b[^?.!]{0,40}\ballerg",
    re.IGNORECASE)
_MAY_I_HAVE = re.compile(r"\b(?:can|could|should|may)\s+(?:i|we)\s+(?:have|try|get|order|make|cook)\b", re.IGNORECASE)

# --- what the request is about ---------------------------------------------------------------------------------------
# Words of eating in general: not ingredients, and never used to say a food is safe or unsafe.
_FOOD_DOMAIN = re.compile(
    r"\b(?:foods?|eat|eating|ate|drinks?|drinking|meals?|dinners?|lunch(?:es)?|breakfasts?|brunch|suppers?|snacks?|"
    r"dish(?:es)?|recipes?|cook(?:ing|ed)?|bak(?:e|ing)|menus?|restaurants?|takeaway|takeout|cafes?|café|bistro|"
    r"diners?|buffet|cuisines?|starters?|desserts?|hungry|craving|tasty|delicious|street\s+food|food\s+stalls?|kitchen|"
    r"chef|portions?|platters?|allerg\w*)\b", re.IGNORECASE)
# Words of another domain: they keep a choice open when it is plainly not about food.
_OTHER_DOMAIN = re.compile(
    r"\b(?:learn(?:ing)?|study(?:ing)?|read(?:ing)?|watch(?:ing)?|install(?:ing)?|deploy(?:ing)?|hire|hiring|"
    r"wear(?:ing)?|rent(?:ing)?|invest(?:ing)?|apply(?:ing)?|upgrade|configure|project|framework|library|libraries|"
    r"programming|language|code|coding|app|apps|software|tools?|laptops?|computers?|phones?|tablets?|cars?|bikes?|"
    r"jobs?|courses?|"
    r"degree|books?|films?|movies?|shows?|games?|career|school|university|flights?|stocks?|funds?|accounts?|editor|"
    r"database|server|browser|fonts?|colou?rs?|design|team|names?|titles?|gifts?|presents?|songs?|music|playlists?|"
    r"words?|phrases?|slogans?|emails?|messages?|captions?|holidays?|trips?|destinations?|workouts?|exercises?|"
    r"routines?|hobb(?:y|ies)|pets?|cats?|dogs?|outfits?|haircuts?|strateg(?:y|ies)|approach|plans?\s+for\s+my\s+day|"
    r"react|vue|angular|svelte|python|javascript|typescript|java|"
    r"rust|golang|kotlin|swift|ruby|php|django|flask|rails|node(?:\.js)?|linux|windows|macos|ios|android|aws|azure|"
    r"docker|kubernetes|postgres(?:ql)?|mysql|sqlite|mongodb|git|vscode)\b", re.IGNORECASE)


def _is_choice(text: str) -> bool:
    words = re.findall(r"[\w'-]+", text)
    bare = len(words) <= _MAX_BARE_WORDS and bool(_ALTERNATIVES.search(text))
    return bare or bool(_CHOOSE.search(text))


def classify(request: str, recent: str | Callable[[], str] = "",
             names_food: Callable[[str], bool] = lambda _text: False) -> str | None:
    """FOOD when the request asks to suggest, choose, rank or approve food; AMBIGUOUS when it is a bare choice or
    approval about nothing it names; None otherwise. recent: the last exchange of this conversation, read locally
    (a function is called only when the request itself names no domain).
    names_food: whether a text names one of the allergy's own food words (the allergy guard's lexicon); a hit counts
    as food, and a miss proves nothing."""
    text = " ".join((request or "").split())
    if not text:
        return None
    suggests, chooses, approves = bool(_SUGGEST.search(text)), _is_choice(text), bool(_APPROVE.search(text))
    may_have = bool(_MAY_I_HAVE.search(text))
    if not (suggests or chooses or approves or may_have):
        return None
    if approves and re.search(r"\b(?:eat|drink|consume)\b|\ballerg", text, re.IGNORECASE):
        return FOOD  # "can I eat this?", "is it safe for my allergy?"
    if _FOOD_DOMAIN.search(text) or names_food(text):
        return FOOD
    if _OTHER_DOMAIN.search(text):
        return None
    recent = recent() if callable(recent) else recent
    if recent:  # "which should I choose?" after a question about dinner, or about a project
        if _FOOD_DOMAIN.search(recent) or names_food(recent):
            return FOOD
        if _OTHER_DOMAIN.search(recent):
            return None
    return AMBIGUOUS if (chooses or approves or suggests) else None


# --- what is shown ---------------------------------------------------------------------------------------------------
RESTRICTED = ("{told} you're allergic to {allergens}. While that allergy is saved, Personal Agent doesn't suggest or "
              "approve food for you, or choose between dishes, because it can't reliably check whether any recipe or "
              "restaurant meal is safe for your allergy. Check with whoever makes the food. I can still explain "
              "dishes, ingredients, labels and cooking methods, and manage your to-dos, notes and saved facts; send "
              "those requests on their own.")
RESTRICTED_UNCLEAR = ("{told} you're allergic to {allergens}, and I can't tell whether this choice is about food. "
                      "While that allergy is saved, Personal Agent doesn't suggest or approve food for you, or choose "
                      "between dishes. If it is about food, check with whoever makes it. If it isn't, say what the "
                      "choice is for (for example, \"for my project\") and ask again.")


def statement(kind: str, told: str, allergens: str) -> str:
    """The fixed statement for a restricted request (kind: FOOD or AMBIGUOUS)."""
    template = RESTRICTED if kind == FOOD else RESTRICTED_UNCLEAR
    return template.format(told=told[:1].upper() + told[1:], allergens=allergens)


def is_food_choice_request(message: str) -> bool:
    """The registry's matcher (capabilities.py): whether the message, read alone, asks to suggest, choose, rank or
    approve food, or is a bare choice. The route also needs a known allergy; without one it is not taken."""
    return classify(message) is not None


__all__ = ["AMBIGUOUS", "FOOD", "RESTRICTED", "RESTRICTED_UNCLEAR", "classify", "is_food_choice_request", "statement"]
