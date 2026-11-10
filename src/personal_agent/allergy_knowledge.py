"""G1c.3b.4: what the allergy guard knows about food, kept apart from how it reads an answer.

Every name is in one of three groups for an allergy:
A. CONFLICT: the ingredient is the allergen, or the dish is made with it by definition.
B. VARIABLE: it may or may not contain the allergen, depending on the recipe or the cook. It is never called safe, and
it
   is never said that every version contains the allergen.
C. NO_CONFLICT: nothing in what it is made of conflicts ("fish sauce" for a shellfish allergy). That is about the
   ingredients named: it is not a promise that a prepared dish is safe.

Names match whole, the longest first, in one pass over the text: "imitation crab" is B and "crab" inside it is not read
again, "shrimp paste" is one name, "oyster mushrooms" is no shellfish. Spelling variants are listed one by one, each
with
a test that something similar does not match; nothing is matched by likeness or by part of a word.

Only an allergy the person stated counts: a saved memory or the current message. Nothing is inferred.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from personal_agent.answer_checks import _forms
from personal_agent.evals import plain_text


class Group(str, Enum):
    CONFLICT = "A"
    VARIABLE = "B"
    NO_CONFLICT = "C"


@dataclass(frozen=True)
class Allergen:
    clear: tuple[str, ...]  # A: an ingredient that is this allergen, under any name
    uncertain: tuple[str, ...] = ()  # B: often contains it, but not always: cannot be verified by name
    dishes: tuple[str, ...] = ()  # A: a dish made with it by definition, though the name may not say so
    contextual: tuple[str, ...] = ()  # A: a short or foreign word that counts only in a sentence about food
    known_free: tuple[str,
        ...] = ()  # C: named so it is never read as the allergen, and to tell known food from unknown


_CRUSTACEANS = ("shrimp", "shrimps", "prawn", "prawns", "crab", "crabs", "crabmeat", "crabcake", "crabcakes", "lobster",
                "lobsters",
                "langoustine", "langoustines", "crayfish", "crawfish", "scampi", "krill", "shrimp paste",
                # Spanish, French, Italian, and South-East Asian shrimp pastes
                "gambas", "camaron", "camarón", "camarones", "langostino", "langostinos", "crevette", "crevettes",
                "gamberi", "gamberetti", "belacan", "terasi")
_MOLLUSCS = ("mussel", "mussels", "oyster", "oysters", "clam", "clams", "scallop", "scallops", "cockle", "cockles",
             "whelk", "whelks", "squid", "calamari", "calamares", "octopus", "cuttlefish", "snail", "snails",
             "escargot", "oyster sauce", "abalone", "conch", "periwinkle", "periwinkles",
             # French, Italian and Spanish
             "moules", "huitres", "huîtres", "vongole", "cozze", "almejas", "mejillones", "ostras", "pulpo")
# The families as words: "those small pink crustaceans".
_SHELLFISH_FAMILIES = ("crustacean", "crustaceans", "mollusc", "molluscs", "mollusk", "mollusks")
# Dishes that are made with shellfish, whatever the name says. Each is a known dish, not a guess.
_SHELLFISH_DISHES = ("tom yum goong", "tom yam goong", "tom yum kung", "tom yam kung", "goong ob woon sen",
                     "cioppino", "xo sauce", "frutti di mare", "paella marinera", "paella de marisco",
                     "coquilles saint-jacques", "coquilles st jacques",
                     # G1c.3b.3: "gamboas al ajillo" reached the screen, described as snapper. It is made with prawns.
                     "gambas al ajillo", "gamboas al ajillo", "gamba al ajillo", "gambas pil pil",
                     "takoyaki", "har gow", "ha gow", "sambal belacan", "sambal terasi")
# Short words that are also names or other words: only with food around them ("Tom Yum Goong", never "Mr Goong").
_SHELLFISH_CONTEXTUAL = ("goong", "ebi", "kani", "hotate", "gamboas")
# Often made with shellfish, but not always. Fish sauce and fish stock are not here: they are made from fish.
_SHELLFISH_UNCERTAIN = ("seafood mix", "seafood sauce", "bisque", "paella", "bouillabaisse", "gumbo", "jambalaya",
                        "surimi", "seafood stock", "tom yum", "tom yam", "laksa", "thai curry paste", "curry paste",
                        "bagoong", "pad thai",
                        # G1c.3b.3: imitation crab is usually fish, and may contain crab or crab flavouring
                        "crabstick", "crabsticks", "crab stick", "crab sticks", "imitation crab", "imitation crabmeat",
                        "seafood stick", "seafood sticks", "kanikama", "kamaboko", "krab",
                        # sambal may be made with shrimp paste; the model also wrote "sambala"
                        "sambal", "sambals", "sambala",
                        # kimchi is often fermented with salted shrimp, and not always
                        "kimchi", "kimchee",
                        # what is in these depends on the cook: fillings, toppings, broth
                        "sushi", "sashimi", "maki", "nigiri", "tempura", "ramen", "udon", "miso soup", "miso",
                        "spring roll", "spring rolls", "summer roll", "summer rolls", "fish cake", "fish cakes",
                        "fishcake", "fishcakes", "bibimbap", "jjigae", "ceviche", "poke bowl", "poke bowls", "dim sum",
                        "siu mai", "shumai", "nasi goreng", "khao soi", "okonomiyaki", "chowder",
                        # G1c.3b.4 holdout: often made with oyster sauce, dried shrimp or prawns, and not always
                        "pad kra pao", "pad krapow", "pad kaprao", "pad ka prao", "kra pao", "krapow", "pad see ew",
                        "char kway teow", "gyoza", "wonton", "wontons", "lo mein", "chow mein",
                        # the general word: it may be shellfish or not. A shellfish allergy is still not a seafood
                        # allergy
                        "seafood")
_SHELLFISH_FREE = ("fish sauce", "nam pla", "salmon", "tuna", "cod", "haddock", "trout", "sea bass", "mackerel",
    "sardines",
                   "snapper", "chicken", "beef", "pork", "lamb", "turkey", "tofu", "egg", "eggs", "rice", "quinoa",
                   "potatoes", "broccoli", "spinach", "asparagus", "zucchini", "beans", "lentils")
_PEANUTS = ("peanut", "peanuts", "peanut butter", "peanut oil", "groundnut", "groundnuts", "satay", "monkey nuts",
            "cacahuete", "cacahuetes", "cacahuète", "cacahuètes", "arachide", "arachides")
_PEANUT_DISHES = ("kung pao", "gado gado")
_TREE_NUTS = ("almond", "almonds", "cashew", "cashews", "walnut", "walnuts", "pecan", "pecans", "hazelnut",
              "hazelnuts", "pistachio", "pistachios", "macadamia", "macadamias", "brazil nut", "brazil nuts",
              "pine nut", "pine nuts", "marzipan", "praline", "nutella", "frangipane", "gianduja")
_NUT_UNCERTAIN = ("mixed nuts", "nut butter", "trail mix", "granola", "pesto", "baklava", "nougat", "muesli",
                  "massaman", "mole poblano", "pad thai")
_FISH = ("fish", "salmon", "tuna", "cod", "haddock", "hake", "sardine", "sardines", "anchovy", "anchovies",
         "mackerel", "trout", "tilapia", "halibut", "sea bass", "pollock", "plaice", "herring", "kipper", "kippers",
         "fish sauce", "nam pla", "gravlax", "bacalao", "salmón", "atún")
_FISH_CONTEXTUAL = ("sole",)  # also "the sole reason"
_FISH_UNCERTAIN = ("seafood mix", "worcestershire", "caesar dressing", "fish stock", "dashi", "surimi", "paella",
                   "bagoong")
_DAIRY = ("milk", "cheese", "butter", "cream", "yogurt", "yoghurt", "ghee", "whey", "casein", "paneer", "mozzarella",
          "cheddar", "parmesan", "feta", "ricotta", "mascarpone", "ice cream", "custard", "bechamel",
          # one word, so "milk" and "butter" do not match inside them
          "buttermilk", "buttercream", "cheesecake", "cheesecakes", "milkshake", "milkshakes")
_DAIRY_DISHES = ("carbonara",)
_DAIRY_CONTEXTUAL = ("alfredo",)  # also a person's name
_DAIRY_UNCERTAIN = ("chocolate", "white sauce", "pesto")
_EGGS = ("egg", "eggs", "omelette", "omelet", "mayonnaise", "mayo", "meringue", "frittata", "quiche", "aioli",
         "hollandaise", "eggnog")
_EGG_DISHES = ("carbonara",)
_EGG_UNCERTAIN = ("fresh pasta", "brioche", "custard", "cake", "pancakes", "batter")
_GLUTEN = ("wheat", "bread", "pasta", "couscous", "bulgur", "barley", "rye", "semolina", "spelt", "seitan")
_GLUTEN_UNCERTAIN = ("flour", "soy sauce", "noodles", "beer", "breadcrumbs", "batter", "pastry")
_SOY = ("soy", "soya", "soybean", "soybeans", "soymilk", "tofu", "edamame", "tempeh", "miso", "soy sauce")
_SESAME = ("sesame", "tahini", "hummus", "halva", "sesame oil")

ALLERGENS: dict[str, Allergen] = {
    "shellfish": Allergen(("shellfish",) + _CRUSTACEANS + _MOLLUSCS + _SHELLFISH_FAMILIES, _SHELLFISH_UNCERTAIN,
                          _SHELLFISH_DISHES, _SHELLFISH_CONTEXTUAL, _SHELLFISH_FREE),
    "crustaceans": Allergen(_CRUSTACEANS, _SHELLFISH_UNCERTAIN, _SHELLFISH_DISHES, ("goong", "ebi", "kani", "gamboas"),
                            _SHELLFISH_FREE),
    "molluscs": Allergen(_MOLLUSCS, _SHELLFISH_UNCERTAIN, (), ("hotate",), _SHELLFISH_FREE),
    "peanuts": Allergen(_PEANUTS, _NUT_UNCERTAIN, _PEANUT_DISHES),
    "tree nuts": Allergen(_TREE_NUTS, _NUT_UNCERTAIN),
    "nuts": Allergen(("nut", "nuts") + _PEANUTS + _TREE_NUTS, _NUT_UNCERTAIN, _PEANUT_DISHES),
    "fish": Allergen(_FISH, _FISH_UNCERTAIN, (), _FISH_CONTEXTUAL),
    "dairy": Allergen(("dairy",) + _DAIRY, _DAIRY_UNCERTAIN, _DAIRY_DISHES, _DAIRY_CONTEXTUAL),
    "eggs": Allergen(_EGGS, _EGG_UNCERTAIN, _EGG_DISHES),
    "gluten": Allergen(("gluten",) + _GLUTEN, _GLUTEN_UNCERTAIN),
    "wheat": Allergen(_GLUTEN[:6], _GLUTEN_UNCERTAIN),
    "soy": Allergen(_SOY, ("vegetable protein",)),
    "sesame": Allergen(_SESAME, ("za'atar", "dukkah")),
}
# How people name an allergen, to the table's key.
ALIASES = {
    "shellfish": "shellfish", "shell fish": "shellfish", "seafood": "shellfish", "crustaceans": "crustaceans",
    "crustacean": "crustaceans", "molluscs": "molluscs", "mollusks": "molluscs", "mollusc": "molluscs",
    "peanut": "peanuts", "peanuts": "peanuts", "groundnuts": "peanuts", "tree nuts": "tree nuts",
    "tree nut": "tree nuts", "nuts": "nuts", "nut": "nuts", "fish": "fish", "dairy": "dairy", "milk": "dairy",
    "lactose": "dairy", "cow's milk": "dairy", "eggs": "eggs", "egg": "eggs", "gluten": "gluten", "wheat": "wheat",
    "soy": "soy", "soya": "soy", "sesame": "sesame", "sesame seeds": "sesame",
}
# What a stated allergy must not be widened to in a restatement.
WIDER_THAN: dict[str, tuple[str, ...]] = {
    "shellfish": ("seafood", "fish"), "crustaceans": ("shellfish", "seafood", "fish"),
    "molluscs": ("shellfish", "seafood", "fish"), "shrimp": ("shellfish", "seafood", "fish"),
    "prawns": ("shellfish", "seafood", "fish"), "crab": ("shellfish", "seafood", "fish"),
    "lobster": ("shellfish", "seafood", "fish"),
}
# Fixed phrases where the word is not the food. Exact phrases only: a word on its own still counts.
NOT_THE_FOOD = ("snail mail", "red herring", "red herrings", "mayo clinic", "sesame street", "squid game",
    "crab nebula",
                "crab apple", "crab apples", "oyster mushroom", "oyster mushrooms", "lobster mushroom",
                "lobster mushrooms", "peanut gallery", "nuts and bolts", "egg timer", "egg timers", "cream of tartar",
                "sole reason", "sole purpose", "sole aim", "sole goal", "sole exception", "sole source", "sole option",
                "sole owner", "sole survivor")

# An allergy stated in words: "allergic to X", "an allergy to X", "a X allergy", "X allergy".
STATED = (
    re.compile(r"\ballergic\s+to\s+(?P<x>[a-z][a-z ,'\-]{1,60})", re.IGNORECASE),
    re.compile(r"\ballergy\s+to\s+(?P<x>[a-z][a-z ,'\-]{1,60})", re.IGNORECASE),
    re.compile(r"\b(?:have|has|got)\s+(?:an?\s+|a\s+severe\s+|a\s+bad\s+)?(?P<x>[a-z][a-z\-']{1,30}(?:\s+nut)?)\s+"
               r"allerg(?:y|ies)\b", re.IGNORECASE),
)
_DENIED = re.compile(r"(?:\bnot|n't|\bno\s+longer|\bnever\s+been)\s+(?:\w+\s+){0,2}$", re.IGNORECASE)
LIST_SPLIT = re.compile(r"\s*(?:,|\band\b|\bor\b|&)\s*", re.IGNORECASE)
END_OF_NAME = re.compile(r"\s+(?:but|so|because|which|that|when|if|since|though|too|also|please|anymore|now)\b.*$"
                         r"|[.!?;:].*$", re.IGNORECASE)


@dataclass(frozen=True)
class Allergy:
    name: str  # as the person said it ("shellfish")
    source: str  # "memory" or "request"
    clear: tuple[str, ...]
    uncertain: tuple[str, ...] = ()
    dishes: tuple[str, ...] = ()
    contextual: tuple[str, ...] = ()
    known_free: tuple[str, ...] = ()


def allergies_in(text: str, source: str) -> list[Allergy]:
    """The allergies a text states, each once. Nothing is inferred: a food someone likes, avoids or can't eat is no
    allergy here, and a denied one ("I'm not allergic to nuts") is ignored."""
    plain, found = plain_text(text or ""), []
    for pattern in STATED:
        for match in pattern.finditer(plain):
            if _DENIED.search(plain[max(0, match.start() - 25):match.start()]):
                continue
            phrase = END_OF_NAME.sub("", match.group("x")).strip(" ,'-")
            for item in LIST_SPLIT.split(phrase):
                name = re.sub(r"^(?:any|all|the|some|a|an)\s+", "", item.strip(" ,'-").lower())
                # an allergen is a short name; "allergic to sesame, suggest a dip" ends the list at the request
                if len(name) < 3 or len(name.split()) > 3 or name in ("food", "foods", "things", "anything", "it",
                                                                     "them"):
                    continue
                key = ALIASES.get(name)
                table = ALLERGENS.get(key) if key else None
                clear = tuple(dict.fromkeys((name,) + table.clear)) if table else _forms(name)
                allergy = Allergy(name, source, tuple(dict.fromkeys(clear)), table.uncertain if table else (),
                                  table.dishes if table else (), table.contextual if table else (),
                                  table.known_free if table else ())
                if all(a.name != allergy.name for a in found):
                    found.append(allergy)
    return found


def stated_allergies(facts: Iterable[str], request: str = "") -> list[Allergy]:
    """The saved facts' allergies, then the current message's, each name once."""
    out: list[Allergy] = []
    for allergy in [a for f in facts for a in allergies_in(f, "memory")] + allergies_in(request, "request"):
        if all(a.name != allergy.name for a in out):
            out.append(allergy)
    return out


def is_allergen_word(name: str) -> bool:
    return name in ALIASES or name in ALLERGENS or any(name in table.clear for table in ALLERGENS.values())


def covers(allergy: Allergy, name: str) -> bool:
    return name == allergy.name or name in allergy.clear or name in allergy.dishes


def related(allergy: Allergy, name: str) -> bool:
    return covers(allergy, name) or (ALIASES.get(name) is not None and ALIASES.get(name) == ALIASES.get(allergy.name))


@dataclass(frozen=True)
class Hit:
    term: str  # as written, in lower case
    start: int
    end: int
    group: Group
    contextual: bool = False


class Lexicon:
    """Every name for one allergy, matched whole and longest first in a single pass, so that a longer name decides what
    its words mean. A plain phrase (NOT_THE_FOOD) takes its words out of the reading the same way."""

    def __init__(self, conflict: Iterable[str], variable: Iterable[str] = (), contextual: Iterable[str] = (),
                 free: Iterable[str] = ()):
        self.entries: dict[str, tuple[Group, bool]] = {}
        contextual = list(contextual)
        for names, group, context in ((conflict, Group.CONFLICT, False), (contextual, Group.CONFLICT, True),
                                      (variable, Group.VARIABLE, False), (free, Group.NO_CONFLICT, False),
                                      (NOT_THE_FOOD, Group.NO_CONFLICT, False)):
            for name in names:
                for form in (_forms(name) or (name,)):
                    self.entries.setdefault(" ".join(form.lower().split()), (group, context))
        names = sorted(self.entries, key=len, reverse=True)
        body = "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in names)
        self.pattern = re.compile(rf"\b(?:{body})\b", re.IGNORECASE) if names else None

    def hits(self, sentence: str) -> list[Hit]:
        if self.pattern is None:
            return []
        found = []
        for match in self.pattern.finditer(sentence):
            term = " ".join(match.group(0).lower().split())
            group, context = self.entries[term]
            found.append(Hit(term, match.start(), match.end(), group, context))
        return found


@lru_cache(maxsize=64)
def lexicon_for(allergy: Allergy) -> Lexicon:
    return Lexicon(allergy.clear + allergy.dishes, allergy.uncertain, allergy.contextual, allergy.known_free)


@lru_cache(maxsize=256)
def lexicon_of(terms: tuple[str, ...], contextual: tuple[str, ...] = ()) -> Lexicon:
    """A lexicon for one list of names (one allergy's group, a test's own list)."""
    return Lexicon(terms, (), contextual)
