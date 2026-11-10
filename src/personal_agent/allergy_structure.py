"""The structure layer of the allergy guard: an answer as meaningful units (a recipe, a list item, a lead-in, a
paragraph),
so that what is removed goes whole and what is left is repaired. It reads text only and knows nothing about
allergies."""

from __future__ import annotations

import re
from dataclasses import dataclass

# --- structure: what can be taken out as a whole ------------------------------------------------------------------

_ITEM_START = re.compile(r"^(?:[-*+•]|\d{1,2}[.)])\s+")
_NUMBERED = re.compile(r"^(\d{1,2})([.)])(\s+)")
_MARKUP = re.compile(r"^(?:[-*+•]\s+|\d{1,2}[.)]\s+|#{1,6}\s+|step\s+\d+\s*:\s*|\*+|_+|\s+)+", re.IGNORECASE)
_STEP_VERBS = frozenset("""add arrange bake baste beat blend boil braise bring brown brush chill chop clean coat combine
    cook cool cover cut deglaze devein dice drain drizzle dry finish fold fry garnish get grate grease grill heat knead
    layer let marinate mash melt mince mix peel place plate poach pour preheat prepare prep reduce remove rest rinse
    roast saute sauté scatter sear season serve set shred simmer slice soak spoon sprinkle steam stir strain stuff
    tear thaw toast top toss transfer trim turn warm wash whisk wipe""".split())
_QUANTITY = re.compile(r"^\d+(?:[./]\d+)?\s*(?:lbs?|oz|g|kg|ml|l|cups?|tbsp|tsp|tablespoons?|teaspoons?|cloves?|"
                       r"pinch(?:es)?|bunch(?:es)?|cans?|fillets?)\b", re.IGNORECASE)
_RECIPE_WORD = re.compile(r"\brecipe\b|\bingredients?\b|\binstructions?\b|\bdirections\b|\bmethod\b|\bsteps\b",
                          re.IGNORECASE)
_MANY_DISHES = re.compile(r"\brecipes\b|\bideas\b|\boptions\b", re.IGNORECASE)  # a heading over separate dishes
_RECIPE_PART = re.compile(r"^(?:ingredients?|instructions?|directions?|method|steps?|preparation)\b", re.IGNORECASE)
_MIN_STEPS = 2


def blocks(answer: str) -> list[str]:
    """The answer cut into blocks, in order: a blank line ends a block; inside a paragraph, a top-level list item starts
    one, and indented lines and sub-items stay with the item above them."""
    out: list[str] = []
    for paragraph in re.split(r"\n\s*\n", answer.strip()):
        current: list[str] = []
        for line in paragraph.split("\n"):
            top_item = bool(_ITEM_START.match(line)) and not line[:1].isspace()
            if top_item and current:
                out.append("\n".join(current))
                current = []
            current.append(line)
        if current:
            out.append("\n".join(current))
    return [b for b in out if b.strip()]


@dataclass
class Unit:
    """What is kept or removed as one: a recipe, a list item, a lead-in, a paragraph."""
    parts: list[str]
    kind: str  # "recipe", "item", "lead", "section" or "prose"
    group: int | None = None  # the items of one list and their lead-in
    frame: str = ""  # the lead-in above a list item: it sets the item's context


def _is_item(part: str) -> bool:
    return bool(_ITEM_START.match(part))


def _bare(part: str) -> str:
    return _MARKUP.sub("", part.split("\n")[0]).strip().strip("*_").strip()


def _is_heading(part: str) -> bool:
    if "\n" in part.strip() or _is_item(part):
        return False
    line = part.strip()
    if re.match(r"^#{1,6}\s", line) or re.fullmatch(r"\*\*.+\*\*:?", line):
        return True
    return line.endswith(":") and len(line.split()) <= 25 or (len(line.split()) <= 8 and line[-1] not in ".!?")


def _is_step(part: str) -> bool:
    bare = _bare(part)
    first = re.match(r"[^\W\d_]+", bare)
    return bool(_QUANTITY.match(bare)) or (first is not None and first.group(0).lower() in _STEP_VERBS)


def _is_procedure(items: list[str]) -> bool:
    """A numbered or bulleted list of steps: most items start with a cooking verb or a quantity."""
    steps = sum(_is_step(i) for i in items)
    return steps >= _MIN_STEPS and steps * 2 >= len(items)


def _take_items(parts: list[str], start: int) -> tuple[list[str], int]:
    end = start
    while end < len(parts) and _is_item(parts[end]):
        end += 1
    return parts[start:end], end


# G1c.3b.7: sections that only make sense with the recipe above them ("Tips for an Easy Version", "Variations",
# "Serving suggestions"): they belong to it, so they go with it.
_DEPENDENT_PART = re.compile(r"\b(?:tips?|notes?|variations?|version|serving|serve|storage|store|leftovers|"
                             r"make[- ]ahead|"
                             r"substitutions?|swaps?|garnish(?:es)?|pairings?|to\s+serve|"
                             r"troubleshooting)\b", re.IGNORECASE)
_MAX_PART_WORDS = 7
_PART_WORD = re.compile(r"\b(?:ingredients?|instructions?|directions|method|steps|preparation)\b", re.IGNORECASE)


_GENERIC_HEADING_WORDS = frozenset("""a an the for of to and or with your this that my our some more extra best easy
    easier quick quicker simple simpler fast faster pro chef chef's cooking serving success results dish recipe meal
    version better great perfect few final make making home""".split())


def _recipe_part(part: str, recipe: list[str]) -> bool:
    """A heading for a further section of the recipe above it: its ingredients, method or steps under another title
    ("Quick Stir-Fry Steps"), or a section that depends on it (tips, variations, serving). A dependent heading about
    something else ("Desk Tidy Tip") is not one: its other words must be generic or come from the recipe."""
    bare = _bare(part).rstrip(":").strip("*_ ")
    if _RECIPE_PART.match(bare):
        return True
    if len(bare.split()) > _MAX_PART_WORDS or not (_RECIPE_WORD.search(bare) or _DEPENDENT_PART.search(bare)):
        return False
    if _PART_WORD.search(bare):
        return True  # "Quick Stir-Fry Steps": the method under another title (a new "... Recipe" is a new recipe)
    if _RECIPE_WORD.search(bare) and not _DEPENDENT_PART.search(bare):
        return False
    text = " ".join(recipe).lower()
    others = [w for w in re.findall(r"[a-z][a-z'-]+", bare.lower())
              if not _RECIPE_WORD.fullmatch(w) and not _DEPENDENT_PART.fullmatch(w) and w not in _GENERIC_HEADING_WORDS]
    return all(re.search(rf"\b{re.escape(w)}", text) for w in others)


def _take_recipe_parts(parts: list[str], start: int, into: list[str]) -> int:
    """Further sections of the same recipe: an "Ingredients:" or "Method" heading with the list under it, and the
    sections that depend on it (tips, variations) with their list or paragraph."""
    i = start
    while i < len(parts) and _is_heading(parts[i]) and _recipe_part(parts[i], into):
        into.append(parts[i])
        i += 1
        run, i = _take_items(parts, i)
        if not run and i < len(parts) and not _is_heading(parts[i]) and _DEPENDENT_PART.search(_bare(into[-1])):
            run, i = [parts[i]], i + 1  # a tip written as a paragraph
        into.extend(run)
    return i


def units(answer: str) -> list[Unit]:
    """The answer as units, in order. A recipe (a titled or procedural list, with its ingredient and method sections)
    is one unit; the items of a list of separate ideas are one unit each."""
    parts, out, i, group = blocks(answer), [], 0, 0
    while i < len(parts):
        part = parts[i]
        if _is_item(part):
            run, i = _take_items(parts, i)
            group += 1
            if _is_procedure(run):
                members = list(run)
                i = _take_recipe_parts(parts, i, members)
                out.append(Unit(members, "recipe"))
            else:
                out.extend(Unit([item], "item", group) for item in run)
            continue
        if _is_heading(part) and i + 1 < len(parts):
            following = parts[i + 1]
            is_title = bool(_RECIPE_WORD.search(part)) and not _MANY_DISHES.search(part)
            if _is_item(following):
                run, end = _take_items(parts, i + 1)
                if is_title or _is_procedure(run):
                    members = [part] + run
                    i = _take_recipe_parts(parts, end, members)
                    out.append(Unit(members, "recipe"))
                    continue
                group += 1
                out.append(Unit([part], "lead", group))
                out.extend(Unit([item], "item", group, frame=part) for item in run)
                i = end
                continue
            if is_title and _is_heading(following) and _RECIPE_PART.match(_bare(following)):
                members = [part]
                i = _take_recipe_parts(parts, i + 1, members)
                out.append(Unit(members, "recipe"))
                continue
            if not _is_heading(following) and not part.rstrip().endswith(":"):
                out.append(Unit([part, following], "section"))
                i += 2
                continue
            if re.fullmatch(r"\*\*.+\*\*:?", part.strip()) and not _is_heading(following):  # a bold title and its text
                out.append(Unit([part, following], "section"))
                i += 2
                continue
        out.append(Unit([part], "prose"))
        i += 1
    return out


def _renumbered(items: list[str]) -> list[str]:
    """A list's items after removals: numbered from 1 again, in the numbering style the list used."""
    out, n = [], 0
    for item in items:
        match = _NUMBERED.match(item)
        if match:
            n += 1
            item = f"{n}{match.group(2)}{match.group(3)}{item[match.end():]}"
        out.append(item)
    return out


def _render(kept: list[Unit]) -> str:
    """The kept units as text: a list's items on consecutive lines, renumbered; everything else apart."""
    pieces: list[str] = []
    i = 0
    while i < len(kept):
        unit = kept[i]
        if unit.kind == "item":
            run = [unit]
            while i + 1 < len(kept) and kept[i + 1].kind == "item" and kept[i + 1].group == unit.group:
                i += 1
                run.append(kept[i])
            pieces.append("\n".join(_renumbered([u.parts[0] for u in run])))
        else:
            pieces.append("\n\n".join(unit.parts))
        i += 1
    return "\n\n".join(pieces)
