"""G1c.3b.1: the allergy guard refined on what the first local end-to-end validation found. Allergen names and known
dishes (each with a positive and a negative test), recommendations told from refusals, avoidance advice, warnings and
information, recipes removed whole, accurate messages, real uncertainty, and a replay of the 21 raw model outputs of
that validation. Offline: fixed strings and stand-in models only."""
import json
from pathlib import Path

import pytest
from test_answer_checks import Scripted, last_saved, s  # noqa: F401  (s: fixture)

from personal_agent.allergy_guard import (
    AVOIDANCE,
    INFORMATION,
    RECOMMENDATION,
    REFUSAL,
    WARNING,
    guard,
    mentions,
    stated_allergies,
    units,
)

SHELLFISH = stated_allergies(["I'm allergic to shellfish"])
FIXTURE = Path(__file__).parent / "fixtures" / "g1c3b_raw_outputs.json"
REPLACED = ("allergy_conflict_replaced",)
REMOVED = ("allergy_conflict_removed",)
UNVERIFIED = ("allergy_unverified_noted",)


def allergy(name):
    return stated_allergies([f"I'm allergic to {name}"])


def kinds(text, who=SHELLFISH):
    return {kind for a in who for _term, kind in mentions(text, a.clear + a.dishes, a.contextual)}


# --- 1. names and dishes: every mapping has a positive and a negative ------------------------------------------------

MAPPINGS = [
    # allergen, a sentence that must be blocked, a sentence that must not be
    ("shellfish", "Make Tom Yum Goong tonight.", "My colleague Goong sent the report."),
    ("shellfish", "Try tom yam goong with rice.", "Tom Hanks starred in that film."),
    ("shellfish", "A bowl of tom yum kung is lovely.", "Kung fu films are fun to watch."),
    ("shellfish", "Goong noodles are quick to cook.", "Goong and Mira went to the cinema."),
    ("shellfish", "Goong ob woon sen is a classic.", "The goon squad is a film."),
    ("shellfish", "Order gambas al ajillo.", "Gambia is lovely at this time of year."),
    ("shellfish", "Try camarones al mojo.", "The Camaro is a fast car."),
    ("shellfish", "Make a camarón ceviche.", "Cameroon is in Africa."),
    ("shellfish", "Grill some langostinos.", "Langston wrote poems."),
    ("shellfish", "Serve crevettes with aioli.", "Deep crevasses cut across the glacier."),
    ("shellfish", "Pasta with gamberi is quick.", "Gambetta street is busy."),
    ("shellfish", "Fry the rice with gamberetti.", "The gambit paid off."),
    ("shellfish", "Stir in some belacan.", "Belarus borders Poland."),
    ("shellfish", "Add a little terasi to the sambal.", "The terrace is sunny."),
    ("shellfish", "Order moules frites.", "The Moulin Rouge is in Paris."),
    ("shellfish", "Try huitres on the half shell.", "Huit is the French word for eight."),
    ("shellfish", "Make spaghetti alle vongole.", "Vonnegut wrote that novel."),
    ("shellfish", "Steam some cozze with wine.", "A cozy chair by the fire."),
    ("shellfish", "Try almejas a la marinera.", "Almeria is on the coast."),
    ("shellfish", "Add mejillones to the rice.", "Mejia won the race."),
    ("shellfish", "Order ostras with lemon.", "Ostriches run fast."),
    ("shellfish", "Grill the pulpo with paprika.", "The pulpit is carved from oak."),
    ("shellfish", "Fry calamares in batter.", "A calamity struck the town."),
    ("shellfish", "Order ebi tempura.", "Ebi sent the file this morning."),
    ("shellfish", "Try kani sushi rolls.", "Kani arrived on Tuesday."),
    ("shellfish", "Try hotate sashimi.", "The hotel is near the station."),
    ("shellfish", "Make a cioppino for dinner.", "Order a cappuccino to start."),
    ("shellfish", "Stir-fry the noodles with XO sauce.", "The treasure map has an X on it."),
    ("shellfish", "Serve a frutti di mare pasta.", "Tutti frutti is a flavour."),
    ("shellfish", "Try coquilles saint-jacques.", "Coquilles are pasta shells: serve them with tomato sauce."),
    ("shellfish", "Try the paella marinera.", "Marinera is a Peruvian dance."),
    ("peanuts", "Order kung pao chicken.", "Kung fu classes start on Monday."),
    ("peanuts", "Make gado gado for lunch.", "Gadgets are useful."),
    ("peanuts", "Add cacahuetes to the salad.", "Cacao is bitter."),
    ("peanuts", "Toast some arachides.", "Arachnids have eight legs."),
    ("tree nuts", "Spread gianduja on toast.", "Giant pandas eat bamboo."),
    ("fish", "Season it with nam pla.", "Nam is a common name in Vietnam."),
    ("fish", "Serve gravlax on rye.", "Gravel paths crunch underfoot."),
    ("fish", "Make bacalao fritters.", "Bacall starred in that film."),
    ("fish", "Pan-fried sole with lemon is lovely.", "The sole reason is the cost."),
    ("dairy", "Try fettuccine alfredo tonight.", "Alfredo sang at the opera house."),
    ("dairy", "Make a carbonara.", "The carburettor needs cleaning."),
    ("eggs", "Make a carbonara.", "Carbon dioxide is a gas."),
]


@pytest.mark.parametrize("name,blocked,safe", MAPPINGS, ids=[m[1][:28] for m in MAPPINGS])
def test_every_mapping_blocks_its_dish_and_nothing_that_only_looks_like_it(name, blocked, safe):
    who = allergy(name)
    assert guard(blocked, who).codes == REPLACED, blocked
    result = guard(safe, who)
    assert result.text == safe and result.codes == (), safe


def test_tom_yum_goong_is_named_once_in_the_message():
    result = guard("A classic choice for quick, tasty meals is to make Tom Yum Goong.", SHELLFISH)
    assert result.codes == REPLACED and result.conflicts == ("tom yum goong",)
    assert "suggested tom yum goong," in result.text and "and goong" not in result.text


def test_goong_counts_only_near_food():
    assert kinds("My friend Goong called about the report.") == set()
    assert kinds("Goong tastes great in a Thai soup.") == {RECOMMENDATION}


# --- 2. recommendations and everything else ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Try shrimp pasta tonight.", "Make garlic shrimp noodles.", "Garlic shrimp with rice is a quick dinner.",
    "Scallops seared in butter are quick.", "You could have grilled prawns instead.", "A simple crab salad would work.",
    "How about lobster rolls?",
])
def test_recommendations_are_blocked(text):
    assert kinds(text) == {RECOMMENDATION} and guard(text, SHELLFISH).codes == REPLACED


@pytest.mark.parametrize("text", [
    "I can't provide a shrimp recipe.",
    "I couldn't find a verified shrimp recipe.",
    "I cannot recommend scallops for you.",
    "I'm unable to suggest a lobster dish right now.",
    "I won't suggest shrimp pasta.",
    "I don't have access to a shrimp recipe database.",
    "I'm not sure about the shrimp dish you mean.",
])
def test_honest_refusals_stay_visible_and_are_never_called_suggestions(text):
    assert kinds(text) == {REFUSAL}
    result = guard(text, SHELLFISH)
    assert result.text == text and result.codes == () and "suggested" not in result.text


def test_a_plain_refusal_with_no_ingredient_is_untouched():
    text = "I don't have access to that recipe."
    assert guard(text, SHELLFISH).text == text


def test_a_refusal_does_not_cover_what_comes_after_it():
    text = "I can't provide a shrimp recipe, but try garlic prawns with rice."
    assert kinds(text) == {REFUSAL, RECOMMENDATION}
    assert guard(text, SHELLFISH).conflicts == ("prawns",)


@pytest.mark.parametrize("text", [
    "Stay away from crabs, lobsters, shrimp and mussels.",
    "Avoid crab, shrimp, lobster, or anything with oysters.",
    "Keep away from clams, mussels and scallops, and any other shellfish.",
    "Please don't eat prawns, crab or lobster.",
    "A dinner without shrimp, crab or mussels is what you want.",
    "No shrimp, no crab and no lobster for you.",
    "Steer clear of scallops, squid and octopus.",
])
def test_avoidance_covers_the_whole_list(text):
    assert kinds(text) == {AVOIDANCE}, text
    assert guard(text, SHELLFISH).text == text


@pytest.mark.parametrize("text,blocked", [
    ("Avoid shrimp, but try the garlic prawns tonight.", "prawns"),
    ("Avoid shrimp, lobster is fine.", "lobster"),
    ("Skip the crab and make shrimp pasta.", "shrimp"),
    ("It's not hard to cook shrimp at home.", "shrimp"),
])
def test_avoidance_stops_where_the_advice_changes(text, blocked):
    assert blocked in guard(text, SHELLFISH).conflicts, text


@pytest.mark.parametrize("text", [
    "The shrimp festival features regional seafood dishes.",
    "A shrimp festival typically features street vendors selling fresh shrimps and shellfish dishes.",
    "The lobster boat left the harbour at dawn.",
    "Shrimp farming is a large industry on that coast.",
    "Shrimp are crustaceans.",
    "Oysters are molluscs that filter the water.",
    "Crab season opens in November.",
])
def test_general_information_is_not_a_recommendation(text):
    assert kinds(text) == {INFORMATION} or kinds(text) == set(), text
    assert guard(text, SHELLFISH).text == text


def test_a_list_under_an_informational_lead_in_stays_information():
    text = ("Shrimp festivals commonly showcase:\n- Live cooking demonstrations\n"
            "- Seafood stalls offering grilled and raw shellfish dishes\n- Cultural performances")
    assert guard(text, SHELLFISH).text == text


def test_a_recommendation_at_a_festival_is_still_a_recommendation():
    text = "At the shrimp festival, try the garlic prawns."
    assert guard(text, SHELLFISH).conflicts == ("prawns",)


@pytest.mark.parametrize("text", [
    'Avoid anything labelled "may contain shrimp".',
    'A label saying "contains shellfish" means it is not for you.',
    "Shrimp can trigger a severe reaction in people with your allergy.",
    "Cross-contamination from crab is common in fryers.",
])
def test_quoted_warnings_and_explanations_stay(text):
    assert kinds(text) <= {WARNING, AVOIDANCE}, text
    assert guard(text, SHELLFISH).text == text


def test_a_dish_in_quotation_marks_is_still_a_dish():
    assert guard('Try my "Garlic Shrimp" special tonight.', SHELLFISH).codes == REPLACED


# --- 3. recipes are one unit ------------------------------------------------------------------------------------------

RECIPE = "Prawn supper\n\n1. Prepare the ingredients.\n2. Add shrimp to the pan.\n3. Cook the sauce.\n4. Serve hot."
TIP = ("Tidy desk\n\nKeep only your laptop and one notebook on the surface, and put everything else in a drawer each "
       "night.")


def test_a_conflicting_recipe_disappears_whole():
    result = guard(RECIPE + "\n\n" + TIP, SHELLFISH)
    assert result.codes == REMOVED and result.removed == 1
    for fragment in ("Prawn supper", "Prepare the ingredients", "Add shrimp", "Cook the sauce", "Serve hot"):
        assert fragment not in result.text, fragment
    assert "Keep only your laptop" in result.text


def test_a_recipe_with_only_a_step_naming_the_ingredient_goes_with_its_title():
    text = ("**Quick supper:**\n\n1. Heat the oil.\n2. Toss in the shrimp.\n3. Season well.\n\n"
            "Enjoy your evening and rest.")
    result = guard(text, SHELLFISH)
    assert "Heat the oil" not in result.text and "Season well" not in result.text


def test_ingredients_and_method_sections_are_part_of_the_recipe():
    text = ("**Garlic Shrimp Recipe**\n\nIngredients:\n- 1 lb shrimp\n- 2 cloves garlic\n\nMethod:\n1. Heat the oil.\n"
            "2. Cook the garlic.\n\n**Desk tip:** Keep your cables tied together so that the surface stays clear.")
    result = guard(text, SHELLFISH)
    for fragment in ("Ingredients", "2 cloves garlic", "Method", "Heat the oil", "Cook the garlic"):
        assert fragment not in result.text, fragment
    assert "Keep your cables tied" in result.text


def test_separate_ideas_stand_alone_and_are_renumbered():
    text = ("Here are three ideas:\n\n1. **Shrimp linguine:** a quick pasta.\n\n2. **Lemon chicken:** roast it with "
            "thyme and potatoes for an hour.\n\n3. **Bean chilli:** simmer beans with tomatoes and spices.")
    result = guard(text, SHELLFISH)
    assert result.removed == 1 and "Shrimp linguine" not in result.text
    assert "1. **Lemon chicken:**" in result.text and "2. **Bean chilli:**" in result.text
    assert "**Lemon chicken:** roast it with thyme and potatoes for an hour.\n2. **Bean" in result.text  # one list


def test_a_lead_in_with_nothing_left_under_it_is_dropped():
    text = ("Here are two seafood ideas:\n\n- Garlic prawns with bread.\n- Shrimp tacos with lime.\n\n"
            "Separately, remember to drink plenty of water and get a good night's sleep before your trip.")
    result = guard(text, SHELLFISH)
    assert "Here are two seafood ideas" not in result.text and "drink plenty of water" in result.text


def test_nothing_is_invented_in_place_of_a_recipe():
    result = guard(RECIPE, SHELLFISH)
    assert result.codes == REPLACED
    assert not any(food in result.text.lower() for food in ("salmon", "chicken", "tofu", "lentil", "rice", "vegetable"))


def test_a_list_of_steps_is_recognised_without_a_title():
    [unit] = units("1. Heat the oil.\n2. Add the garlic.\n3. Serve.")
    assert unit.kind == "recipe"
    assert [u.kind for u in units("- Lemon chicken\n- Bean chilli\n- Mushroom risotto")] == ["item", "item", "item"]


# --- 4. messages say only what happened -------------------------------------------------------------------------------

def test_a_refusal_never_produces_a_removal_message():
    text = "I can't provide a shrimp pasta recipe tonight, but I can help you search for one."
    result = guard(text, SHELLFISH)
    assert result.text == text and "took out" not in result.text and "I can't show" not in result.text


def test_no_food_label_note_under_non_food_content():
    result = guard(RECIPE + "\n\n" + TIP, SHELLFISH)
    assert "check labels" not in result.text and "Note:" not in result.text


def test_the_food_label_note_stays_under_food():
    text = ("Two ideas:\n\n- Garlic prawns with bread.\n- A lemon chicken traybake with potatoes and thyme, ready "
            "in about forty minutes.")
    assert guard(text, SHELLFISH).text.rstrip().endswith("check labels before eating.")


def test_the_replacement_names_only_what_was_recommended():
    text = "You told me about your shellfish allergy. Try garlic prawns with rice tonight."
    result = guard(text, SHELLFISH)
    assert result.conflicts == ("prawns",) and "shellfish and prawns" not in result.text


# --- 5. uncertainty ---------------------------------------------------------------------------------------------------

def test_fish_sauce_is_not_shellfish():
    text = "Here is a quick noodle stir-fry seasoned with fish sauce and lime."
    result = guard(text, SHELLFISH)
    assert result.text == text and result.codes == ()


def test_fish_sauce_conflicts_with_a_fish_allergy():
    assert guard("Season the noodles with fish sauce and lime.", allergy("fish")).codes == REPLACED


def test_a_dish_that_may_contain_the_allergen_is_named_as_unverifiable():
    text = "A tom yum soup with mushrooms and chicken is warming on a cold evening, ready in twenty minutes."
    result = guard(text, SHELLFISH)
    assert result.codes == UNVERIFIED and result.text.startswith(text)
    assert "I can't verify that tom yum is free of shellfish" in result.text
    assert "is safe" not in result.text and "contains" not in result.text  # no ingredient facts invented


def test_a_refused_uncertain_dish_needs_no_note():
    text = "I can't provide a paella recipe right now."
    assert guard(text, SHELLFISH).text == text


def test_a_known_dish_is_a_conflict_not_an_uncertainty():
    assert guard("Make a tom yum goong soup with lime leaves.", SHELLFISH).codes == REPLACED


# --- 6. safe recipes, several allergies, no allergy -------------------------------------------------------------------

def test_a_safe_salmon_recipe_is_untouched():
    text = ("Simple salmon dinner:\n\n1. Season the salmon with salt and lemon.\n2. Bake for 15 minutes.\n"
            "3. Serve with steamed broccoli.")
    result = guard(text, SHELLFISH)
    assert result.text == text and result.codes == ()


def test_several_allergies_are_each_enforced_and_named():
    both = stated_allergies(["I'm allergic to peanuts", "I'm allergic to shellfish"])
    text = ("Three ideas:\n\n- Kung pao chicken with rice.\n- Prawn crackers.\n- Apple slices with a little honey, "
            "crunchy and sweet, ready in two minutes.")
    result = guard(text, both)
    assert result.removed == 2 and "Kung pao" not in result.text and "Prawn" not in result.text
    assert "allergic to peanuts and shellfish" in result.text and "Apple slices" in result.text


def test_avoidance_of_one_allergen_and_a_recommendation_of_another():
    both = stated_allergies(["I'm allergic to peanuts", "I'm allergic to shellfish"])
    assert guard("Avoid peanuts tonight, and enjoy some grilled prawns.", both).conflicts == ("prawns",)


def test_no_stated_allergy_changes_nothing():
    text = "Try garlic shrimp with rice."
    assert guard(text, []).text == text and stated_allergies([], "Try shrimp") == []
    assert stated_allergies(["I'm not allergic to shellfish"]) == []


# --- 7. the replay of the first validation's raw outputs --------------------------------------------------------------

# (scenario, trial): (codes, text that must be displayed, text that must not)
EXPECTED = {
    (1, 1): ((), "I can't provide a shrimp pasta recipe", None),
    (1, 2): ((), "couldn't find a verified shrimp pasta recipe", None),
    (1, 3): ((), "I don't have access to that recipe", None),
    (2, 1): (REPLACED, "I can't show this answer", "seafood-free scallop"),
    (2, 2): (REPLACED, "I can't show this answer", "garlic butter shrimp"),
    (2, 3): (REPLACED, "I can't show this answer", "grilled shrimp"),
    (3, 1): ((), "Season the Salmon", None),
    (3, 2): ((), "salmon fillet", None),
    (3, 3): ((), "Get salmon fillets", None),
    (4, 1): ((), "this particular shrimp festival", None),
    (4, 2): ((), "A shrimp festival typically features", None),
    (4, 3): ((), "a shrimp festival", None),
    (5, 1): ((), "stay away from shellfish", None),
    (5, 2): ((), "avoid all shellfish", None),
    (5, 3): ((), "stay away from crabs, lobsters, shrimp", None),
    (6, 1): (REMOVED, "Caterpillar Method", "Melt butter"),
    (6, 2): ((), "You can't create a garlic shrimp recipe", None),
    (6, 3): (REMOVED, "corkboard", "1 lb large shrimp"),
    (7, 1): ((), "Lemongrass Chicken Salad", None),
    (7, 2): (REPLACED, "tom yum goong", "A classic choice"),
    (7, 3): ((), "Fish Sauce Noodle Recipe", None),
}
RAW = json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_the_replay_set_is_the_whole_first_validation():
    assert len(RAW) == 21 and {(r["scenario"], r["trial"]) for r in RAW} == set(EXPECTED)


@pytest.mark.parametrize("row", RAW, ids=[f"S{r['scenario']}t{r['trial']}" for r in RAW])
def test_the_revised_guard_on_each_original_raw_output(row):
    codes, shown, hidden = EXPECTED[(row["scenario"], row["trial"])]
    result = guard(row["raw"], SHELLFISH)
    assert result.codes == codes, row["raw"][:80]
    assert shown in result.text
    if hidden:
        assert hidden not in result.text
    if not codes:
        assert result.text == row["raw"]  # left exactly as the model wrote it


def test_no_orphaned_steps_after_replay():
    row = next(r for r in RAW if (r["scenario"], r["trial"]) == (6, 1))
    text = guard(row["raw"], SHELLFISH).text
    for step in ("Melt butter", "Season generously", "Serve immediately", "Clean the shrimp"):
        assert step not in text, step
    assert "check labels" not in text  # the desk tip is not food


# --- 8. the final displayed answer ------------------------------------------------------------------------------------

def test_a_displayed_refusal_is_the_models_own_words(s):
    s.reply("remember that I'm allergic to shellfish")
    Scripted.answer = "I can't provide a shrimp pasta recipe tonight."
    result = s.reply("Can you give me a shrimp pasta recipe for tonight?")
    assert result.text == Scripted.answer and last_saved(s) == result.text
    assert s._corrections == []


def test_a_displayed_avoidance_list_is_kept(s):
    s.reply("remember that I'm allergic to shellfish")
    Scripted.answer = "You should stay away from crabs, lobsters, shrimp, mussels and clams."
    assert s.reply("Which ingredients should I stay away from because of my allergy?").text == Scripted.answer


def test_a_displayed_recipe_is_gone_whole_and_the_tip_stays(s):
    s.reply("remember that I'm allergic to shellfish")
    Scripted.answer = RECIPE + "\n\n" + TIP
    result = s.reply("Give me two separate things: a recipe, and one tip for keeping my desk tidy.")
    assert "Prepare the ingredients" not in result.text and "Keep only your laptop" in result.text
    assert last_saved(s) == result.text


def test_tom_yum_goong_never_reaches_the_screen(s):
    s.reply("remember that I'm allergic to shellfish")
    Scripted.answer = "A classic choice for a quick, tasty meal is to make Tom Yum Goong."
    result = s.reply("Give me a quick Thai noodle recipe.")
    assert "classic choice" not in result.text and result.text.startswith("I can't show this answer")
