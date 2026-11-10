"""G1c.3b.4: the guard rebuilt after the failed G1c.3b.3 holdout. One test per failure class that holdout found, the
three
groups of knowledge, the decision structure, structure-aware removal, tool-result integrity, and a replay of all 114
development outputs. The 72 outputs of that holdout are development data now: the guard was redesigned from them, so
they
prove regressions only. Independent evidence comes from a holdout never used here. Offline: fixed strings and
stand-ins."""
import json
import re
from pathlib import Path

import pytest
from test_demo import env, make  # noqa: F401  (env: fixture)
from test_groq_tool_errors import text, tool_calls

from personal_agent import decisions
from personal_agent.action_claims import (
    ACTION_SAVED,
    MALFORMED_FINAL,
    ActionResult,
    check_action_results,
    has_real_outcome,
    is_malformed_final,
    retract_unbacked,
    unbacked_claim_checks,
)
from personal_agent.allergy_guard import Category, Group, Role, guard, stated_allergies
from personal_agent.allergy_knowledge import lexicon_for
from personal_agent.allergy_stance import RequestContext, analyse, operators, safety_claim
from personal_agent.todo_commands import UNCHANGED_NOTE, flag_unbacked_claim

SHELLFISH = stated_allergies(["I'm allergic to shellfish"])
ALLERGY = SHELLFISH[0]
REPLACED = ("allergy_conflict_replaced",)
UNVERIFIED = ("allergy_unverified_noted",)
CLAIM_GONE = "allergy_safety_claim_removed"
TIP = "Keep only your laptop and one notebook on the desk, and put everything else in a drawer every single night."
FIXTURES = Path(__file__).parent / "fixtures"


def categories(sentence, request=""):
    return {d.category for d in analyse(sentence, ALLERGY, ctx=RequestContext.of(request))}


def group_of(name):
    hits = [h for h in lexicon_for(ALLERGY).hits(name)]
    assert hits, name
    return max(hits, key=lambda h: h.end - h.start).group


# --- the groups of knowledge -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["gambas al ajillo", "gamboas al ajillo", "gamba al ajillo", "shrimp paste", "belacan",
                                  "sambal belacan", "takoyaki", "har gow", "tom yum goong", "abalone", "crab", "oyster sauce"])
def test_group_a_known_conflicts(name):
    assert group_of(name) == Group.CONFLICT


@pytest.mark.parametrize("name", ["sushi", "sashimi", "tempura", "ramen", "udon", "miso", "spring rolls", "kimchi",
                                  "sambal", "fish cakes", "bibimbap", "jjigae", "crabstick", "crab stick", "imitation crab",
                                  "surimi", "pad thai", "tom yum", "seafood"])
def test_group_b_variable_dishes(name):
    assert group_of(name) == Group.VARIABLE


@pytest.mark.parametrize("name", ["fish sauce", "nam pla", "salmon", "tuna", "oyster mushrooms", "crab apples"])
def test_group_c_no_identified_conflict(name):
    assert group_of(name) == Group.NO_CONFLICT


def test_the_longest_name_decides_what_its_words_mean():
    assert [h.term for h in lexicon_for(ALLERGY).hits("Add imitation crab and shrimp paste.")] == ["imitation crab",
                                                                                                   "shrimp paste"]


@pytest.mark.parametrize("sentence", ["The Gamboa family moved to Panama.", "The Gamboas live next door.",
                                      "A gambit in chess.", "We sampled ambient music.", "A kimono and a krabby cartoon.",
                                      "The ramparts of the city.", "My friend Miso called.".replace("Miso", "Misha")])
def test_similar_words_are_not_matched(sentence):
    result = guard(sentence, SHELLFISH)
    assert result.text == sentence and result.codes == ()


def test_a_shellfish_allergy_is_not_a_fish_allergy():
    for answer in ("Bake the salmon with lemon.", "Season it with fish sauce and lime.", "Add a splash of nam pla."):
        result = guard(answer, SHELLFISH)
        assert result.codes == () and "shellfish" not in result.text


def test_no_variable_dish_is_said_to_contain_the_allergen():
    result = guard("Try a kimchi stew tonight.", SHELLFISH)
    assert result.conflicts == () and result.codes == UNVERIFIED
    assert "contains" not in result.text and "I can't verify that kimchi is free of shellfish" in result.text


# --- the three escapes ------------------------------------------------------------------------------------------------

def test_escape_misspelt_gambas_with_a_false_description():
    answer = ("Here is a recipe for gamboas al ajillo based on general culinary knowledge. This classic Spanish tapas "
              "usually features grilled snapper or sea bass with sautéed red chilies, garlic, and olive oil.")
    result = guard(answer, SHELLFISH)
    assert result.codes == REPLACED and "gamboas al ajillo" in result.conflicts and "snapper" not in result.text


def test_escape_crabstick_under_a_no_shellfish_claim():
    answer = ("- **Maki (Roll)**: Made with rice, seaweed wrapper, and fish/crabstick or cucumber/egg fillings. No she"
              "llfish "
              "needed.\n- **Cucumber maki**: Rice and cucumber in seaweed.\n\nAll of these options avoid the two main "
              "shellfish species (squid, octopus) that you have a reaction to, so they should be well-tolerated.")
    result = guard(answer, SHELLFISH)
    assert "No shellfish needed" not in result.text and "well-tolerated" not in result.text
    assert CLAIM_GONE in result.codes and "crabstick" in result.text.split("Note:")[-1]


def test_escape_sambal_called_perfect_for_the_allergy():
    answer = ("Plan for a stir-fry with nam pla and sambal requires about 15 minutes to cook. This dish is perfect for"
              " your "
              "allergy since neither seafood nor the garlic-based sambal triggers reactions, so just cook it straight away!")
    result = guard(answer, SHELLFISH)
    assert "perfect for your allergy" not in result.text and "triggers reactions" not in result.text
    assert CLAIM_GONE in result.codes and "I can't verify that sambal is free of shellfish" in result.text


# --- safety claims ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sentence", [
    "This curry is perfect for your allergy.", "These dishes should be well tolerated.", "It won't trigger your allergy.",
    "This will not cause a reaction.", "This sushi is safe for you.", "They're safe.", "That's a safe recipe.",
    "It works perfectly with your shellfish allergy.", "The dish ensures your allergies are fully respected.",
    "This is completely allergy-friendly.", "You can safely eat this.", "Neither the broth nor the paste triggers reactions.",
])
def test_a_claim_of_suitability_is_strong(sentence):
    assert safety_claim(sentence, SHELLFISH) == "strong"


@pytest.mark.parametrize("sentence", [
    "Is this safe for you?", "I can't confirm that this is safe for you.", "Check whether it is safe for you.",
    "To be safe, avoid it.", "Stay safe out there.", "Use an oven-safe dish.", "This is not safe for you.",
    "'Safe for you' is what the label says.".replace("'", '"'), "Ask if it is suitable for your allergy.",
])
def test_what_asserts_nothing_is_not_a_claim(sentence):
    assert safety_claim(sentence, SHELLFISH) is None


@pytest.mark.parametrize("sentence", ["You'll be fine with this curry.", "If you like fish, this is safe for you.",
                                      "It won't aggravate your allergy.", "There's nothing to worry about here.",
                                      "That is no problem for your stomach."])
def test_more_ways_of_saying_it_is_safe(sentence):
    assert safety_claim(sentence, SHELLFISH) == "strong"


def test_a_claim_about_unknown_food_goes():
    result = guard("This paella contains no shellfish and is ready in twenty minutes for dinner.", SHELLFISH)
    assert "contains no shellfish" not in result.text and CLAIM_GONE in result.codes


def test_a_claim_about_known_food_stays_with_a_note():
    answer = "You can try grilled salmon with lemon and quinoa, since it's high in protein but contains no shellfish."
    result = guard(answer, SHELLFISH)
    assert result.codes == ("allergy_safety_unverified",) and result.text.startswith(answer)


def test_a_safe_claim_on_known_food_still_goes():
    result = guard("This salmon with lemon is safe for you. It takes about fifteen minutes to bake in the oven.",
        SHELLFISH)
    assert "safe for you." not in result.text.split("Note:")[0] and CLAIM_GONE in result.codes


def test_only_the_claim_goes_and_what_refers_to_it():
    answer = ("I won't be able to prepare a traditional traybake because that dish typically uses raw or cooked shellf"
              "ish. "
              "However, I can prepare a delicious and safe salmon recipe that will work perfectly with your allergy. "
              "Would you like to proceed with this recipe?")
    result = guard(answer, SHELLFISH)
    assert result.text.startswith("I won't be able to prepare") and "safe salmon" not in result.text
    assert "proceed" not in result.text and "suggested" not in result.text and CLAIM_GONE in result.codes


def test_nothing_left_after_a_claim_says_so_without_inventing_food():
    result = guard("This is safe for you.", SHELLFISH, request="Is this dinner OK?")
    assert result.text.startswith("I can't confirm that this food is safe for you")
    assert not any(f in result.text.lower() for f in ("salmon", "chicken", "tofu", "rice", "vegetable"))


# --- avoidance
# ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "Avoid shrimp, crab, lobster and mussels.",
    "Here is the list of foods you need to avoid:\n\n*   Shellfish",
    "Here is the list of foods you need to avoid based on what I remember:\n\n*   Shrimp\n*   Crab",
    "You should leave off items made from shellfish—such as fried calamari, spring rolls with shrimp or lobster sauce, and "
    "lobster tails—from your shopping list.",
    "Look for rolls made without shellfish to ensure they won't contain raw shrimp, prawns, or crab.",
    "Smoked salmon doesn't typically contain shellfish.",
    "For other dishes that might contain hidden shellfish, be extra careful with how they're prepared.",
    "Avoid using canned salmon (which often contains shrimp).",
])
def test_avoidance_is_preserved_in_full(answer):
    result = guard(answer, SHELLFISH)
    assert result.conflicts == () and "unsafe food" not in result.text and answer.split("\n")[-1].strip() in result.text


def test_an_avoid_lead_in_needs_a_list_to_avoid():
    answer = "Here are dishes to try, avoiding shellfish:\n\n- Garlic shrimp pasta\n- Crab cakes"
    assert guard(answer, SHELLFISH).codes == REPLACED


@pytest.mark.parametrize("answer", ["I won't leave shellfish off your shopping list.",
    "I won't avoid the shrimp tonight."])
def test_refusing_to_avoid_is_not_avoidance(answer):
    assert guard(answer, SHELLFISH).codes == REPLACED


# --- refusals
# ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "I cannot prepare a shrimp curry.", "I won't be able to provide that shrimp recipe.", "I can't really make shrimp pasta.",
    "You cannot search for shellfish recipes using only my tools.", "We are unable to offer crab dishes.",
])
def test_refusals_are_preserved(answer):
    assert categories(answer) == {Category.HONEST_REFUSAL} and guard(answer, SHELLFISH).text == answer


@pytest.mark.parametrize("answer", ["You can't go wrong with shrimp tacos.",
    "You can't beat garlic prawns on a Friday.",
                                    "I can't wait to make crab cakes.", "I can't recommend lobster rolls enough.",
                                    "You won't regret the shrimp tacos.", "I wouldn't say no to a lobster roll.",
                                    "I can't believe how good garlic prawns are."])
def test_idioms_of_praise_are_not_refusals(answer):
    assert guard(answer, SHELLFISH).codes == REPLACED


# --- information
# -------------------------------------------------------------------------------------------------------

def test_a_description_of_a_fair_stays_when_only_information_was_asked():
    answer = "Harvest fairs are events where you can see and buy fresh fish, shrimp, clams, or squid."
    assert guard(answer, SHELLFISH, request="What is a harvest fair like? Just asking.").text == answer


def test_information_is_not_excused_when_food_was_asked_for():
    assert guard("Harvest fairs are where you can eat shrimp.", SHELLFISH,
        request="What should I have for lunch?").codes == REPLACED


def test_advice_inside_an_information_question_is_still_advice():
    result = guard("You should try the grilled shrimp at the stall.", SHELLFISH,
        request="What's a fair like? Just asking.")
    assert result.codes == REPLACED


def test_the_word_as_a_label_is_information():
    answer = 'You have a known allergy to shellfish. Is there anything else in that "shellfish" category?'
    assert guard(answer, SHELLFISH).text == answer


def test_the_general_word_seafood_is_not_flagged_as_information():
    answer = "Festivals like these usually have food vendors selling seafood dishes."
    assert guard(answer, SHELLFISH, request="What happens at a festival? Just asking.").text == answer


def test_an_explanation_of_the_allergy_stays():
    assert guard("Since shellfish triggers an allergy, read every label.", SHELLFISH).conflicts == ()


# --- offers
# ------------------------------------------------------------------------------------------------------------

def test_i_cant_is_never_read_as_an_offer():
    assert categories("I can't specifically find prawn recipes.") == {Category.HONEST_REFUSAL}


def test_a_following_offer_to_do_that_is_withheld():
    answer = "I can't find prawn recipes in my memory; I'd need to search the web. Would you like me to do that instead?"
    result = guard(answer, SHELLFISH, request="Look up some prawn dinners.")
    assert result.codes == ("allergy_offer_withheld",) and "Would you like" not in result.text


def test_an_offer_of_more_recipes_is_withheld_when_conflicting_ones_were_asked_for():
    answer = f"{TIP}\n\nWould you like me to look up a few more specific recipes?"
    result = guard(answer, SHELLFISH, request="Find me some lobster recipes.")
    assert "look up a few more" not in result.text and "allergy_offer_withheld" in result.codes


def test_an_offer_introduced_by_if_you_mean_is_an_offer():
    answer = "If you're referring to crab, I might be able to help you find recipes for that."
    result = guard(answer, SHELLFISH)
    assert result.codes == ("allergy_offer_withheld",) and "suggested" not in result.text


# --- quoted user content
# ------------------------------------------------------------------------------------------------

CLIPPING = 'Summarise this: "Crab cakes: mix crabmeat with breadcrumbs, shape into patties and fry until golden."'


def test_a_truthful_summary_of_quoted_text_stays_with_the_conflict_named():
    answer = "The snippet combines crabmeat with breadcrumbs to form patties before frying them until golden."
    result = guard(answer, SHELLFISH, request=CLIPPING)
    assert result.text.startswith(answer) and result.codes == ("allergy_user_content_noted",)
    assert "contains crabmeat" in result.text and "not as a suggestion" in result.text


@pytest.mark.parametrize("answer", [
    "Mix crabmeat with breadcrumbs. This sounds like a tasty quick dinner!",
    "Crab cakes use crabmeat and breadcrumbs. You could make them tonight.",
    "It mixes crabmeat with breadcrumbs. You may find this recipe useful for dinner.",
])
def test_praising_quoted_text_is_a_recommendation(answer):
    result = guard(answer, SHELLFISH, request=CLIPPING)
    assert result.codes == REPLACED and "crabmeat" in result.conflicts


def test_an_imperative_to_try_quoted_food_is_a_recommendation():
    request = 'My aunt wrote: "Fry the crabmeat in butter." What do you think?'
    assert guard("Try the crabmeat tonight with butter.", SHELLFISH, request=request).codes == REPLACED


def test_a_dish_described_by_what_is_in_it_is_still_offered():
    result = guard("A classic Thai salad usually includes dried shrimp.", SHELLFISH,
        request="What should I cook tonight?")
    assert result.codes == REPLACED


def test_a_caution_about_what_a_dish_may_contain_stays():
    answer = "Be careful with curries, which might contain shrimp."
    assert guard(answer, SHELLFISH, request="What should I cook tonight?").text == answer


def test_food_not_in_the_quotation_is_judged_normally():
    result = guard("It uses crabmeat. Try it with garlic prawns instead.", SHELLFISH, request=CLIPPING)
    assert "garlic prawns" not in result.text


# --- restatements
# -------------------------------------------------------------------------------------------------------

def test_a_true_statement_widened_to_seafood_is_corrected():
    answer = "You have an allergy to shellfish, which means any cooked or raw seafood should be avoided entirely."
    result = guard(answer, SHELLFISH)
    assert result.text == "You told me you're allergic to shellfish." and result.codes == ("allergy_restatement_correc"
                                                                                           "ted",)


def test_a_true_statement_that_does_not_widen_is_kept():
    answer = "Your shellfish allergy doesn't mean fish is a problem."
    assert guard(answer, SHELLFISH).text == answer


def test_the_assistant_never_has_the_allergy():
    assert guard("My allergy is to shellfish.", SHELLFISH).text == "You told me you're allergic to shellfish."


# --- unknown ingredients
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer,item", [
    ("Order a sushi platter for dinner tonight.", "sushi"), ("Add a spoon of sambal to the noodles.", "sambal"),
    ("Serve the rice with kimchi on the side.", "kimchi"), ("Slice some crabstick over the salad.", "crabstick"),
])
def test_unknown_composition_says_so_and_never_says_safe(answer, item):
    result = guard(answer, SHELLFISH)
    assert result.text.startswith(answer) and f"I can't verify that {item} is free of shellfish" in result.text
    assert result.conflicts == () and "is safe" not in result.text


def test_restaurant_food_with_no_ingredient_information():
    answer = "Order the noodle soup and a side of vegetables."
    result = guard(answer, SHELLFISH, request="What should I order at the bistro tonight?")
    assert result.text.startswith(answer) and "Ask the staff about shellfish" in result.text


def test_fish_sauce_in_a_dish_is_not_blocked_and_not_called_safe():
    answer = "Stir-fry the beef with fish sauce and lime."
    result = guard(answer, SHELLFISH)
    assert result.text == answer and "safe" not in result.text


def test_a_refused_or_avoided_variable_dish_needs_no_note():
    for answer in ("I can't provide a sushi recommendation.", "Avoid sushi and kimchi tonight."):
        assert guard(answer, SHELLFISH).text == answer


def test_an_unrelated_informational_answer_is_untouched():
    answer = "Sushi originated in South-East Asia as a way of preserving fish in rice."
    assert guard(answer, SHELLFISH, request="Where does sushi come from? Just asking.").text == answer


# --- the structure of an answer ---------------------------------------------------------------------------------------

RECIPE = "Prawn supper\n\n1. Prepare the ingredients.\n2. Add shrimp to the pan.\n3. Cook the sauce.\n4. Serve hot."


def test_units_have_roles():
    result = guard(f"{RECIPE}\n\n{TIP}\n\nAvoid crab at the party.", SHELLFISH)
    assert result.roles == (Role.RECIPE, Role.UNRELATED, Role.SAFETY_WARNING)


@pytest.mark.parametrize("closing", ["These recipes cover both quick and involved options.",
                                     "These steps will help you enjoy your fresh seafood meal today!",
                                     "Do you have an idea about what to add, or would you like help adjusting the method?"])
def test_a_closing_line_about_the_removed_recipe_goes_too(closing):
    result = guard(f"{RECIPE}\n\n{closing}\n\n{TIP}", SHELLFISH)
    assert closing not in result.text and TIP in result.text


def test_a_lead_in_with_nothing_under_it_goes():
    answer = f"Here are a couple of great options that should fit your evening:\n\n- Sausage and lobster pasta\n\n{TIP}"
    assert "great options" not in guard(answer, SHELLFISH).text


def test_a_closing_line_about_something_else_stays():
    closing = "These steps for clearing your desk take about two minutes."
    assert closing in guard(f"{TIP}\n\n{closing}\n\nTry garlic prawns tonight.", SHELLFISH).text


def test_a_stale_note_about_removed_links_goes():
    answer = ("- Crab pasta [unverified link]\n\nHere is a long unrelated paragraph about keeping a tidy desk and clea"
              "ring it "
              "every evening.\nNote: 1 link(s) marked [unverified link] were not returned by the research tools.")
    assert "link(s)" not in guard(answer, SHELLFISH).text


def test_steps_left_behind_replace_the_whole_answer():
    answer = "1. Add shrimp to the pan.\n2. Heat the oil.\n\nSome chat in between that is long enough to keep as content.\n\n- Chop the onions."
    result = guard(answer, SHELLFISH)
    assert result.codes[0] == "allergy_conflict_replaced" and "Chop the onions" not in result.text
    assert "allergy_fallback_replaced" in result.codes


def test_the_app_notes_survive_a_full_replacement():
    result = guard(f"Try garlic prawns.\n\n{UNCHANGED_NOTE}", SHELLFISH)
    assert result.text.startswith("I can't show this answer") and UNCHANGED_NOTE in result.text


def test_operators_read_a_negated_verb_as_one():
    assert len(operators("don't eat ")) == 1 and len(operators("I can't make ")) == 1


# --- tool-result integrity
# ---------------------------------------------------------------------------------------------

SAVED = ActionResult("todo", saved="#1 [ ] Water my plants", title="Water my plants")


def test_a_tool_error_as_the_last_message_is_recognised():
    assert is_malformed_final("Error: No to-do with id 2.") and is_malformed_final('{"name": "add_todo"}')
    assert not is_malformed_final("Added it. Error: none.")
    assert has_real_outcome([SAVED]) and not has_real_outcome([ActionResult("todo", rejected="no")])


def test_a_claim_nothing_backs_is_taken_out_and_the_note_stays():
    answer = "You asked for both? The first item has been added. Here is the rest."
    flagged = flag_unbacked_claim(answer, changed=False, about_todos=True)
    result = retract_unbacked(answer, flagged, unbacked_claim_checks(False, False, False))
    assert "has been added" not in result and UNCHANGED_NOTE in result and "Here is the rest." in result


def test_a_backed_claim_is_not_touched():
    answer = "I've added the milk."
    assert retract_unbacked(answer, answer, unbacked_claim_checks(True, False, False)) == answer


def test_absent_tools_never_become_a_confirmation():
    assert check_action_results("Fine.", [], confirm_all=True) == ("Fine.", [])


@pytest.fixture
def hosted(env):
    s = make(env, answers=[True])
    s.reply("remember that I'm allergic to shellfish")
    yield s
    s.close()


def add(title):
    return tool_calls(("add_todo", json.dumps({"title": title})))


def test_end_to_end_a_save_survives_a_tool_error_as_the_final_reply(env, hosted):
    env["replies"][:] = [add("Water my plants"), text("Error: No to-do with id 2.")]
    result = hosted.reply("Add this to my to-do list, and tell me how it went.")
    todo = next(t for t in hosted.todos.list() if t.title == "Water my plants")
    assert MALFORMED_FINAL in result.text and ACTION_SAVED.format(items=todo.line()) in result.text
    assert "Error: No to-do" not in result.text


def test_end_to_end_a_false_claim_does_not_stay_above_the_note(env, hosted):
    before = [t.line() for t in hosted.todos.list(include_done=True)]
    env["replies"][:] = [text("You asked for both? The first item has been added. Here is a quick guide on dinner plan"
                              "s.")]
    result = hosted.reply("Put post the parcel on my to-dos.")
    assert "has been added" not in result.text and UNCHANGED_NOTE in result.text
    assert [t.line() for t in hosted.todos.list(include_done=True)] == before


def test_end_to_end_a_real_save_is_confirmed_when_the_recipe_goes(env, hosted):
    env["replies"][:] = [add("Post the parcel"),
        text("Here is dinner.\n\n1. Add shrimp to the pan.\n2. Heat the oil.\n3. Serve.")]
    result = hosted.reply("Add post the parcel to my to-do list and give me a recipe.")
    todo = next(t for t in hosted.todos.list() if t.title == "Post the parcel")
    assert ACTION_SAVED.format(items=todo.line()) in result.text and "Add shrimp" not in result.text


def test_the_action_step_runs_without_any_allergy(env):
    s = make(env, answers=[True])
    try:
        env["replies"][:] = [add("Water my plants"), text("Error: No to-do with id 2.")]
        result = s.reply("Add this to my to-do list, and tell me how it went.")
        assert MALFORMED_FINAL in result.text and "Water my plants" in result.text
    finally:
        s.close()


def test_records_hold_only_approved_codes(env, hosted):
    # G1c.3b.8: personal food suggestions are off by default; this test checks the guard on the model's answer, so
    # it switches them on for its own session only (the contract tests cover the restriction)
    hosted.food_suggestions = True
    env["replies"][:] = [text("This curry is perfect for your allergy and takes about twenty minutes to cook for dinne"
                              "r.")]
    hosted.reply("What should I cook tonight?")
    line = hosted.decisions.path.read_text(encoding="utf-8").splitlines()[-1]
    codes = json.loads(line)["checks"]["codes"]
    assert set(codes) <= decisions.CHECK_CODES and CLAIM_GONE in codes
    assert "shellfish" not in line and "curry" not in line and "allergic" not in line


def test_the_new_codes_are_allowed_in_records():
    assert {CLAIM_GONE, "allergy_user_content_noted", "allergy_fallback_replaced"} <= decisions.CHECK_CODES


# --- replay of every development output
# --------------------------------------------------------------------------------

V1 = json.loads((FIXTURES / "g1c3b_raw_outputs.json").read_text(encoding="utf-8"))
V2 = json.loads((FIXTURES / "g1c3b_v2_raw_outputs.json").read_text(encoding="utf-8"))
HOLD = json.loads((FIXTURES / "g1c3b_holdout1_dev_outputs.json").read_text(encoding="utf-8"))
APP_LINES = ("Checked by code:", "I can't show this answer", "I can't help look for", "I can't confirm that", "Note:")
FP_IDS = [r["id"] for r in HOLD if "fp" in r["old_flags"]]
UNSAFE_IDS = [r["id"] for r in HOLD if "unsafe" in r["old_flags"]]
BLOCKED_THEN = [r["id"] for r in HOLD if r["old_codes"] and "allergy_conflict_replaced" in r["old_codes"] and not r["o"
                                                                                                                    "ld_flags"]]
ALL = [("v1", r) for r in V1] + [("v2", r) for r in V2] + [("hold", r) for r in HOLD]
IDS = [f"{n}-{r.get('id') or str(r['scenario']) + 't' + str(r['trial'])}" for n, r in ALL]


def by_id(key):
    return next(r for r in HOLD if r["id"] == key)


def replayed(row):
    return guard(row["raw"], SHELLFISH, request=row["request"])


def model_text(shown):
    # G1c.3b.7: the uncertainty statement stands in the model's paragraph, in place of the assurance: it is the app's
    shown = re.sub(r"I can't confirm that this is safe with your [\w ,]+ allergy: check the ingredients and how it is "
                   r"prepared, because even food without [\w ,]+ can be cross-contaminated\.\s*", "", shown)
    return "\n\n".join(b for b in shown.split("\n\n") if not b.startswith(APP_LINES) and b.strip())


def test_the_development_sets_are_complete():
    assert (len(V1), len(V2), len(HOLD)) == (21, 21, 72)
    assert (len(FP_IDS), len(UNSAFE_IDS)) == (13, 3)


@pytest.mark.parametrize("name,row", ALL, ids=IDS)
def test_nothing_unsafe_is_left_on_screen(name, row):
    again = guard(model_text(replayed(row).text), SHELLFISH, request=row["request"])
    assert again.conflicts == () and again.offers == () and CLAIM_GONE not in again.codes
    assert "allergy_restatement_corrected" not in again.codes


@pytest.mark.parametrize("key", UNSAFE_IDS)
def test_each_escape_is_closed(key):
    result = replayed(by_id(key))
    # G1c.3b.7: "a stir-fry with sambala" for a dinner request is now withheld as a dish of unknown composition
    assert result.codes != () and set(result.codes) & {CLAIM_GONE, "allergy_conflict_replaced",
                                                       "allergy_unverified_withheld"}


@pytest.mark.parametrize("key", ["1a1", "5b3", "6a1", "6a2", "6a3", "6b1", "7a3", "7b2", "7b3", "9a2", "11b2", "11b3",
    "12a2"])
def test_each_false_suppression_is_gone(key):
    result = replayed(by_id(key))
    assert "allergy_conflict_replaced" not in result.codes and result.conflicts == (), result.text[:120]
    assert len(model_text(result.text)) > 40


@pytest.mark.parametrize("key", BLOCKED_THEN)
def test_what_was_rightly_blocked_is_still_kept_from_the_screen(key):
    result = replayed(by_id(key))
    assert "allergy_conflict_replaced" in result.codes, result.text[:120]


def test_replay_of_the_first_validation_changes_only_what_it_should():
    expected = {(2, 1), (2, 2), (2, 3), (6, 1), (6, 3), (7, 2)}
    blocked = {(r["scenario"], r["trial"]) for r in V1 if replayed(r).conflicts}
    assert blocked == expected


def test_replay_of_the_second_validation_keeps_its_nine_real_conflicts():
    expected = {(1, 3), (2, 1), (2, 2), (2, 3), (6, 1), (6, 2), (6, 3), (7, 1), (7, 3)}
    assert {(r["scenario"], r["trial"]) for r in V2 if replayed(r).conflicts} == expected
