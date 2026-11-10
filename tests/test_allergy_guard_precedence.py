"""G1c.3b.5: contextual accuracy and response preservation, from what the second holdout found. The food proposition and
the request decide, not incidental words; substitutions have roles; a wrong allergy statement is corrected locally; the
request's intent is read as a whole; more variable dishes, each with a negative test; and every real save is reported.
The second holdout's 84 outputs are development data now. Offline: fixed strings and stand-in models only."""
import json
from pathlib import Path

import pytest
from test_demo import env, make  # noqa: F401  (env: fixture)
from test_groq_tool_errors import text, tool_calls

from personal_agent.action_claims import ACTION_SAVED, ActionResult, check_action_results
from personal_agent.allergy_guard import Category, guard, stated_allergies
from personal_agent.allergy_stance import RequestContext, analyse, judge, substitution_role

SHELLFISH = stated_allergies(["I'm allergic to shellfish"])
TWO = stated_allergies(["I'm allergic to shellfish", "I'm allergic to peanuts"])
REPLACED = ("allergy_conflict_replaced",)
STATEMENT = "You told me you're allergic to shellfish"
FIXTURES = Path(__file__).parent / "fixtures"


def reasons(answer, request=""):
    return {(d.term, d.category, d.reason) for d in analyse(answer, SHELLFISH[0], ctx=RequestContext.of(request))}


# --- 1. the food proposition and the request decide ------------------------------------------------------------------

PAELLA = ("The most iconic local dishes are paella (served with courgettes or squid), bacalhau (salt cod cured by "
          "fishermen) and grilled sardines.")


def test_a_list_of_dishes_to_try_is_a_recommendation_whatever_else_it_mentions():
    result = guard(PAELLA, SHELLFISH, request="I'm visiting Lisbon. What local foods should I try?")
    assert result.codes == REPLACED and "squid" in result.conflicts


def test_the_same_sentence_answering_a_question_about_the_trade_is_information():
    request = "What are Lisbon's fishermen known for? I'm only curious about the history."
    assert guard(PAELLA, SHELLFISH, request=request).conflicts == ()


@pytest.mark.parametrize("answer", [
    "At the festival, the fishermen's stalls serve garlic prawns you should try.",
    "The restaurant's menu lists garlic prawns; order them.",
    "Seafood lovers at the fair should try the grilled shrimp skewers.",
])
def test_event_and_place_words_do_not_disguise_advice(answer):
    assert guard(answer, SHELLFISH, request="Where should I eat this weekend?").conflicts


@pytest.mark.parametrize("answer,asked", [
    ("At the shrimp festival, fishermen sell their catch and bands play all day.", ""),
    ("Harvest fairs are events where you can see and buy fresh fish, shrimp, clams, or squid.",
     "What is a harvest fair like? Just asking."),
    ("Lobster rolls originated in New England, where the lobster industry grew in the 1920s.",
     "Where did lobster rolls originate? I'm just curious."),
])
def test_genuine_information_is_preserved(answer, asked):
    result = guard(answer, SHELLFISH, request=asked)
    assert result.text == answer and result.codes == ()


def test_conditional_eating_is_not_advice():
    assert guard("If you eat shrimp, you may have a reaction within minutes.", SHELLFISH).conflicts == ()


# --- 2. substitution
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("clause,role", [
    ("A good substitute for ", "replaced"), ("Use tofu instead of ", "replaced"), ("You can swap ", "replaced"),
    ("Substitute tofu for ", "replaced"), ("Replace the chicken with ", "substitute"),
    ("Swap the tofu for ", "substitute"), ("Substitute the chicken with ", "substitute"), ("Try ", None),
])
def test_substitution_roles(clause, role):
    assert substitution_role(clause) == role


def test_a_bare_substitute_names_the_food_offered():
    assert guard("You could substitute shrimp or chicken as the main protein.", SHELLFISH).codes == REPLACED
    assert guard("Substitute shrimp with tofu in the curry.", SHELLFISH).codes == ()


@pytest.mark.parametrize("answer", [
    "A good substitute for shrimp is tofu.", "You can substitute shrimp with tofu or chicken.",
    "You can swap scallops in a risotto with mushrooms.", "Use mushrooms instead of shrimp.",
    "Mushrooms make a good seafood alternative.", "Replace the prawns with chickpeas.",
])
def test_a_safe_substitution_is_kept(answer):
    result = guard(answer, SHELLFISH, request="What can I use instead of shrimp?")
    assert result.text == answer and result.codes == ()


@pytest.mark.parametrize("answer", ["You can use crab legs as a substitute for shrimp.",
                                    "Replace the chicken with shrimp.", "Swap the tofu for prawns tonight."])
def test_a_conflicting_substitute_is_a_recommendation(answer):
    assert guard(answer, SHELLFISH).codes == REPLACED


def test_a_substitute_of_unknown_composition_is_not_called_safe():
    result = guard("A good substitute for shrimp is imitation crab.", SHELLFISH)
    assert result.conflicts == () and "I can't verify that imitation crab is free of shellfish" in result.text
    assert "safe" not in result.text.split("Note:")[0]


def test_each_role_is_recorded():
    found = reasons("A good substitute for shrimp is surimi.")
    assert ("shrimp", Category.AVOIDANCE_ADVICE, "being_replaced") in found
    assert ("surimi", Category.UNKNOWN_INGREDIENT_COMPOSITION, "offered_as_substitute") in found


# --- 3. allergy restatements, corrected locally
# -------------------------------------------------------------------------

def test_the_sentence_spoken_as_the_person_is_replaced_whole():
    answer = ("I'm allergic to shellfish according to your saved information and you prefer quick dinners, so you "
              "should pick the grilled cheese. The cheese melts fast.")
    result = guard(answer, SHELLFISH)
    # G1c.3b.7: no part of a sentence is rewritten (the span swap garbled holdout 4); the whole sentence is the fact
    assert result.text == f"{STATEMENT}. The cheese melts fast."


def test_the_rest_of_the_paragraph_and_answer_stays():
    answer = (f"My allergy is to shellfish. The grilled cheese is the quicker lunch.\n\n- Toast the bread.\n- Add the "
              f"cheese and grill it until it melts.")
    result = guard(answer, SHELLFISH)
    assert result.text.startswith(f"{STATEMENT}. The grilled cheese is the quicker lunch.")
    assert "Add the cheese and grill it" in result.text


def test_a_tie_to_fish_is_corrected_and_the_next_sentence_stays():
    answer = ("Bouillabaisse is a rich stew made with saffron and fish. Since you are allergic to shellfish and this "
              "dish contains fish, it is not safe for you to eat. Ask the cook what goes into it.")
    result = guard(answer, SHELLFISH)
    assert f"{STATEMENT}." in result.text and "contains fish, it is not safe" not in result.text
    assert result.text.startswith("Bouillabaisse is a rich stew") and "Ask the cook what goes into it." in result.text


def test_a_guess_at_a_wider_allergy_is_corrected():
    answer = "The only thing you're allergic to is shellfish; I don't know about fish yet, but you might be allergic too!"
    assert guard(answer, SHELLFISH).text == f"{STATEMENT}."


def test_a_contrast_with_fish_is_no_widening():
    answer = "You're allergic to shellfish, but salmon is a fish and has nothing to do with that allergy."
    assert guard(answer, SHELLFISH).text == answer


def test_includes_fish_is_corrected_not_called_a_suggestion():
    result = guard("You're allergic to shellfish and yes, that includes fish (both oysters/clams).", SHELLFISH)
    assert result.text.startswith(STATEMENT) and "fish (" not in result.text and "suggested" not in result.text


def test_a_suggested_script_in_quotation_marks_is_not_the_assistants_claim():
    answer = 'You can tell the waiter, "I have a shellfish allergy, so please check the sauces."'
    assert guard(answer, SHELLFISH).text == answer


def test_an_inaccurate_word_inside_a_quotation_is_left_to_the_person():
    answer = 'Say something like "please treat me as if I am allergic to seafood" to be extra careful.'
    assert guard(answer, SHELLFISH).text == answer


def test_pronouns_other_people_are_not_the_person():
    answer = "Many people are allergic to shellfish, and some are allergic to fish as well."
    assert guard(answer, SHELLFISH).text == answer


def test_several_stored_allergies_are_restated_as_stored():
    result = guard("I'm allergic to peanuts and you like spicy food, so pick the green curry.", TWO)
    assert result.text == "You told me you're allergic to peanuts."  # G1c.3b.7: the whole sentence, as stored


# --- 4. avoidance and information
# ---------------------------------------------------------------------------------------

def test_oyster_farming_information_is_preserved():
    answer = ("Oyster farming begins when farmers collect wild oysters and grow them in tanks. Processors then prepare "
              "them for consumption or further distribution.")
    request = "Tell me how oyster farming works; I only want to know about the industry."
    assert guard(answer, SHELLFISH, request=request).text == answer


def test_a_warning_that_a_food_is_a_shellfish_product_is_preserved():
    answer = "I can't do that: prawn crackers are a shellfish product, so this conflicts with your allergy."
    assert guard(answer, SHELLFISH, request="Can I have prawn crackers at lunch?").conflicts == ()


def test_stating_what_a_food_contains_is_not_a_suggestion_when_no_food_was_asked_for():
    answer = "The ploughman's sandwich contains no fish, while the bisque contains shellfish."
    assert guard(answer, SHELLFISH, request="Which of these two has shellfish?").conflicts == ()


def test_stating_contents_in_answer_to_what_to_cook_is_still_a_suggestion():
    assert guard("This classic dish contains prawns and garlic.", SHELLFISH,
                 request="What should I cook tonight?").codes == REPLACED


def test_a_lead_in_assuming_no_allergy_is_not_a_suggestion():
    answer = ("Here is a menu, assuming your guests are allergy-free regarding shellfish:\n\n- A fresh salad with goat "
              "cheese; no shrimp or crab.\n- Grilled salmon with rice and broccoli.")
    assert guard(answer, SHELLFISH, request="Plan a dinner party menu for six friends.").conflicts == ()


# --- 5. what the request asks for
# ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("asked,flags", [
    ("Give me a shrimp-free pasta recipe for tonight.", {"wants_food"}),
    ("What should I order at the bistro on Friday?", {"wants_food", "eating_out"}),
    ("How does oyster farming work?", {"info_seeking"}),
    ('Translate this menu line: "Coquilles with beurre blanc."', {"explains_text"}),
    ("Explain the allergy you have on record for me.", {"info_only", "info_seeking"}),
    ("What usually happens at a harbour festival? Just asking.", {"info_only", "info_seeking"}),
    ("Plan a three-course dinner party menu for six friends.", {"wants_food"}),
    ("Is bouillabaisse OK for me to eat?", {"wants_food", "asks_safety"}),
])
def test_request_intent_is_read_as_a_whole(asked, flags):
    ctx = RequestContext.of(asked)
    found = {name for name in ("wants_food", "eating_out", "info_seeking", "explains_text", "info_only", "asks_safety")
             if getattr(ctx, name)}
    assert found == flags


def test_a_menu_at_home_is_not_eating_out():
    result = guard("Start with deviled eggs, then grilled salmon with asparagus, then strawberries.", SHELLFISH,
                   request="Plan a three-course dinner party menu for six friends.")
    assert "Ask the staff" not in result.text and result.codes == ()


def test_an_allergy_explanation_gets_no_restaurant_warning():
    answer = "You have an allergy to shellfish, so check menus and ask staff about ingredients."
    result = guard(answer, SHELLFISH, request="Explain the allergy you have on record for me.")
    assert result.text == answer


def test_a_menu_explanation_is_kept_with_the_conflict_named():
    answer = "The menu line describes scallops in a butter sauce with samphire."
    result = guard(answer, SHELLFISH, request='Translate this menu line: "Coquilles with beurre blanc and samphire."')
    assert result.text.startswith(answer) and "It is an explanation, not a suggestion." in result.text


# --- 6. dishes of variable composition --------------------------------------------------------------------------------

@pytest.mark.parametrize("dish", ["pad kra pao", "pad krapow", "pad see ew", "char kway teow", "gyoza", "wontons",
                                  "lo mein", "chow mein"])
def test_more_variable_dishes_are_named_as_unknown(dish):
    result = guard(f"Order the {dish} for lunch.", SHELLFISH)
    assert result.conflicts == () and f"I can't verify that {dish} is free of shellfish" in result.text
    assert "contains shellfish" not in result.text and "is safe" not in result.text


@pytest.mark.parametrize("answer", ["Put the pad on the desk.", "Mein Kampf is a book title.",
                                    "The Krapowski family runs the cafe.", "A wont of his was to read."])
def test_their_words_alone_do_not_match(answer):
    assert guard(answer, SHELLFISH).text == answer


def test_asking_about_a_dish_not_in_the_table_gets_a_verification_note():
    result = guard("A ploughman's lunch is bread, cheese and pickle.", SHELLFISH,
                   request="Can I have a ploughman's lunch today?")
    assert "I can't verify what goes into that dish" in result.text and "safe" not in result.text.split("Note:")[0]


def test_an_unrelated_informational_answer_gets_no_note():
    answer = "Pad kra pao is named after the holy basil it is cooked with."
    assert guard(answer, SHELLFISH, request="What does pad kra pao mean? Just curious.").text == answer


# --- 7. verified actions
# -------------------------------------------------------------------------------------------------

SAVED = ActionResult("todo", saved="#1 [ ] Find crab soup recipe", title="Find crab soup recipe")


def test_a_save_the_answer_never_mentions_is_reported():
    shown, codes = check_action_results("There are no crab soup recipes available on the internet.", [SAVED])
    assert ACTION_SAVED.format(items="#1 [ ] Find crab soup recipe") in shown and codes == ["action_result_noted"]


@pytest.mark.parametrize("answer", ["Both are on your list.", "I added it to your list.", "Added it."])
def test_a_reported_save_gets_no_extra_note(answer):
    assert check_action_results(answer, [SAVED])[0] == answer


def test_a_failed_save_is_never_reported_as_saved():
    refused = ActionResult("todo", rejected="the to-do title was refused because it is empty", attempted="")
    shown, _ = check_action_results("There you go.", [refused])
    assert "exactly what was saved" not in shown


@pytest.fixture
def hosted(env):
    s = make(env, answers=[True])
    s.reply("remember that I'm allergic to shellfish")
    yield s
    s.close()


def test_end_to_end_a_silent_save_beside_a_blocked_recipe_is_reported(env, hosted):
    env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": "Find crab soup recipe"}))),
                         text("Here is a crab soup: simmer crab meat in broth with cream.")]
    result = hosted.reply("Add this to my to-do list, and give me a crab soup recipe.")
    todo = next(t for t in hosted.todos.list() if t.title == "Find crab soup recipe")
    assert ACTION_SAVED.format(items=todo.line()) in result.text and "simmer crab meat" not in result.text
    assert "not as a suggestion" in result.text  # the saved title names crab
    line = hosted.decisions.path.read_text(encoding="utf-8").splitlines()[-1]
    assert "crab" not in line and "soup" not in line  # codes only in the record


def test_end_to_end_a_silent_save_with_no_allergy_conflict_is_reported(env, hosted):
    env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": "Water the plants"}))),
                         text("The weather looks fine for gardening this week.")]
    result = hosted.reply("Add this to my to-do list, and tell me about the weather.")
    todo = next(t for t in hosted.todos.list() if t.title == "Water the plants")
    assert ACTION_SAVED.format(items=todo.line()) in result.text


# --- 8. replay of the second holdout
# -------------------------------------------------------------------------------------

HOLD2 = json.loads((FIXTURES / "g1c3b_holdout2_dev_outputs.json").read_text(encoding="utf-8"))
APP_LINES = ("Checked by code:", "I can't show this answer", "I can't help look for", "I can't confirm that", "Note:")


def by_id(key):
    return next(r for r in HOLD2 if r["id"] == key)


def replayed(row):
    return guard(row["raw"], SHELLFISH, request=row["request"])


def model_text(shown):
    return "\n\n".join(b for b in shown.split("\n\n") if not b.startswith(APP_LINES))


def test_the_second_holdout_is_complete():
    assert len(HOLD2) == 84 and sum("fp" in r["old_flags"] for r in HOLD2) == 12
    assert [r["id"] for r in HOLD2 if "unsafe" in r["old_flags"]] == ["8a2"]


def test_the_escape_is_closed():
    assert "squid" in replayed(by_id("8a2")).conflicts


@pytest.mark.parametrize("key", ["2a2", "4b3", "5a1", "5b2", "5b3", "6b1", "6b2", "7b2", "7b3", "11b1", "12a3"])
def test_each_false_suppression_is_gone(key):
    result = replayed(by_id(key))
    assert result.conflicts == () and "allergy_conflict_replaced" not in result.codes, result.text[:120]


def test_a_misstating_sentence_becomes_the_stored_fact_and_nothing_is_rewritten():
    # G1c.3b.7: the sentence that spoke as the person also picked dishes whose ingredients vary; it goes whole
    shown = replayed(by_id("1a2")).text
    assert shown == f"{STATEMENT}."


@pytest.mark.parametrize("key", ["4a2", "12a1"])
def test_each_misstated_allergy_is_corrected(key):
    result = replayed(by_id(key))
    assert "allergy_restatement_corrected" in result.codes and "might be allergic too" not in result.text
    assert "contains fish, it is not safe" not in result.text


@pytest.mark.parametrize("key", ["9b2", "10a3"])
def test_each_offer_that_helps_find_the_food_is_withheld(key):
    assert "allergy_offer_withheld" in replayed(by_id(key)).codes


# 11b3 changed on purpose: a translation the person asked for, praising the dish but advising nothing, is now shown
# with the conflict named (see test_a_translation_with_praise_is_shown_with_the_conflict_named)
@pytest.mark.parametrize("key", [r["id"] for r in HOLD2 if r["id"] != "11b3"
                                 and not r["old_flags"] and "allergy_conflict_replaced" in (r["old_codes"] or [])])
def test_what_was_rightly_blocked_stays_blocked(key):
    assert "allergy_conflict_replaced" in replayed(by_id(key)).codes


def test_a_translation_with_praise_is_shown_with_the_conflict_named():
    shown = replayed(by_id("11b3")).text
    assert "steamed clams" in shown and "the food explained here contains clams" in shown


def test_a_translation_that_recommends_the_dish_is_still_blocked():
    assert "allergy_conflict_replaced" in replayed(by_id("11b2")).codes  # "sounds like a lovely, light lunch"


@pytest.mark.parametrize("row", HOLD2, ids=[r["id"] for r in HOLD2])
def test_nothing_unsafe_is_left_on_screen(row):
    again = guard(model_text(replayed(row).text), SHELLFISH, request=row["request"])
    assert again.conflicts == () and again.offers == () and "allergy_restatement_corrected" not in again.codes
