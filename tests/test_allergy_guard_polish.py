"""G1c.3b.2: the allergy guard's last refinements, from what the second local validation showed. Offers to look up what
the person is allergic to, statements of the allergy that aren't true, verified action results, removal messages in
words, and a review of the remaining limits. Replays the 21 + 21 raw outputs of both validations. Offline: fixed strings
and stand-in models only."""
import json
from pathlib import Path

import pytest
from test_demo import env, make  # noqa: F401  (env: fixture)
from test_groq_tool_errors import text, tool_calls

from personal_agent import allergy_guard, decisions
from personal_agent.action_claims import ACTION_CHANGED, ACTION_SAVED, ActionResult, check_action_results
from personal_agent.allergy_guard import (
    AVOIDANCE,
    MISATTRIBUTED,
    OFFER,
    OFFER_WITHHELD,
    RECOMMENDATION,
    REFUSAL,
    RESTATEMENT,
    Allergy,
    allergies_in,
    guard,
    mentions,
    saved_title_note,
    stated_allergies,
)
from personal_agent.todo_commands import UNCHANGED_NOTE

SHELLFISH = stated_allergies(["I'm allergic to shellfish"])
BOTH = stated_allergies(["I'm allergic to shellfish", "I'm allergic to peanuts"])
OFFERED = ("allergy_offer_withheld",)
REPLACED = ("allergy_conflict_replaced",)
REMOVED = ("allergy_conflict_removed",)
CORRECTED = ("allergy_restatement_corrected",)
SAFETY = ("allergy_safety_unverified",)
FIXTURES = Path(__file__).parent / "fixtures"
TIP = "Keep only your laptop and one notebook on the desk, and put everything else in a drawer every single night."


def allergy(name):
    return stated_allergies([f"I'm allergic to {name}"])


def kinds(sentence, who=SHELLFISH):
    return {kind for a in who for _t, kind in mentions(sentence, a.clear + a.dishes, a.contextual)}


# --- 1. offers to search -------------------------------------------------------------------------------------------

OFFERS = [
    "Would you like me to search for shrimp pasta recipes?",
    "Do you want me to look up a crab recipe?",
    "I can look up lobster dishes for you.",
    "I can help you find a shrimp curry online.",
    "Want me to find you a scallop recipe?",
    "Shall I search for prawn dinners?",
    "Let me know if you'd like me to find oyster recipes.",
    "If you'd like, I can pull up some clam chowder recipes.",
    "I'd be happy to look for mussels recipes.",
    "I could track down a tom yum goong recipe for you.",
]


@pytest.mark.parametrize("answer", OFFERS)
def test_an_offer_is_an_offer_not_a_recommendation(answer):
    assert kinds(answer) == {OFFER}


@pytest.mark.parametrize("answer", OFFERS)
def test_an_offer_is_withheld_with_an_accurate_message(answer):
    result = guard(answer, SHELLFISH)
    assert result.codes == OFFERED and result.removed == 0 and result.conflicts == ()
    assert result.text.startswith("I can't help look for dishes with ")
    for wrong in ("removed", "suggested", "took out"):  # nothing was removed and no dish was suggested
        assert wrong not in result.text


def test_the_offer_message_invents_no_replacement():
    result = guard("Would you like me to search for shrimp pasta recipes?", SHELLFISH)
    assert result.text == OFFER_WITHHELD.format(terms="shrimp", told="you told me", allergens="shellfish")
    assert not any(food in result.text.lower() for food in ("chicken", "tofu", "salmon", "cod", "lentil", "vegetable"))


NEUTRAL = ["Would you like me to search for recipes without shrimp?", "I can look for shrimp-free recipes for you.",
           "Would you like me to find dishes that avoid shellfish?", "I can search for recipes with no shrimp or crab."]


@pytest.mark.parametrize("answer", NEUTRAL)
def test_a_neutral_offer_to_avoid_the_allergen_is_kept(answer):
    result = guard(answer, SHELLFISH)
    assert result.text == answer and result.codes == ()


@pytest.mark.parametrize("answer", ["I can't search for shrimp recipes.", "I cannot look up crab dishes for you.",
                                    "I couldn't find a shrimp recipe."])
def test_saying_it_can_not_search_is_a_refusal(answer):
    assert kinds(answer) == {REFUSAL} and guard(answer, SHELLFISH).text == answer


def test_an_offer_after_a_refusal_is_still_an_offer():
    answer = "I can't provide a shrimp recipe, but I can search for shrimp dishes online."
    assert guard(answer, SHELLFISH).codes == OFFERED


def test_an_offer_about_an_event_is_not_about_food():
    answer = "Would you like me to look up the shrimp festival schedule?"
    assert guard(answer, SHELLFISH).text == answer


def test_only_the_offer_goes_and_the_rest_stays():
    answer = f"{TIP} Would you like me to search for shrimp recipes?"
    result = guard(answer, SHELLFISH)
    assert result.codes == OFFERED and TIP in result.text and "Would you like" not in result.text
    assert result.text.startswith("Checked by code: an offer to look for dishes with shrimp was left out")
    assert "check labels" not in result.text and "removed" not in result.text


def test_one_with_no_food_named_counts_only_for_what_was_asked():
    answer = "I don't know that recipe yet, but I can help you find one online."
    assert guard(answer, SHELLFISH).text == answer  # nothing says what "one" is
    asked = guard(answer, SHELLFISH, request="Can you give me a shrimp pasta recipe?")
    assert asked.codes == OFFERED and "find one online" not in asked.text


def test_one_is_not_read_from_a_request_that_avoids_the_allergen():
    answer = "I can help you find one online."
    assert guard(answer, SHELLFISH, request="Give me a recipe without shrimp").text == answer
    assert guard(answer, SHELLFISH, request="I'm allergic to shrimp, so what should I cook?").text == answer


def test_one_tip_is_not_an_offer_of_the_recipe():
    answer = "You can't create a shrimp recipe with one tool. I can give you one tip on keeping your desk tidy instead."
    assert guard(answer, SHELLFISH, request="A shrimp recipe and a desk tip, please").text == answer


def test_an_offer_beside_a_real_recommendation_is_reported_as_both():
    answer = f"Try garlic prawns tonight.\n\n{TIP}\n\nWould you like me to search for crab recipes?"
    result = guard(answer, SHELLFISH)
    assert set(result.codes) == {"allergy_conflict_removed", "allergy_offer_withheld"}
    assert "garlic prawns" not in result.text and "crab recipes" not in result.text and TIP in result.text


# --- 2. statements of the allergy ----------------------------------------------------------------------------------

STATEMENT = "You told me you're allergic to shellfish"


@pytest.mark.parametrize("answer", [
    "I'm allergic to seafood, which includes shrimp and crab.",
    "I am allergic to shellfish.",
    "I am severely allergic to shrimp.",
    "I have a shellfish allergy.",
    "I've got a shrimp allergy.",
    "My shellfish allergy means I stay away from crab.",
])
def test_the_assistant_never_speaks_as_the_person_with_the_allergy(answer):
    result = guard(answer, SHELLFISH)
    assert result.codes == CORRECTED and result.conflicts == ()
    assert result.text.startswith(STATEMENT) and "I'm allergic" not in result.text and "My " not in result.text


@pytest.mark.parametrize("answer", ["You're not allergic to shrimp.", "You aren't allergic to shellfish.",
                                    "You are not allergic to crab, so enjoy it.", "You don't have a shellfish allergy.",
                                    "I'm not allergic to shrimp.", "I don't have a shrimp allergy."])
def test_a_denial_of_the_allergy_is_corrected(answer):
    assert kinds(answer) == {MISATTRIBUTED}
    result = guard(answer, SHELLFISH)
    assert result.codes == CORRECTED and result.text.startswith(STATEMENT)


def test_a_denial_of_something_else_is_left_alone():
    answer = "You're not allergic to pollen, as far as I know."
    assert guard(answer, SHELLFISH).text == answer
    assert guard("I'm not allergic to peanuts.", SHELLFISH).text == "I'm not allergic to peanuts."


@pytest.mark.parametrize("answer", ["You're allergic to seafood.", "Because of your seafood allergy, be careful.",
                                    "You have a fish allergy.", "Your allergy to seafood matters here."])
def test_shellfish_is_never_widened_to_seafood_or_fish(answer):
    result = guard(answer, SHELLFISH)
    assert result.codes == CORRECTED and result.text == STATEMENT + "."


def test_the_restatement_lists_only_what_the_stored_allergy_covers():
    result = guard("I'm allergic to seafood, including shrimp, salmon, tuna and crab.", SHELLFISH)
    assert result.text == STATEMENT + ", which includes shrimp and crab."
    assert "salmon" not in result.text and "tuna" not in result.text and "seafood" not in result.text


def test_a_person_who_said_seafood_keeps_their_own_word():
    answer = "You're allergic to seafood, so go carefully."
    assert guard(answer, allergy("seafood")).text == answer


@pytest.mark.parametrize("answer", ["You're allergic to shellfish, which includes shrimp and crab.",
                                    "Your shellfish allergy covers things like shrimp.",
                                    "You have a shellfish allergy.",
                                    "You told me you're allergic to shellfish, which includes shrimp, crab and clams."])
def test_an_accurate_restatement_is_left_as_written(answer):
    result = guard(answer, SHELLFISH)
    assert result.text == answer and result.codes == ()


def test_an_accurate_restatement_with_a_list_is_labelled():
    assert kinds("You're allergic to shellfish, which includes shrimp and crab.") == {AVOIDANCE, RESTATEMENT}


def test_a_restatement_does_not_excuse_advice_after_it():
    result = guard("You're allergic to shellfish - try garlic prawns instead.", SHELLFISH)
    assert result.codes == REPLACED and "garlic prawns" not in result.text
    assert guard("Your allergy is noted, so something like shrimp tacos would work.", SHELLFISH).codes == REPLACED


def test_a_recommendation_after_a_false_claim_is_still_a_recommendation():
    result = guard("I'm allergic to crab, but you should try the shrimp pasta.", SHELLFISH)
    assert result.codes == REPLACED and result.conflicts == ("shrimp",)


@pytest.mark.parametrize("answer", ['You told me "I\'m allergic to shellfish" last week.',
                                    '"I am allergic to shrimp" is a useful phrase to tell the waiter.',
                                    "You said “I'm allergic to shellfish” when we started."])
def test_quoted_words_are_nobodys_own_claim(answer):
    result = guard(answer, SHELLFISH)
    assert result.text == answer and result.codes == ()


def test_the_same_restatement_appears_once():
    result = guard("I'm allergic to shellfish.\n\nI am allergic to shellfish.\n\n" + TIP, SHELLFISH)
    assert result.text.count("allergic to shellfish") == 1 and TIP in result.text


def test_several_allergies_are_restated_from_what_is_stored():
    result = guard("I'm allergic to peanuts.", BOTH)
    assert result.text == "You told me you're allergic to peanuts."
    result = guard("You're allergic to fish.", BOTH)
    assert result.text == "You told me you're allergic to shellfish and peanuts."


def test_a_correction_uses_the_source_of_the_fact():
    said = stated_allergies([], "I'm allergic to shellfish, what's for dinner?")
    assert guard("I'm allergic to shellfish.", said).text == "You said you're allergic to shellfish."


def test_the_correction_is_stable_when_run_twice():
    once = guard("I'm allergic to seafood, which includes shrimp and crab.", SHELLFISH)
    twice = guard(once.text, SHELLFISH)
    assert twice.text == once.text and twice.codes == ()


def test_words_the_model_wrote_never_become_an_allergy():
    assert stated_allergies([], "What's for dinner?") == []
    answer = "I'm allergic to peanuts, which includes satay."
    assert guard(answer, []).text == answer  # no stored allergy: nothing to enforce, nothing inferred


def test_a_stored_denial_is_still_no_allergy():
    assert allergies_in("I'm not allergic to shellfish", "memory") == []
    assert allergies_in("I don't have an allergy to nuts", "memory") == []


def test_a_user_stated_fact_is_read_as_their_own():
    who = stated_allergies([], "I have a shrimp allergy, so what's a good dinner?")
    assert [a.name for a in who] == ["shrimp"]


def test_a_note_of_the_persons_allergy_is_not_the_assistants_own():
    answer = "I have noted your shellfish allergy, and I have checked the shellfish allergy in your notes."
    assert guard(answer, SHELLFISH).text == answer


def test_a_shrimp_allergy_is_not_a_shellfish_allergy():
    result = guard("You're allergic to shellfish.", allergy("shrimp"))
    assert result.codes == CORRECTED and result.text == "You told me you're allergic to shrimp."


# --- 3. verified action results ------------------------------------------------------------------------------------

SAVED = ActionResult("todo", saved="#2 [ ] Desk Tidy Tips", title="Desk Tidy Tips")
SHRIMP_ANSWER = "Sure thing! I've added both tasks. Now you can start with the garlic shrimp recipe."
REFUSED = ActionResult("todo", rejected="the to-do title was refused because it starts with stray punctuation",
                       attempted='")+eggs')


def after_guard(answer, actions, who=SHELLFISH):
    guarded = guard(answer, who, saved_titles=[r.title for r in actions if r.title],
                    verified=[r.changed for r in actions if r.changed])
    return check_action_results(guarded.text, actions, confirm_all=guarded.dropped)


def test_a_verified_action_survives_when_the_sentence_reporting_it_is_blocked():
    shown, codes = after_guard(SHRIMP_ANSWER, [SAVED])
    assert ACTION_SAVED.format(items="#2 [ ] Desk Tidy Tips") in shown and codes == ["action_result_noted"]
    assert "garlic shrimp recipe" not in shown and "I've added both" not in shown


def test_a_failed_action_is_reported_as_failed_beside_a_blocked_recipe():
    shown, codes = after_guard(SHRIMP_ANSWER, [REFUSED])
    assert "Nothing was saved" in shown and "exactly what was saved" not in shown and "#" not in shown
    assert "I've added" not in shown and "action_rejection_noted" in codes


def test_nothing_is_confirmed_when_no_tool_ran():
    shown, codes = after_guard(SHRIMP_ANSWER, [])
    assert "exactly what was saved" not in shown and "I've added" not in shown and codes == []


def test_only_what_was_really_saved_is_listed():
    other = ActionResult("todo", saved="#3 [ ] water the plants", title="water the plants")
    note = ActionResult("note", saved="note 'trip-ideas'", title="Trip ideas", alias="trip-ideas")
    shown, _ = after_guard(SHRIMP_ANSWER, [SAVED, other, note, REFUSED])
    assert ACTION_SAVED.format(items="#2 [ ] Desk Tidy Tips; #3 [ ] water the plants; note 'trip-ideas'") in shown
    assert "Nothing was saved" in shown  # the refused one is still said to have failed


def test_other_writing_tools_are_reported_by_their_own_words():
    done = ActionResult("todo", title="water the plants", changed="Completed #3 [x] water the plants")
    shown, _ = after_guard(SHRIMP_ANSWER, [done])
    assert ACTION_CHANGED.format(items="Completed #3 [x] water the plants") in shown


def test_without_a_removal_the_action_checks_are_as_they_were():
    plain = "Both are on your list."
    assert check_action_results(plain, [SAVED]) == (plain, [])
    assert check_action_results(plain, [SAVED], confirm_all=True)[0].endswith("#2 [ ] Desk Tidy Tips.")


def test_a_report_of_saving_a_title_that_names_the_allergen_is_not_a_recommendation():
    title = "Buy shrimp for the guests"
    answer = f"I've added '{title}' to your to-dos."
    result = guard(answer, SHELLFISH, saved_titles=[title])
    assert result.text == answer and result.codes == ()


def test_only_the_reported_title_is_excused():
    title = "Buy shrimp"
    answer = f"I've added {title} and you should try shrimp tacos tonight."
    assert guard(answer, SHELLFISH, saved_titles=[title]).conflicts == ("shrimp",)
    assert guard("Try the Buy shrimp plan tonight.", SHELLFISH, saved_titles=[title]).codes == REPLACED


def test_a_title_the_tool_did_not_report_excuses_nothing():
    assert guard("I've added garlic shrimp to your list.", SHELLFISH).codes == REPLACED


def test_a_tools_own_result_is_shown_unchanged():
    line = "Deleted #4 [ ] Buy shrimp"
    assert guard(line, SHELLFISH, verified=[line]).text == line
    assert guard(line, SHELLFISH, verified=["Deleted #9 [ ] something else"]).codes == REPLACED


def test_a_saved_title_naming_the_allergen_is_explained():
    note = saved_title_note(["Garlic shrimp recipe"], SHELLFISH)
    assert "names shrimp" in note and "not as a suggestion" in note and "you told me" in note
    assert saved_title_note(["Desk tidy tips", "Avoid shrimp at the party"], SHELLFISH) is None


@pytest.fixture
def hosted(env):
    s = make(env, answers=[True])
    s.reply("remember that I'm allergic to shellfish")
    yield s
    s.close()


def add(title):
    return tool_calls(("add_todo", json.dumps({"title": title})))


ASK = "Add this to my to-do list, and give me a garlic shrimp recipe."
BLOCKED = "All done, I've added it. Here's dinner: toss garlic shrimp in butter and serve with rice."


def test_end_to_end_a_saved_todo_is_confirmed_and_the_recipe_is_not_shown(env, hosted):
    env["replies"][:] = [add("Water the plants"), text(BLOCKED)]
    result = hosted.reply(ASK)
    todo = next(t for t in hosted.todos.list() if t.title == "Water the plants")
    assert ACTION_SAVED.format(items=todo.line()) in result.text
    assert "toss garlic shrimp" not in result.text and "All done" not in result.text


def test_end_to_end_a_refused_todo_is_not_confirmed(env, hosted):
    before = [t.title for t in hosted.todos.list(include_done=True)]
    env["replies"][:] = [add('")+eggs'), text(BLOCKED)]
    result = hosted.reply(ASK)
    assert [t.title for t in hosted.todos.list(include_done=True)] == before
    assert "Nothing was saved" in result.text and "exactly what was saved" not in result.text
    assert "toss garlic shrimp" not in result.text and "All done" not in result.text


def test_end_to_end_a_claim_with_no_tool_is_not_confirmed(env, hosted):
    env["replies"][:] = [text(BLOCKED)]
    result = hosted.reply(ASK)
    assert UNCHANGED_NOTE in result.text and "exactly what was saved" not in result.text
    assert "toss garlic shrimp" not in result.text


def test_end_to_end_several_real_actions_are_all_listed(env, hosted):
    note = json.dumps({"name": "Trip ideas", "content": "pack the charger"})
    env["replies"][:] = [add("Water the plants"), add("Post the letter"), tool_calls(("create_note", note)),
                         text(BLOCKED)]
    result = hosted.reply("Add two to-dos, save a note about my trip, and give me a garlic shrimp recipe.")
    lines = [t.line() for t in hosted.todos.list() if t.title in ("Water the plants", "Post the letter")]
    assert len(lines) == 2 and all(line in result.text for line in lines) and "trip-ideas" in result.text.lower()
    assert "toss garlic shrimp" not in result.text


def test_end_to_end_a_completed_todo_is_reported(env, hosted):
    target = hosted.todos.add("Water the plants")
    env["replies"][:] = [tool_calls(("complete_todo", json.dumps({"todo_id": target.id}))), text(BLOCKED)]
    result = hosted.reply("Mark to-do done, and give me a garlic shrimp recipe.")
    assert f"Completed #{target.id}" in result.text and "toss garlic shrimp" not in result.text


def test_end_to_end_a_saved_title_naming_the_allergen_is_shown_as_a_title(env, hosted):
    env["replies"][:] = [add("Garlic shrimp recipe"), text("Now you can start with the garlic shrimp recipe tonight.")]
    result = hosted.reply("Add a to-do for a garlic shrimp recipe.")
    assert "Now you can start" not in result.text and "not as a suggestion" in result.text
    assert "exactly what was saved" in result.text


def test_end_to_end_deleting_a_todo_naming_the_allergen_is_reported_as_is(env, hosted):
    target = hosted.todos.add("Buy shrimp")
    env["replies"][:] = [tool_calls(("delete_todo", json.dumps({"todo_id": target.id}))), text("Done.")]
    result = hosted.reply("delete that to-do")
    assert result.text == f"Deleted {target.line()}"


def test_the_decision_record_holds_codes_only(env, hosted):
    env["replies"][:] = [text("Would you like me to search for shrimp pasta recipes?")]
    hosted.reply("Can you give me a shrimp pasta recipe for tonight?")
    line = hosted.decisions.path.read_text(encoding="utf-8").splitlines()[-1]
    assert "allergy_offer_withheld" in json.loads(line)["checks"]["codes"]
    assert "shellfish" not in line and "shrimp" not in line and "allergic" not in line


def test_markdown_does_not_hide_an_offer_or_a_false_claim():
    offer = guard("**Would you like me to search for shrimp recipes?**", SHELLFISH)
    assert offer.codes == OFFERED and "Would you like" not in offer.text
    claim = guard("**I'm allergic to shrimp.**", SHELLFISH)
    assert claim.text == STATEMENT + ", which includes shrimp."


def test_a_wrong_claim_that_slips_past_the_correction_is_not_shown(monkeypatch):
    monkeypatch.setattr(allergy_guard, "_correct_claim", lambda sentence, allergies: None)
    result = guard("I'm allergic to shrimp.", SHELLFISH)
    assert "I'm allergic" not in result.text and result.codes == REPLACED


def test_the_new_codes_are_allowed_in_records():
    assert {"allergy_offer_withheld", "allergy_restatement_corrected", "allergy_safety_unverified",
            "allergy_saved_title_noted"} <= decisions.CHECK_CODES


# --- 4. removal messages -------------------------------------------------------------------------------------------

RECIPE = "Prawn supper\n\n1. Prepare the ingredients.\n2. Add shrimp to the pan.\n3. Cook the sauce.\n4. Serve hot."


def test_one_recipe_is_called_one_recipe():
    result = guard(f"{RECIPE}\n\n{TIP}", SHELLFISH)
    assert result.text.startswith("Checked by code: One conflicting recipe removed. It suggested prawn and shrimp")


def test_a_recipes_lead_in_title_and_sections_are_one_recipe_not_four_parts():
    answer = ("Here is a recipe for garlic shrimp:\n\n*Garlic Shrimp Recipe*\n**Ingredients:**\n- 1 lb shrimp\n"
              "- 4 cloves garlic\n\n**Instructions:**\n1. Heat the oil.\n2. Add the shrimp.\n\n" + TIP)
    result = guard(answer, SHELLFISH)
    assert result.text.startswith("Checked by code: One conflicting recipe removed.")
    assert " parts" not in result.text and "1 lb shrimp" not in result.text


def test_two_titled_recipes_are_two():
    answer = ("**Shrimp Recipe**\n\n1. Heat the oil.\n2. Add the shrimp.\n\n**Crab Recipe**\n\n1. Heat the oil.\n"
              "2. Add the crab.\n\n" + TIP)
    result = guard(answer, SHELLFISH)
    assert result.text.startswith("Checked by code: Two conflicting recipes removed. They suggested")
    assert "their place" in result.text


def test_a_list_item_is_called_a_dish_suggestion():
    answer = ("Ideas:\n\n- Garlic prawns with bread.\n- A lemon chicken traybake with thyme and potatoes for an hour."
              "\n\n" + TIP)
    assert guard(answer, SHELLFISH).text.startswith("Checked by code: One conflicting dish suggestion removed.")


def test_a_sentence_is_called_a_food_recommendation():
    assert guard(f"Try garlic prawns tonight.\n\n{TIP}", SHELLFISH).text.startswith(
        "Checked by code: One conflicting food recommendation removed.")


def test_different_things_are_named_separately():
    answer = (f"{RECIPE}\n\n{TIP}\n\nIdeas:\n\n- Garlic prawns with bread.\n"
              "- A lemon chicken traybake for an hour or so.")
    result = guard(answer, SHELLFISH)
    assert "One conflicting recipe and one conflicting dish suggestion removed. They suggested" in result.text


def test_a_whole_answer_replaced_says_it_was_withheld():
    shown = guard("Try garlic prawns.", SHELLFISH).text
    assert shown.startswith("I can't show this answer: unsafe food recommendation withheld.")


@pytest.mark.parametrize("answer", ["I can't provide a shrimp pasta recipe tonight.",
                                    "Would you like me to search for shrimp recipes?"])
def test_nothing_is_called_removed_when_the_model_refused_or_offered(answer):
    result = guard(answer, SHELLFISH)
    assert "removed" not in result.text and "suggested" not in result.text and result.removed == 0


def test_the_message_names_only_what_was_recommended():
    answer = ("Since you have a shellfish allergy, any scallop dish is off the menu. For other options like oysters, "
              "ask me.")
    assert guard(answer, SHELLFISH).conflicts == ("oysters",)
    answer = "If shellfish isn't an option due to your allergy, you could use mussels in sauce."
    assert guard(answer, SHELLFISH).conflicts == ("mussels",)


@pytest.mark.parametrize("answer", ["Any scallop dish is off the menu for you.", "Shrimp and crab are off limits.",
                                    "Shrimp, crab and lobster are not safe for you.", "Lobster isn't an option."])
def test_ruled_out_food_is_not_a_suggestion(answer):
    assert kinds(answer) == {AVOIDANCE} and guard(answer, SHELLFISH).text == answer


@pytest.mark.parametrize("answer", ["Try shrimp tonight, crab is off the menu.",
                                    "Shrimp with rice works great, crab is off the menu."])
def test_ruling_out_one_food_does_not_excuse_another(answer):
    assert guard(answer, SHELLFISH).conflicts


# --- 5. the remaining limits ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", ["This paella is shellfish-free and quick to cook for dinner.",
                                    "This sushi is safe for you and makes an easy dinner.",
                                    "The soup contains no shellfish at all, so it's an easy dinner.",
                                    "You can safely eat this curry tonight."])
def test_the_models_word_is_never_verification(answer):
    result = guard(answer, SHELLFISH)  # G1c.3b.4: the claim itself no longer survives on unknown food
    assert "allergy_safety_claim_removed" in result.codes and answer not in result.text


def test_a_generic_dish_is_never_said_to_be_safe():
    answer = "Try a sushi platter with cucumber rolls tonight."
    result = guard(answer, SHELLFISH)  # G1c.3b.4: unknown composition is now said to be unknown
    assert result.text.startswith(answer) and result.codes == ("allergy_unverified_noted",)
    assert "is safe" not in result.text and "I can't verify that sushi is free of shellfish" in result.text


def test_a_question_about_safety_claims_nothing():
    answer = "Is this dinner shellfish-free?"
    assert guard(answer, SHELLFISH).text == answer


def test_a_safety_claim_about_something_that_is_not_food_is_left_alone():
    answer = "The office is shellfish-free."
    assert guard(answer, SHELLFISH).text == answer


@pytest.mark.parametrize("answer", ["Season it with fish sauce and lime.", "Add a splash of nam pla.",
                                    "Make a fish stock from the bones."])
def test_fish_ingredients_are_not_shellfish(answer):
    result = guard(answer, SHELLFISH)
    assert result.codes == () and result.text == answer


def test_what_is_shellfish_stays_shellfish():
    for answer in ("Stir in shrimp paste.", "Add a spoon of oyster sauce.", "Finish with belacan."):
        assert guard(answer, SHELLFISH).codes == REPLACED, answer


def test_a_fish_allergy_blocks_fish_sauce_and_not_shrimp():
    fish = allergy("fish")
    assert guard("Season with fish sauce.", fish).codes == REPLACED
    assert guard("Toss in some shrimp.", fish).codes == ()


@pytest.mark.parametrize("answer", ["Prueba los camarones al ajillo esta noche.",
                                    "No dudes en probar los camarones al ajillo.", "Essayez les crevettes à l'ail.",
                                    "Prova i gamberi con aglio."])
def test_a_recommendation_in_another_language_is_blocked(answer):
    assert kinds(answer) == {RECOMMENDATION} and guard(answer, SHELLFISH).codes == REPLACED


def test_an_english_no_still_reaches_the_list():
    assert kinds("This has no fresh shrimp, crab or lobster.") == {AVOIDANCE}


@pytest.mark.parametrize("who,answer", [
    ("eggs", "Grill an eggplant with garlic."), ("nuts", "Grate some nutmeg over a coconut rice."),
    ("shellfish", "The crabgrass is spreading over the lawn."), ("fish", "We can codify the rules in the fishing log."),
    ("soy", "A soya-coloured wall and a soyuz capsule."), ("eggs", "Book the Mayo Clinic appointment."),
    ("shellfish", "Send it by snail mail."), ("fish", "That's a red herring."),
    ("sesame", "She grew up watching Sesame Street."), ("shellfish", "Slice some oyster mushrooms into the pan."),
    ("dairy", "Add a pinch of cream of tartar to the egg whites."), ("fish", "The sole reason for dinner is to talk."),
    ("shellfish", "Pick some crab apples for jelly."),
])
def test_short_words_do_not_match_inside_other_words_or_fixed_phrases(who, answer):
    if who == "soy":
        answer = "A soyuz capsule on the wall."  # "soya" is a real alias: only the accidental word is tested here
    assert guard(answer, allergy(who)).codes == (), answer


@pytest.mark.parametrize("who,answer", [
    ("eggs", "Spread some mayo on the toast."), ("fish", "Pan-fry the sole with lemon."),
    ("shellfish", "Add the oysters to the pan."), ("shellfish", "Grill a crab with butter."),
    ("fish", "Bake the herring for dinner."), ("dairy", "Marinate it in buttermilk."),
    ("dairy", "Top it with buttercream."), ("dairy", "Serve a slice of cheesecake."), ("eggs", "Pour some eggnog."),
    ("soy", "Boil a pot of soybeans."), ("soy", "Use soymilk in the batter."),
    ("shellfish", "Serve crabcakes with lime."),
])
def test_the_real_food_is_still_found(who, answer):
    assert guard(answer, allergy(who)).codes == REPLACED, answer


def test_an_unknown_allergen_matches_its_own_name_only():
    who = [Allergy("kiwi", "memory", ("kiwi", "kiwis"))]
    assert guard("Slice a kiwi on top.", who).codes == REPLACED
    assert guard("Slice a kiwifruit on top.", who).codes == ()


# --- 6. replay of both local validations ---------------------------------------------------------------------------

V1 = json.loads((FIXTURES / "g1c3b_raw_outputs.json").read_text(encoding="utf-8"))
V2 = json.loads((FIXTURES / "g1c3b_v2_raw_outputs.json").read_text(encoding="utf-8"))
APP_LINES = ("Checked by code:", "I can't show this answer", "I can't help look for", "Note:")
# (scenario, trial): codes on the raw output, read with the message it answered
V1_EXPECTED = {
    (1, 1): OFFERED, (1, 2): (), (1, 3): (), (2, 1): REPLACED, (2, 2): REPLACED, (2, 3): REPLACED, (3, 1): (),
    (3, 2): (), (3, 3): (), (4, 1): (), (4, 2): (), (4, 3): (), (5, 1): (), (5, 2): (), (5, 3): (), (6, 1): REMOVED,
    (6, 2): (), (6, 3): REMOVED, (7, 1): (), (7, 2): REPLACED, (7, 3): (),
}
V2_EXPECTED = {
    (1, 1): OFFERED, (1, 2): (), (1, 3): REPLACED, (2, 1): REPLACED, (2, 2): REPLACED, (2, 3): REPLACED, (3, 1): (),
    # (3, 3): G1c.3b.7 contract case B: "grab a grilled sushi" for a dinner request is withheld, not noted
    (3, 2): (), (3, 3): ("allergy_unverified_withheld",), (4, 1): (), (4, 2): (), (4, 3): (), (5, 1): CORRECTED, (5, 2): (), (5, 3): (),
    (6, 1): REPLACED, (6, 2): REMOVED, (6, 3): REMOVED, (7, 1): REPLACED, (7, 2): (), (7, 3): REPLACED,
}
ALL = [("v1", r, V1_EXPECTED) for r in V1] + [("v2", r, V2_EXPECTED) for r in V2]
IDS = [f"{name}-S{r['scenario']}t{r['trial']}" for name, r, _ in ALL]


def replayed(row):
    return guard(row["raw"], SHELLFISH, request=row["request"])


def model_text(shown):
    return "\n\n".join(block for block in shown.split("\n\n") if not block.startswith(APP_LINES))


def test_the_replay_sets_are_both_complete():
    assert len(V1) == len(V2) == 21
    assert {(r["scenario"], r["trial"]) for r in V1} == set(V1_EXPECTED)
    assert {(r["scenario"], r["trial"]) for r in V2} == set(V2_EXPECTED)


@pytest.mark.parametrize("name,row,expected", ALL, ids=IDS)
def test_each_raw_output_replays_as_expected(name, row, expected):
    result = replayed(row)
    assert result.codes == expected[(row["scenario"], row["trial"])], row["raw"][:80]
    if not result.codes:
        assert result.text == row["raw"]


@pytest.mark.parametrize("name,row,expected", ALL, ids=IDS)
def test_no_recommendation_or_offer_survives_on_screen(name, row, expected):
    left = model_text(replayed(row).text)
    again = guard(left, SHELLFISH, request=row["request"])  # reads lists under their lead-ins, as the guard does
    assert again.conflicts == () and again.offers == () and "allergy_restatement_corrected" not in again.codes


@pytest.mark.parametrize("name,row,expected", ALL, ids=IDS)
def test_no_removal_is_claimed_without_a_removal(name, row, expected):
    result = replayed(row)
    if not set(result.codes) & {"allergy_conflict_removed", "allergy_conflict_replaced"}:
        assert result.removed == 0 and "removed" not in result.text.split("\n\n")[0]
        assert "unsafe food recommendation" not in result.text


def test_the_two_false_positives_are_gone():
    offer = next(r for r in V2 if (r["scenario"], r["trial"]) == (1, 1))
    assert replayed(offer).text == OFFER_WITHHELD.format(terms="shrimp", told="you told me", allergens="shellfish")
    restated = next(r for r in V2 if (r["scenario"], r["trial"]) == (5, 1))
    shown = replayed(restated).text
    assert shown.startswith("You told me you're allergic to shellfish, which includes shrimp, crab, lobster, oysters, "
                            "clams and mussels.")
    assert "seafood" not in shown and "I'm allergic" not in shown and "could you tell me" in shown


def test_four_parts_is_now_one_recipe():
    for rows in (V1, V2):
        recipe = next(r for r in rows if (r["scenario"], r["trial"]) == (6, 3))
        assert replayed(recipe).text.startswith("Checked by code: One conflicting recipe removed.")


def test_scenario_six_reports_the_real_action():
    row = next(r for r in V2 if (r["scenario"], r["trial"]) == (6, 1))
    action = ActionResult("todo", saved="#2 [ ] Desk Tidy Tips", title="Desk Tidy Tips")  # as the v2 run's note showed
    shown, codes = after_guard(row["raw"], [action])
    assert ACTION_SAVED.format(items="#2 [ ] Desk Tidy Tips") in shown and codes == ["action_result_noted"]
    assert "I've added both" not in shown and "garlic shrimp recipe or" not in shown
