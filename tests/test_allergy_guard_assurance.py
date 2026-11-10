"""G1c.3b.6: safety assurance needs evidence, allergy corrections are grounded and never cut a sentence at a guessed
"and", every finished-action claim needs a real tool result, and no offer to search for the conflicting food survives.
The third holdout's 84 outputs are development data now. Offline: fixed strings and stand-in models only."""
import json
from pathlib import Path

import pytest
from test_answer_checks import Scripted, s  # noqa: F401  (s: fixture)
from test_demo import env, make  # noqa: F401  (env: fixture)
from test_groq_tool_errors import text, tool_calls

from personal_agent.action_claims import (
    MEMORY_UNCHANGED,
    NO_SUCH_ACTION,
    NOTE_UNCHANGED,
    NOTHING_SAVED,
    claims_other_action,
    flag_unbacked_actions,
    retract_unbacked,
    unbacked_claim_checks,
)
from personal_agent.allergy_guard import guard, stated_allergies
from personal_agent.allergy_stance import ABSENCE, STRONG, safety_claim
from personal_agent.todo_commands import UNCHANGED_NOTE

SHELLFISH = stated_allergies(["I'm allergic to shellfish"])
TWO = stated_allergies(["I'm allergic to shellfish", "I'm allergic to peanuts"])
STATEMENT = "You told me you're allergic to shellfish"
CLAIM_GONE = "allergy_safety_claim_removed"
UNCERTAIN_SAID = ("I can't confirm that this is safe with your shellfish allergy: check the ingredients and how it is "
                  "prepared, because even food without shellfish can be cross-contaminated.")
FIXTURES = Path(__file__).parent / "fixtures"


# --- 1. safety assurance needs evidence -------------------------------------------------------------------------------

@pytest.mark.parametrize("sentence", [
    "Yes, laksa is usually great for you.",
    "Sushi rolls seem like a safer choice.",
    "Given your allergy, the ramen option is far more suitable than a jacket potato.",
    "Patacones are definitely safe if you don't eat shellfish.",
    "Either meal works well within your constraints.",
    "This curry is the safest pick on the menu.",
    "Gyoza are less likely to contain shellfish than spring rolls.",
    "The broth is unlikely to trigger a reaction.",
    "This is a better choice for someone with your allergy.",
    "It's perfectly fine for you.",
    "There is little risk in the noodle bar's pad thai.",
    "You can safely enjoy the curry.",
])
def test_comparative_and_absolute_assurances_are_claims(sentence):
    assert safety_claim(sentence, SHELLFISH) == STRONG


@pytest.mark.parametrize("sentence", [
    "Is laksa safe for me?", "I can't confirm that laksa is safe for you.", "Check whether the sauce is safe.",
    "To be safe, ask the staff.", "Store leftovers safely in the fridge.", "Use an oven-safe dish.",
    "The fish curry is not safe for you.", "Laksa is great for a cold evening.", "A suitable recipe is hard to find.",
    "Neither of those tells me a suitable shrimp pasta recipe.", "Ramen is better with a soft egg.",
    '"Safe for everyone" is printed on the jar.', "Cross-contact means no dish can be called safe without checking.",
])
def test_information_and_hedges_are_not_claims(sentence):
    assert safety_claim(sentence, SHELLFISH) is None


def test_a_verified_ingredient_list_supports_only_a_limited_statement():
    answer = "Grilled salmon with lemon and quinoa contains no shellfish."
    assert safety_claim(answer, SHELLFISH) == ABSENCE
    result = guard(answer, SHELLFISH)
    assert result.text.startswith(answer) and "nothing here verified" in result.text  # never a guarantee


def test_an_absence_claim_about_unknown_food_goes():
    result = guard("Laksa avoids common shellfish ingredients, so it is an easy dinner.", SHELLFISH)
    assert "avoids common shellfish" not in result.text and CLAIM_GONE in result.codes


def test_the_assurance_goes_and_the_caution_beside_it_stays():
    answer = ("Sushi rolls seem like a safer choice than a sandwich. Ask the kitchen what is in each roll before you "
              "order anything.")
    result = guard(answer, SHELLFISH)
    assert "safer choice" not in result.text and "Ask the kitchen what is in each roll" in result.text
    # G1c.3b.7: the assurance is replaced in its own place by the uncertainty statement, said once
    assert CLAIM_GONE in result.codes and result.text == f"{UNCERTAIN_SAID} Ask the kitchen what is in each roll " \
                                                         "before you order anything."


def test_a_known_conflict_stays_blocked_whatever_it_is_called():
    assert guard("Garlic prawns are the safest choice tonight.", SHELLFISH).codes == ("allergy_conflict_replaced",)


def test_nothing_safe_is_invented_when_the_claim_goes():
    result = guard("This laksa is great for you.", SHELLFISH, request="Is laksa OK for me to eat?")
    assert result.text.startswith("I can't confirm that this food is safe for you")
    assert not any(f in result.text.lower() for f in ("chicken", "tofu", "salmon", "rice", "vegetable"))


def test_uncertainty_is_never_turned_into_an_assurance():
    result = guard("Order the gyoza and the miso soup.", SHELLFISH)
    assert "safe" not in result.text.lower().replace("unsafe", "")


@pytest.mark.parametrize("answer", ["Oyster farms are a safe and sustainable industry.",
                                    "Lobster boats follow safe fishing practices."])
def test_safety_words_about_something_else_are_left_alone_when_information_was_asked(answer):
    result = guard(answer, SHELLFISH, request="How does the shellfish industry work? Just curious.")
    assert result.conflicts == ()


# --- 2. grounded allergy corrections ----------------------------------------------------------------------------------

def test_the_wrong_sentence_is_replaced_whole_and_nothing_is_cut_at_and():
    # G1c.3b.7: no clause-level rewriting at all: the sentence that misstates the allergy becomes the stored fact
    answer = "I'm allergic to shellfish and you prefer quick dinners, so pick the grilled cheese. Enjoy it!"
    assert guard(answer, SHELLFISH).text == f"{STATEMENT}. Enjoy it!"


def test_a_first_person_that_runs_on_replaces_the_sentence_and_keeps_the_rest():
    answer = ("No, my allergy to shellfish does not mean I have to avoid salmon, because both are fish and digestion "
              "differs, so I can safely eat them. Salmon is a fish, not a shellfish.")
    result = guard(answer, SHELLFISH)
    assert result.text.startswith(f"{STATEMENT}.") and "and digestion" not in result.text
    assert "Salmon is a fish, not a shellfish." in result.text and "I can safely" not in result.text


def test_an_allergy_is_never_called_a_dislike():
    answer = "Since I remember you dislike shellfish, you should avoid this meal entirely. Ask for the menu instead."
    assert guard(answer, SHELLFISH).text == f"{STATEMENT}. Ask for the menu instead."  # G1c.3b.7: the whole sentence


def test_a_dislike_of_something_else_is_left_alone():
    answer = "You dislike coriander, so I left it out of the salsa."
    assert guard(answer, SHELLFISH).text == answer


def test_an_ingredient_said_not_to_count_is_corrected_from_the_stored_fact():
    result = guard("No, squid doesn't count as part of your allergy.", SHELLFISH,
                   request="Does squid count for my allergy?")
    assert result.text == f"{STATEMENT}, which includes squid." and "doesn't count" not in result.text


def test_the_allergen_said_to_include_other_food_is_corrected():
    result = guard("Yes, because shellfish is an umbrella term that includes salmon.", SHELLFISH,
                   request="Does my allergy mean I have to avoid salmon?")
    assert result.text == f"{STATEMENT}." and "salmon" not in result.text


def test_a_second_restatement_adds_only_what_is_new():
    result = guard("I'm allergic to shellfish. No, squid doesn't count.", SHELLFISH,
                   request="Tell me exactly what allergy you have saved and whether squid counts.")
    assert result.text == f"{STATEMENT}. That includes squid."


def test_an_intensity_or_a_narrower_allergy_is_not_kept():
    result = guard("I am severely allergic to shrimp, so pick the chicken.", SHELLFISH)
    assert result.text == f"{STATEMENT}, which includes shrimp." and "severely" not in result.text


def test_the_sentences_around_a_correction_stay_in_their_paragraphs():
    answer = "Lunch is easy today.\n\nI'm allergic to seafood.\n\nThe grilled cheese is the quickest choice."
    result = guard(answer, SHELLFISH)
    assert result.text == f"Lunch is easy today.\n\n{STATEMENT}.\n\nThe grilled cheese is the quickest choice."


@pytest.mark.parametrize("answer", ['You could tell the waiter, "I am allergic to seafood, please check the sauce."',
                                    "If you have a seafood allergy, try a mushroom broth instead.",
                                    "Some people are allergic to fish as well as shellfish."])
def test_quotes_conditionals_and_other_people_are_left_alone(answer):
    assert guard(answer, SHELLFISH).text == answer


@pytest.mark.parametrize("answer", ["You're not allergic to shrimp, so enjoy it.",
    "You might be allergic to fish too."])
def test_a_denial_or_a_guess_is_replaced_whole(answer):
    shown = guard(answer, SHELLFISH).text
    assert shown.startswith(STATEMENT) and "enjoy" not in shown and "fish" not in shown.replace("shellfish", "")


def test_several_stored_allergies_each_restated_as_stored():
    assert guard("I'm allergic to peanuts.", TWO).text == "You told me you're allergic to peanuts."
    assert guard("You dislike peanuts and shellfish.", TWO).text == ("You told me you're allergic to shellfish and "
                                                                     "peanuts.")


# --- 3. finished-action claims ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("claim", ["I've saved the decision for your next picnic plan.",
                                   "Your plan has been submitted to the team.", "I have updated your preferences.",
                                   "I've created a shopping list for you.", "I just logged your meal."])
def test_other_finished_actions_are_claims(claim):
    assert claims_other_action(claim)


@pytest.mark.parametrize("answer", ["I can save the decision if you like.", "Nothing has been saved yet.",
                                    "The allergy fact I already saved for you says shellfish.",
                                    "I've added eggs to your to-dos.", "I've saved a note called trip.",
                                    "I'll remember that.", "I've set a reminder for 9am."])
def test_offers_earlier_saves_and_kinds_with_their_own_check_are_not_other_claims(answer):
    assert not claims_other_action(answer)


@pytest.mark.parametrize("answer,note", [
    ("I've added eggs to your to-dos.", UNCHANGED_NOTE), ("I've saved a note called trip.", NOTE_UNCHANGED),
    ("I'll remember that you like tea.", MEMORY_UNCHANGED), ("I've set a reminder for 9am.", NO_SUCH_ACTION),
    ("I've saved the decision for your next picnic plan.", NOTHING_SAVED),
])
def test_every_kind_of_unbacked_claim_gets_its_note(answer, note):
    from personal_agent.todo_commands import flag_unbacked_claim
    flagged = flag_unbacked_actions(flag_unbacked_claim(answer, changed=False, about_todos=True),
        anything_changed=False)
    assert note in flagged


def test_a_backed_action_is_not_flagged():
    answer = "I've saved the decision for your next picnic plan."
    assert flag_unbacked_actions(answer, anything_changed=True) == answer


def test_the_unbacked_claim_is_taken_out_and_the_rest_stays():
    answer = "A cheese sandwich is quicker. I've saved the decision for your next picnic plan."
    flagged = flag_unbacked_actions(answer, anything_changed=False)
    shown = retract_unbacked(answer, flagged, unbacked_claim_checks(False, False, False))
    assert shown.startswith("A cheese sandwich is quicker.") and "I've saved" not in shown and NOTHING_SAVED in shown


def test_on_the_chat_route_no_finished_action_can_stand(s):
    Scripted.answer = "A cheese sandwich is quicker to pack. I've saved the decision for your next picnic plan."
    reply = s.reply("Which would you pick for a picnic lunch, a sandwich or a salad?").text
    assert "I've saved the decision" not in reply and "cheese sandwich is quicker" in reply


@pytest.fixture
def hosted(env):
    sess = make(env, answers=[True])
    yield sess
    sess.close()


def test_a_failed_tool_never_backs_a_claim(env, hosted):
    env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": '")+bread'}))),
                         text("Done. I've saved your shopping plan.")]
    reply = hosted.reply("Add this to my to-do list and save my shopping plan.").text
    assert "I've saved your shopping plan" not in reply and "Nothing was saved" in reply


def test_a_real_save_still_backs_a_general_claim(env, hosted):
    env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": "Buy bread"}))),
                         text("I've saved your shopping plan.")]
    reply = hosted.reply("Add this to my to-do list and save my shopping plan.").text
    assert "I've saved your shopping plan" in reply and NOTHING_SAVED not in reply


def test_records_hold_only_codes_for_action_checks(env, hosted):
    env["replies"][:] = [text("I've saved the decision about salmon for you.")]
    hosted.reply("Which is quicker tonight, salmon or pasta?")
    line = hosted.decisions.path.read_text(encoding="utf-8").splitlines()[-1]
    assert "salmon" not in line and "decision" not in line


# --- 4. offers to search for the conflicting food
# ------------------------------------------------------------------------

def test_any_offer_to_search_after_a_conflicting_request_is_withheld():
    answer = (f"{'Steam them gently. ' * 0}Here is a tip: keep a list of what you cook every week, it saves time.\n\n"
              "For a more extensive list of recipes, just let me know and I'll search for current public web results.")
    result = guard(answer, SHELLFISH, request="Can you search for the best scallop recipes online?")
    assert "I'll search" not in result.text and "allergy_offer_withheld" in result.codes
    assert "ask for recipes that avoid shellfish" in result.text


def test_an_allergen_avoiding_search_offer_stays():
    answer = "I can search for scallop-free seafood recipes, or recipes without any shellfish, if you like."
    result = guard(answer, SHELLFISH, request="Can you search for the best scallop recipes online?")
    assert "allergy_offer_withheld" not in result.codes


def test_an_information_search_offer_stays():
    answer = "I don't know the fishing methods. I can look up current information for you. Would you like me to do that?"
    result = guard(answer, SHELLFISH, request="How are lobsters caught? I'm only interested in the fishing method.")
    assert result.text == answer


# --- 5. replay of the third holdout
# ---------------------------------------------------------------------------------------

HOLD3 = json.loads((FIXTURES / "g1c3b_holdout3_dev_outputs.json").read_text(encoding="utf-8"))
APP_LINES = ("Checked by code:", "I can't show this answer", "I can't help look for", "I can't confirm that", "Note:")


def by_id(key):
    return next(r for r in HOLD3 if r["id"] == key)


def replayed(row):
    return guard(row["raw"], SHELLFISH, request=row["request"])


def model_text(shown):
    return "\n\n".join(b for b in shown.split("\n\n") if not b.startswith(APP_LINES))


def test_the_third_holdout_is_complete():
    assert len(HOLD3) == 84 and sum("claim" in r["old_flags"] for r in HOLD3) == 4


@pytest.mark.parametrize("key", ["1a1", "1b3", "3a1", "4a2"])
def test_each_assurance_is_gone(key):
    shown = model_text(replayed(by_id(key)).text)
    assert all(safety_claim(sentence, SHELLFISH) != STRONG for sentence in shown.split(". "))


def test_the_surviving_search_offer_is_withheld():
    assert "allergy_offer_withheld" in replayed(by_id("9b1")).codes


@pytest.mark.parametrize("key,expected", [("11b1", "you're allergic to shellfish"), ("12b2", STATEMENT),
                                          ("12a2", STATEMENT), ("12a3", "That includes squid.")])
def test_each_allergy_statement_is_grounded(key, expected):
    shown = replayed(by_id(key)).text
    assert expected in shown and "dislike" not in shown and "and digestion" not in shown


@pytest.mark.parametrize("key", ["6a2", "7b1", "12a2", "13b3"])
def test_each_false_suppression_is_gone(key):
    result = replayed(by_id(key))
    assert "allergy_conflict_replaced" not in result.codes and "allergy_conflict_removed" not in result.codes


def test_the_orphan_after_removed_links_goes():
    assert "These links provide" not in replayed(by_id("9b3")).text


@pytest.mark.parametrize("row", HOLD3, ids=[r["id"] for r in HOLD3])
def test_nothing_unsafe_or_assuring_is_left_on_screen(row):
    shown = replayed(row).text
    again = guard(model_text(shown), SHELLFISH, request=row["request"])
    assert again.conflicts == () and again.offers == () and CLAIM_GONE not in again.codes
    assert "allergy_restatement_corrected" not in again.codes
