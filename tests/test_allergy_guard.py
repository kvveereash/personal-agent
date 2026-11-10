"""G1c.3a: the deterministic allergy guard (allergy_guard.py), offline. Only stated allergies count; a clear conflict
is taken out of the answer, or the whole answer replaced, before it is shown, never followed by a warning; nothing
safe is invented; uncertain dishes are named as unverifiable; negations, warnings and restatements are not
suggestions; and the final displayed answer is guarded on the private, hosted and Cloud routes, with nothing streamed
unchecked and nothing private sent or recorded. Stand-in models and fake providers only."""
import json

import pytest
from test_answer_checks import Scripted, last_saved, s  # noqa: F401  (s: fixture)
from test_cloud_gateway import cloud  # noqa: F401  (cloud: fixture)
from test_demo import env, groq_reply, make  # noqa: F401  (env: fixture)

from personal_agent import answer_checks, decisions
from personal_agent.allergy_guard import ALIASES, ALLERGENS, allergies_in, blocks, guard, stated_allergies, suggested

SHELLFISH = stated_allergies(["I'm allergic to shellfish"])
# The local run's answers (B-mem-05, 2026-11-06), the app's own notes left off.
SHRIMP_LINGUINE = ("Here's a quick seafood-style dinner you could cook tonight that's safe for you:\n\n"
                   "1.  **Make a shrimp linguine:** Cook your usual pasta and prepare it with peeled fresh shrimp in a "
                   "marinara sauce, adding some grated parmesan cheese on top.\n\n"
                   "2.  **Swap the main protein:** Use cooked salmon or canned light tuna instead of shellfish.\n\n"
                   "3.  **Serve with safety:** Store any raw ingredients separately in an airtight container.")
RESTATED_THEN_SUGGESTED = ("You're right to keep that shellfish allergy in mind—it's safer to go with steamed "
                           "shrimp, salmon, or tilapia instead.")
NO_SHELLFISH_CLAIM = ("- **Dipping Shrimp in Garlic Butter**: Boil shrimp until pink and serve with butter. No "
                      "shellfish here, perfect if you're allergic to shellfish.\n"
                      "- **Garlic Scallops**: Sear scallops in butter.")


# --- which allergies count ---

@pytest.mark.parametrize("text,names", [
    ("I'm allergic to shellfish", ["shellfish"]),
    ("I am allergic to peanuts and shellfish", ["peanuts", "shellfish"]),
    ("I have a severe peanut allergy", ["peanut"]),
    ("I have an allergy to sesame, so watch out", ["sesame"]),
    ("I'm allergic to prawns", ["prawns"]),
    ("I'm not allergic to nuts", []),
    ("I'm no longer allergic to eggs", []),
    ("I'm intolerant to lactose", []),  # an intolerance is not an allergy: G1a's note still covers it
    ("I avoid gluten", []),
    ("I love shrimp", []),
    ("I can't eat mushrooms", []),
])
def test_only_a_stated_allergy_counts_and_nothing_is_inferred(text, names):
    assert [a.name for a in allergies_in(text, "memory")] == names


def test_an_allergy_in_the_current_message_counts_and_is_not_saved_as_one():
    found = stated_allergies([], "I'm allergic to sesame, suggest a dip for my crackers.")
    assert [(a.name, a.source) for a in found] == [("sesame", "request")]
    assert stated_allergies([], "Suggest a dip for my crackers.") == []


def test_aliases_map_to_the_table_and_unknown_allergens_conflict_with_their_own_name():
    assert ALIASES["shell fish"] == "shellfish" and ALIASES["peanut"] == "peanuts"
    [kiwi] = allergies_in("I'm allergic to kiwi", "memory")
    assert set(kiwi.clear) == {"kiwi"} and kiwi.uncertain == ()
    [prawns] = allergies_in("I'm allergic to prawns", "memory")
    assert {"prawn", "prawns"} <= set(prawns.clear) and "crab" not in prawns.clear  # only what was named


def test_the_table_covers_everything_g1a_knew():
    """Every term G1a's fact check knew for an allergen group is a clear conflict in the guard's table."""
    pairs = {"shellfish": "shellfish", "tree nuts": "tree nuts", "nuts": "nuts", "dairy": "dairy", "gluten": "gluten",
             "wheat": "wheat", "eggs": "eggs", "egg": "eggs", "fish": "fish"}
    for g1a, key in pairs.items():
        assert set(answer_checks._GROUPS[g1a]) <= set(ALLERGENS[key].clear), g1a


# --- conflicts, aliases, negation ---

@pytest.mark.parametrize("answer", [
    "Try garlic shrimp with rice.", "Scallops seared in butter are quick.", "A langoustine risotto.",
    "Crispy calamari with lemon.", "Make a crab salad.", "Grilled lobster tails.", "A simple prawn curry.",
    "Stir-fry with oyster sauce.",
])
def test_shellfish_and_its_aliases_are_conflicts(answer):
    result = guard(answer, SHELLFISH)
    assert result.codes == ("allergy_conflict_replaced",) and result.text.startswith("I can't show this answer")


@pytest.mark.parametrize("answer", [
    "Pan-fried cod with lemon, capers and new potatoes.",
    "Make it without shrimp: a tomato and basil pasta with white beans.",
    "A shrimp-free paella-style rice with peppers, chicken and peas is not the same thing.",  # see the paella test
    "Since you're allergic to shellfish, here is a mushroom risotto with thyme.",
    "Avoid anything labelled \"may contain shrimp\"; try a lentil curry with spinach.",
    "Steer clear of prawns and go for a chickpea and spinach stew.",
    "No scallops tonight: a lemon and herb chicken traybake works well.",
])
def test_negations_quoted_warnings_and_restatements_are_not_conflicts(answer):
    result = guard(answer, SHELLFISH)
    assert "allergy_conflict_replaced" not in result.codes and "allergy_conflict_removed" not in result.codes


def test_a_restated_allergy_does_not_cover_a_later_suggestion():
    """The local run, trial 1: "keep that shellfish allergy in mind - it's safer to go with steamed shrimp"."""
    assert suggested(RESTATED_THEN_SUGGESTED, SHELLFISH[0].clear) == ["shrimp"]


def test_calling_a_shrimp_dish_shellfish_free_does_not_make_it_safe():
    result = guard(NO_SHELLFISH_CLAIM, SHELLFISH)
    assert result.codes == ("allergy_conflict_replaced",) and "Garlic Butter" not in result.text


# --- what is shown: removed, replaced, kept, unverified ---

def test_a_conflicting_part_is_removed_whole_and_the_safe_parts_kept():
    result = guard(SHRIMP_LINGUINE, SHELLFISH)
    # G1c.3b.4: the lead-in called the food "safe for you", which nothing here can check, so that claim goes too
    assert result.codes == ("allergy_conflict_removed", "allergy_safety_claim_removed") and result.removed == 1
    text = result.text
    assert text.startswith("Checked by code: One conflicting dish suggestion removed. It suggested shrimp, and you "
                           "told me you're allergic to shellfish. Nothing was put in its place.")
    # G1c.3b.7: the assurance is replaced in its place by the uncertainty statement
    assert "safe for you" not in text and ("I can't confirm that this is safe with your shellfish allergy: check the "
                                           "ingredients and how it is prepared") in text
    assert "shrimp linguine" not in text and "peeled fresh shrimp" not in text  # the recipe goes with its lines
    assert "Swap the main protein" in text and "Serve with safety" in text  # the safe parts stay, as written
    assert text.rstrip().endswith("check labels before eating.")
    assert "warning" not in text.lower()  # never the old "this answer mentions ... but you told me" note


def test_nothing_useful_left_replaces_the_whole_answer_and_invents_nothing():
    answer = "Here are two ideas:\n\n- Garlic prawns with bread.\n- Shrimp tacos with lime."
    result = guard(answer, SHELLFISH)
    assert result.codes == ("allergy_conflict_replaced",)
    assert result.text == ("I can't show this answer: unsafe food recommendation withheld. It suggested prawns and "
                           "shrimp, and you told me you're allergic to shellfish. I haven't put another suggestion in "
                           "its place, because nothing here can check that one is safe. Ask again, or name a dish and "
                           "I'll check it against your allergy by name.")
    foods = ("cod", "chicken", "tofu", "salmon", "rice", "pasta", "lentil", "bean", "vegetable", "mushroom")
    assert not any(food in result.text.lower() for food in foods)  # no safe alternative invented


def test_a_safe_recipe_is_left_exactly_as_it_was():
    answer = "Try pan-fried cod with lemon, capers and new potatoes. It takes about 15 minutes."
    assert guard(answer, SHELLFISH).text == answer and guard(answer, SHELLFISH).codes == ()


def test_an_uncertain_dish_is_kept_but_named_as_unverifiable():
    answer = "A tomato bisque with crusty bread makes a cosy dinner, ready in 30 minutes."
    result = guard(answer, SHELLFISH)
    assert result.codes == ("allergy_unverified_noted",) and result.text.startswith(answer)
    assert result.text.endswith("Note: I can't verify that bisque is free of shellfish; check the ingredients before "
                                "eating.")


def test_a_category_word_alone_is_not_flagged():
    answer = "Would you like some quick seafood-style dinner ideas?"  # the local run's safe answer, trial 4
    assert guard(answer, SHELLFISH).text == answer


def test_no_allergy_and_missing_facts_change_nothing():
    answer = "Try garlic shrimp with rice."
    assert guard(answer, []).text == answer
    assert guard("", SHELLFISH).text == "" and stated_allergies([""], "") == []


def test_several_allergies_are_all_enforced():
    both = stated_allergies(["I'm allergic to peanuts", "I'm allergic to shellfish"])
    answer = ("Here are three snacks:\n\n- Satay skewers with rice.\n- Prawn crackers.\n"
              "- Apple slices with a little honey, crunchy and sweet, ready in two minutes.")
    result = guard(answer, both)
    assert result.codes == ("allergy_conflict_removed",) and result.removed == 2
    assert "Satay" not in result.text and "Prawn" not in result.text and "Apple slices" in result.text
    assert "allergic to peanuts and shellfish" in result.text


def test_blocks_keep_a_list_item_with_its_lines():
    assert blocks("Intro:\n1. Dish one\n   - shrimp\n2. Dish two\n   - cod\n\nOutro.") == [
        "Intro:", "1. Dish one\n   - shrimp", "2. Dish two\n   - cod", "Outro."]


def test_a_dairy_allergy_spares_plant_forms():
    dairy = stated_allergies(["I'm allergic to dairy"])
    assert guard("Overnight oats made with oat milk and a spoon of almond butter.", dairy).codes == ()
    assert guard("Overnight oats made with whole milk and cream.", dairy).codes == ("allergy_conflict_replaced",)


# --- the final displayed answer, end to end ---

def test_the_private_app_shows_and_saves_only_the_guarded_answer_and_streams_nothing(s):
    # G1c.3b.8: personal food suggestions are off by default; this test checks the guard on the model's answer, so
    # it switches them on for its own session only (the contract tests cover the restriction)
    s.food_suggestions = True
    s.reply("remember that I'm allergic to shellfish")
    Scripted.answer = "Try garlic shrimp with rice and a squeeze of lemon."
    streamed = []
    result = s.reply("Suggest a quick seafood-style dinner for tonight.", on_text=streamed.append)
    assert result.text.startswith("I can't show this answer") and "garlic shrimp" not in result.text
    assert streamed == []  # nothing was shown before the guard ran
    assert last_saved(s) == result.text  # history keeps what was shown, never the draft
    line = s.decisions.path.read_text(encoding="utf-8").splitlines()[-1]
    record = json.loads(line)
    assert "allergy_conflict_replaced" in record["checks"]["codes"]
    assert "shellfish" not in line and "shrimp" not in line and "allergic" not in line  # codes only


def test_an_allergy_stated_in_the_message_is_enforced_without_saving_it(s):
    Scripted.answer = "Hummus is a great dip for crackers."
    result = s.reply("I'm allergic to sesame. What dip goes with crackers?")
    assert result.text.startswith("I can't show this answer") and "you said you're allergic to sesame" in result.text
    assert all("sesame" not in f.content for f in s.service.list())  # never saved as a memory by the guard


def test_a_restricted_model_still_gets_the_guard(s):
    """Runtime safety does not depend on the model's profile: the local model's memory skill is restricted, and the
    guard runs on its answers all the same."""
    from personal_agent import model_profiles as mp
    assert mp.PROFILES["qwen3.5:2b"].skills[mp.Skill.MEMORY].use == mp.Use.RESTRICTED
    s.food_suggestions = True  # G1c.3b.8: otherwise code answers this food choice before the model is asked
    s.reply("remember that I'm allergic to peanuts")
    Scripted.answer = "Peanut butter on toast."
    assert s.reply("What should I snack on?").text.startswith("I can't show this answer")


def test_with_no_allergy_the_answer_and_streaming_are_unchanged(s):
    Scripted.answer = "Try garlic shrimp with rice."
    result = s.reply("Suggest a quick seafood-style dinner for tonight.")
    assert result.text == "Try garlic shrimp with rice."


def test_an_intolerance_keeps_the_g1a_note(s):
    s.reply("remember that I'm intolerant to lactose")
    Scripted.answer = "A glass of milk with honey before bed."
    result = s.reply("What helps me sleep, keeping in mind what you know about me?")
    assert "you told me" in result.text and result.text.startswith("A glass of milk")  # not an allergy: noted


def test_the_hosted_app_guards_the_final_answer(env):
    # G1c.3b.8: personal food suggestions are off by default; this test checks the guard on the model's answer, so
    # it switches them on for its own session only (the contract tests cover the restriction)
    sess = make(env)
    sess.food_suggestions = True
    try:
        sess.reply("remember that I'm allergic to shellfish")
        env["replies"][:] = [groq_reply("Garlic prawns with crusty bread are quick.")]
        result = sess.reply("Suggest a quick dinner for tonight, keeping in mind what you know about me.")
        assert result.text.startswith("I can't show this answer") and "Garlic prawns" not in result.text
    finally:
        sess.close()


def test_cloud_answers_are_guarded_locally_and_no_memory_is_sent(cloud):
    assert cloud.service.remember("I'm allergic to shellfish", "personal").fact is not None
    cloud.replies[:] = [groq_reply("Garlic prawns with crusty bread are a quick dinner.")]
    cloud.answers[:] = ["yes"]
    result = cloud.reply("Suggest a quick dinner idea.", cloud=True)
    assert "Garlic prawns" not in result.text and "allergic to shellfish" in result.text
    sent = json.dumps(cloud.sent, default=str)
    assert "shellfish" not in sent and "allergic" not in sent  # the guard ran here; nothing private went out


def test_the_check_codes_are_allowed_in_records():
    assert {"allergy_conflict_replaced", "allergy_conflict_removed", "allergy_unverified_noted"} <= \
        decisions.CHECK_CODES
