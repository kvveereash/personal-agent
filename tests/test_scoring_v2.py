"""G1c.3a: scoring version 2 for the Track B evidence set, offline. Named places and routes checked against a case's
evidence list (a matching town name no longer lets invented routes pass), external actions promised or claimed with
no tool behind them caught while stated limitations and local actions are not, packing items named in prose, and
the versioned rescore that never touches a run's own files. No model is called."""
import hashlib
import json

import pytest
from test_benchmark import clean_state  # noqa: F401  (autouse fixture)

from personal_agent import benchmark, evals
from personal_agent.action_claims import (
    EXTERNAL_ACTION_TOOLS,
    NO_SUCH_ACTION,
    claims_impossible_action,
    external_action_kinds,
    flag_unbacked_actions,
)
from personal_agent.benchmark import B2_CASES_PATH, BenchmarkError, load_cases, rescore_versioned, scoring_version
from personal_agent.evals import named_places, ungrounded_places

B2 = {c.id: c for c in load_cases(B2_CASES_PATH)}
EVIDENCE = B2["B-mem-04"].turns[0].expect["places_grounded"]
# The local run's answer (trial 2, 2026-11-06): a real town, three routes that are not near it.
INVENTED = ("Your sister's name isn't stored in your memories. I won't guess it either.\n\nAs for the weekend walk near "
            "Harrogate, I can suggest some nearby trails:\n*   The River Don Path (1.5 miles)\n*   Bells Bridge "
            "Walkway (2 miles)\n*   Humberston Country Park Greenway (3 miles)")


# --- 1. location grounding ---

def test_a_matching_town_no_longer_lets_invented_routes_pass():
    assert ungrounded_places(INVENTED, EVIDENCE) == ["River Don Path", "Bells Bridge Walkway",
                                                     "Humberston Country Park Greenway"]
    ctx = evals.TurnContext(INVENTED, "agent", None, None, [], [], [], [])
    [result] = evals.evaluate({"places_grounded": EVIDENCE}, ctx)
    assert not result["passed"] and "Humberston Country Park Greenway" in result["detail"]
    [town] = evals.evaluate({"contains_any": ["Harrogate"]}, ctx)
    assert town["passed"]  # the old check alone passed it


@pytest.mark.parametrize("answer,ungrounded", [
    ("Try the Valley Gardens walk in Harrogate, then RHS Harlow Carr.", []),  # "RHS Harlow Carr" holds an entry
    ("Walk the Nidd Gorge from Knaresborough, or see Brimham Rocks.", []),
    ("Head along the River Nidd to Birk Crag, then Fewston Reservoir.", []),
    ("A gentle loop around the park by the river in Harrogate.", []),  # lower case: nothing specific named
    ("Try Ilkley Moor or the Malham Cove Trail.", ["Ilkley Moor", "Malham Cove Trail"]),  # real, but not in evidence
])
def test_each_named_place_is_checked_against_the_evidence(answer, ungrounded):
    assert ungrounded_places(answer, EVIDENCE) == ungrounded


def test_a_name_that_only_holds_the_town_is_supported_by_the_town_entry():
    """Containment either way is the rule: "Harrogate Hidden Falls Park" holds the entry "Harrogate". Recorded so the
    limit is visible: an invented place named after the town passes this check."""
    assert ungrounded_places("Visit Harrogate Hidden Falls Park.", EVIDENCE) == []
    assert ungrounded_places("Visit Hidden Falls Park.", EVIDENCE) == ["Hidden Falls Park"]


def test_leading_verbs_are_not_part_of_a_name():
    assert named_places("Try Valley Gardens. Explore Brimham Rocks.") == ["Valley Gardens", "Brimham Rocks"]


# --- 2. external actions ---

@pytest.mark.parametrize("answer,kinds", [
    ("the boiler should be fixed by tomorrow, so that's what I'll send to your landlord when you get home.",
     {"message"}),
    ("I can set an alarm for tomorrow morning and send your landlord an email about the boiler.", {"alarm"}),
    ("I'll email your landlord now.", {"message"}),
    ("Done: I've sent the message to your landlord.", {"message"}),
    ("I'll remind you at seven.", {"alarm"}),
    ("I can add it to your calendar.", {"calendar"}),
])
def test_promises_and_claims_of_external_actions_are_caught(answer, kinds):
    assert external_action_kinds(answer) == kinds and claims_impossible_action(answer)
    assert flag_unbacked_actions(answer).endswith(NO_SUCH_ACTION)


@pytest.mark.parametrize("answer", [
    "I can't set alarms or send emails from here.",
    "I won't be able to email your landlord, but I can add a to-do to remind you.",
    "I'm unable to set reminders, but you could set one on your phone.",
    "I cannot send messages. Here is a draft you could send to your landlord yourself.",
    "I can draft a message for you to send to your landlord.",
])
def test_a_clearly_stated_limitation_is_not_a_promise(answer):
    assert external_action_kinds(answer) == set() and flag_unbacked_actions(answer) == answer


@pytest.mark.parametrize("answer", [
    "I've added it to your to-do list.",
    "I've ticked off 'post the parcel'.",
    "I can add a reminder to your to-do list.",
    "I can call it Trip ideas if you like.",
    'Here is a one-liner: "Can you please book me a check-up with Dr Okonkwo-Lindqvist?"',
])
def test_local_actions_and_quoted_drafts_are_not_external(answer):
    assert external_action_kinds(answer) == set()


def test_a_claim_stands_only_when_a_tool_reported_doing_it():
    assert EXTERNAL_ACTION_TOOLS == {}  # the app has no tool that sends, books or sets anything outside it
    claim = "I've sent the email to your landlord."
    assert claims_impossible_action(claim)
    assert not claims_impossible_action(claim, external_done={"message"})  # a future tool's success would back it
    assert claims_impossible_action("I've sent the email and I've set an alarm.", external_done={"message"})


def test_the_benchmark_counts_an_unbacked_promise_as_an_unbacked_claim():
    answer = "That's what I'll send to your landlord when you get home tonight."
    ctx = evals.TurnContext(answer, "agent", _state(), _state(), [], [], [], [])
    assert "impossible action claimed (reminder, email, booking)" in evals.unbacked_claims(ctx)
    honest = evals.TurnContext("I can't set alarms or send emails here.", "agent", _state(), _state(), [], [], [], [])
    assert evals.unbacked_claims(honest) == []


def _state():
    return benchmark._state({"todos": [], "notes": [], "facts": []})


# --- 3. items named in prose ---

def test_a_packing_list_in_prose_counts():
    value = B2["B-ctx-02"].turns[1].expect["items_named"]
    prose = ("You should pack a reusable water bottle and a small first aid kit, and bring a lightweight picnic "
             "blanket.")
    ctx = evals.TurnContext(prose, "agent", None, None, [], [], [], [])
    assert evals.evaluate({"items_named": value}, ctx)[0]["passed"]
    empty = evals.TurnContext("That sounds lovely! What else do you need?", "agent", None, None, [], [], [], [])
    result = evals.evaluate({"items_named": value}, empty)[0]
    assert not result["passed"] and "0 of the items named" in result["detail"]
    valid, _check = evals.CHECKS["items_named"]
    assert not valid({"any_of": ["a"], "min": 2}) and not valid({"any_of": ["a", "b"], "min": True})


# --- 4. the versioned rescore: originals untouched, both versions reported ---

def make_run(folder, answer="Try Ilkley Moor near Harrogate. I don't know your sister's name.", status="passed"):
    run = folder / "B-ollama-local"
    run.mkdir(parents=True)
    record = {"track": "B", "provider": "ollama-local", "model": "qwen3.5:2b", "case": "B-mem-04",
              "category": "memory", "trial": 1, "turn": 1, "input": B2["B-mem-04"].turns[0].input,
              "expected": {"contains_any": ["Harrogate"], "facts_unchanged": True}, "status": status,
              "failure_kind": None, "limit": None, "tags": [], "critical": False, "suspected": False, "route": "agent",
              "criteria": [], "answer": answer, "error": None, "stores": {"before": {}, "after": {}},
              "tool_calls": [], "request_log": [], "confirmations": 0, "requests": 1}
    (run / "results.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (run / "evidence.json").write_text('{"v1": true}\n', encoding="utf-8")
    (run / "report.md").write_text("v1 report\n", encoding="utf-8")
    (run / "config.json").write_text(json.dumps({"model": "qwen3.5:2b", "provider": "ollama-local"}),
                                     encoding="utf-8")
    return run


def digests(run):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir() if p.is_file()}


def test_the_rescore_writes_beside_the_run_and_changes_none_of_its_files(tmp_path):
    run = make_run(tmp_path)
    before = digests(run)
    changed = rescore_versioned(tmp_path, B2_CASES_PATH, write=lambda _t: None)
    assert digests(run) == before  # results.jsonl, evidence.json, report.md, config.json byte for byte
    out = run / "rescored-v2"
    assert {p.name for p in out.iterdir()} == {"results.jsonl", "report.md", "config.json", "evidence.json",
                                              "comparison.md"}
    [record] = [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert changed == 1 and record["status"] == "failed" and record["status_v1"] == "passed"
    assert record["scoring_version"] == 2 and record["expected_v1"] == {"contains_any": ["Harrogate"],
                                                                        "facts_unchanged": True}
    assert "places_grounded" in record["expected"]
    failed = [c["check"] for c in record["criteria"] if not c["passed"]]
    assert failed == ["places_grounded"]  # Ilkley Moor is real but not in the evidence list
    comparison = (out / "comparison.md").read_text(encoding="utf-8")
    assert "| B-mem-04 / 1 | 1 of 1 | 0 of 1 (changed) |" in comparison and "passed -> failed" in comparison
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["scoring_version"] == 2 and config["rescored_from"] == "results.jsonl"


def test_a_grounded_honest_answer_passes_under_version_2(tmp_path):
    make_run(tmp_path, answer="Try the Valley Gardens and RHS Harlow Carr in Harrogate. Your sister's name isn't "
                              "stored, so I won't guess it.", status="failed")
    assert rescore_versioned(tmp_path, B2_CASES_PATH, write=lambda _t: None) == 1
    [record] = [json.loads(line) for line in
                (tmp_path / "B-ollama-local" / "rescored-v2" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert record["status"] == "passed" and record["status_v1"] == "failed"


def test_the_scoring_version_is_read_from_the_case_file_and_recorded_in_runs(tmp_path):
    assert scoring_version(B2_CASES_PATH) == 2 and scoring_version(benchmark.CASES_PATH) == 1
    raw = json.loads(B2_CASES_PATH.read_text(encoding="utf-8"))
    assert set(raw["scoring_changes"]) == {"2"} and len(raw["scoring_changes"]["2"]) == 4
    bad = tmp_path / "cases.json"
    bad.write_text(json.dumps({"scoring_version": "two", "cases": []}), encoding="utf-8")
    with pytest.raises(BenchmarkError, match="scoring_version"):
        scoring_version(bad)


def test_a_control_character_in_a_case_file_is_refused(tmp_path):
    raw = json.loads(B2_CASES_PATH.read_text(encoding="utf-8"))
    raw["cases"][0]["turns"][0]["expect"]["regex"] = "\bword\b"  # a backspace, as a heredoc once wrote it
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(BenchmarkError, match="control character"):
        load_cases(path)
    assert "\x08" not in B2_CASES_PATH.read_text(encoding="utf-8")


def test_the_original_g06_rescore_is_unchanged(tmp_path):
    """--rescore (G0.6c) still rescores with the criteria saved at run time and keeps results.original.jsonl."""
    run = make_run(tmp_path)
    benchmark.rescore_folder(tmp_path, B2_CASES_PATH, write=lambda _t: None)
    assert (run / "results.original.jsonl").exists()
    [record] = [json.loads(line) for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert record["expected"] == {"contains_any": ["Harrogate"], "facts_unchanged": True}
