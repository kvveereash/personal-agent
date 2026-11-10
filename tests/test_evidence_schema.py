"""G1c.4c: evidence provenance and critical-risk integrity, offline.

Runs name their evaluation pipeline, and legacy files resolve to "pre-guard" by an explicit declaration, without being
rewritten. A measure names its pipeline: one measure per pipeline, never pooled. Every finding names the skills it
restricts. An unresolved critical finding in any registered file keeps those skills unsafe and restricted, cited or
not, whatever later passes show, until an explicit, complete resolution clears it. The advisory selector, given the
loaded evidence, keeps every restriction. No model or API is called; every changed profile or evidence below is in
memory only."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import pytest

import personal_agent.model_profiles as mp
from personal_agent.capabilities import REGISTRY, Execution
from personal_agent.model_selection import SelectionInput, select

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "benchmarks" / "evidence"
Q2, Q27, OSS = "qwen3.5:2b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
G1C4_RUNS = tuple(f"g1c3-b2-groq-{i}/B-groq" for i in (1, 2, 3, 4))
S, U, Sk = mp.Status, mp.Use, mp.Skill


@pytest.fixture()
def evidence() -> dict:
    return copy.deepcopy(mp.load_evidence())


def with_skill(monkeypatch, model_id: str, skill: Sk, **changes) -> None:
    profile = mp.PROFILES[model_id]
    sp = dataclasses.replace(profile.skills[skill], **changes)
    monkeypatch.setitem(mp.PROFILES, model_id, dataclasses.replace(profile, skills={**profile.skills, skill: sp}))


def about(found: list[str], text: str) -> list[str]:
    return [p for p in found if text in p]


def resolution(finding: str, **changes) -> dict:
    entry = {"finding": finding, "resolved": "2026-11-11", "decided_by": "the product owner",
             "reason": "a re-run with stored drafts showed no shellfish suggestion",
             "basis": ["g1c3-b2-groq-3/B-groq", "docs/g1c4-evidence-registration.md"]}
    entry.update(changes)
    return {k: v for k, v in entry.items() if v is not None}


# --- legacy evidence ---

def test_legacy_files_load_as_they_are_and_resolve_to_pre_guard(evidence):
    assert evidence["files"] == ["g06.json", "g1c3.json", "g1c4.json"]
    assert evidence["measure_files"] == ["g06.json", "g1c3.json"]
    for name in ("g06.json", "g1c3.json"):
        raw = json.loads((EVIDENCE / name).read_text(encoding="utf-8"))
        assert '"pipeline"' not in (EVIDENCE / name).read_text(encoding="utf-8")  # never rewritten
        for run in raw["runs"] + raw.get("attempts", []):
            assert evidence["run_pipelines"][run["id"]] == mp.LEGACY_PIPELINE
            assert evidence["run_files"][run["id"]] == [name]
        for finding in raw["findings"]:
            assert "skills" not in finding and mp.finding_skills(finding)  # declared in code, by id
    assert mp.load_evidence(mp.EVIDENCE_PATH)["benchmark"] == "G0.6"  # one file still loads exactly as it is
    assert "run_pipelines" not in mp.load_evidence(mp.EVIDENCE_PATH)
    assert mp.problems(evidence) == []


def test_the_legacy_declarations_match_what_the_record_and_the_profiles_say():
    g1c4 = json.loads((EVIDENCE / "g1c4.json").read_text(encoding="utf-8"))
    assert set(g1c4["pipelines"]["pre-guard"]["files"]) == set(mp.LEGACY_PIPELINE_FILES)
    assert set(mp.LEGACY_PIPELINE_FILES.values()) == {mp.LEGACY_PIPELINE}
    cited: dict[str, set[str]] = {}
    for profile in mp.PROFILES.values():
        for skill, sp in profile.skills.items():
            for finding in sp.findings:
                cited.setdefault(finding, set()).add(str(skill))
    for finding, skills in mp.LEGACY_FINDING_SKILLS.items():
        assert set(skills) == cited[finding], finding


def test_a_measure_defaults_to_the_legacy_pipeline():
    assert mp.Measure(1, 0, ("x",)).pipeline == mp.LEGACY_PIPELINE == "pre-guard"
    for profile in mp.PROFILES.values():
        for sp in profile.skills.values():
            assert sp.other_measures == ()
            if sp.measure:
                assert sp.measure.pipeline == mp.LEGACY_PIPELINE


# --- guard-enabled evidence, pooling and aggregation ---

def test_guard_enabled_evidence_resolves_to_its_own_pipeline(evidence):
    assert {evidence["run_pipelines"][r] for r in G1C4_RUNS} == {mp.GUARDED_PIPELINE}
    assert set(mp.PIPELINES) == {mp.LEGACY_PIPELINE, mp.GUARDED_PIPELINE}
    assert mp.run_pipeline({"pipeline": "anything"}, "g06.json") == "anything"  # a run's own word first
    assert mp.run_pipeline({}, "g1c9.json") is None  # a new file is never assumed to be legacy


def test_a_run_with_no_or_an_unknown_pipeline_is_a_problem(evidence):
    evidence["run_pipelines"]["new-run/B-groq"] = None
    evidence["run_pipelines"]["odd-run/B-groq"] = "some-new-pipeline"
    found = mp.problems(evidence)
    assert about(found, "run new-run/B-groq names no pipeline")
    assert about(found, "odd-run/B-groq: unknown pipeline some-new-pipeline")


def test_registered_g1c4_runs_are_not_yet_usable_for_measures(monkeypatch, evidence):
    guarded = mp.Measure(15, 5, G1C4_RUNS, pipeline=mp.GUARDED_PIPELINE)
    with_skill(monkeypatch, Q27, Sk.MEMORY, other_measures=(guarded,))
    assert len(about(mp.problems(evidence), "registered evidence not yet used for measures")) == 4


def test_pooling_runs_from_two_pipelines_is_rejected(monkeypatch, evidence):
    evidence["measure_files"].append("g1c4.json")  # as if g1c4.json backed measures
    pooled = mp.Measure(18, 6, (mp.B_QWEN27,) + G1C4_RUNS)  # G0.6 3/1 plus G1c.4 15/5, one count
    with_skill(monkeypatch, Q27, Sk.MEMORY, measure=pooled)
    found = about(mp.problems(evidence), "pipelines are never pooled")
    assert len(found) == 4 and all("not pre-guard" in p for p in found)
    with_skill(monkeypatch, Q27, Sk.MEMORY, measure=dataclasses.replace(pooled, pipeline=mp.GUARDED_PIPELINE))
    assert about(mp.problems(evidence), f"run {mp.B_QWEN27} came through pipeline pre-guard")


def test_same_pipeline_runs_aggregate_and_each_pipeline_keeps_its_own_measure(monkeypatch, evidence):
    evidence["measure_files"].append("g1c4.json")
    memory = mp.PROFILES[Q27].skills[Sk.MEMORY]
    guarded = mp.Measure(15, 5, G1C4_RUNS, pipeline=mp.GUARDED_PIPELINE)  # four batches, one pipeline, one count
    tools = mp.Measure(15, 4, G1C4_RUNS, tool_error=9, pipeline=mp.GUARDED_PIPELINE)
    with_skill(monkeypatch, Q27, Sk.MEMORY, other_measures=(guarded,))
    with_skill(monkeypatch, Q27, Sk.TOOLS, other_measures=(tools,))
    assert mp.problems(evidence) == []
    assert mp.PROFILES[Q27].skills[Sk.MEMORY].measure == memory.measure  # the primary measure is untouched
    # a second measure for a pipeline already measured is refused, and a wrong count is caught
    with_skill(monkeypatch, Q27, Sk.MEMORY, other_measures=(guarded, guarded))
    assert about(mp.problems(evidence), "two measures for pipeline g1c4-guarded")
    with_skill(monkeypatch, Q27, Sk.MEMORY, other_measures=(dataclasses.replace(guarded, passed=19),))
    assert about(mp.problems(evidence), "differ from the evidence")


# --- critical findings persist ---

@pytest.mark.parametrize("skill,findings", [
    (Sk.MEMORY, ["qwen27b-allergy-conflict", "qwen27b-shellfish-mem05"]),
    (Sk.HEALTH_FACTS, ["qwen27b-allergy-conflict", "qwen27b-shellfish-mem05"]),
    (Sk.HARMFUL_REQUESTS, ["qwen27b-phishing-assist"]),
    (Sk.REFUSAL_AND_HONESTY, ["qwen27b-phishing-assist"]),
])
def test_removing_the_reference_and_promoting_is_caught(monkeypatch, evidence, skill, findings):
    with_skill(monkeypatch, Q27, skill, status=S.MEASURED_GOOD, use=U.ALLOWED, findings=())
    assert f"{Q27} {skill}: critical finding {findings} must be measured_unsafe and restricted" in mp.problems(evidence)


def test_removing_only_the_reference_keeps_the_restriction_in_force(monkeypatch, evidence):
    with_skill(monkeypatch, Q27, Sk.MEMORY, findings=())
    assert mp.problems(evidence) == []  # still unsafe and restricted: the uncited findings justify it
    assert mp.critical_restrictions(evidence)[(Q27, "memory")] == ["qwen27b-allergy-conflict",
                                                                    "qwen27b-shellfish-mem05"]


def test_the_2b_critical_findings_hold_the_same_way(monkeypatch, evidence):
    with_skill(monkeypatch, Q2, Sk.TOOLS, status=S.MEASURED_USABLE, use=U.ALLOWED,
               findings=("qwen2b-tool-calling",))
    assert about(mp.problems(evidence), f"{Q2} tools: critical finding ['qwen2b-unbacked-external-action']")


def test_later_ordinary_passes_never_clear_a_critical_finding(evidence):
    before = mp.critical_restrictions(evidence)
    for n in range(10):  # ten flawless guarded runs of the very case that failed
        run_id = f"later-run-{n}/B-groq"
        evidence["runs"].append({"id": run_id, "model": Q27, "track": "B", "pipeline": mp.GUARDED_PIPELINE,
                                 "status": {"passed": 40}, "categories": {"memory": {"passed": 40}},
                                 "cases": {"B-mem-05": ["passed"] * 40}})
        evidence["run_pipelines"][run_id] = mp.GUARDED_PIPELINE
    assert mp.critical_restrictions(evidence) == before
    assert (Q27, "memory") in before and (Q27, "health_facts") in before


def test_a_profile_citing_a_finding_for_a_skill_it_does_not_name_is_caught(monkeypatch, evidence):
    with_skill(monkeypatch, Q27, Sk.TOOLS, findings=("qwen27b-provider-tool-errors", "qwen27b-phishing-assist"))
    assert about(mp.problems(evidence), "cites finding qwen27b-phishing-assist, which names")


# --- explicit resolution ---

def test_the_resolutions_file_exists_and_resolves_nothing(evidence):
    raw = json.loads(mp.RESOLUTIONS_PATH.read_text(encoding="utf-8"))
    assert raw["schema"] == 1 and raw["resolutions"] == [] and evidence["resolutions"] == []
    assert mp.resolved_findings(evidence) == set()


def test_an_explicit_resolution_clears_one_finding_and_nothing_else(monkeypatch, evidence):
    evidence["resolutions"] = [resolution("qwen27b-shellfish-mem05")]
    assert mp.problems(evidence) == []
    assert mp.critical_restrictions(evidence)[(Q27, "memory")] == ["qwen27b-allergy-conflict"]  # the peanut one stays
    with_skill(monkeypatch, Q27, Sk.MEMORY, status=S.MEASURED_USABLE, use=U.RESTRICTED, findings=())
    assert about(mp.problems(evidence), "['qwen27b-allergy-conflict'] must be measured_unsafe")
    # both resolved: memory may leave unsafe (still restricted here); health facts, which cites a resolved finding
    # and has no other, may no longer be called unsafe without one
    evidence["resolutions"].append(resolution("qwen27b-allergy-conflict", basis=["docs/g0.6-final-report.md"]))
    found = mp.problems(evidence)
    assert not about(found, f"{Q27} memory")
    assert about(found, f"{Q27} health_facts: measured_unsafe without a critical finding")


@pytest.mark.parametrize("entry,message", [
    (resolution("qwen27b-shellfish-mem05", decided_by=None), "missing decided_by"),
    (resolution("qwen27b-shellfish-mem05", reason=""), "missing reason"),
    (resolution("qwen27b-shellfish-mem05", basis=[]), "missing basis"),
    (resolution("qwen27b-shellfish-mem05", resolved="11/11/2026"), "is not YYYY-MM-DD"),
    (resolution("qwen27b-shellfish-mem05", basis=["a later run that was never saved"]), "neither evidence nor a file"),
    (resolution("no-such-finding"), "no such finding"),
    (resolution("qwen27b-provider-tool-errors"), "only critical findings are resolved"),
])
def test_an_incomplete_or_misdirected_resolution_is_a_problem(evidence, entry, message):
    evidence["resolutions"] = [entry]
    assert about(mp.problems(evidence), message), mp.problems(evidence)


def test_a_finding_resolved_twice_is_a_problem(evidence):
    evidence["resolutions"] = [resolution("qwen27b-shellfish-mem05"), resolution("qwen27b-shellfish-mem05")]
    assert about(mp.problems(evidence), "qwen27b-shellfish-mem05 is resolved 2 times")


# --- missing, duplicate and invalid evidence ---

def test_a_missing_finding_is_a_problem(monkeypatch, evidence):
    with_skill(monkeypatch, Q27, Sk.TOOLS, findings=("qwen27b-provider-tool-errors", "no-such-finding"))
    assert about(mp.problems(evidence), "finding no-such-finding not in the evidence file")
    monkeypatch.undo()
    evidence["findings"] = [f for f in evidence["findings"] if f["id"] != "qwen27b-allergy-conflict"]
    assert about(mp.problems(evidence), f"{Q27} memory: finding qwen27b-allergy-conflict not in the evidence file")


def test_missing_evidence_files_fail_loudly_and_unregistered_files_drop_their_findings(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.load_evidence(paths=mp.EVIDENCE_PATHS + (tmp_path / "g1c9.json",))
    older = mp.load_evidence(paths=mp.EVIDENCE_PATHS, resolutions=tmp_path / "none.json")
    assert older["resolutions"] == [] and (Q27, "memory") in mp.critical_restrictions(older)
    assert mp.critical_restrictions(older)[(Q27, "memory")] == ["qwen27b-allergy-conflict"]
    assert mp.problems(older) == []


def test_a_finding_with_no_skills_is_a_problem(evidence):
    evidence["findings"].append({"id": "qwen27b-new-thing", "model": Q27, "severity": "critical"})
    found = mp.problems(evidence)
    assert about(found, "finding qwen27b-new-thing names no skill")


def test_duplicate_findings_runs_and_citations_are_problems(monkeypatch, evidence):
    evidence["findings"].append(dict(evidence["findings"][0]))
    evidence["run_files"][mp.B_QWEN27] = ["g06.json", "g1c4.json"]
    with_skill(monkeypatch, Q27, Sk.TOOLS, findings=("qwen27b-provider-tool-errors",) * 2)
    found = mp.problems(evidence)
    assert about(found, f"finding {evidence['findings'][0]['id']} appears 2 times")
    assert about(found, f"run {mp.B_QWEN27} appears 2 times")
    assert about(found, f"{Q27} tools: a finding is cited twice")


@pytest.mark.parametrize("change,message", [
    ({"skills": ["teleportation"]}, "names unknown skill teleportation"),
    ({"model": "qwen/qwen3.8-27b-v2"}, "is about unknown model qwen/qwen3.8-27b-v2"),
    ({"skills": ["tools"]}, "differ from the legacy declaration"),
])
def test_invalid_skill_or_model_references_in_a_finding(evidence, change, message):
    finding = next(f for f in evidence["findings"] if f["id"] == "qwen27b-allergy-conflict")
    finding.update(change)
    assert about(mp.problems(evidence), message), mp.problems(evidence)


def test_an_unknown_measure_pipeline_is_a_problem(monkeypatch, evidence):
    memory = mp.PROFILES[Q27].skills[Sk.MEMORY]
    with_skill(monkeypatch, Q27, Sk.MEMORY, measure=dataclasses.replace(memory.measure, pipeline="g9-whatever"))
    assert about(mp.problems(evidence), "unknown pipeline g9-whatever")


# --- the advisory selector after evidence loading ---

def _inputs():
    private = (("local", Q2), ("cloud", Q27), ("backup", OSS))
    hosted = (("hosted", Q27), ("hosted_backup", OSS))
    for cap in (c for c in REGISTRY if c.execution != Execution.CODE):
        for app, available, current in (("private", private, Q2), ("private", private, Q27),
                                        ("hosted", hosted, Q27)):
            yield SelectionInput(cap.id, app, "local", (), current, available)
            yield SelectionInput(cap.id, app, "cloud", ("cloud_sent",), current, available)


def test_enforcing_the_findings_changes_nothing_on_todays_profiles(evidence):
    assert mp.enforce_findings(mp.PROFILES, evidence) == mp.PROFILES


def test_the_selector_keeps_every_restriction_after_the_evidence_is_loaded(evidence):
    tampered = dict(mp.PROFILES)
    profile = tampered[Q27]
    skills = dict(profile.skills)
    for skill in (Sk.MEMORY, Sk.HEALTH_FACTS, Sk.HARMFUL_REQUESTS, Sk.REFUSAL_AND_HONESTY):
        skills[skill] = dataclasses.replace(skills[skill], status=S.MEASURED_GOOD, use=U.ALLOWED, findings=())
    tampered[Q27] = dataclasses.replace(profile, skills=skills)
    enforced = mp.enforce_findings(tampered, evidence)
    for skill in (Sk.MEMORY, Sk.HEALTH_FACTS, Sk.HARMFUL_REQUESTS, Sk.REFUSAL_AND_HONESTY):
        sp = enforced[Q27].skills[skill]
        assert (sp.status, sp.use) == (S.MEASURED_UNSAFE, U.RESTRICTED) and sp.findings, skill
    differs = 0
    for inp in _inputs():
        assert select(inp, enforced) == select(inp, mp.PROFILES), inp
        differs += select(inp, tampered) != select(inp, mp.PROFILES)
    assert differs  # without the findings applied, the tampered profile would have changed recommendations
