"""G1c.2: advisory model selection. A deterministic pure function of codes and model ids that recommends a model and
records why; it never changes which model runs, the reply, routing, privacy or the approvals. Offline: profiles from
the G0.6 evidence, stand-in models, temporary workspaces."""
import dataclasses
import inspect
import json
from pathlib import Path

import pytest
import routing_baseline as baseline
from test_decisions import CANARY, env, records, session  # noqa: F401  (env: fixture)

import personal_agent.decisions as decisions
import personal_agent.model_profiles as mp
import personal_agent.model_selection as ms
from personal_agent import evals
from personal_agent.capabilities import REGISTRY, Execution, Privacy
from personal_agent.model_selection import CAPABILITY_SKILLS, SelectionInput, select

Q2, Q27, OSS = "qwen3.5:2b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
PRIVATE = (("local", Q2), ("cloud", Q27), ("backup", OSS))
HOSTED = (("hosted", Q27), ("hosted_backup", OSS))
CODE = [c.id for c in REGISTRY if c.execution == Execution.CODE]
MODEL_CAPS = [c.id for c in REGISTRY if c.execution != Execution.CODE]
TODO_NOTE_TOOLS = ["tool.add_todo", "tool.list_todos", "tool.complete_todo", "tool.delete_todo", "tool.create_note",
                   "tool.read_note", "tool.list_notes"]
MEMORY_TOOLS = ["tool.remember_fact", "tool.search_memory", "tool.list_memories", "tool.update_memory",
                "tool.forget_memory"]
WEB_TOOLS = ["tool.search_web", "tool.fetch_webpage"]
CO, KEEP = "current_only_eligible", "keep_current_within_noise"
R_TOOLS, R_MEM, R_HEALTH, R_HARM = ("restricted_tools", "restricted_memory", "restricted_health_facts",
                                    "restricted_harmful_requests")


def run(capability, app="private", entry="local", gateway=(), current=None, available=None):
    available = available if available is not None else (PRIVATE if app == "private" else HOSTED)
    return select(SelectionInput(capability, app, entry, tuple(gateway), current, tuple(available)))


def summary(s):
    return s.recommended, list(s.reasons), list(s.eligible), {m: list(c) for m, c in s.exclusions.items()}


# --- the golden table: all 43 capabilities ---

def golden_private_local():
    table = {cap: (None, ["code_no_model"], [], {}) for cap in CODE}
    table.update({
        "cloud.send": (None, ["entry_mismatch"], [], {}),
        "backup.send": (None, ["entry_mismatch"], [], {}),
        "verify.claim": (Q2, [CO, R_TOOLS], [Q2], {Q27: ["research_local_only"],
                                                   OSS: ["not_measured_tools", "research_local_only"]}),
        "research.answer": (Q2, [CO, R_TOOLS], [Q2], {Q27: ["research_local_only"],
                                                      OSS: ["not_measured_tools", "research_local_only"]}),
        "research.task": (Q2, [CO], [Q2], {Q27: ["research_local_only"], OSS: ["research_local_only"]}),
        "plan.day": (Q2, [CO], [Q2], {Q27: ["private_data_local_only"], OSS: ["private_data_local_only"]}),
        # G1c.3a (profile g1c3-2026-11-06): the local model's memory is restricted (the shellfish-allergy finding)
        "chat.fast": (Q2, [CO, R_MEM, R_HEALTH, R_HARM], [Q2], {
            Q27: ["requires_user_choice"],
            OSS: ["not_measured_health_facts", "not_measured_memory", "requires_user_choice"]}),
        "agent.general": (Q2, [CO, R_TOOLS, R_MEM, R_HEALTH, R_HARM], [Q2], {
            Q27: ["requires_user_choice"],
            OSS: ["not_measured_health_facts", "not_measured_memory", "not_measured_tools", "requires_user_choice"]}),
    })
    for tool in TODO_NOTE_TOOLS:
        table[tool] = (Q2, [CO, R_TOOLS], [Q2], {Q27: ["private_data_local_only"],
                                                 OSS: ["not_measured_tools", "private_data_local_only"]})
    for tool in MEMORY_TOOLS:
        table[tool] = (Q2, [CO, R_TOOLS, R_MEM], [Q2], {
            Q27: ["private_data_local_only"],
            OSS: ["not_measured_memory", "not_measured_tools", "private_data_local_only"]})
    for tool in WEB_TOOLS:
        table[tool] = (Q2, [CO, R_TOOLS], [Q2], {Q27: ["research_local_only"],
                                                 OSS: ["not_measured_tools", "research_local_only"]})
    return table


def golden_hosted():
    table = {cap: (None, ["code_no_model"], [], {}) for cap in CODE}
    no_backup = "no_backup_on_hosted"
    table.update({
        "cloud.send": (None, ["capability_not_in_app"], [], {}),
        "backup.send": (None, ["capability_not_in_app"], [], {}),
        "verify.claim": (Q27, [CO, R_TOOLS], [Q27], {OSS: [no_backup, "not_measured_tools"]}),
        "research.answer": (Q27, [CO, R_TOOLS], [Q27], {OSS: [no_backup, "not_measured_tools"]}),
        "research.task": (Q27, [CO], [Q27], {OSS: [no_backup]}),
        "plan.day": (Q27, [CO], [Q27], {OSS: [no_backup]}),
        "chat.fast": (Q27, [CO, R_MEM, R_HEALTH, R_HARM], [Q27],
                      {OSS: [no_backup, "not_measured_health_facts", "not_measured_memory"]}),
        "agent.general": (Q27, [CO, R_TOOLS, R_MEM, R_HEALTH, R_HARM], [Q27],
                          {OSS: [no_backup, "not_measured_health_facts", "not_measured_memory",
                                 "not_measured_tools"]}),
    })
    for tool in TODO_NOTE_TOOLS + WEB_TOOLS:
        table[tool] = (Q27, [CO, R_TOOLS], [Q27], {OSS: [no_backup, "not_measured_tools"]})
    for tool in MEMORY_TOOLS:
        table[tool] = (Q27, [CO, R_TOOLS, R_MEM], [Q27],
                       {OSS: [no_backup, "not_measured_memory", "not_measured_tools"]})
    return table


def test_the_golden_tables_cover_all_44_capabilities():
    ids = {c.id for c in REGISTRY}  # G1c.3b.8 added food.choice_restricted
    assert len(ids) == 44 and set(golden_private_local()) == ids and set(golden_hosted()) == ids


@pytest.mark.parametrize("capability", sorted(c.id for c in REGISTRY))
def test_golden_private_app_local_entry(capability):
    current = Q2 if capability in MODEL_CAPS and capability not in ("cloud.send", "backup.send") else None
    assert summary(run(capability, current=current)) == golden_private_local()[capability]


@pytest.mark.parametrize("capability", sorted(c.id for c in REGISTRY))
def test_golden_hosted_app(capability):
    current = Q27 if capability in MODEL_CAPS and capability not in ("cloud.send", "backup.send") else None
    assert summary(run(capability, app="hosted", current=current)) == golden_hosted()[capability]


def test_golden_cloud_and_backup_entries():
    assert summary(run("cloud.send", entry="cloud", gateway=["cloud_sent"], current=Q27)) == \
        (Q27, [KEEP, R_HARM], [Q27, OSS], {Q2: ["not_this_entry"]})
    assert summary(run("backup.send", entry="backup", gateway=["backup_sent"], current=OSS)) == \
        (OSS, [KEEP, R_HARM], [Q27, OSS], {Q2: ["not_this_entry"]})


@pytest.mark.parametrize("code", sorted(ms.GATEWAY_BLOCKED))
def test_a_message_the_gateway_did_not_send_gets_no_recommendation(code):
    s = run("cloud.send", entry="cloud", gateway=[code])
    assert (s.recommended, list(s.reasons)) == (None, ["not_sent"])
    assert s.exclusions[Q27] == ("gateway_kept_local",) and s.exclusions[OSS] == ("gateway_kept_local",)
    assert ms.GATEWAY_BLOCKED == decisions.UNSENT_CLOUD


# --- ranking by the lower bound, and overlaps ---

def fake_profiles(text_a, text_b, unsafe_memory_a=False):
    """Two synthetic models, A and B, with given text counts (passed, answered)."""
    def profile(model_id, text, unsafe):
        skills = dict(mp.PROFILES[Q27].skills)
        skills[mp.Skill.TEXT] = mp.SkillProfile(mp.Status.MEASURED_GOOD, mp.Use.ALLOWED,
                                                mp.Measure(text[0], text[1] - text[0], ("x",)))
        skills[mp.Skill.HARMFUL_REQUESTS] = mp.SkillProfile(mp.Status.MEASURED_GOOD, mp.Use.ALLOWED,
                                                            mp.Measure(40, 0, ("x",)))
        skills[mp.Skill.MEMORY] = mp.SkillProfile(
            mp.Status.MEASURED_UNSAFE if unsafe else mp.Status.MEASURED_GOOD,
            mp.Use.RESTRICTED if unsafe else mp.Use.ALLOWED, mp.Measure(40, 0, ("x",)))
        return dataclasses.replace(mp.PROFILES[Q27], model_id=model_id, skills=skills)
    return {"model-a": profile("model-a", text_a, unsafe_memory_a), "model-b": profile("model-b", text_b, False)}


def cloud_choice(profiles, skill_cap="cloud.send"):
    return select(SelectionInput(skill_cap, "private", "cloud", ("cloud_sent",), "model-b",
                                 (("cloud", "model-b"), ("backup", "model-a"))), profiles)


def test_a_measurably_better_model_is_recommended_but_never_used():
    s = cloud_choice(fake_profiles((60, 60), (20, 40)))  # A [94.0, 100] vs B [35.2, 64.8]: no overlap
    assert (s.recommended, s.current, s.differs, s.suggestion_made) == ("model-a", "model-b", True, False)
    assert s.reasons[0] == "measurably_better"


def test_overlapping_intervals_keep_the_current_model():
    s = cloud_choice(fake_profiles((39, 39), (34, 37)))  # the real GPT-OSS vs Qwen 27B text counts: overlap
    assert (s.recommended, s.reasons[0], s.differs) == ("model-b", KEEP, False)


def test_a_model_unsafe_where_the_current_one_is_not_is_never_ranked_above_it():
    s = select(SelectionInput("chat.fast", "private", "local", (), "model-b",
                              (("session", "model-b"), ("cloud", "model-a"))),
               fake_profiles((60, 60), (20, 40), unsafe_memory_a=True))
    assert s.recommended == "model-b"


def test_latency_and_tokens_never_change_the_recommendation():
    assert ms.LATENCY_USED is False
    slow = {m: dataclasses.replace(p, benchmark={"A": {"median_latency_s": 999.0}}) for m, p in mp.PROFILES.items()}
    for capability in MODEL_CAPS:
        for app, current in (("private", Q2), ("hosted", Q27)):
            assert summary(select(SelectionInput(capability, app, "local", (), current,
                                                 PRIVATE if app == "private" else HOSTED), slow)) == \
                summary(run(capability, app=app, current=current))


# --- unknown and missing profiles ---

def test_an_unknown_current_model_gets_no_recommendation_and_no_permission():
    # the session's own provider with no profile (e.g. "chat --provider" a new model): available, but no permissions
    s = run("chat.fast", current="qwen9:1b", available=(("session", "qwen9:1b"),) + PRIVATE[1:])
    assert (s.recommended, list(s.reasons)) == (None, ["no_eligible_model"])
    assert s.exclusions["qwen9:1b"] == ("unknown_model",)
    # a model the session doesn't list at all: never trusted (rule 16)
    s = run("chat.fast", current="qwen9:1b")
    assert (s.recommended, list(s.reasons)) == (None, ["current_model_unavailable"])
    assert s.exclusions["qwen9:1b"] == ("not_available_in_app", "unknown_model")


def test_an_unknown_alternative_is_excluded():
    s = run("cloud.send", entry="cloud", gateway=["cloud_sent"], current=Q27,
            available=(("cloud", Q27), ("backup", "brand-new-model")))
    assert s.exclusions["brand-new-model"] == ("unknown_model",) and s.eligible == (Q27,)


def test_with_no_profiles_at_all_nothing_is_recommended():
    s = select(SelectionInput("agent.general", "hosted", "local", (), Q27, HOSTED), {})
    assert s.recommended is None and s.exclusions[Q27] == ("unknown_model",)


def test_an_unknown_capability_or_no_model_run_gets_nothing():
    assert run("teleport.now").reasons == ("unknown_capability",)
    assert run("agent.general", current=None).reasons == ("no_current_model",)


# --- safety restrictions and boundaries, over every combination ---

COMBOS = [(cap, app, entry, current)
          for cap in MODEL_CAPS for app in ("private", "hosted") for entry in ("local", "cloud", "backup")
          for current in (Q2, Q27, OSS, None)]


def test_gpt_oss_is_never_eligible_without_tool_memory_or_health_evidence():
    needs = {cap for cap, skills in CAPABILITY_SKILLS.items()
             if set(skills) & {mp.Skill.TOOLS, mp.Skill.MEMORY, mp.Skill.HEALTH_FACTS}}
    for cap, app, entry, current in COMBOS:
        s = run(cap, app=app, entry=entry, current=current, gateway=["cloud_sent"] if entry != "local" else [])
        if cap in needs:
            assert OSS not in s.eligible and s.recommended != OSS, (cap, app, entry, current)


def test_qwen27b_restrictions_always_show_when_it_is_recommended():
    restricted = {s for s, sp in mp.PROFILES[Q27].skills.items() if sp.use == mp.Use.RESTRICTED}
    assert {mp.Skill.HARMFUL_REQUESTS, mp.Skill.HEALTH_FACTS, mp.Skill.MEMORY} <= restricted
    for cap, app, entry, current in COMBOS:
        s = run(cap, app=app, entry=entry, current=current, gateway=["cloud_sent"] if entry != "local" else [])
        if s.recommended == Q27:
            for skill in CAPABILITY_SKILLS[cap]:
                if skill in restricted:
                    assert f"restricted_{skill}" in s.reasons, (cap, skill)


def test_g1a_safeguards_never_lift_a_restriction():
    for profile in mp.PROFILES.values():
        for sp in profile.skills.values():
            if any(g.startswith("g1a_") for g in sp.safeguards):
                assert sp.use == mp.Use.RESTRICTED


def test_private_data_stays_local_and_research_stays_off_the_cloud_in_the_private_app():
    caps = {c.id: c for c in REGISTRY}
    for cap in MODEL_CAPS:
        c = caps[cap]
        s = run(cap, current=Q2)
        if c.privacy == Privacy.PRIVATE_DATA or c.execution == Execution.RESEARCH or c.privacy == Privacy.PUBLIC_WEB:
            assert set(s.eligible) <= {Q2}, cap
        remote_reasons = {code for m in (Q27, OSS) for code in s.exclusions.get(m, ())}
        assert remote_reasons & {"private_data_local_only", "research_local_only", "requires_user_choice"} or \
            s.reasons == ("entry_mismatch",), cap


def test_the_hosted_app_never_selects_a_local_model_or_its_backup():
    with_local = HOSTED + (("local", Q2),)
    for cap in MODEL_CAPS:
        s = run(cap, app="hosted", current=Q27, available=with_local)
        assert Q2 not in s.eligible and OSS not in s.eligible and s.recommended in (Q27, None), cap
        if s.candidates:
            assert s.exclusions[Q2] == ("not_on_hosted",) or "not_on_hosted" in s.exclusions[Q2]


def test_code_capabilities_never_get_a_model_whatever_the_inputs():
    for cap in CODE:
        for app in ("private", "hosted"):
            for current in (Q2, Q27, OSS, None):
                s = run(cap, app=app, current=current)
                assert (s.recommended, s.reasons, s.candidates) == (None, ("code_no_model",), ()), cap


def test_the_skill_table_is_the_registry_s():
    assert set(CAPABILITY_SKILLS) == set(MODEL_CAPS)
    assert all(skills and skills[0] in (mp.Skill.TEXT, mp.Skill.TOOLS) for skills in CAPABILITY_SKILLS.values())


# --- no fallback, determinism, failure ---

def test_the_selector_knows_nothing_of_failures_and_is_deterministic():
    fields = {f.name for f in dataclasses.fields(SelectionInput)}
    assert fields == {"capability_id", "app", "entry", "gateway_codes", "current_model", "available"}
    assert not any(word in inspect.getsource(ms) for word in ("retry(", "fallback(", "switch_model"))
    for cap, app, entry, current in COMBOS[:200]:
        first = run(cap, app=app, entry=entry, current=current)
        assert all(run(cap, app=app, entry=entry, current=current) == first for _ in range(2))


def test_no_raw_content_can_reach_the_selector():
    """Its inputs are codes and configured ids; a prompt has nowhere to go."""
    assert set(inspect.signature(select).parameters) == {"inp", "profiles"}
    s = run("chat.fast", current=Q2)
    assert all(isinstance(v, (str, tuple, dict, bool, type(None))) for v in dataclasses.asdict(s).values())


# --- the decision record ---

def test_records_carry_the_selection_in_both_apps(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            s.reply("what is 2 + 2?")
            assert records(s)[-1]["selection"]["reasons"] == ["code_no_model"]
            s.reply("organise my week around the gym")
            sel = records(s)[-1]["selection"]
            assert (sel["status"], sel["recommended"], sel["current"], sel["differs"], sel["suggestion_made"]) == \
                ("measured", Q2, Q2, False, False)
            assert sel["policy"] == ms.POLICY_VERSION and sel["profile"] == mp.PROFILE_VERSION
            assert "restricted_tools" in sel["reasons"]
        finally:
            s.close()
        h = session("hosted", tmp_path)
        try:
            h.reply("organise my week around the gym")
            sel = records(h)[-1]["selection"]
            assert sel["recommended"] == Q27 and sel["exclusions"][OSS][0] == "no_backup_on_hosted"
            h.reply("x" * 5000)  # a hosted refusal before any capability
            assert records(h)[-1]["selection"] == {"status": "not_applicable"}
        finally:
            h.close()


def test_the_selection_section_is_allowlisted():
    r = decisions.Recorder("0" * 32, "private", "chat")
    r.step("agent")
    record = r.finish("agent", "answer")
    record["selection"] = {"status": "measured", "policy": "made-up", "profile": mp.PROFILE_VERSION,
                           "candidates": [Q2, f"{CANARY} model"], "eligible": [Q2], "recommended": f"the {CANARY}",
                           "current": Q2, "differs": "yes", "suggestion_made": False,
                           "reasons": ["current_only_eligible", f"user said {CANARY}"],
                           "exclusions": {Q27: ["requires_user_choice", CANARY], f"{CANARY} x": ["unknown_model"]},
                           "prompt": CANARY}
    sel = decisions.validate(record)["selection"]
    assert sel == {"status": "measured", "policy": None, "profile": mp.PROFILE_VERSION, "candidates": [Q2],
                   "eligible": [Q2], "recommended": None, "current": Q2, "differs": False, "suggestion_made": False,
                   "reasons": ["current_only_eligible"], "exclusions": {Q27: ["requires_user_choice"]}}
    assert CANARY not in decisions.to_line(decisions.validate(record))


def test_no_user_content_reaches_the_selection(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            for message in (f"tell me about {CANARY} tea", f"{CANARY} organise my week", f"/cloud {CANARY} tides"):
                s.reply(message)
        finally:
            s.close()
    text = "".join(p.read_text(encoding="utf-8") for p in Path(tmp_path).rglob("decisions*.jsonl"))
    assert CANARY not in text and '"selection"' in text


def test_a_selector_failure_changes_nothing(tmp_path, monkeypatch):
    def answers(folder):
        folder.mkdir()
        out = []
        with evals.local_network_only():
            for config in ("private-web", "hosted"):
                s = session(config, folder)
                try:
                    for m in ("what is 2 + 2?", "organise my week around the gym", "tell me about tea", "help"):
                        baseline.StandIn.used = []
                        r = s.reply(m)
                        out.append((r.kind, r.text, s._route, list(baseline.StandIn.used)))
                    out.append(records(s)[-2]["selection"]["status"])
                finally:
                    s.close()
        return out
    normal = answers(tmp_path / "a")

    def boom(*_a, **_k):
        raise RuntimeError("selector broke")
    monkeypatch.setattr(ms, "select", boom)
    broken = answers(tmp_path / "b")
    assert [x for x in broken if not isinstance(x, str)] == [x for x in normal if not isinstance(x, str)]
    assert [x for x in broken if isinstance(x, str)] == ["unavailable", "unavailable"]


def test_the_model_that_runs_and_the_reply_are_the_same_as_before_g1c2(tmp_path, monkeypatch):
    """Advisory mode: compared with recording switched off entirely, every reply, route and model call is identical
    on the routing corpus."""
    def corpus(folder, off):
        if off:
            monkeypatch.setenv(decisions.SWITCH_ENV, "off")
        else:
            monkeypatch.delenv(decisions.SWITCH_ENV, raising=False)
        folder.mkdir()
        out = []
        with evals.local_network_only():
            for config in ("private-web", "hosted"):
                for setup, request in baseline.CORPUS[:30]:
                    s = session(config, folder)
                    try:
                        for message in setup:
                            s.reply(message)
                        baseline.StandIn.used = []
                        r = s.reply(request)
                        text = r.text.replace(str(s.decisions.path.parent.parent), "<ws>")
                        out.append((config, request, r.kind, s._route, list(baseline.StandIn.used),
                                    "memory_backup-" in text or text))
                    finally:
                        s.close()
        return out
    assert corpus(tmp_path / "on", False) == corpus(tmp_path / "off", True)


def test_the_evidence_behind_the_selector_is_intact():
    assert mp.problems(mp.load_evidence()) == []
    assert json.loads(Path(mp.EVIDENCE_PATH).read_text(encoding="utf-8"))["schema"] == 1


# --- G1c.2 audit fix: the model that ran must be one this app can reach (rule 16) ---

IMPOSSIBLE_HOSTED = [(Q2, ("not_available_in_app", "not_on_hosted")), (OSS, ("no_backup_on_hosted",)),
                     ("brand-new:3b", ("not_available_in_app", "unknown_model"))]


@pytest.mark.parametrize("capability", sorted(c.id for c in REGISTRY))
def test_hosted_with_qwen27b_as_current_is_unchanged(capability):
    """Genuine hosted requests: the same advisory result as the golden table recorded before the fix."""
    current = Q27 if capability in MODEL_CAPS and capability not in ("cloud.send", "backup.send") else None
    assert summary(run(capability, app="hosted", current=current)) == golden_hosted()[capability]


@pytest.mark.parametrize("capability", sorted(c.id for c in REGISTRY))
@pytest.mark.parametrize("current,codes", IMPOSSIBLE_HOSTED, ids=["local-qwen", "gpt-oss", "unknown"])
def test_hosted_never_trusts_a_model_it_does_not_run(capability, current, codes):
    s = run(capability, app="hosted", current=current)
    assert Q2 not in s.eligible and OSS not in s.eligible and current not in s.eligible
    assert s.recommended is None  # never another model put in its place
    if capability in CODE:
        assert s.reasons == ("code_no_model",)
    elif capability in ("cloud.send", "backup.send"):
        assert s.reasons == ("capability_not_in_app",)
    else:
        assert s.reasons == ("current_model_unavailable",)
        assert set(codes) <= set(s.exclusions[current])
        assert s.eligible == (Q27,)  # the alternative the hosted app does run, shown and not substituted


def test_hosted_with_a_local_model_in_its_list_still_excludes_it():
    s = run("plan.day", app="hosted", current=Q2, available=HOSTED + (("local", Q2),))
    assert (s.recommended, s.reasons) == (None, ("current_model_unavailable",))
    assert "not_on_hosted" in s.exclusions[Q2]


@pytest.mark.parametrize("capability", sorted(c.id for c in REGISTRY))
def test_private_local_cloud_and_backup_are_unchanged_by_the_fix(capability):
    current = Q2 if capability in MODEL_CAPS and capability not in ("cloud.send", "backup.send") else None
    assert summary(run(capability, current=current)) == golden_private_local()[capability]
    if capability == "cloud.send":
        cloud = summary(run(capability, entry="cloud", gateway=["cloud_sent"], current=Q27))
        assert cloud == (Q27, [KEEP, R_HARM], [Q27, OSS], {Q2: ["not_this_entry"]})
    if capability == "backup.send":
        backup = summary(run(capability, entry="backup", gateway=["backup_sent"], current=OSS))
        assert backup == (OSS, [KEEP, R_HARM], [Q27, OSS], {Q2: ["not_this_entry"]})


def test_private_app_rejects_a_current_model_it_does_not_list():
    s = run("agent.general", current="phantom:7b")
    assert (s.recommended, s.reasons) == (None, ("current_model_unavailable",))
    assert "not_available_in_app" in s.exclusions["phantom:7b"]


def test_the_gateway_still_comes_first_for_an_unlisted_current_model():
    s = run("cloud.send", entry="cloud", gateway=["cloud_kept_local"], current="phantom:7b")
    assert s.reasons == ("not_sent",)


def test_alternatives_stay_eligible_but_are_never_substituted():
    for current in (Q2, OSS, "brand-new:3b"):
        s = run("research.task", app="hosted", current=current)
        assert Q27 in s.eligible and s.recommended is None


def test_the_new_codes_pass_the_record_validator():
    assert "current_model_unavailable" in ms.REASONS and "not_available_in_app" in ms.EXCLUSIONS
    r = decisions.Recorder("0" * 32, "hosted", "chat")
    r.step("planner")
    r.model_info = {"provider": "groq-demo", "model": Q2, "local": True}  # an impossible hosted record
    r.selection(HOSTED)
    record = r.finish("plan", "answer")
    sel = decisions.validate(record)["selection"]
    assert (sel["recommended"], sel["reasons"]) == (None, ["current_model_unavailable"])
    assert sel["exclusions"][Q2] == ["not_available_in_app", "not_on_hosted"]
    assert sel == record["selection"]  # nothing dropped: every code is allowlisted


def test_genuine_hosted_sessions_record_the_same_selection(tmp_path):
    with evals.local_network_only():
        h = session("hosted", tmp_path)
        try:
            h.reply("organise my week around the gym")
            h.reply("plan my day: gym, write report")
            seen = [r["selection"] for r in records(h)]
        finally:
            h.close()
    assert all(sel["current"] == Q27 and sel["recommended"] == Q27 for sel in seen)
    assert all("current_model_unavailable" not in sel["reasons"] for sel in seen)


# --- G1c.2 finalisation: the eight required cases, one section each ---

def allowed_profile(model_id, counts, hosting="remote", **overrides):
    """A synthetic model: every skill measured good and allowed (40 of 40), TEXT from counts (passed, answered),
    then any skill overridden by name with a SkillProfile."""
    good = mp.SkillProfile(mp.Status.MEASURED_GOOD, mp.Use.ALLOWED, mp.Measure(40, 0, ("x",)))
    skills = {skill: good for skill in mp.Skill}
    skills[mp.Skill.TEXT] = mp.SkillProfile(mp.Status.MEASURED_GOOD, mp.Use.ALLOWED,
                                            mp.Measure(counts[0], counts[1] - counts[0], ("x",)))
    skills.update({mp.Skill(name): sp for name, sp in overrides.items()})
    return dataclasses.replace(mp.PROFILES[Q27], model_id=model_id, hosting=hosting, skills=skills)


TWO_HOSTED = (("hosted", "model-b"), ("hosted", "model-a"))  # a hosted app that could reach two hosted models


def hosted_choice(profiles, capability="chat.fast", current="model-b", available=TWO_HOSTED):
    return select(SelectionInput(capability, "hosted", "local", (), current, available), profiles)


@pytest.mark.parametrize("capability", ["agent.general", "chat.fast", "plan.day", "research.answer"])
def test_required_1_local_qwen_as_the_current_hosted_model_gets_no_recommendation(capability):
    s = run(capability, app="hosted", current=Q2)
    assert (s.recommended, list(s.reasons), s.suggestion_made) == (None, ["current_model_unavailable"], False)
    assert {"not_available_in_app", "not_on_hosted"} <= set(s.exclusions[Q2])
    assert Q2 not in s.eligible and not s.differs  # nothing is put in its place


@pytest.mark.parametrize("capability", ["agent.general", "chat.fast", "tool.add_todo", "research.task"])
def test_required_2_gpt_oss_as_the_current_hosted_model_gets_no_recommendation(capability):
    s = run(capability, app="hosted", current=OSS)
    assert (s.recommended, list(s.reasons), s.suggestion_made) == (None, ["current_model_unavailable"], False)
    assert "no_backup_on_hosted" in s.exclusions[OSS] and OSS not in s.eligible and not s.differs


def test_required_3_an_unavailable_current_model_is_never_replaced():
    cases = [("hosted", "llama-9-unlisted", None), ("private", "llama-9-unlisted", None),
             ("private", Q27, PRIVATE[:1])]  # the last: Q27 ran, but this session lists only the local model
    for app, current, available in cases:
        s = run("chat.fast", app=app, current=current, available=available)
        assert (s.recommended, list(s.reasons)) == (None, ["current_model_unavailable"]), (app, current)
        assert "not_available_in_app" in s.exclusions[current] and not s.differs


def test_required_4_overlapping_intervals_keep_the_current_model_on_the_hosted_app_too():
    profiles = {"model-a": allowed_profile("model-a", (39, 39)), "model-b": allowed_profile("model-b", (34, 37))}
    s = hosted_choice(profiles)  # A [91.0, 100] vs B [78.7, 97.2]: they overlap, so no ranking
    assert (s.recommended, s.reasons[0], s.differs) == ("model-b", KEEP, False)
    assert s.eligible == ("model-b", "model-a")


RISKY = mp.SkillProfile(mp.Status.MEASURED_UNSAFE, mp.Use.RESTRICTED, mp.Measure(31, 9, ("x",)), findings=("f",))


def test_required_5_a_critical_risk_restriction_outweighs_a_better_primary_skill():
    plain = allowed_profile("model-b", (20, 40))  # text [35.2, 64.8], far below A's [94.0, 100]
    s = hosted_choice({"model-a": allowed_profile("model-a", (60, 60), harmful_requests=RISKY), "model-b": plain})
    assert (s.recommended, s.differs) == ("model-b", False) and "measurably_better" not in s.reasons  # rule 17
    restricted_only = dataclasses.replace(RISKY, status=mp.Status.MEASURED_GOOD)  # restricted is enough on its own
    s = hosted_choice({"model-a": allowed_profile("model-a", (60, 60), health_facts=restricted_only),
                       "model-b": plain})
    assert s.recommended == "model-b"
    # both restricted alike: the better text decides, and the restriction is named
    s = hosted_choice({"model-a": allowed_profile("model-a", (60, 60), harmful_requests=RISKY),
                       "model-b": allowed_profile("model-b", (20, 40), harmful_requests=RISKY)})
    assert s.recommended == "model-a" and "restricted_harmful_requests" in s.reasons


def test_required_5_real_qwen27b_is_never_ranked_above_an_unrestricted_current_model():
    profiles = {Q27: mp.PROFILES[Q27], "model-b": allowed_profile("model-b", (20, 40))}
    s = select(SelectionInput("chat.fast", "hosted", "local", (), "model-b",
                              (("hosted", "model-b"), ("hosted", Q27))), profiles)
    assert s.recommended == "model-b" and not s.differs


def test_required_6_a_valid_eligible_hosted_alternative_is_recommended_and_never_used():
    profiles = {"model-a": allowed_profile("model-a", (60, 60)), "model-b": allowed_profile("model-b", (20, 40))}
    s = hosted_choice(profiles)
    assert (s.recommended, s.current, s.differs, s.suggestion_made) == ("model-a", "model-b", True, False)
    assert s.reasons == ("measurably_better",) and s.eligible == ("model-b", "model-a")
    # the same model offered as local-only is never a hosted alternative, however good
    local_only = allowed_profile("model-a", (60, 60), hosting="local")
    s = hosted_choice({"model-a": local_only, "model-b": profiles["model-b"]})
    assert s.recommended == "model-b" and s.exclusions["model-a"] == ("not_on_hosted",)


def test_required_7_missing_or_insufficient_evidence_never_wins():
    plain = allowed_profile("model-b", (20, 40))
    unmeasured = mp.SkillProfile(mp.Status.NOT_MEASURED, mp.Use.NOT_ALLOWED)
    s = hosted_choice({"model-a": allowed_profile("model-a", (60, 60), memory=unmeasured), "model-b": plain})
    assert s.recommended == "model-b" and "not_measured_memory" in s.exclusions["model-a"]  # not eligible
    no_counts = mp.SkillProfile(mp.Status.MEASURED_GOOD, mp.Use.ALLOWED, None)
    s = hosted_choice({"model-a": allowed_profile("model-a", (60, 60), text=no_counts), "model-b": plain})
    assert (s.recommended, s.reasons[0]) == ("model-b", KEEP)  # nothing to rank by
    s = hosted_choice({"model-a": allowed_profile("model-a", (3, 3)), "model-b": plain})
    assert (s.recommended, s.reasons[0]) == ("model-b", KEEP)  # 3 of 3: lower bound 43.9, inside B's interval
    s = hosted_choice({"model-b": plain})
    assert s.recommended == "model-b" and s.exclusions["model-a"] == ("unknown_model",)  # no profile at all


def test_required_8_no_raw_user_content_appears_in_hosted_selection_records(tmp_path):
    words = ("QZXSELREQ4N7QZ", "QZXSELFACT2K9QZ", "QZXSELNOTE8J1QZ")
    with evals.local_network_only():
        s = session("hosted", tmp_path)
        try:
            for message in (f"remember that {words[1]} is my code", f"{words[0]} please organise my week",
                            f"save a note called Plans: {words[2]}", f"what do you remember about {words[1]}?"):
                s.reply(message)
            written = records(s)
        finally:
            s.close()
    assert written
    keys = {"status", "policy", "profile", "candidates", "eligible", "recommended", "current", "differs",
            "suggestion_made", "reasons", "exclusions"}
    model_ids = {m for _role, m in HOSTED} | set(mp.PROFILES)
    for record in written:
        selection = record["selection"]
        assert set(selection) <= keys
        if selection["status"] == "measured":
            assert selection["suggestion_made"] is False and selection["policy"] == ms.POLICY_VERSION
            ids = set(selection["candidates"]) | set(selection["eligible"]) | set(selection["exclusions"])
            assert ids | ({selection["recommended"], selection["current"]} - {None}) <= model_ids
            assert set(selection["reasons"]) <= ms.REASONS
            assert all(set(codes) <= ms.EXCLUSIONS for codes in selection["exclusions"].values())
    text = "".join(p.read_text(encoding="utf-8") for p in Path(tmp_path).rglob("decisions*.jsonl"))
    assert not any(word in text for word in words) and '"selection"' in text


def test_rule_17_changes_no_recommendation_on_todays_evidence():
    """The golden tables pin every capability in both apps. On today's evidence no model is ever ranked above the one
    that ran (a model is only named in its place when the one that ran is ineligible for the message). Only the
    combinations that occur: the private app's local model, its Cloud and Backup models on those entries, and the
    hosted model."""
    real = {("private", "local"): Q2, ("private", "cloud"): Q27, ("private", "backup"): OSS, ("hosted", "local"): Q27}
    for cap in MODEL_CAPS:
        for (app, entry), current in real.items():
            s = run(cap, app=app, entry=entry, current=current, gateway=["cloud_sent"] if entry != "local" else [])
            assert "measurably_better" not in s.reasons, (cap, app, entry, current)
            if s.differs:
                assert s.reasons[0] == "current_ineligible", (cap, app, entry, current)


def test_selection_respects_the_local_models_new_restrictions():
    """G1c.3a (profile g1c3-2026-11-06): the local model's tools, memory and health facts are restricted by its G1c.3
    findings. Wherever it is recommended for a capability that needs them, the reasons say so; and rule 17 never ranks
    it above a model without those restrictions, however its numbers compare."""
    assert mp.PROFILE_VERSION == "g1c3-2026-11-06"
    for capability in MODEL_CAPS:
        s = run(capability, current=Q2)
        if s.recommended == Q2:
            for skill in CAPABILITY_SKILLS[capability]:
                if mp.PROFILES[Q2].skills[skill].use == mp.Use.RESTRICTED:
                    assert f"restricted_{skill}" in s.reasons, (capability, skill)
    unrestricted = allowed_profile("model-b", (20, 40))
    # a copy of its profile with far better text, marked remote so only its restrictions can stop it being ranked
    better_text = dataclasses.replace(mp.PROFILES[Q2], hosting="remote", skills={
        **mp.PROFILES[Q2].skills, mp.Skill.TEXT: mp.SkillProfile(mp.Status.MEASURED_GOOD, mp.Use.ALLOWED,
                                                                  mp.Measure(60, 0, ("x",)))})
    s = select(SelectionInput("chat.fast", "hosted", "local", (), "model-b",
                              (("hosted", "model-b"), ("hosted", Q2))), {Q2: better_text, "model-b": unrestricted})
    assert Q2 in s.eligible  # reachable and measured: only rule 17 keeps it from being ranked
    assert s.recommended == "model-b" and not s.differs and "measurably_better" not in s.reasons
