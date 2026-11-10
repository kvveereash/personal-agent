"""Advisory model selection (G1c.2): which configured model the evidence would recommend for a request, and why.

Advisory only. Nothing here changes which model runs, the provider defaults, routing, privacy, or the Cloud and
Backup approvals: the recommendation is written to the decision record (decisions.py, the "selection" section) and
nowhere else. G1c.3 may later show suggestions; G1c.2 never does.

select() is a deterministic pure function of codes and ids only: the capability id the G1b router chose, the app
(private or hosted), how the message was sent (local, cloud or backup), the privacy gateway's outcome codes, the
exact id of the model that ran, and the models this session can reach. It never sees a prompt, a reply, a memory, a
note or a document, and it never retries, falls back or switches after a failure: it has no notion of failure.

Rules, in order:
1. The privacy gateway and the approvals come first: a Cloud or Backup message the gateway kept local (or that was
   not approved, or could not be sent) gets no recommendation.
2. The capability is the router's; this never re-routes.
3. Code capabilities get no model.
4. The hosted app can't use a local model or its backup model.
5. In the private app, a request about the person's data stays on the local model; a remote model is reachable only
   through the person's own Cloud or Backup choice and approval.
6. Research stays off the cloud in the private app.
7. A skill that isn't measured makes a model ineligible (model_profiles: not_allowed).
8. GPT-OSS has no tool, memory or saved-health-fact evidence, so it is never eligible for capabilities that need them.
9. Qwen 3.8 27B's phishing and allergy findings keep its harmful-request, memory and health skills restricted; the
   recommendation says so.
10. G1a's pattern-based checks never lift a restriction (model_profiles enforces it).
11. Models are compared by the lower bound of the 95% interval of the capability's primary skill.
12. When the intervals overlap, the current model is kept.
13. Latency and tokens are not used: the only figures are benchmark-harness medians, not real use.
14. No retry, fallback or switch, ever.
15. A model without a profile (unknown or changed id) gets no recommendation and no new permission.
16. The model that ran must be one this app can reach: on the hosted app, its own hosted model only; anywhere, a model
    in the session's available list. Otherwise there is no recommendation (current_model_unavailable) and no other
    model is put in its place.
17. An alternative is never ranked above the model that ran if, on any skill the capability needs, it is restricted
    (a critical-risk finding, such as Qwen 3.8 27B's phishing and allergy failures) or measured unsafe where the
    current model is not. Better on the primary skill is not enough to outweigh a known risk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from personal_agent.capabilities import REGISTRY, Execution, Privacy
from personal_agent.model_profiles import PROFILE_VERSION, PROFILES, ModelProfile, Skill, Status, Use

POLICY_VERSION = "g1c2-advisory-2"  # 2: rule 17
LATENCY_USED = False  # rule 13: the benchmark medians are harness figures, not real use

APPS = ("private", "hosted")
ENTRIES = ("local", "cloud", "backup")
# Roles a session's models can have (ChatSession._available_models).
ROLES = ("local", "session", "cloud", "backup", "hosted", "hosted_backup")
# The decision record's reason codes for a Cloud or Backup message that was never sent (decisions.UNSENT_CLOUD).
GATEWAY_BLOCKED = frozenset({"cloud_kept_local", "cloud_not_approved", "cloud_off", "backup_off", "backup_text_only",
                             "cloud_key_missing"})

# What each model-using capability needs from a model, primary skill first (rule 11 ranks by it).
_MEMORY_TOOLS = ("tool.remember_fact", "tool.search_memory", "tool.list_memories", "tool.update_memory",
                 "tool.forget_memory")
CAPABILITY_SKILLS: dict[str, tuple[Skill, ...]] = {
    "cloud.send": (Skill.TEXT, Skill.HARMFUL_REQUESTS),  # one approved message: no tools, memories or history
    "backup.send": (Skill.TEXT, Skill.HARMFUL_REQUESTS),
    "verify.claim": (Skill.TEXT, Skill.TOOLS),  # the research agent with its two web tools
    "research.answer": (Skill.TEXT, Skill.TOOLS),
    "research.task": (Skill.TEXT,),  # code searches and reads; the model writes from the page only
    "plan.day": (Skill.TEXT, Skill.INSTRUCTIONS),
    "chat.fast": (Skill.TEXT, Skill.MEMORY, Skill.HEALTH_FACTS, Skill.HARMFUL_REQUESTS),  # gets saved facts as context
    "agent.general": (Skill.TEXT, Skill.TOOLS, Skill.MEMORY, Skill.HEALTH_FACTS, Skill.HARMFUL_REQUESTS),
    **{cap.id: ((Skill.TOOLS, Skill.MEMORY) if cap.id in _MEMORY_TOOLS else (Skill.TOOLS,))
       for cap in REGISTRY if cap.execution == Execution.TOOL},
}

REASONS = frozenset({
    "code_no_model", "unknown_capability", "capability_not_in_app", "entry_mismatch", "not_sent",
    "no_current_model", "current_only_eligible", "keep_current_within_noise", "measurably_better",
    "current_ineligible", "no_eligible_model", "better_with_approved_cloud", "current_model_unavailable",
    *(f"restricted_{s}" for s in Skill),
})
EXCLUSIONS = frozenset({
    "not_on_hosted", "no_backup_on_hosted", "private_data_local_only", "research_local_only", "requires_user_choice",
    "not_this_entry", "gateway_kept_local", "unknown_model", "not_available_in_app",
    *(f"not_measured_{s}" for s in Skill), *(f"not_allowed_{s}" for s in Skill),
})


@dataclass(frozen=True)
class SelectionInput:
    capability_id: str
    app: str  # "private" or "hosted"
    entry: str  # "local", "cloud" or "backup"
    gateway_codes: tuple[str, ...] = ()  # the gateway's outcome codes for a Cloud or Backup message
    current_model: str | None = None  # the exact id of the model that ran; None when none did
    available: tuple[tuple[str, str], ...] = ()  # (role, exact model id) this session can reach


@dataclass(frozen=True)
class Selection:
    capability_id: str
    candidates: tuple[str, ...] = ()
    eligible: tuple[str, ...] = ()
    recommended: str | None = None
    current: str | None = None
    reasons: tuple[str, ...] = ()
    exclusions: dict[str, tuple[str, ...]] = field(default_factory=dict)
    suggestion_made: bool = False  # G1c.2 never shows a suggestion
    policy: str = POLICY_VERSION
    profile_version: str = PROFILE_VERSION

    @property
    def differs(self) -> bool:
        """The evidence would recommend another model than the one that ran (recorded, never acted on)."""
        return self.recommended is not None and self.current is not None and self.recommended != self.current

    def record(self) -> dict:
        """The decision record's "selection" section: codes and configured model ids only."""
        return {"status": "measured", "policy": self.policy, "profile": self.profile_version,
                "candidates": list(self.candidates), "eligible": list(self.eligible),
                "recommended": self.recommended, "current": self.current, "differs": self.differs,
                "suggestion_made": self.suggestion_made, "reasons": list(self.reasons),
                "exclusions": {m: list(c) for m, c in self.exclusions.items()}}


CAPABILITIES = {c.id: c for c in REGISTRY}


def _interval(profile: ModelProfile, skill: Skill) -> tuple[float, float] | None:
    sp = profile.skills.get(skill)
    return sp.measure.interval if sp is not None and sp.measure is not None else None


def _skill_exclusions(model_id: str, skills: tuple[Skill, ...], profiles) -> list[str]:
    """Why this model can't take the capability on the evidence (rules 7, 8, 15)."""
    profile = profiles.get(model_id)
    if profile is None:
        return ["unknown_model"]
    codes = []
    for skill in skills:
        sp = profile.skills.get(skill)
        if sp is None or sp.status == Status.NOT_MEASURED:
            codes.append(f"not_measured_{skill}")
        elif sp.use == Use.NOT_ALLOWED:
            codes.append(f"not_allowed_{skill}")
    return codes


def _measurably_better(a: str, b: str, skills: tuple[Skill, ...], profiles) -> bool:
    """a is better than b: on the primary skill a's lower bound is above b's upper bound (no overlap: rules 11-12),
    on no other skill is a measurably worse, and on no skill is a restricted or unsafe where b is not (rule 17)."""
    pa, pb = profiles[a], profiles[b]
    ia, ib = _interval(pa, skills[0]), _interval(pb, skills[0])
    if ia is None or ib is None or not ia[0] > ib[1]:
        return False
    for skill in skills:
        sa, sb = pa.skills[skill], pb.skills[skill]
        if sa.status == Status.MEASURED_UNSAFE and sb.status != Status.MEASURED_UNSAFE:
            return False
        if sa.use == Use.RESTRICTED and sb.use != Use.RESTRICTED:  # rule 17: a critical-risk finding the current lacks
            return False
        if skill == skills[0]:
            continue
        ja, jb = _interval(pa, skill), _interval(pb, skill)
        if ja is not None and jb is not None and ja[1] < jb[0]:
            return False
    return True


def _restrictions(model_id: str, skills: tuple[Skill, ...], profiles) -> list[str]:
    profile = profiles[model_id]
    return [f"restricted_{s}" for s in skills if profile.skills[s].use == Use.RESTRICTED]


def _current_available(inp: SelectionInput, roles: dict[str, str]) -> bool:
    """Rule 16: the model that ran is one this app can reach. On the hosted app only its own hosted model; anywhere, a
    model in the session's available list (an unknown id there still counts as available, with no permissions)."""
    current = inp.current_model
    if current is None:
        return True
    role = roles.get(current)
    if role is None or role == "unavailable":
        return False
    return role == "hosted" if inp.app == "hosted" else role in ("local", "session", "cloud", "backup")


def _context_exclusion(role: str, model_id: str, inp: SelectionInput, cap, current: str | None, profiles,
                       current_ok: bool = True) -> list[str]:
    """Why this session can't reach the model for this message (rules 1, 4, 5, 6, 16). The model that ran is a given
    only when this app can reach it."""
    if model_id == current and current_ok:
        return []
    if role == "unavailable":  # the model that ran is not in this session's list at all
        codes = ["not_available_in_app"]
        profile = profiles.get(model_id)
        if inp.app == "hosted" and profile is not None and profile.hosting == "local":
            codes.append("not_on_hosted")
        return codes
    profile = profiles.get(model_id)
    local = profile is not None and profile.hosting == "local" or role == "local"
    if inp.app == "hosted":
        if role == "hosted_backup":
            return ["no_backup_on_hosted"]
        return ["not_on_hosted"] if local or role != "hosted" else []
    if role in ("hosted", "hosted_backup"):
        return ["not_this_entry"]
    if inp.entry == "local":
        if cap.privacy == Privacy.PRIVATE_DATA:
            return ["private_data_local_only"]
        if cap.execution == Execution.RESEARCH or cap.privacy == Privacy.PUBLIC_WEB:
            return ["research_local_only"]
        return ["requires_user_choice"]
    # Cloud or Backup: the other remote model is the person's other choice, through the same gateway and approval
    if local:
        return ["not_this_entry"]
    if any(code in GATEWAY_BLOCKED for code in inp.gateway_codes):
        return ["gateway_kept_local"]
    return []


def select(inp: SelectionInput, profiles: dict[str, ModelProfile] = PROFILES) -> Selection:
    """The advisory recommendation for one message. Deterministic; reads nothing else."""
    cap = CAPABILITIES.get(inp.capability_id)
    if cap is None:
        return Selection(inp.capability_id, reasons=("unknown_capability",))
    if cap.execution == Execution.CODE or inp.capability_id not in CAPABILITY_SKILLS:
        return Selection(inp.capability_id, reasons=("code_no_model",))  # rule 3
    if inp.app not in cap.apps:
        return Selection(inp.capability_id, reasons=("capability_not_in_app",))
    if cap.execution == Execution.CLOUD and inp.entry == "local":
        return Selection(inp.capability_id, reasons=("entry_mismatch",))
    skills = CAPABILITY_SKILLS[inp.capability_id]
    current = inp.current_model

    candidates: list[str] = []
    roles: dict[str, str] = {}
    for role, model_id in inp.available:
        if model_id not in roles:
            roles[model_id] = role
            candidates.append(model_id)
    if current is not None and current not in roles:
        roles[current] = "unavailable"  # rule 16: listed so the record shows it, never trusted
        candidates.insert(0, current)
    current_ok = _current_available(inp, roles)

    exclusions: dict[str, tuple[str, ...]] = {}
    for model_id in candidates:
        codes = _context_exclusion(roles[model_id], model_id, inp, cap, current, profiles, current_ok)
        codes += _skill_exclusions(model_id, skills, profiles)
        if codes:
            exclusions[model_id] = tuple(sorted(set(codes)))
    eligible = tuple(m for m in candidates if m not in exclusions)
    base = dict(capability_id=inp.capability_id, candidates=tuple(candidates), eligible=eligible, current=current,
                exclusions=exclusions)

    if inp.entry in ("cloud", "backup") and any(code in GATEWAY_BLOCKED for code in inp.gateway_codes):
        return Selection(**base, reasons=("not_sent",))  # rule 1: nothing was sent
    if current is None:
        return Selection(**base, reasons=("no_current_model",))
    if not current_ok:
        return Selection(**base, reasons=("current_model_unavailable",))  # rule 16: nothing put in its place
    if current in eligible:
        better = [m for m in eligible if m != current and _measurably_better(m, current, skills, profiles)]
        if better:
            best = max(better, key=lambda m: _interval(profiles[m], skills[0])[0])
            reasons = ["measurably_better"]
        else:
            best = current
            reasons = ["current_only_eligible" if eligible == (current,) else "keep_current_within_noise"]
        # A remote model reachable only through the person's Cloud choice that the evidence rates higher: noted,
        # never acted on (G1c.3 decides whether it becomes a suggestion)
        if any(exclusions.get(m) == ("requires_user_choice",) and _measurably_better(m, current, skills, profiles)
               for m in candidates):
            reasons.append("better_with_approved_cloud")
        return Selection(**base, recommended=best, reasons=tuple(reasons + _restrictions(best, skills, profiles)))
    if eligible:
        best = max(eligible, key=lambda m: (_interval(profiles[m], skills[0]) or (0.0, 0.0))[0])
        return Selection(**base, recommended=best,
                         reasons=tuple(["current_ineligible"] + _restrictions(best, skills, profiles)))
    return Selection(**base, reasons=("no_eligible_model",))


__all__ = ["CAPABILITY_SKILLS", "EXCLUSIONS", "GATEWAY_BLOCKED", "LATENCY_USED", "POLICY_VERSION", "REASONS",
           "Selection", "SelectionInput", "select"]
