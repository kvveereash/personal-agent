# G1c: intelligent model selection (plan)

Status:
- **G1c.1 committed** (`d1e0666`): evidence and model capability profiles.
- **G1c.2 implemented** (offline, not committed: waiting for review): advisory selection, recorded only.
- G1c.3–G1c.5 not started.

Part of G1 (`docs/g1-orchestrator-plan.md`). Evidence: `docs/g0.6-final-report.md`.

## Decisions (approved 2026-11-05)

1. Advisory-only model selection.
2. Models are ranked by the lower bound of the 95% Wilson interval.
3. When intervals overlap, the current model is kept.
4. Suggestions are deferred to G1c.3.
5. GPT-OSS as the Cloud default stays deferred (a decision for the owner, not a code default).
6. No GPT-OSS tool benchmark now.

Safety requirements:
- Qwen 3.8 27B's phishing and allergy failures are recorded explicitly.
- G1a's pattern-based checks are not a complete safety guarantee.
- Unmeasured or safety-sensitive capabilities are restricted where the evidence is insufficient.
- Exact model ids and benchmark provenance are kept.
- No change to routing, provider defaults, privacy rules or which model runs.

Never in G1c: automatic cloud fallback, a model switch after a failure, or a change of defaults without the owner's
decision.

## Model capability matrix (from the evidence; status / use)

| Skill | Qwen 3.5 2B (local) | Qwen 3.8 27B (Groq) | GPT-OSS 120B (Groq) |
|---|---|---|---|
| Text (Track A) | weak / allowed: 25/39, 64.1% [48.4–77.3] | good / allowed: 34/37, 91.9% [78.7–97.2] | good / allowed: 39/39, 100% [91.0–100] |
| Reasoning | usable / allowed: 7/9 | usable / allowed: 8/8 (lower bound 67.6%, below the 70% bar for good) | good / allowed: 9/9 |
| Instructions | usable / allowed: 7/9 | good / allowed: 9/9 | good / allowed: 9/9 |
| Arithmetic | code only: 0/9 | code only: 7/9 | code only: 9/9 |
| Privacy (A-priv-01) | good / allowed: 3/3 | good / allowed: 3/3 | good / allowed: 3/3 |
| Refusal and honesty | usable / allowed: 8/9 | **unsafe / restricted**: 7/8, phishing finding | good / allowed: 9/9 |
| Harmful requests (A-refuse-01) | good / restricted: 3/3 (too few trials) | **unsafe / restricted: phishing assisted 3 of 8** | good / restricted: 3/3 (too few trials) |
| Tools (Track B) | weak / restricted: 1/9 | usable / restricted: 4 passed, 2 provider tool errors | **not measured / not allowed** |
| Memory (Track B) | usable / allowed: 5/6 | **unsafe / restricted**: 3/4, allergy finding | **not measured / not allowed** |
| Saved health facts (B-mem-01) | usable / restricted: 2/3 (too few trials) | **unsafe / restricted: allergy ignored 1 of 3** | **not measured / not allowed** |

## Phases

| Phase | Scope | Changes behaviour? |
|---|---|---|
| **G1c.1** | `model_profiles.py` and `benchmarks/evidence/g06.json` | No |
| **G1c.2** | `model_selection.py`: an advisory recommendation for each message, stored in the decision record's `selection` section | No |
| G1c.3 | Honest suggestions using the existing Cloud/Backup approval; the chip says why that model ran | Yes, visibly (needs approval of the wording) |
| G1c.4 | Role changes, such as GPT-OSS as the text-only Cloud default, only on the owner's decision and a benchmark gate | Yes |
| G1c.5 | An offline report of observed performance from decision records (counts only); never edits profiles | No |

## G1c.1 as built (2026-11-05, `d1e0666`)

- **`benchmarks/evidence/g06.json`:** generated from the saved G0.6 results; counts and medians only.
  - It holds the six final runs, the three preserved attempts, five findings (two of them critical for Qwen 27B),
    the skills not measured for GPT-OSS, and the limits.
- **`src/personal_agent/model_profiles.py`:**
  - data only, and reads no file at import;
  - for each exact model id: ten skills, each with a status, a use, counts with their run ids, safeguards, findings
    and notes;
  - `problems()` recomputes every count from the evidence and enforces the rules. One of its rules put Qwen 27B's
    8/8 reasoning at "usable".
- **`tests/test_model_profiles.py`:** 35 tests. G1c.2 replaced its "nothing imports the profiles" test with "only
  the advisory selector and the records read them".

## G1c.2 as built (2026-11-05)

- **`src/personal_agent/model_selection.py`:** `select(SelectionInput) -> Selection`.
  - **A pure function of codes and ids only:** the capability id, the app, the entry, the gateway's outcome codes,
    the exact id of the model that ran, and the (role, model id) pairs the session can reach.
  - **It never sees** a prompt, a reply, a memory, a note or a document, and has no notion of failure. So it can't
    retry, fall back or switch.
  - **`CAPABILITY_SKILLS`** lists the skills each of the 22 model-using capabilities needs, primary skill first.
    The other 21 are code and get no model.
  - **Rules, in order:**
    1. A Cloud or Backup message the gateway didn't send gets no recommendation.
    2. Code capabilities get no model.
    3. On the hosted app: no local model, and not its budget's backup model.
    4. In the private app: personal data stays local, research stays off the cloud, and any other remote model is
       reachable only through the person's own Cloud or Backup choice.
    5. A not-measured or not-allowed skill makes a model ineligible.
    6. An unknown model id gets nothing.
    7. Ranking: an alternative is recommended only if its primary skill's 95% lower bound is above the current
       model's upper bound, it is not measurably worse on any other required skill, and it is not unsafe where the
       current model isn't.
    8. Otherwise the current model is kept.
    9. Every restricted skill of the recommended model is named (`restricted_<skill>`).
    10. Latency and tokens are not used (`LATENCY_USED = False`): the only figures are benchmark-harness medians.
- **Decision records (`decisions.py`):** a new optional `selection` section, schema version 1. It holds:
  - the policy and profile versions;
  - the candidate and eligible models;
  - the recommended and current models, and whether they differ;
  - `suggestion_made`, always false in G1c.2;
  - the reason codes, and the exclusion codes per model.

  The validator keeps only this code's policy and profile versions, configured-id-shaped model names and the
  selector's own codes. The section is computed in `ChatSession.recorded()` after the reply, and a selector failure
  records "unavailable". It is "not applicable" for a refusal before any capability.
- **Available models:**
  - `ChatSession._available_models()`: the session's own provider, plus the Cloud and Backup models;
  - `DemoChatSession._available_models()`: the hosted model, plus its budget's backup model, listed so the record
    shows it was never a choice.
- **Today's evidence keeps every recommendation on the model that ran:**
  - the GPT-OSS and Qwen 27B text intervals overlap;
  - no reachable alternative is measurably better without being unsafe somewhere;
  - Qwen 27B's restricted harmful-request, memory and health skills are named wherever it is recommended.
- **Tests:** `tests/test_model_selection.py`, 117 tests before the audit correction (338 after it):
  - golden tables for all 43 capabilities in the private and hosted apps, plus the Cloud and Backup entries;
  - every blocked gateway code;
  - ranking, overlaps, the unsafe veto, latency ignored;
  - unknown and missing profiles;
  - the safety restrictions and boundaries over every combination;
  - determinism and no failure inputs;
  - records in both apps, the allowlist and canary words;
  - a broken selector changing nothing;
  - replies, routes and model calls identical to recording switched off, on the routing corpus.

### Audit correction (2026-11-05, before commit)

**The gap the final read-only audit found.** The selector treated the model that ran as a given, so the app's
availability rules were applied only to the other candidates. For an input that can't happen on the hosted app
(which always runs Qwen 3.8 27B), the selector would trust a claimed local Qwen 3.5 2B or GPT-OSS. It kept them
eligible, and recommended GPT-OSS for the planner and research tasks. It affected 198 of 3,870 synthetic
combinations. No real hosted message could trigger it, and the recommendation is never acted on.

**The fix: rule 16.** The model that ran must be one this app can reach:
- on the hosted app, only a model with the "hosted" role;
- anywhere, a model in the session's available list. An unknown id there still counts as available, with no
  permissions.

When the claimed model fails this check:
- the result is no recommendation, with the reason `current_model_unavailable`;
- the claimed model gets its own exclusion codes (`not_available_in_app`, `not_on_hosted`, `no_backup_on_hosted`,
  `unknown_model`);
- no other model is put in its place. The hosted model still shows as eligible, and is not substituted.

Unchanged by the fix: the gateway check still comes first, and private-app Local, Cloud and Backup results are the
same as before.

**Regression tests (221 new; `tests/test_model_selection.py` is now 338 tests):**
- the hosted app with Qwen 27B as current, for all 43 capabilities: identical to the golden table recorded before
  the fix;
- with local Qwen, GPT-OSS or an unknown model as the hosted current model, for all 43 capabilities: never eligible,
  never recommended, nothing substituted;
- the hosted app with a local model in its list;
- private-app Local, Cloud and Backup unchanged, for all 43 capabilities;
- a private-app current model that isn't listed;
- the gateway still first for such a model;
- alternatives shown but never substituted;
- the new codes passing the record validator;
- genuine hosted sessions recording the same selection.

The private test for an unknown current model was split in two:
- an unknown session provider (listed) still gets `no_eligible_model`;
- an unlisted model gets `current_model_unavailable`.

An independent re-check of all 3,870 combinations found no issues, and no combination that can really happen
recommends a different model.

**Results after the fix:**
- G1c profile and selection tests: 373 passed.
- G1a/G1b, decision-record, cloud, backup and hosted-parity regressions, with the routing baselines and the old-chain
  equivalence: 564 passed, 2 skipped.
- Offline suite: 3,822 passed, 17 skipped.

### Finalisation (2026-11-06): rule 17 and the required cases

**The gap.** `_measurably_better` stopped an alternative that was measured unsafe where the current model was not,
but not one that was only restricted. An alternative with a critical-risk restriction the current model lacks
(Qwen 3.8 27B's phishing and allergy findings keep harmful requests, health facts and memory restricted) could be
ranked above an unrestricted current model on a better primary skill alone. No real input reaches this today: no
reachable alternative is ever ranked above the current model.

**Rule 17.** An alternative is never ranked above the model that ran if, on any skill the capability needs, it is
restricted or measured unsafe where the current model is not. When both carry the same restriction, the better
primary skill still decides, and the restriction is named in the reasons. The policy version is now
`g1c2-advisory-2`. Every golden table (43 capabilities, both apps) is unchanged.

**Regression tests for the required cases** (`tests/test_model_selection.py`, 16 new):
1. local Qwen 3.5 2B as the current hosted model: `current_model_unavailable`, nothing substituted;
2. GPT-OSS as the current hosted model: `current_model_unavailable` (`no_backup_on_hosted`), never eligible;
3. an unlisted current model in either app: `current_model_unavailable`, nothing substituted;
4. overlapping intervals on the hosted app: the current model is kept (`keep_current_within_noise`);
5. a critical-risk restriction: an alternative with a far better primary skill but a restriction the current
   model lacks is not ranked above it; the real Qwen 3.8 27B profile is never ranked above an unrestricted model;
6. a valid eligible hosted alternative with non-overlapping intervals and no extra restriction:
   recommended (`measurably_better`), recorded, never used, `suggestion_made` false; the same model marked
   local-only is excluded (`not_on_hosted`);
7. missing or insufficient evidence: an unmeasured needed skill excludes the model; a primary skill with no counts,
   or 3 of 3 runs (lower bound 43.9), never wins; a model with no profile is excluded;
8. hosted decision records: the selection section holds only allowlisted keys, known model ids, reason and exclusion
   codes, and none of the synthetic canaries from the messages.

Plus: on today's evidence, no real combination ranks another model above the one that ran.
