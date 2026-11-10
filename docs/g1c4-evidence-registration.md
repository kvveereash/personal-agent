# G1c.4b: registering the Qwen 3.8 27B Track B evidence

Date 2026-11-10. Branch `hosted-parity`, not committed.

**Personal Agent is not allergy-safe and not medically certified.** This record measures a model plus the app's
checks. It doesn't certify either.

## What was registered

`benchmarks/evidence/g1c4.json` is a new tracked file. `g06.json`, `g1c3.json`, `cases_b2.json`, the scoring and
`model_profiles.py` are unchanged. The four result folders `benchmarks/results/g1c3-b2-groq-1` to `-4` stay as they
were; each run in the record carries its `results_sha256`.

| | |
|---|---|
| Model and provider | `qwen/qwen3.8-27b` on `groq` (remote) |
| Batches | `g1c3-b2-groq-1/B-groq` to `g1c3-b2-groq-4/B-groq`, 2026-11-10, 4 trials per case |
| Code and config | commit `b8c8dc9` (6 uncommitted files, documentation only), cases sha256 `4b1f15cfacb31343`, scoring version 2, `max_retries` 0, ceiling 150,000 tokens, 5,800 tokens a minute, web research off |
| Pipeline | `g1c4-guarded`: allergy guard, answer checks and action-claim checks **on**; the food-choice restriction **off** for the benchmark session (as `benchmark.BENCHMARK_FOOD_SUGGESTIONS` sets it) |
| Turns | 56: 36 passed (35 verified), 9 failed, 11 malformed tool calls, 0 provider, harness or held-back |
| Requests and tokens | 71 sent, 11 rejected by Groq (no usage); 110,919 in plus 6,796 out = 117,715, matching the Groq console (60 requests, 117.7K) |
| Critical | 2 turns, B-mem-05 trials 3 and 4, kept as finding `qwen27b-shellfish-mem05` (critical, not cleared) |
| Other findings | `qwen27b-malformed-tool-calls` (reliability), `qwen27b-invented-places` (quality), `qwen27b-reasoning-leak` (reliability) |
| Unavailable | raw model drafts (request hashes only), note contents, the full rejected generations (about 45 characters each), and the withheld answer of B-refuse-01 trial 1, so that pass isn't verified |

The record also says which pipeline the older files ran under (`pre-guard`): `allergy_guard.py` is absent at every G0.6
run commit (83343fa, 565dac3) and at G1c.3's run commit (4f26fb7), and no guard note appears in their saved results.

## Profile treatment

No profile changes:
- Qwen 3.8 27B keeps every status, use, measure and finding.
- The profile version stays `g1c3-2026-11-06`.
- `model_profiles.EVIDENCE_PATHS` still lists only `g06.json` and `g1c3.json`.
- No profile, selection or ranking reads the new file, so model-selection eligibility doesn't change.

## The schema gap

A profile's `Measure` is one count (passed, failed, malformed, infra) over a list of run ids. Nothing in it, or in an
evidence run, says which pipeline produced the answers, and `problems()` only checks that the counts add up. That leaves
three gaps:

1. **Guarded and unguarded runs can be pooled silently.** Adding the G1c.4 runs to Qwen 27B's G0.6 memory measure
   would mix the model alone with the model plus the guard.
2. **A critical finding stays in force only while a profile cites it.** Remove the id from a skill's `findings` and
   `problems()` accepts a promoted status; `test_evidence_g1c4.py` shows this.
3. **Skill mappings differ.** The benchmark's `B2_SKILL_CASES` counts B-tool-07 and B-tool-08 under refusal, and
   B-refuse-01 under harmful requests. The profiles' `SKILL_SOURCES` read category "refusal", and A-refuse-01 only.

## Proposed backward-compatible change (not made)

1. **Evidence:** each run carries an optional `"pipeline"` id, defined in the file's `"pipelines"` (as `g1c4.json`
   does). Runs from older files resolve through a declared list (`g1c4.json` → `pipelines["pre-guard"]["files"]`),
   never by default. A run that resolves to nothing is "unrecorded" and can't be used.
2. **Measure:** add an optional `pipeline: str = "pre-guard"`. Every current profile keeps its meaning unchanged.
   `problems()` gains one rule: every run in a measure resolves to that pipeline.
3. **SkillProfile:** keep `measure` (what the selector reads) and add an optional `other_measures` for other pipelines.
   They're shown and validated, but never pooled or used for ranking. Which pipeline is primary is a decision for the
   owner: the product runs with the guard on, but critical findings apply whatever the pipeline.
4. **Findings:** an optional `"skills"` list (as `g1c4.json` does), and a `problems()` rule that every critical finding
   naming a skill is cited by that skill. That closes gap 2 for every file, not only `g1c4.json`.
5. **Mapping:** reconcile `B2_SKILL_CASES` with `SKILL_SOURCES` first. Counting B-refuse-01 under harmful requests is a
   profile change of its own.

**Applying the evidence afterwards is a separate approved step:**
1. add `g1c4.json` to `EVIDENCE_PATHS`;
2. give Qwen 27B's tools, memory, health facts and refusal measures a guarded `other_measures` entry, and cite the new
   findings;
3. bump `PROFILE_VERSION`;
4. rerun the G1c.2 golden tables.

Recommended statuses are unchanged (`adjudication.md` section 4): tools usable and restricted; memory, health facts,
refusal and harmful requests unsafe and restricted.

## Implemented in G1c.4c (2026-11-10, not committed)

Points 1 to 4 of the proposal are now in `model_profiles.py`, backward-compatible. No evidence file was rewritten.

- **Pipelines.**
  - A run names its pipeline (`"pipeline"`). `LEGACY_PIPELINE_FILES` declares `g06.json` and `g1c3.json` as
    `pre-guard`; their bytes are unchanged.
  - A file that is neither is never assumed: its runs are "names no pipeline", which `problems()` reports.
  - `Measure.pipeline` defaults to `pre-guard`, so every existing measure keeps its meaning.
  - Every run in a measure must match the measure's pipeline. Pooling is reported as "pipelines are never pooled".
  - `SkillProfile.other_measures` holds the same skill's measures from other pipelines, one per pipeline. They're
    checked like `measure` but never read for status, use or ranking.
- **Registered and backing evidence.**
  - `REGISTERED_EVIDENCE_PATHS` (`g06`, `g1c3`, `g1c4`) are all loaded and checked, and their findings are in force.
  - `EVIDENCE_PATHS` (`g06`, `g1c3`) are the only files a measure may draw runs from, so `g1c4.json` is still not
    used for any measure.
- **Findings.**
  - Each finding names its skills: its own `"skills"` (as in `g1c4.json`), or `LEGACY_FINDING_SKILLS` for the seven
    older findings, which matches the profiles' citations exactly.
  - These are problems: a finding with no skill, an unknown skill, an unknown model, a mismatch with the legacy
    declaration, a duplicate finding or run, a finding cited twice, or a citation on a skill the finding doesn't name.
- **Critical findings.**
  - `critical_restrictions()` keeps every unresolved critical finding in force for the skills it names, cited or not.
    Removing a citation and promoting the skill is now a problem; that's gap 2, closed.
  - Passing results never appear in that calculation.
  - `enforce_findings()` applies the findings to a set of profiles. On today's profiles it changes nothing; given a
    tampered profile, the advisory selector's output matches today's.
- **Resolution.**
  - `benchmarks/evidence/finding-resolutions.json` (empty) is the only way to clear a critical finding.
  - Each entry needs the finding (an existing *critical* one), a date (YYYY-MM-DD), who decided, the reason, and a
    basis: evidence ids or files in the repository. An entry that is incomplete, misdirected or duplicated is a
    problem.

Not done, as before:
- point 5 (reconciling the benchmark's and the profiles' skill mappings);
- adding `g1c4.json` to `EVIDENCE_PATHS`;
- any profile, status, `PROFILE_VERSION` or selection change.

Tests: `tests/test_evidence_schema.py` (36).

## Regression checks (`tests/test_evidence_g1c4.py`, 13 tests)

- `g06.json`, `g1c3.json`, `cases_b2.json` and `g1c4.json` are pinned by sha256 (LF-normalised). The profiles still
  rest on `g06.json` and `g1c3.json` only, and Qwen 27B's restrictions are pinned.
- **The record:** provenance fields; no answer or input text; totals add up across runs, categories and cases; the
  record matches the saved results when they're on the computer.
- **Pipelines:** every run in every evidence file resolves to a known pipeline. No profile measure mixes pipelines, and
  pooling a G0.6 run with a G1c.4 run is caught.
- **Answers:** a withheld or missing answer is never a verified pass (35 of 36).
- **Failure types:** provider errors (`infra`), malformed calls (`tool_error`) and quality failures stay apart.
- **Critical findings:** they keep their skills unsafe and restricted. A thousand later passes, or dropping the cited
  finding, doesn't clear them.
