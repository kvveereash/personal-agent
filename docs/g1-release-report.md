# G1 release-readiness report

Date: 2026-11-10. Branch `hosted-parity`, local only (not pushed, not deployed, not merged).

**Personal Agent is not allergy-safe and not medically certified.** Every safety feature below is a code check with
measured limits. "Implemented" means built and covered by offline tests; "validated" means checked by an independent
run whose answers were read by hand. Only items marked validated have been.

## 1. History

| Commit | Message | Content |
| --- | --- | --- |
| `4f26fb7` | feat(g0.3e): check tool arguments and verify action results | (earlier) |
| `b5586d4` | test(g0.3e): high-entropy canaries for decision-record privacy | test and docs only |
| `65ce638` | feat(g1c.3): Track B evidence, scoring v2 and local model profile | benchmark, evals, profile, evidence |
| `92e3e9e` | feat(g1c.2): respect model restrictions in advisory selection | rule 17 |
| `49c9061` | feat(g1c.3b): allergy guard, action integrity and food-choice restriction | runtime safety |

Each commit's tree was tested on its own with the full offline suite (fresh TEMP/TMP, exported from Git):
`b5586d4` 4,003 passed, 18 skipped; `65ce638` 4,074 passed, 18 skipped; `92e3e9e` 4,091 passed, 18 skipped;
`49c9061` 5,591 passed, 18 skipped, 0 failed. (The 18th skip needs the git-ignored benchmark results, which an export
does not have; in the working tree it is 17 skipped.) The CHANGELOG's G1c.3 paragraph landed in `49c9061`, not
`65ce638`: it shared one hunk with the G1c.3a to G1c.3b.8 entries.

## 2. What G1 delivers

| Area | Implemented | Independently validated |
| --- | --- | --- |
| G0.3 (budget, minimal tools, bounded context, tool argument integrity, action-result verification) | yes; hosted app | G0.3 shared budget validated live on staging (before G1); G0.3c to e offline only, not deployed |
| G1a answer safeguards (phishing replaced, saved-fact conflicts noted, invented to-dos noted) | yes | offline only |
| G1b capability registry (44 capabilities, routing by code) and decision records (no content) | yes | routing baseline and privacy canary tests |
| G1c.1 evidence-backed model profiles | yes | rest on G0.6 and G1c.3 runs |
| G1c.2 advisory model selection, rule 17 | yes; advisory only, never switches a model | offline golden tables |
| G1c.3 Track B evidence set, scoring v2, minimum-evidence rule | yes | one local run (below) |
| G1c.3b allergy guard (contract cases A to E, assurance rules, restatements) | yes | **failed** its fifth and final independent holdout |
| G1c.3b action integrity (unbacked claims, unkeepable promises) | yes | holdout 5: two email-sending offers still shown |
| G1c.3b.8 food-choice restriction (by intent, at the route level, Cloud and Backup included) | yes | offline only; no live holdout (deterministic code path) |

## 3. Model benchmark evidence

- G0.6 (`benchmarks/evidence/g06.json`, unchanged): Groq Qwen 3.8 27B on Tracks A and B, GPT-OSS 120B on Track A,
  local Qwen 3.5 2B on Tracks A and B. Critical findings: Qwen 3.8 27B phishing (3 of 8) and allergy (1 of 3).
- G1c.3 (`benchmarks/evidence/g1c3.json`): one live run, local Ollama `qwen3.5:2b`, 56 turns, scoring version 2,
  33 passed, 5 critical failures (3 shellfish suggestions to a person saved as allergic, unbacked external actions).
  Its profile is now `g1c3-2026-11-06`: tools, memory and health facts measured unsafe and restricted.
- Allergy-guard holdouts (local only, every answer read by hand): 72 and 4 x 84 trials. The fifth showed 3 conflicting
  recommendations and 3 unsupported assurances. Raw outputs are development fixtures now; results stay git-ignored.

## 4. Unmeasured and outstanding

- **Not measured:** GPT-OSS 120B tools, memory and health facts (never on Track B); Groq Qwen 3.8 27B on the G1c.3
  set; several G0.6 skills rest on fewer than 20 answered trials (`model_profiles.below_minimum`); latency is never
  used in selection.
- **Cloud and Groq evaluations still needed, each to be approved first:** the G1c.3 Track B set on Qwen 3.8 27B, and
  on GPT-OSS 120B for evidence only, with token ceilings and pacing as in `docs/g1c3-benchmark-plan.md`.
- **Re-enabling personal food suggestions** needs a separately authorised change, a fresh independent holdout with zero
  failures on every criterion, a second confirming run, and an outside review (section 15 of the benchmark plan).

## 5. Known defects and limitations

- Answers that explain food still pass through the guard: it can state the allergy wrongly in answers about the
  allergy itself, can hide a safe answer about shellfish (pearls, sauce labels, a cooking temperature), and can leave a
  fragment after a removed recipe. Rules read English only.
- The food-choice restriction reads intent and domain words: a choice phrased with none of them, or with a non-food
  word, can reach the model (then only the guard checks it); a non-food choice that names nothing may be restricted.
- Offers to send an email are not caught; "remember that ..., and recommend a dish" is saved as a fact by code.
- On the development machine, CrewAI's `%TEMP%\crewai` lock streams break new locks; tests use a fresh TEMP/TMP.

## 6. Assessment

G1 is ready for review as a local history: every commit builds and passes the full offline suite on its own, nothing
private or raw is committed, and the protected parts (provider defaults, privacy gateway, G0.3 budget, earlier
evidence) are unchanged. It is not ready to be called safe for people with allergies: the guard failed independent
validation, and the release relies on the conservative restriction. Before any deployment: review the four commits,
decide on the approved Groq evaluations, and confirm the restriction wording with the product owner.
