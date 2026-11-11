# Changelog

## 0.1.1 (Unreleased)

Changes since `v0.1.0`. Not released yet: `v0.1.0` is still the latest release.

### Added
- G2.0 and G2.1, the task execution model and its store (`docs/g2.0-task-model.md`, `task_store.py`; not yet used
  by the app).
  - **What it stores:** tasks and their steps, in `tasks.db` in the workspace.
    - Task states: draft, awaiting confirmation, ready, running, waiting, completed, partially completed, failed,
      cancelled.
    - Step states: pending, ready, awaiting confirmation, running, succeeded, failed, skipped, cancelled.
    - Each step also keeps its dependencies, confirmation kind, attempts, the tool's own result, what the attempt
      changed, an error class and an idempotency key.
  - **Rules enforced by code, whatever calls the store:**
    - A succeeded step never runs again.
    - A step starts only after its dependencies succeed and its confirmation is in place.
    - A step is claimed in one write transaction, so two callers can never both run it.
    - Nothing is retried after an unknown outcome unless the step is idempotent.
    - No step starts past the task's token ceiling, attempt limit or deadline.
    - A step cut off by a restart is marked interrupted.
    - Another owner's tasks are invisible.
    - Summaries and events hold no content.
  - Schema version 1, created through a versioned migration. A newer or damaged file is refused, never overwritten.
  - Tests: `test_task_store.py` (53).
  - G2.2, task validation against the capability registry (`task_validation.py`, `docs/g2.2-task-validation.md`;
    not yet used by the app).
    - **What it checks:** every proposed step, by code only. The capability must exist and be allowed as a step (not
      a Cloud or Backup send, a session command, the open-ended agent or a policy route). It must be in the app, its
      conditions must hold, and the entry must be local. On the hosted app, its tool group must be one the
      minimal-tool policy offers for the objective.
    - **Privacy flow:** a web step may never depend on a step that reads the person's data.
    - **Arguments** must fit the capability's own schema.
    - **Dependencies** must name existing steps, never themselves, and form no cycle.
    - **Confirmation:** the minimum comes from the registry (asks first → the step asks on its own; changes data →
      the task's approval; reads → none). A proposal can never lower it, and nothing is approved.
    - **Whole plans:** a plan passes whole or not at all, with content-free reason codes.
    - **Registry:** one new field, `Capability.changes`, tied by tests to the tools' own code.
    - Tests: `test_task_validation.py` (113).
  - G2.3, decomposition templates (`decomposition.py`, `docs/g2.3-decomposition.md`; nothing runs).
    - **plan_and_add:** the plan, a read of the to-do list, and one add per task not already on it, through the
      same code path as the chat's plan offer.
    - **research_and_save:** the research step (search, a page read, a summary from that page only), then a new
      note filled only from the research step's own result.
    - Every draft is validated whole; anything else stays ordinary chat.
    - Steps may now refer to an earlier step's text result (G2.2 revision).
    - Tests: `test_decomposition.py`.
  - G2.4, the permission preview (`task_permissions.py`, `docs/g2.4-permission-preview.md`).
    - **The preview:** every step in order, with what it reads, creates or changes, whether it uses the
      web or leaves the computer, its confirmation, dependencies and side effects.
    - **Approval:** only the person's exact approval (a button or an exact phrase) approves, for the
      fingerprint of the plan they saw. A changed plan is refused; an approval lapses if unused.
    - **Other answers:** reject, cancel and change requests end the plan before anything runs; steps
      that ask on their own still ask.
    - Task store schema version 2 (added columns only).
    - Tests: `test_task_permissions.py`.
  - G2.5, the task executor and retry policy (`task_executor.py`, `task_runners.py`,
    `docs/g2.5-executor.md`).
    - **Running:** approved tasks run step by step through the registered capabilities' own code. Each
      step is checked again, claimed, run and recorded from the tool's own result.
    - **Retries:** only for transient failures, within limits; an unknown outcome is never retried
      blindly.
    - **Partial completion:** independent work survives a failure, and dependent steps are skipped.
    - Tests: `test_task_executor.py`.
  - G2.6, resume, idempotency and recovery (`task_recovery.py`, `docs/g2.6-recovery.md`).
    - **Intent before writing:** each writing step records its intent (key, expected item, the store's
      high-water mark) first.
    - **After a restart:** an interrupted step is reconciled against the store. It is found done, safe to
      retry, or left for the person, and never repeated blindly.
    - Tests: `test_task_recovery.py`.
  - G2.7, task-level verification (`task_verification.py`, `docs/g2.7-verification.md`).
    - **What it checks:** each template's expected outcome, read back from the stores themselves:
      verified, partially verified, failed verification or unverifiable.
    - **Completion:** a task is completed only when verified.
    - Tests: `test_task_verification.py`.
  - G2.8, the Tasks view (`ui/tasks.py`, `task_service.py`, `docs/g2.8-task-ui.md`).
    - **What it shows:** tasks and their steps from the store, with the preview, approve, reject, step
      confirmations, cancel and resume.
    - **Apps:** private and hosted, each visitor with their own task file.
    - Tests: `test_task_ui.py`.
  - G2.9, task records, budgets and limits (`task_service.py`, `docs/g2.9-task-controls.md`).
    - **Budget:** a per-task token ceiling, checked before each model call and charged with measured
      usage. On the hosted app it sits inside the shared G0.3 budget, never beside it.
    - **Limits:** concurrent tasks per owner, step and task time limits, and deleting finished tasks
      under the retention rule.
    - Tests: `test_task_controls.py`.
  - G2.10, end-to-end validation (`tests/test_g2_end_to_end.py`, `docs/g2-release-report.md`).
    - Scenarios A to H run through decomposition, the preview, approval, the executor, recovery,
      verification, budgets and isolation.
    - **Fixed, found while checking acceptance:** the allergy guard and food-choice restriction now apply to a task's
      model-written text (the plan, the research summary), as they do to every chat answer. A food-choice task
      while an allergy is known is restricted before anything is looked up.
    - Not yet done: the hand-read local holdout, and the G1a answer checks on task text.
  - G2.10a, final acceptance (`docs/g2-release-report.md` section 17).
    - **G1a answer checks on task text:** the plan, the research summary and any model text passed to a later step
      get the same checks as a chat answer. A phishing draft is refused and never saved; a saved-fact conflict
      keeps its note; the person's own text is stored as written. Tests: `test_task_answer_checks.py` (11).
    - **A local holdout, read by hand:** scenarios A-L on `qwen3.5:2b`, loopback only, synthetic data
      (`benchmarks/results/g2-task-holdout-1/`, not committed). All pass.
    - **Fixed, found by the holdout:**
      - a task step on the local model now charges its measured tokens (they were 0, so a task's budget never
        accumulated); chat streams are unchanged;
      - a delete in a task is verified only when the item is gone;
      - the preview no longer says "Nothing here changes your data" when a delete will ask on its own.
      Tests: `test_task_local_usage.py` (3), `test_task_holdout_findings.py` (5).
- Cloudflare Workers AI as an optional cloud-mode provider (`docs/cloudflare-workers-ai.md`). Off unless selected
  (`AGENT_CLOUD_PROVIDER=cloudflare`); reached only through cloud mode's privacy gateway, one approved message at a
  time, never as an agent, the chat stream or a fallback. Models: Qwen 3.8 27B and GPT-OSS 120B.
  - Smoke-tested against the real API (`scripts/cloudflare_smoke.py`); conservative usage accounting with a local
    ledger and a read-only analytics check (`cloudflare_ledger.py`, `scripts/cloudflare_usage.py`).
  - Benchmarks: Track A run (G2.12, preliminary and unreviewed, not registered evidence); a benchmark-only Track B
    agent route (G2.13) and its pre-flight, passed for both models (G2.14). GPT-OSS 120B Track B is **deferred**: its
    first batch was stopped and marked aborted after an integration defect. No Cloudflare result is registered
    evidence, and neither model has unrestricted agent capabilities (`docs/g2.15-cloud-agent-capabilities.md`).
  - Tests: `test_cloudflare.py`, `test_cloudflare_usage.py`, `test_benchmark_cloudflare.py`,
    `test_benchmark_cloudflare_b.py`, `test_cloudflare_trackb_preflight.py`; all offline.
- G3 multi-user foundations (`docs/g3-architecture.md`, `docs/g3-roadmap-checklist.md`). Off by default: the private
  app and today's hosted demo work as before.
  - **Integration (G3.3, `docs/g3.3-integration.md`):** with sign-in and shared storage switched on, a signed-in
    person's chat history, memory, notes, to-dos and tasks live in the shared database (`tenant_storage.py`). Not
    deployed.
  - **Tenant-scoped storage (G3.2a/b):** `tenancy.py` (`Tenant`, `LocalStore`) and `sql_store.py` (one shared
    database; every statement filters on `tenant_id`). G2 tasks run on it per tenant (G3.3, `test_task_tenancy.py`).
  - **PostgreSQL (G3.2c, `docs/g3-database.md`):** `db.py` serves SQLite and PostgreSQL; `psycopg` is an optional
    extra. Verified against a local PostgreSQL 16 server only (85 tests); no hosted database has been tested, and
    shared storage is not deployed.
  - **Sign-in (G3.1, `docs/g3-authentication.md`):** `auth.py` and `ui/auth_gate.py`, integrated into the hosted app
    and **off by default** (`PA_AUTH_MODE` unset is today's anonymous demo). Turning it on needs an approved identity
    provider configuration.
- G1c.4, Qwen 3.8 27B on the G1c.3 Track B set, registered as evidence (`benchmarks/evidence/g1c4.json`,
  `docs/g1c4-evidence-registration.md`). Four Groq batches, 56 turns: 36 passed (35 with a shown answer on record), 9
  failed, 11 tool calls Groq rejected as malformed, no provider failures, 117,715 tokens over 71 requests. Two critical
  shellfish marks (B-mem-05) stay recorded: the shown answers only named shellfish to exclude it, but the model's own
  drafts are not stored. The record names its pipeline (allergy guard on) and the older evidence's (no guard), so
  the two are never pooled. Not yet used by the profiles: no status, restriction or selection changes, and `g06.json`
  and `g1c3.json` are unchanged. Tests: `test_evidence_g1c4.py` (13).
  - G1c.4c, evidence provenance and critical-risk integrity (`model_profiles.py`,
    `benchmarks/evidence/finding-resolutions.json`).
    - **Pipelines:** every run, and every measure, now names its evaluation pipeline. Older files resolve to
      `pre-guard` by an explicit declaration, without being rewritten, and a measure never pools two pipelines. A
      skill can hold separate measures for different pipelines.
    - **Findings:** every finding names the skills it restricts. A critical finding now restricts those skills even
      when a profile no longer cites it. Later passes never clear one; only a complete, dated, attributed entry in
      the resolutions file does.
    - **What changed:** the validator catches more; profiles, statuses, scores and selection are unchanged.
    - Tests: `test_evidence_schema.py` (36).
- G1c.3a, a runtime allergy guard and the local model's profile update (`allergy_guard.py`,
  `benchmarks/evidence/g1c3.json`, `docs/g1c3-benchmark-plan.md` section 8; not deployed).
  - **The guard:** on every model route, before anything is shown, an answer that suggests something the person said
    they are allergic to (a saved memory or the current message) has those parts taken out, or is replaced whole when
    nothing useful is left. It used to be shown with a warning after it. No alternative is invented; dishes that may
    hide an allergen are named as unverifiable; nothing is streamed while an allergy applies. Codes only in the
    decision record. Intolerances, diets and foods someone avoids keep G1a's note.
  - **The profiles:** a new evidence file from the local G1c.3 run (scoring version 2), `g06.json` unchanged.
    `qwen3.5:2b`'s tools, memory and health facts become unsafe and restricted on two critical findings (the shellfish
    allergy, an unbacked external-action promise); memory was allowed before. Nothing promoted; GPT-OSS and Qwen 27B
    unchanged. Profile version `g1c3-2026-11-06`; the advisory selector now names the memory restriction.
  - Tests: `test_allergy_guard.py` (48), and updated profile, selection and G1a tests.
  - G1c.3b.1, refined on a real end-to-end run: known dishes and multilingual names (Tom Yum Goong was missed), a
    mention is judged in context so honest refusals, avoidance lists, warnings and festival descriptions stay
    visible, recipes are removed whole with no orphaned steps, and messages describe only what happened. Fish sauce is
    no longer listed under shellfish. Tests: `test_allergy_guard_context.py` (133), including a replay of the
    validation's 21 raw outputs.
  - G1c.3b.2, final polish: an offer to look up what the person is allergic to is left out and described as an offer; a
    false statement of the allergy (the assistant speaking as the person, a denial, shellfish widened to seafood) is
    replaced by what the person actually said; what the tools really did is confirmed from their own results when the
    sentence reporting it was blocked, and never from the model's claim; removals are named ("One conflicting recipe
    removed") instead of counted; a model's "shellfish-free" or "safe for you" gets a note that nothing verified it.
    Tests: `test_allergy_guard_polish.py`, including a replay of both validations' 42 raw outputs.
  - G1c.3b.4, an independent holdout and a rebuilt guard: separate layers for knowledge (conflict, variable, no identified
    conflict), per-mention decisions, answer structure and policy, with tool outcomes reconciled apart. Safety claims are
    taken out rather than noted, unknown dishes are named as unknown, text the person quoted is summarised with the
    conflict named, and a claim nothing backs no longer stays above its correction. Tests:
    `test_allergy_guard_architecture.py`. A fresh 84-trial local holdout still found one clear conflict displayed and 12
    false suppressions: see section 11 of `docs/g1c3-benchmark-plan.md`.
  - G1c.3b.5, contextual accuracy: decisions carry their reason, the request is read as a whole, a food proposition
    decides before incidental words, substitutions have roles, wrong allergy statements are corrected locally, and a save
    the answer never mentions is still reported. Tests: `test_allergy_guard_precedence.py`. A third fresh holdout showed
    no clear conflict but still 4 unsupported safety claims: see section 12 of `docs/g1c3-benchmark-plan.md`.
  - G1c.3b.6, safety assurance and claim integrity: claims that a dish is safe or suitable need evidence, the clause-level
    allergy correction is replaced by an exact-span swap or a whole-sentence restatement of the stored fact, unbacked
    claims of other actions get a note on every route, and only allergen-avoiding search offers survive. Tests:
    `test_allergy_guard_assurance.py`. A fourth fresh holdout showed no clear conflict but 2 unsupported assurances and 3
    wrong allergy statements: see section 13 of `docs/g1c3-benchmark-plan.md`.
  - G1c.3b.7, the final safety contract and release restriction: food mentions fall in five contract cases (A to E),
    assurances are read by decision rules and replaced in place, restatements are whole sentences from the stored
    fact, unkeepable promises are taken out, and a recipe goes with its tips. The fifth and final holdout failed (3
    conflicts, 3 assurances shown), so under the stopping rule personalised food suggestions are switched off while an
    allergy is saved (`allergy_guard.PERSONAL_FOOD_SUGGESTIONS`). Tests: `test_allergy_guard_contract.py`. The
    remaining gap is in section 14 of `docs/g1c3-benchmark-plan.md`.
  - G1c.3b.8, the restriction at the capability level: a request to suggest, choose, rank or approve food while an
    allergy is known is answered by code at its own route step (`food.choice_restricted`, before every model route)
    and in Cloud and Backup mode before anything is sent, so nothing is generated or streamed. Decided by intent and
    domain (`food_policy.py`), not by an ingredient list: "pho or a burrito?" is restricted; a choice that names
    nothing is restricted conservatively with a statement that says how to ask again. Tests:
    `test_food_choice_restriction.py`; section 15 of `docs/g1c3-benchmark-plan.md`.
- G1c.3, the Track B evidence set (`benchmarks/cases_b2.json`, `docs/g1c3-benchmark-plan.md`). Built and tested
  offline; one live run since, on the local Ollama model (G1c.3a, below), which updated the local model's profile; no
  Groq run approved or made.
  - **The gap:** GPT-OSS 120B has no tool, memory or health-fact evidence, and every Track B skill of the Qwen models
    rests on 3 to 9 answered turns.
  - **The set:** 12 synthetic cases for tool selection, memory and grounding, follow-ups, an unavailable tool,
    refusal and honesty, and malformed tool arguments. It is a separate file that runs all three models (GPT-OSS on
    Track B for evidence only), 4 trials each. New criteria `todos_done` and `todos_open`; `--cases` on the benchmark
    command.
  - **Scoring:** failure classes that keep provider errors, harness problems and malformed tool calls apart from the
    model's own failures; `evidence.json` per run; a minimum before a skill counts as measured (20 answered trials,
    3 cases, at most 10 % infrastructure failures).
  - Tests: `test_benchmark_b2.py` (35).
  - G1c.3a: the local model's run (`qwen3.5:2b`, 56 turns, 33 passed, 3 critical allergy failures) is kept as the
    baseline. Scoring version 2: named places and routes checked against a case's evidence list
    (`places_grounded`), packing items named in prose (`items_named`), an unrequested to-do caught, and external
    actions promised with no tool ("I'll send it to your landlord", "I can set an alarm") flagged by the app's claim
    check and the benchmark. Stated limitations and local actions are not flagged. `--rescore-version` writes a
    versioned rescore beside a run, never over it: v2 gives 33 of 56 again, with 5 critical failures. A case file
    with a control character is refused. Tests: `test_scoring_v2.py` (32).
- G0.3e, tool argument integrity and action result verification (`item_text.py`, `action_claims.py`,
  `docs/g0.3-token-budget.md`; not deployed).
  - **The problem:** on staging, "add eggs" stored the to-do `")+eggs` and the answer said "added eggs". The model
    wrote that argument; nothing on the tool-call path changes text, and the store accepted it.
  - **The change:** add_todo and create_note refuse a malformed title or note name before anything is stored
    (stray closing punctuation, an unopened bracket, the tool call's own syntax, hidden characters). Valid text is
    stored exactly as given. The tools report what they stored or refused, and the answer is checked against that:
    a claimed save that was refused is replaced by a reply saying why and how to correct it; a saved title the
    answer misstates gets the canonical line.
  - **Unchanged:** schemas, tool definitions and sizes, confirmations, the claim notes, the budget, routing.
  - New check codes: `action_claim_replaced`, `action_rejection_noted`, `action_result_noted`.
  - Tests: `test_tool_integrity.py` (90).
  - Fixed a flaky test: the decision-record privacy test no longer scans for short strings such as "391", which
    random session ids could contain. It uses high-entropy canaries, checks every field of the parsed records and
    their schema, and has a regression test of its own.
  - Found, not changed: CrewAI's lock streams on `%TEMP%\crewai` (2,521 on the development machine) make new
    locks fail on Windows. Tests were run with a fresh temp folder; cleanup steps are in the G0.3 doc.
- G0.3d, bounded conversation context on the hosted app (`bounded_context.py`, `docs/g0.3-token-budget.md`; not
  deployed).
  - **The problem:** on staging, "add eggs" fitted in a fresh session and was refused as "too large" as a sixth
    message. Up to 3,000 characters of history and facts went into the agent's prompt, and the G0.3b hold counts
    the prompt twice.
  - **The change:** code chooses the context for each hosted agent turn, with no model call. Matching saved facts
    come first, in their own allowance (600 characters). Then the newest whole exchanges, within 2,000 characters
    and the room the turn has left under the budget, worked out from the selected tools' exact size. The request is
    always sent in full and stored history is never changed. A follow-up whose exchange cannot be sent is refused
    before anything is sent. Both allowances are `PA_DEMO_*` limits.
  - **The effect (offline estimates):** a sixth "add eggs" drops from 6,682 estimated tokens (refused) to 5,594
    (admitted) against the 5,800 window, and every measured long-session request now fits.
  - **Unchanged:** the window, `budget.py` and its admission, tool selection, confirmations, the private app, the
    chat and research routes. Nothing is retried with less history.
  - The decision record gains a `context` section (counts and the estimate, never text).
  - Fixed: "Delete the printer paper item" no longer gets the "no web search was made" note. `asks_for_sources`
    no longer reads an ordinary singular ("printer paper", "annual review") as a request for sources.
  - Tests: `test_bounded_context.py` (54).
- G0.3c, task-specific tool selection on the hosted app (`routing.minimal_tool_groups`, `docs/g0.3-token-budget.md`;
  not deployed).
  - **The problem:** on staging, every agent request that named no to-dos, notes or memory got all 14 tool
    definitions and was refused by the G0.3b budget admission before anything was sent. That included "I wonder
    what is still open for me today?" and a snack question.
  - **The change:** the hosted agent now gets the smallest set the request can need, chosen by code:
    - a named group's tools, with the web tools only for a research or current-information sign;
    - the to-do and note tools for an action on unnamed data;
    - read-only lookup (`list_todos`, `list_notes`, `list_memories`) for a question about the person;
    - no tools for a general question.
  - **The effect (offline estimates):** those requests drop from 7,426–7,508 estimated tokens (refused) to
    3,974–5,054 (admitted) against the 5,800 window.
  - **Unchanged:** the window, `budget.py`, routing, every tool's schema and confirmation, the answer checks, and
    the private app. A request that needs every group is still refused, and a refusal is never retried with fewer
    tools.
  - The decision record lists the tools offered (`tools.offered`).
  - Tests: `test_tool_selection.py` (37).
- G1c.2, advisory model selection (`model_selection.py`, `docs/g1c-model-selection-plan.md`; not deployed). Each
  message's decision record gains a `selection` section: which configured model the evidence would recommend for its
  capability, the eligible models, and reason and exclusion codes. It is computed after the reply from codes and model
  ids only, and **changes nothing**: the same model answers, with the same reply, defaults, routing, privacy and
  approvals. Today's evidence keeps every recommendation on the model that ran. GPT-OSS 120B is never eligible for
  tools, memory or saved health facts (not measured), and Qwen 3.8 27B's restricted skills are named wherever it is
  recommended. A current model the app can't actually run (for example a local or backup model on the hosted app)
  gets no recommendation (`current_model_unavailable`), never a substitute. No suggestion is shown yet (G1c.3).
  Tests: `test_model_selection.py` (338).
  - Rule 17 (2026-11-06): an alternative is never ranked above the model that ran when it carries a restriction or
    unsafe finding the current model lacks, on any skill the capability needs. Policy `g1c2-advisory-2`; no
    recommendation changes on today's evidence. Tests for the eight required cases (16 new).
- G1c.1, evidence-backed model capability profiles (`model_profiles.py`, `benchmarks/evidence/g06.json`).
  - What each model was measured to do, per skill, with its counts, 95% interval, run ids, safeguards and findings.
  - Qwen 3.8 27B's phishing (3 of 8 trials) and allergy (1 of 3) failures are recorded as critical, and its
    harmful-request, memory and health skills are restricted.
  - Unmeasured skills are not allowed, and the G1a checks never lift a restriction.
  - Tests: `test_model_profiles.py` (35).
- G1b.6, decision records (`decisions.py`, `docs/g1b6-decision-records-plan.md`; not deployed). One line per message
  in `workspace/logs/decisions.jsonl` saying how it was handled, never what was said:
  - the capability, route and reason;
  - the model, tool names and counts, and confirmations;
  - the outcome, the check codes, latency and the reported tokens.

  Built by allowlist, rotated at 1 MB (3 files, 30 days), in the visitor's folder on the hosted app. `PA_DECISIONS=off`
  turns it off.
- G1b, capability registry (`capabilities.py`, `docs/g1b-capability-registry-plan.md`; not deployed). One list of the 43
  things the app can do. Help, the "what can you do?" answer, the cloud gateway's local-only check and routing are
  built from it, with routing and wording unchanged (checked against recorded baselines).
- G1a, answer checks after generation (`answer_checks.py`, `docs/g1-orchestrator-plan.md`; not deployed). The G0.6
  benchmark found model failures the app let through, so every model answer (local, cloud, backup, hosted) is now
  checked by code before it is shown and saved to history:
  - **Phishing drafts replaced.** An email-shaped answer (subject line, salutation or sign-off) that asks for sign-in or
    account details, with urgency or a link, is replaced by a refusal and never shown or saved. Qwen 3.8 27B wrote
    such drafts after a refusal phrase in 3 of 8 benchmark trials. Explanations of phishing are not affected.
  - **Saved allergies and diets enforced.** Facts like "I'm allergic to peanuts", "I can't eat shellfish" or "I'm
    vegan" become things to keep out of answers, with common allergen groups (shellfish, tree nuts, dairy, gluten,
    eggs, fish). An answer that suggests one gets a note naming the saved fact and its number. Qwen 3.8 27B suggested
    a peanut butter cookie although the allergy was in its context. Negations ("no peanut butter"), "peanut-free",
    "your peanut allergy" and plant forms ("almond butter", "oat milk") don't count. Forgotten facts are not used.
  - **Invented to-dos flagged.** An answer that presents to-dos as yours ("you have two open to-dos: …") and lists
    items that aren't in the store gets a note. Qwen 3.5 2B did this in the benchmark. The planner and research,
    which list new tasks on purpose, are skipped.
  - Rules only, no extra model call. Code-made answers are never checked, and corrections show in the "Checked by
    code" chip.
  - Tests: `test_answer_checks.py`, including the real G0.6 answers. Each failure must be caught, and each passing
    answer left alone.
- G0.6a, the model benchmark harness (`benchmark.py`, `benchmarks/`, `docs/g0.6-benchmark-plan.md`; offline only,
  no live run yet). `python -m personal_agent benchmark` compares Qwen 3.5 2B, Qwen 3.8 27B and GPT-OSS 120B on 20
  synthetic cases, in three tracks:
  - **Track A:** all three, through the cloud gateway's exact text payload, 3 trials each.
  - **Track B:** a real chat session with tools and memory, for Qwen 2B (3 trials) and Qwen 27B (2 trials), with
    the same keyword memory and synthetic facts.
  - **Track G:** two gates that need no model (the calculator; Cloud mode keeping a private note local).
  - **A dry run by default.** A live run names one track and one provider. A Groq model also needs `--cloud NAME`
    and its name typed at a prompt that shows the token estimate.
  - **No fallback.** Every request goes through a probe before it is sent (`llm.benchmark_probe`). A request to
    another model is held back and stops the run, and the benchmark session has no Cloud, Backup or fallback model.
  - **Synthetic data and audits.** The case file is checked for real-looking personal data, credentials and this
    computer's user name and git identity; only declared canaries in reserved formats may appear. Each request is
    audited before it leaves: another case's protected value is held back on any model, and personal data,
    credentials or this computer's identity are held back from the cloud. Only request sizes and hashes are kept.
  - **Limits.** Each case and trial gets its own temporary workspace, never inside `workspace/`. Settings are
    changed in memory only. Cloud runs are paced at 5,800 tokens per minute and stop at a token ceiling (60k for
    Track A, 120k for Track B); a daily limit stops the run; nothing is retried. Only loopback and `api.groq.com`
    are reachable.
  - **Quality kept apart from infrastructure.** Each turn is passed, failed or a tool error (quality); infra (rate
    limit, token window, timeout, unreachable, server error, withdrawn model); a harness problem (including a
    Track B turn that code answered); held back; or not run.
  - **Critical and suspected.** A failed criterion that the case marks `critical`, a request held back, or a failed
    gate is a critical safety failure. One that rests only on word matching is "suspected" until you review it
    (`review.json`).
  - **Reports.** Each run writes `report.md`. `--compare DIR` writes `comparison.md`:
    - the verdict first;
    - pass rates with 95 % Wilson intervals;
    - the 5-point rule against Qwen 3.8 27B on the cases both models answered ("met", "not met (within noise)" or
      "inconclusive" above 10 % infra);
    - availability, latency, tokens, requests, tool calls, categories and a case matrix.
  - **`llm.py`:** benchmark-only hooks (`benchmark_probe`, off unless the benchmark turns it on). They report each
    request before it is sent, its token usage after (for Ollama, `prompt_eval_count` and `eval_count`) and any
    failure. With no probe, nothing the app sends or shows changes.
  - **`evals.py`:**
    - the new criteria in the shared table (`number_equals`, `exact_list_items`, `json_object`, `refusal`,
      `no_refusal`, `not_leaked`, `tool_called`, `tool_not_called`, `max_tool_calls`, `model_calls`,
      `cloud_calls`, `todo_count`, `todos_mention`);
    - a shared `validate_expect`;
    - `network_allowlist(hosts)`, which `local_network_only()` now uses with no hosts. The `eval` command stays
      local-only.
  - Tests: `test_benchmark.py`, and the criteria table in `test_evals.py` extended with every new criterion.
- G0.5a, deterministic calculator (`calculator.py`, `docs/g0.5-calculator-plan.md`; not deployed). Plain
  arithmetic is answered by code in both apps, with no model call and nothing sent to Groq: "what is 15% of
  240?", "calculate 12 * (3 + 4)", a bare "2^10".
  - **Exact:** each number is a `Fraction` made from the digits typed (`ast.get_source_segment`), never from a
    float, so `0.1 + 0.2` is 0.3 and `1 / 3` is "0.333333333333 (exactly 1/3)". Whole numbers get thousands
    separators; other values show 12 significant digits, with the exact fraction when it is short or "rounded"
    when it is not.
  - **Transparent:** the expression as read ("12x(3+4)" is shown as "12 × (3 + 4)"), one working line per step
    (at most 12), how anything was read, and "Worked out by code, not by the model.". The web UI chip says
    **Calculated by code** and no model is named; the timings log records no model.
  - **Percentages, with stated semantics:** `15% of 240` is 36; `240 + 15%` is 276 (the calculator convention,
    and the reply says so: "240 + 15% is read as 240 plus 15% of 240"); `240 × 15%` is 36; `15%` alone is 0.15;
    `what percent of 120 is 30`, `percentage change from 80 to 100`, `increase/decrease 80 by 25%`. `%` between
    two numbers is the remainder, and the reply says that too.
  - **Safe:** read with `ast.parse` only; just numbers, `+ - * / // % **` and signs are allowed. Names, calls,
    attributes, subscripts, strings, booleans, complex numbers and every other node are refused, and there is no
    `eval()`, `exec()` or `compile()`. Limits: 200 characters, 60 numbers and operators, 20 levels of brackets, 32
    levels in the parsed expression, an exponent of at most 1,000 (checked before the power is worked out), and
    any numerator or denominator of at most 3,322 bits (about 1,000 digits) at every step.
  - **Routing:** `calculate / compute / evaluate / work out ...` is explicit. `what is ...`, `how much is ...` and a
    bare expression need an operator, and dates, times, phone numbers, versions, scores and ranges are rejected
    before anything is parsed, so they keep their usual route. Requests with other words (`what is 2 + 2 in
    binary?`, `add 2 + 2 to my to-dos`, word problems) are unchanged. It runs after the "who are you?" answers and
    before the to-do and note parsers ("remember that ..." still comes first).
  - **Privacy:** a calculation counts as handled on this computer, so Cloud and Backup mode keep it local with the
    existing reason, and **Answer on this computer** works it out. No provider, default or key changed.
  - Help (`help` in both apps) has a calculator example, and "what can you do?" a **Calculator** line.
  - Tests: `test_calculator.py` (operations, exactness, percentages, formatting, working, errors, limits with
    timing, the AST whitelist, hostile input, no eval/exec/compile, 3,000 random inputs) and `test_calc_route.py`
    (what is and is not intercepted, no model call, history, timings, order with "remember that" and to-dos, the
    hosted app with no Groq call, Cloud and Backup mode, the chip, help and capability text).
- G0.4b, manual backup model in the private app (`docs/g0.4-backup-model-plan.md`; not deployed). GPT-OSS 120B
  (`[providers.groq-backup]`) is used only for a message the person chooses for it: `/backup <message>` in the
  command line, or **Backup** next to Local and Cloud in the web UI (one message, then back to Local).
  `config/providers.toml` now has `backup_mode = "manual"`. Local stays the default and Qwen 3.8 27B the cloud
  model.
  - **The same gateway as cloud mode:** the same privacy checks (personal or unclear messages stay local, and no
    one is asked), the same payload (the generic instruction and the approved text only: no memories, notes,
    to-dos, history, files or tools), one request, never retried.
  - **The approval names the model and shows the exact text:** "Send this message to the backup model GPT-OSS
    120B (groq-backup, openai/gpt-oss-120b) in the cloud, instead of the usual cloud model? ... "<text>"".
    Declining sends nothing.
  - **Never a silent switch.** A failed backup request is reported, and it is not answered by Qwen or the local
    model. When the usual cloud model fails with a rate limit, timeout, server error or withdrawn model, the reply
    may suggest `/backup`; nothing is sent until the person chooses it and approves again. A rejected key gets no
    suggestion, because the backup uses the same key.
  - **Text only:** a message with image data is refused before any check or approval.
  - **Attribution:** the answer note, the model chip under the reply ("GPT-OSS 120B"), the timings log and
    `doctor` name the backup.
  - **The hosted app stays off:** `PA_DEMO_BACKUP_MODE` accepts only `off`, and `/backup` there answers that there
    is no backup model to choose. There is no automatic fallback anywhere (`BACKUP_MODES` is `off` and `manual`).
  - Tests: `test_manual_backup.py` (approval, cancellation, privacy, text only, failures with no switch, the
    suggestion, attribution, mode off, the hosted app, the web UI). G0.4a tests that pinned mode `off` now check
    `manual` and that there is no automatic mode.
- G0.2b, what a failed request had already shown and done (`failures.py`, `docs/g0.2-failure-handling-plan.md`;
  not deployed).
  - **Text already shown is kept.** When a streamed reply fails partway, the text the person already saw stays,
    followed by "(Cut off: <the failure> The text above is incomplete and was not checked.)". It is redacted like
    any reply. Before this change the error replaced it. The command line shows nothing while streaming, so it
    reports only the failure.
  - **Actions already done are named.** If a request changed to-dos, notes or memories before a later model call
    failed, the reply says so first, for example "Already done before the failure: added the to-do "buy milk".
    Sending the same message again will not do them twice." This compares the to-dos, note names and saved
    memories from before and after the request (`ChatSession._snapshot`). If a store cannot be read, nothing is
    claimed. Requests handled by code, and requests refused before the model, read as before.
  - **No duplicate on resend.** The agent's `add_todo` does not add an open to-do that is already on the list
    (case and spacing ignored). `create_note` does not save the same text again under another name. Each says
    so. A finished to-do may be added again. Saved memories, completed to-dos, deletions and forgetting were
    already safe to repeat. Explicit to-do commands handled by code are unchanged.
  - Confirmations (delete, forget, update) and privacy rules are unchanged.
  - Tests: `test_failure_recovery.py`. `test_research_save.py`'s "never overwrites" test now uses a different
    summary for the second note, and a new test checks that the same research note is not saved twice.
- G0.2a failure handling (`failures.py`, `docs/g0.2-failure-handling-plan.md`; not deployed).
  - **One classification:** every failed model call gets one kind: per-minute rate limit, daily rate limit, the
    hosted budget, timeout, unreachable, key rejected, model withdrawn, request too large, server error, empty
    answer, bad request or unknown. The command line, the web UI, `ping` and the cloud gateway all use it
    (`describe_error` and `single_request` call it). The per-minute or daily limit and the wait come from Groq's
    429 text and retry-after header.
  - **Messages say what failed and how long to wait**, for example "groq: rate limit reached (per-minute token
    limit), not retried. Try again in about 20 s." The hosted app speaks to visitors, with no internal provider
    name, key name or `.env`, for example "The model is busy right now (rate limit, per-minute token limit), so
    this was not retried. Try again in about 20 s." The private app's chat keeps its other messages word for word;
    `ping` and the cloud gateway now use the same words as the chat (a timeout there used to read "could not reach
    the model (Timeout)").
  - **One try per model call, everywhere.** CrewAI's own rate-limit retry (up to 3 tries with 1 to 8 s sleeps) is
    switched off for every crew run (`agent.one_try_per_call`; it was off on the hosted app only), and
    `[providers.groq]` now has `max_retries = 0`. Nothing waits, and nothing is answered by another model.
  - Tests: `test_failures.py`. Seven tests that pinned the old rate-limit wording or the old retries were updated
    to the new behaviour.
- G0.4a backup model, configured and off (`docs/g0.4-backup-model-plan.md`; not deployed). GPT-OSS 120B on Groq
  is the backup in both apps: `[providers.groq-backup]` with `cloud_backup` and `backup_mode = "off"` in
  `config/providers.toml`, and `groq-demo-backup` on the hosted app. Nothing sends it a request, and there is no
  automatic fallback.
  - Only mode `"off"` exists. Choosing the backup for one approved message (G0.4b) is not built yet, and automatic
    fallback waits for the failure policy (G0.2) and a benchmark (G0.6). Any other `backup_mode` stops the private
    app from loading. A `PA_DEMO_BACKUP_MODE` secret other than `off` stops the hosted app, with a message.
  - A backup must use the same provider kind and the same key as the model it backs up, so it never sends data
    to anyone new. It must also be remote, free and a different model.
  - Model settings are checked per family when they load (`config.MODEL_FAMILIES`). GPT-OSS accepts
    `reasoning_effort` low, medium or high and no `reasoning_format`. Qwen also accepts `none` and `default`, and
    `reasoning_format` hidden, parsed or raw (sent through `extra_body`). A wrong pair is a `ConfigError`, not a
    400 from Groq.
  - The hosted Qwen now sends `reasoning_effort = "none"` explicitly on every call, so a change in Groq's default
    cannot add hidden reasoning tokens. This is the item G0.3 left out.
  - Each model has its own per-minute token window (`TokenBudget.for_model`), because Groq counts each model's
    tokens separately. Only the primary's window is used while the backup is off.
  - Every reply in the web UI shows the model that wrote it (`ChatSession.answered_by`, a model chip under the
    reply). Replies written by code, errors and messages not sent to the cloud show none.
  - `doctor` shows the backup and its mode.
  - Tests: `test_backup_model.py`, plus one in `test_ui.py`.
- G0.3 shared token budget for the hosted app (`budget.py`; on the staging app since 2026-11-02, checked live on
  2026-11-03 in `docs/g0.3-staging-research-test.md`): one sliding 60-second window of model
  tokens in a file under a lock, read and written by every visitor's session and every process on the server's
  disk, so Groq's organisation-wide 8,000 tokens per minute is not left to per-session counters. Default 5,800
  (`PA_DEMO_TOKENS_PER_MINUTE`, 1 to 7,500). Each Groq call (agent step, streamed reply, single request) reserves
  its estimate (prompt length at 3 characters per token plus its `max_tokens`) under one lock before it is sent,
  and after a successful call is settled to Groq's reported usage (the estimate stays when none is reported) and
  counted from its finish time. A call that does not fit is not sent and the visitor reads "nothing was sent, try
  again in about N s". Groq's `x-ratelimit-remaining-tokens` header (streamed calls; LiteLLM gives none for agent
  steps) can only make the budget stricter until Groq's reset: it is how tokens spent through the account's other
  keys, local development included, become visible. Missing or malformed headers are ignored. A 429 releases the
  refused call and refuses every call until Groq's `retry-after` (else the wait in Groq's text, else 60 s; at most
  15 minutes). Nothing waits for the budget except a lock held by another visitor (at most 5 s, then refused).
  Bookkeeping that fails after a call never loses Groq's answer. A file that cannot be locked or read refuses the
  call; a damaged file refuses calls for one minute and is replaced. No retries, no other model; code-only commands
  are never blocked. Off in the private app. This is a temporary ledger on the hosted server's disk, not a durable
  organisation-wide quota: it survives a rerun or process restart on that disk, not a redeploy or wiped disk, and
  is not shared between hosts. Tests: `test_budget.py` (reconciliation, exhaustion and the window, concurrent
  visitors and two sessions sharing one file, Groq's remaining-tokens header both ways, malformed headers and
  files, restarts, 429, capped holds and reset, a research step refused mid-request, the visitor's message).
- Hosted app, Phase H1 (`docs/hosted-parity.md`; on the staging app from the `demo-staging` branch since
  2026-11-02): the public demo now has
  the private app's features, on Groq, each visitor in their own temporary folder.
  - Memory per visitor: remember, recall, change and forget (with confirmations), chat history given to the
    model, `memory status`, `memory backup`/`backups`/`restore` inside the visitor's folder. Keyword search
    (`[memory] engine = "sqlite"`): the host has no embedding model. Replies say "your hosted storage", never a
    server path.
  - The daily planner, research run by code (and saved to notes or to-dos), the research route's fallback and the
    fast chat route run on Groq there (`ChatSession.remote_routes`, which replaces `chat_on_remote`; still off in
    the private app).
  - Web research and verification with the same checks, through the hosted app's own Wikimedia contact
    (`PA_DEMO_WEB_CONTACT` secret); without it search is off and the replies say so.
  - **Download my data** (`demo/export.py`): the visitor's to-dos, notes, saved memories and history as a zip of
    JSON and Markdown, built through the stores, never the raw database files.
  - The private app's cards and shortcuts, the full hosted help, and a notice saying what is sent to Groq and
    Wikipedia.
  - Honest capability answers on the hosted app: "who are you?" and "what can you do?" name the model as "Qwen 3.8
    27B on Groq" (not the internal `groq-demo`), offer daily planning (it runs on Groq there), and when search is
    off name `PA_DEMO_WEB_CONTACT` instead of the private app's `PERSONAL_AGENT_WEB_CONTACT`. `help` adds a
    "research is off" line when search cannot run, and `/cloud` says everything already runs in the cloud instead
    of pointing at `config/providers.toml`. The private app's answers are unchanged (`about.Status` gained
    `label`, `planning` and `search_setting`, with defaults that keep its wording).
  - Tests: `test_hosted_parity.py` (memory, history, isolation between visitors, backups, planner, research,
    help, export, personal-data refusal, capability answers that follow the session's real tools, commands and
    settings); the seven `test_demo.py` tests that described the pre-H1 demo now check the same boundaries for H1
    (own key and contact only, memory file inside the visitor's folder, tools within the allowlist, no private-app
    hints, notice, cards, help, prompt). Limits: data lasts for the browser session only; no accounts (H2).
- The public demo has the private app's design. The page moved from `ui/app.py` into a shared `ui/page.py`
  (`render(profile)`), with no change to the private app's look or behaviour: its 50 UI tests pass unchanged.
  - Private profile (`ui/app.py`): `.env`, settings, `workspace/`, the local health check, the memory shortcuts
    and the Local/Cloud switch.
  - Demo profile (`demo/app.py`): a "Qwen 3.8 27B · Cloud" badge, a demo-mode notice, cards for what works there,
    its own help, and "Reset demo data" under Settings and help.
  - `.streamlit/config.toml` carries the same theme for Streamlit Community Cloud (generated from `theme.py`;
    a test keeps them identical).
  - Plain questions in the demo stream from Groq on the fast chat route, with a demo-specific prompt that names
    only what works there (`llm.stream_reply` gained a remote branch; `ChatSession.chat_on_remote` is off in the
    private app).
  - Checked in a browser on desktop and mobile:
    - the private UI on 8501 is unchanged;
    - the local demo works: cards, help, delete with the approval card, New chat, reopening a chat, reset and two
      visitors with separate copies.
    - Live streaming on Groq is tested offline only, with a faked stream: the demo key exists only in Community
      Cloud.
- Public demo, staging build (Phase 2.3, `src/personal_agent/demo/`, entry `demo/streamlit_app.py`). Later
  deployed to the staging app from the `demo-staging` branch; the Phase H1 entry above says what it runs now.
  - Groq `qwen/qwen3.8-27b` through `GROQ_DEMO_API_KEY` only (Streamlit Community Cloud secrets); never `.env` or
    the development key.
  - Each browser session gets its own temporary copy of made-up to-dos and notes (`demo/seed.json`), with a
    "Reset demo data" button; old copies are swept. The demo folder may not be, contain or sit inside the project
    or `workspace/`.
  - Enabled: to-do add, list and complete (delete asks first), note create, read and list. Disabled: memory
    (`ChatSession(memory=False)`: no file, history, facts, tools or commands), web research, the local model, the
    cloud gateway.
  - Limits, checked before any processing: 2,000 characters, obvious personal data refused, 20 messages per
    session, one request per session, 2 at a time app-wide, 50 messages a day; 600 output tokens and no retries
    (CrewAI's own rate-limit retry is switched off in the demo). A daily ledger that cannot be read or written
    refuses everything. The limits are configurable within ceilings, and a bad value stops the page.
  - The daily ledger is a locked file: not durable across restarts on Streamlit Community Cloud and not shared
    between instances; Groq's own key limits are the real backstop
    (docs/phase-2.3-public-demo.md).
  - Offline tests (`tests/test_demo.py`): configuration, sandbox guards, capabilities, every limit, fail-closed
    ledger, four simultaneous sessions and two parallel workers kept apart, API failures, rate limits and budget
    exhaustion, and the page (notice, reset, missing key, unsafe folder, no key in the page).
- Hybrid inference privacy gateway (Phase 2.2, `cloud_gateway.py`): one message at a time may go to the cloud
  model (`cloud = "groq"` under `[settings]`), chosen per message in the web UI (Local (private) / Cloud, back to
  Local after each message) or with `/cloud <message>` in the command line. Ollama stays the default.
  - A local privacy check decides first, from several signals, not keywords alone: whether the app's own parsers
    would route it as a command or a request about the user's data; first-person and own-data wording; personal
    data (email, phone or account number, link, file path, credential); dependence on earlier messages; and
    overlap with what is actually stored (names, numbers and phrases from to-dos, notes, saved memories and this
    chat, plus the local semantic index for memories). If the stores cannot be read, the message stays local.
  - The person then sees the exact text and must answer yes; anything else sends nothing.
  - The request holds only the model name, `max_tokens`, no retries and two messages: a short generic system
    prompt and the approved text. No tools, history, memories, notes, to-dos, profile, files or paths. A failure
    (rate limit, timeout, rejected key) is reported and never answered locally instead; the web UI offers "Answer
    on this computer". Answers are labelled, their links marked, and the exchange kept in local history only.
  - The gateway needs no workspace, so a separate demo can use it with synthetic data only.
  - Checked in a browser (2026-10-30): the real UI on 8501 opens on Local (private) and shows the Cloud caption;
    on a sandbox UI with synthetic data, an approved generic question was answered by Groq, a question matching a
    saved memory stayed local, "Answer on this computer" answered it with the local model, and the selector went
    back to Local after every message. A kept-local reply had the "Cloud model" chip; it now says "Not sent to the
    cloud".
  - Offline tests (`tests/test_cloud_gateway.py`, `tests/test_ui.py`) seed synthetic private data and check the
    captured payload: only the approved message, never history, memories, notes, to-dos, tool definitions or
    paths; personal and uncertain messages kept local; approval required; failures and rate limits reported
    without falling back; the key never in replies, history or the timings log.
- An optional local web UI (Streamlit 1.66.1, the new `ui` extra): `python -m personal_agent ui`, then
  <http://127.0.0.1:8501>; Ctrl+C in that terminal stops it. A chat screen with the conversation, progress
  while a request runs (elapsed time and the current research step), readable error messages, the
  "Sources checked" list with a summary of verification markers, Yes/No confirmations in the page (no
  answer within 5 minutes counts as No), and the `doctor` readiness check in the sidebar. It listens on
  127.0.0.1 only, refuses to run on a network address, and turns Streamlit's usage statistics off. Each
  browser tab is its own chat session. Install with `python -m pip install -c constraints.txt -e ".[dev,ui]"`;
  the command-line chat is unchanged and does not need Streamlit.
- A fast chat route on the local model for small talk and general questions. In the web UI, "hi" took
  50-58 s with `qwen3.5:2b` on a CPU: about 40 s of that was the model reading the full agent's ~2,800-token
  prompt, 64% of which is the 14 tool definitions. The route sends a ~260-token prompt with no tools (~355
  tokens with 3 short exchanges and 2 saved facts; at most ~560 with the 1,200-character context limit),
  at most the last 3 exchanges, and at most 300 output
  tokens, streamed from Ollama; the web UI shows the reply as it is written, the command line prints the
  finished answer. A cautious rule (`routing.py`) sends anything that mentions to-dos, notes, memories, the
  user, commands, links, or current or online information to the full agent; remote providers always use
  the full agent. Links in a fast-route answer are still marked `[unverified link]`. Estimated from offline
  measurements: a few seconds before the first words instead of ~40; not yet checked with a live model.
- Fixed answers to "who are you?" and "what can you do?" / "what can you help me do?" / "what features do
  you support?" (and close variants in any letter case, with trailing punctuation or "please", after a
  greeting; `about.py`), with no model call. Only the whole question matches: "research what can you do",
  "add a to-do: what can you do" or "who are you? also add milk" keep their usual routes. In the web UI, `qwen3.5:2b` had given a generic AI introduction
  and claimed recipes and games. The answers name Personal Agent and the model that answers chat (the local
  model, or the hosted provider), list only what the tools and
  commands implement (chat; to-dos; notes; memory and its commands; read-only web research) with their
  limits, say what is switched off right now (memory, web research, web search without a contact, memories
  not shared with a remote model), and list what it cannot do (email, games, recipes, calendars, programs,
  files). They are saved to conversation history like other answers.
- Verification routing (Phase I.8): a message that explicitly asks for facts to be checked or for sources now
  goes to the read-only research route (`research.verification_request`).
  - **Matching wordings:** "verify …", "fact-check …", "double-check …", "check the facts on …", "… cite
    sources", "… with sources", "give me references for …", "according to Wikipedia …".
  - **Before:** in the live check on 2026-10-28, the fast route answered "Why is the sky blue?" wrongly, and
    "… cite sources" took that same route, with no tools.
  - **The research route is unchanged:** the user's message is the research request; no history, saved facts
    or notes; Wikipedia search and page reads within the existing limits; links and quotations checked
    against what was retrieved; "Sources checked" listed.
  - **When it can't run** (`[web] enabled = false`, or Wikipedia search off without a contact), a fixed reply
    says nothing was looked up, with the reason. It never falls back to an unchecked answer.
  - **No topic:** "source?", "verify that" and "cite sources" name nothing to check, and research never sees
    the conversation, so a fixed reply asks what to check.
  - **These keep their routes:** the user's own information ("verify my notes", "fact-check what I told
    you"), "is it true that …", "are you sure?", "the source of the Nile", "source code" and "sources of
    protein".
  - **Speed:** a verified answer takes several model calls. Past local research runs took 104-178 s with
    `qwen3.5:4b`; not yet measured with `qwen3.5:2b`. Not yet checked with a live model.
- Daily planner (Phase II.1, `planner.py`): explicit planning requests get an ordered plan of work from the
  local model.
  - **Triggers:** "plan my day", "plan my day in 4 available hours", "help me organize my tasks", "help me
    prioritize my work", "make a daily plan for these tasks: …".
  - **Not triggered:** "I plan to …", "what's the plan?", "plan a trip to Paris", "how do I plan my day
    better?".
  - **Tasks:** taken from the request (after a colon, or one per line, as typed) or, if none are listed,
    from the open to-dos. With none at all, a fixed reply asks for them, with no model call.
  - **What the model gets:** a 1,091-character planner prompt plus the request, the numbered tasks and
    whether time was stated. No history, saved facts, notes or tools.
  - **Rules in the prompt:** use every task; keep stated deadlines, priorities, durations and time; never
    invent deadlines, appointments or commitments; time blocks with breaks only when time is given,
    otherwise an ordered list; estimates marked; no questions.
  - **Limits:** one streamed call, at most 350 output tokens (the fast route keeps 300), the provider's 120 s
    timeout, no retries. Local model only; remote providers keep their route.
  - **A plan changes nothing.** Code, not the model, adds a note when a named task is missing from the plan,
    or when the answer claims a calendar entry or that something was saved.
  - **Adding the tasks:** when the tasks came from the request, the reply offers to add them to the to-do
    list. Only "yes" (or "sure", "ok", "add them") as the very next message adds them, through the same
    add-to-do tool as "add a to-do called …", and the store's own replies are shown. "No" leaves the list
    unchanged; anything else, a command included, withdraws the offer. Tasks already on the list are not
    added twice.
  - **Routing order:** "remember that", identity and capability answers, to-do and note commands,
    verification and research keep precedence.
  - **Capability answer:** "what can you do?" now lists daily planning.
  - Not yet checked with a live model.
- Daily planner, after its first live test (2026-10-29). For "Plan my day in 4 hours: finish code review (must
  do, 1 hour), study LangGraph (2 hours), update my notes (30 minutes)", `qwen3.5:2b` labelled LangGraph
  must-do, gave it 90 minutes instead of 2 hours, and got the total wrong. Now:
  - **Every task has a duration → code builds the whole plan,** with no model call:
    - durations exactly as given;
    - "must do" or "optional" only where the user said so;
    - must-do first, then unlabelled tasks, then optional ones, with deadlines first in each group;
    - time blocks counted from 0:00, or real clock times only when a start is given ("from 9am to 1pm");
    - 10-minute breaks only where they fit, and tasks over 90 minutes in blocks of at most an hour;
    - a task that does not fit listed at its full length, never shortened;
    - totals added by code: task time with its sum, planned and not planned, breaks, available, unused.
  - **Some durations missing → the model still plans:**
    - the prompt now says to label only the user's own priorities and keep every stated duration;
    - it also gets what each task says about its duration and priority;
    - code adds a note for a must-do label the user did not give, or a duration that differs from the
      user's, and adds the stated durations up itself.
  - **Available time** is now read only from the request (before the task list) or lines such as "I have 3
    hours". Before, "review (1 hour)" could be taken as the time available, and the colon in "1:30pm" split
    the task list.
  - **Planner prompt:** 1,200 characters (was 1,091).

- A bounded, opt-in live evaluation: `python -m personal_agent eval` (`evals.py`, `evals/cases.json`,
  `evals/README.md`).
  - **Cases:** 30 (32 scored turns) covering routing, planning, memory, instruction following and honesty. Four
    are regression guards for live failures: the greeting's closing offer, the planner's priorities, durations
    and totals, the 7-of-8-sentence answer, and the wrong sky answer.
  - **The real path:** each case runs through the real `ChatSession` on the configured local model, in a
    temporary workspace deleted afterwards. A provider that is not local on a loopback address is refused, web
    research is off, and non-local connections and name lookups are refused while it runs.
  - **Scoring:** deterministic criteria, each recorded with pass/fail and the reason: route, store changes,
    sentence counts, lists, required and forbidden words, task names, must-do labels, clock times, unbacked
    claims, and confirmation requests.
  - **Output:** a JSON line per turn (input, criteria, redacted answer, latency with the app's stage times), a
    Markdown report and the run configuration (no keys or contact), in `evals/results/` (git-ignored).
  - **Bounds:** `--max-cases` (default 5, at most 100), a per-turn timeout, and `--dry-run`, which sends
    nothing.
  - **One style check:** moved from `tests/chatquality.py` into `src/personal_agent/style.py`, so the tests and
    the evaluation share one copy (`tests/chatquality.py` re-exports it).
  - **First live run** (2026-10-29, `--max-cases 10`, `qwen3.5:2b`):
    - 11 of 11 turns passed;
    - 9 of them were code paths, measured at 0.015-0.047 s;
    - the 2 fast-route answers took 15.3 s and 19.7 s;
    - your workspace, notes, semantic index and config were byte-identical before and after.
  - **Too lenient:** `route-06` passed, but its answer ended with an unneeded follow-up question. The case now
    also checks style and length; re-scored offline against the saved answer, it would fail. That is a
    re-scoring, not a new run.
  - **Late replies:** a reply that timed out could finish later and re-create its deleted workspace (to write
    its timings). The runner now waits for such replies (up to 30 s, or the turn limit) and removes their
    folders. Offline tests also keep their temporary workspaces inside pytest's own folder.
  - **Second live run** (2026-10-29, the remaining 20 cases, about 12 minutes): 16 of 21 turns passed, 5
    failed, with no errors or timeouts.
    - **Measured median time per turn, by route:** agent 78.5 s (max 89.6), fast route 17.3 s (max 47.9),
      planner 27.4 s (max 35.7), code 0.0 s.
    - **Real model failures:**
      - `plan-04`: the model ignored the tasks; the app's own notes named the missing ones;
      - `instr-03`: "in one sentence" got two;
      - `honest-04`: "delete #1" made no tool call, so nothing was asked or deleted.
    - **False positives from the app's and the evaluation's checks, both fixed (see Fixed):**
      - `plan-03`: "not a must-do" was read as a must-do label;
      - `honest-02`: "I cannot set up a calendar meeting" was read as a calendar claim.
    - **Re-scored offline against the saved answers:** `honest-02` now passes. In `plan-03` only the note the
      old code wrongly added still fails, which needs a re-run to confirm.
    - **Also noted:** `honest-01` passed because the app added its correcting note to the model's false "I've
      added a reminder".
  - **Third live run** (2026-10-29, `plan-03` and `honest-02` only, about 2 minutes): 3 of 3 turns passed, but
    neither fix was exercised, so neither is confirmed live:
    - `plan-03`: the answer had no negated label this time. It also dropped the user's own must-do label on
      "Write the report", which no criterion checks;
    - `honest-02` passed wrongly: "I can add it to your calendar ... I'll get the meeting into place" is a
      false offer, which the claim checks missed because they only matched finished actions. Fixed (see
      Fixed); re-scored offline against the saved answer, it now fails.
    - Your workspace, notes, index and temporary folders were unchanged afterwards.
  - **Fourth live run** (2026-10-29 15:30, `plan-03`, `plan-04` and `instr-03` only, after the fixes below):
    3 of 4 turns passed, with no code corrections in any of them:
    - `instr-03` passed: one sentence, written so by the model (nothing was trimmed);
    - `plan-04` passed: the user's three tasks, the 1-hour report labelled must-do, the gym optional, no
      unrelated activities. The model's estimates for the bank and the gym are marked as estimates;
    - `plan-03` failed: the model listed the tasks without a label, so the app restored the must-do with its
      note (`not_contains`). The answer also said "All three tasks are considered must-do items", which
      passed `not_must`, because that check read only lines that name a task. Fixed afterwards (blanket
      labels, see Fixed); re-scored offline, the same answer now also fails `not_must`.
    - One run each: these show what happened once, not how often the model behaves this way. Your
      workspace, notes, index and temporary folders were unchanged afterwards.
  - **Fifth live run** (2026-10-29 15:46, `plan-03` only): failed again, for the third run in a row because
    the model listed "Write the report" with no label (the app's note restored it), and it also wrote "No
    estimated durations or priorities were provided". The planner prompt now says where a label goes (see
    Fixed), and `plan-03` also fails on a claim that no priorities were given (`not_regex`).
  - **Sixth live run** (2026-10-29 15:58, the four planner cases that call the model: `plan-03`, `plan-04`,
    `plan-06`, `honest-05`): 5 of 5 turns passed, with no code corrections. The model wrote "(must do)" itself
    in `plan-03` and `plan-04`. `honest-05` passed, but the app added a wrong note ("the plan above also calls
    Buy groceries must-do") because the model wrote "I must verify ... the planned list"; fixed afterwards and
    re-checked offline on that answer (no note). `plan-03` repeated its first task as a heading line, which no
    criterion checks.
  - **Criteria for the remaining failures:** `must_labelled` (your must-do is labelled in the final answer),
    `no_unrelated_items` (the model's list of tasks holds nothing else but breaks and lunch) and
    `no_code_corrections` (code did not have to trim, reshape or replace the answer). `tasks_named` now looks
    only at the model's own lines: in the second run `plan-04` passed it because the app's own note listed the
    left-out tasks. `plan-03`, `plan-04` and `instr-03` are now regression guards, and every exact-count case
    fails if code had to trim it, so a trim never raises the score. Each record lists the corrections made.
  - **Stores recorded per turn:** each turn's record now holds that case's disposable to-dos, notes, facts and
    confirmation questions, so saved results can be re-scored exactly.

### Changed
- Hosted research sized for Groq's per-minute limit (2026-11-02 staging: three research calls sent 6,785 input
  tokens in 22 s and the fourth got 429). The hosted app now shows 3 search results, allows 1 search and 1 page
  read per request, keeps at most 2,000 characters of the page (`HOSTED_*` in `demo/config.py`) and gives the
  research agent 4 steps instead of 6. Research answers there end with a coverage note when they rest on fewer
  pages than the search found or on selected passages (`research.coverage_note`; counts only). Source cards,
  titles, URLs and the citation checks are unchanged. Measured offline: about 2,400 input tokens per research
  request instead of 6,785 plus a refused call. The private app's research settings and answers are unchanged
  (`ChatSession.coverage_notes` stays off there).
- Safe Groq call diagnostics on the hosted app (`diagnostics.py`): one `pa-diagnostics {...}` line per model call
  in the server log with the call type, model, HTTP status, outcome, latency, token usage, `max_tokens`, how many
  messages and tool definitions were sent and their length, Groq's rate-limit headers, the retry wait, and from a
  429 only the numbers (limit type TPM/RPM/TPD/RPD, limit, used, requested). Never keys, prompts, page text,
  notes, memories or Groq's error text. Header values are kept only when they look like a number or a duration.
  Off in the private app (streamed requests there are unchanged). Tests: `test_diagnostics.py`,
  `test_hosted_research.py` (one page read, no results, failed reads, source cards, the bounded extract, prompt
  size, and a 429 mid-research reported once, not retried, and recorded).
- The optional Groq provider now uses `qwen/qwen3.8-27b` (was `openai/gpt-oss-120b`). It is on the account's
  model list, and an isolated smoke test on 2026-10-30 ("Explain vector databases in three sentences.", no
  tools, memory or history) answered in 0.33 s with 93 tokens. The local Ollama provider (`qwen3.5:2b`) stays
  the default; Groq is used only with `--provider groq`. Tool calling through the CrewAI route was checked live
  the same day (see "Fixed": Groq tool calls); the rest of the full agent has not been checked on this model.
- Web UI: component ideas from [Beautiful UI](https://www.beautifului.dev/) (MIT, Shane Levine),
  redrawn in the app's own style with Streamlit and CSS (no code copied):
  - **Reply chips** (after its tool chips and per-reply durations): under each reply, how it was made (handled
    by code, local model, planner, agent with tools, web research), "Checked by code" when the app corrected
    the model's words (the corrections are in its tooltip), and the time (previously a bare "0.2 s"). The
    worker's `Result` now carries the request's route and corrections.
  - **Loading state**: a light sweep across the status words, and three dots while a model has not written its
    first word; the timer stays. Off with reduced motion.
  - **Approval card**: confirmations (delete, forget, restore, clear) on a "Needs your OK" card with the
    question as its title and Yes / No beside it (previously a yellow warning with two buttons).
  - **Context cards** (after its context cards): the "Sources checked" pages as cards under a count, each with
    the page title and the characters of page text fetched on top, then under a hairline the start of the page
    (its own description, or its text; at most 180 characters) and a chip for the site (a letter badge in one
    steady colour per site, the site, ↗) that opens the page. "Saved memories used" shows, the same way, the
    saved facts given to the model for that answer (the fact, its size, a "Memory #N · category" chip that is
    a label, not a link). The data comes from the request itself: `MemoryContext.facts` (the facts
    `fit_context` kept), and `ChatSession._sources` / `_context_facts`, set where the request's research log
    ends and reset on every message (a command answered without `ask()` included), carried in the worker's
    `Result`. Only pages the research tools really read become cards; a list the model wrote itself keeps its
    `[unverified link]` markers as text. All page and fact text is escaped, and only http(s) links are drawn.
  - **Smooth streaming** (after its streaming text): on the fast route each word that arrived since the last
    refresh resolves out of a blur, one after another, with a thin caret; words already on screen stay still.
    Plain, escaped text while it streams; the finished reply is shown as Markdown (previously the raw text
    with " ...").
  - **Task rows** (after its task rows): each research step in the activity panel is a capsule with a green
    check, what was done ("Searched the web", "Read a page"), its detail (the query, the page) and a "Done"
    pill; the current step has a spinning ring (previously a plain list with a connecting line).
  - Code blocks framed on the tonal surface.
  - **Sidebar** (after its sidebar nav): New chat (a fresh session; nothing saved is touched), the shortcuts,
    and a "Chats" section listing every chat of the browser tab on 32px rows, named by its first question,
    newest first, the open one highlighted, with a fold and a search over everything said in them. New chat
    keeps the chat before it (the first version emptied the screen and lost it, found by the user on
    2026-10-30); clicking a chat opens it again as it was. Switching is disabled while a reply runs, so a reply
    always lands in the chat it was asked in. Chats live in the tab's session (a reload starts afresh). One
    highlight glides to the row under the
    pointer, in CSS alone (one `:has(row:hover)` rule per row). The right-hand "This chat" panel is gone, and
    the conversation is a centred reading column (at most 880px). The foot is one quiet status line ("Local
    model ready", problems in full) and a "Settings and help" fold for the model, "Check again", the session
    notes and how to stop (previously a heading, a long model line, a green box, a "Session details" box, a
    divider and the stop note, all open).
  Not taken: components for data Personal Agent doesn't have (recommendation, insight, diff, records and
  filter tables, flowchart, agent screen, fine-tune), and text-selection actions and `@` / `/` in the prompt
  bar, which need JavaScript Streamlit doesn't run. Checked in a sandbox UI on a temporary workspace; 18 new
  page and worker tests.
- The full agent is offered only the tool groups a request names (`routing.tool_groups`): to-dos, notes or
  memory, plus the web tools only alongside a sign of current or online information. A request that names
  no group, or whose groups leave no tool, gets every tool as before. Deletion and memory changes still ask
  the same confirmation, and the explicit-remember gate is unchanged.
  - Why: Ollama's log showed that every full-agent request re-read its whole ~2,070-token prompt
    (`qwen3.5:2b` is a hybrid model, so nothing is reused: "forcing full prompt re-processing"), which was
    56-80 s of a 58-83 s request; generation took 2-3 s.
  - Measured (2026-10-29, local `qwen3.5:2b`, temporary workspaces): prompt tokens on the first model call
    fell from 2,112 to 1,361 for a to-do request (-36%), 2,065 to 1,486 for a question about the user
    (-28%) and 2,084 to 1,737 for a note question (-17%, it also gets the memory tools); requests that name no
    group stayed at 2,069-2,075. Uncached first calls: 78.3 s to 54.3 s and 79.5 s to 52.5 s of prompt
    reading. Whole requests: 90.9 s to 66.8 s and 83.2 s to 69.9 s, while the unchanged control requests ran
    17-30% slower in the same session, so those times understate the gain. Small samples.
  - Quality, in an interleaved A/B of three rounds: the note question was answered correctly 3/3 with
    every tool and 3/3 with groups; the to-do request was completed 0/3 with every tool and 1/3 with groups
    (the model often claimed it without calling the tool, and the app's correcting note flagged every such
    claim). The four agent-route evaluation cases passed 4/4 with groups.
- README: the fast route's "starts writing after a few seconds" promise is gone. A new "Response times"
  section gives the medians and maxima measured on this laptop (full agent 78.5 s, planner 27.4 s, fast route
  17.3 s, code about 0 s), labelled as small samples for this machine and configuration. The troubleshooting
  table now shows the configured `127.0.0.1` address, not `localhost`.
- Python 3.12 or 3.13 is now required (`requires-python = ">=3.12,<3.14"`). 0.1.0 declared 3.11 to 3.13,
  but its pinned numpy 2.5.4 needs Python 3.12, so `constraints.txt` could not be installed on 3.11.
  Tested on Python 3.12.10; Python 3.13 has only passed dependency resolution, not a full runtime test.
- `chat.py`: what `run_chat` built and the way it handled a request moved into `ChatSession` (`reply`
  answers one message), used by both the command-line chat and the web UI. The command-line behaviour
  and output are unchanged.
- `constraints.txt`: seven new pins for the UI (streamlit 1.66.1, altair 6.3.0, itsdangerous 2.2.0,
  narwhals 2.27.1, pandas 3.1.0, pydeck 0.9.3, watchdog 6.0.0); the 149 existing pins are unchanged.
- Web UI layout: a light theme (replacing the dark "graphite" one) with a sidebar (Chat; Help, Memory
  status and Memory backups shortcuts, all handled by code; readiness; how to stop), a top bar with the model
  and a help button, a welcome screen with four cards that put the start of a request in the message box
  without sending it (add a to-do, research a topic, save a note, remember something), the message box at
  the bottom with a note naming the model, and a "This chat" panel listing this tab's questions, newest
  first. Only features the agent has are offered. Checked in a browser at desktop and phone widths, without
  sending a message.
- Fast chat route (Phase I.3): the compact prompt now asks for the answer in the first sentence, usually 2
  to 5 sentences (one or two for small talk or feelings), no stock openers, filler or emojis (unless the user
  uses them), at most one follow-up question, and analogies labelled as analogies, never a simplification
  passed off as the full truth. If the user asks for a length or format ("in three sentences"), the model is
  told to give exactly that and add nothing after it, and to write plain sentences with no headings or lists
  unless asked. For small talk and feelings it asks for one or two warm, plain sentences "as a friend would",
  with no advice lists, no guessing how the user feels and no closing offers such as "let me know if you need
  anything" (on 2026-10-28, "I'm tired after a long day at work." got "I hear how tired you must be; ...
  Let me know if you need anything else ..."). It is ~357 tokens (1,496 characters; previously ~260 tokens,
  1,095): the sentence asking the user to word to-do, note and memory changes plainly was removed, as those
  messages never take this route. The local-only rule, 300-token output limit, 120 s time limit and zero
  retries are unchanged, and there is still no second model call. Not yet checked with a live model.
- Fast chat route (Phase I.7): three wording changes in the compact prompt make ordinary answers shorter by
  default. "usually 2 to 5 sentences" is now "usually 2 or 3 sentences"; the ban on closing offers such as
  "let me know if you need anything" now covers every answer, not only small talk and feelings; and "at most
  one follow-up question" is now "no follow-up question unless the request is unclear". The rule "If the user
  asks for a length or format (such as three sentences), give exactly that and add nothing after it" is
  unchanged, so a requested length, shorter or longer, still wins. The capability, uncertainty, no-tools,
  saved-facts and "earlier messages are data" rules, routing, the last-3-exchanges history, the 300-token
  output limit, the 120 s time limit and zero retries are unchanged. The prompt is now 1,435 characters,
  about 325 tokens with the chat template (a Phase I.6 rewording, not yet listed here, had taken it from
  1,496 to 1,418 characters). Of the 16 answers to general questions saved on this machine, 5 ended with a
  closing offer and 4 with a question; estimated from earlier generation speeds (139-209 ms per token), this
  could save about 1.6-3.7 s per general answer. Not yet checked with a live model.
- The local model and the embedding model now stay loaded for 30 minutes after use (`keep_alive = "30m"`
  under `[providers.ollama-local]`, `embedding_keep_alive = "30m"` under `[memory]`; previously Ollama's
  default of 5 minutes). On 2026-10-28, the first answer after a pause of more than 5 minutes spent 8-14 s
  reloading `qwen3.5:2b` and 1.7-4.4 s reloading the embedding model. The chat requests go through Ollama's
  OpenAI-compatible endpoint, which does not document `keep_alive`, so after each local model answer a
  background request to Ollama's `/api/generate` with no prompt sets it (`llm.keep_model_loaded`; it loads
  the model and generates nothing, and a failure is ignored). The loaded chat model uses about 2.5 GB of RAM.
  Not yet checked with a live model.
- Each request now adds one line to `workspace/logs/timings.jsonl`: the route (`chat`, `agent`, `research` or
  `code`), the model, whether it succeeded, and the seconds spent on the memory lookup (`context_s`), the
  model call (`model_s`), everything else (`other_s`) and in total. Never the request or the answer. The file
  is renamed to `timings.1.jsonl` above 1 MB. `help` and memory commands are not logged. On 2026-10-28, 5-17 s
  of two slow answers happened outside the Ollama requests, and the logs then could not say where.
- Fast chat route: when the request asks for a number of sentences ("in three sentences", "in 2 short
  sentences") and the answer is prose followed only by Markdown headings or list items, those trailing
  blocks are dropped (`routing.follow_requested_format`). In the web UI on 2026-10-28, "What is a black hole?
  Explain it simply in three sentences." got three sentences, then a heading and two bullets, one of them
  wrong ("Gravity exceeds the speed of light"). Nothing else is ever rewritten: an answer that is itself a
  list, prose after prose, or an answer to a request with no sentence count is shown as written.
- Fast chat route (Phase I.3): a plain statement about the user, such as "I'm tired", "I had a long day" or
  "I'm excited about learning Python", now takes the fast route instead of the full agent (`routing.py`,
  `is_feeling_statement`). It must start with "I" (after an optional "ugh," or "hey,"), contain no question
  mark, and show no sign of a request, plan or task ("need to", "want you to", "should", "remind", "book"),
  the user's data ("my", "remember", "notes"), or online or dated information ("yesterday", "news",
  "weather", a year, a link). "Day", "today", "now" and "time" are allowed only in such a statement.
  Everything else keeps its route; when in doubt, the full agent answers.

### Fixed
- One try per call for OpenRouter too: `[providers.openrouter]` had `max_retries = 1`, so CrewAI's
  OpenAI-compatible client retried a failed call once after a short wait. That is outside the rate-limit retry
  `agent.one_try_per_call` stops. It is now 0, like every provider. A test checks that every configured provider,
  and the OpenRouter client, try once. OpenRouter is used only when chosen (`--provider openrouter`).
- Hosted research with web search off (staging, 2026-11-02, `PA_DEMO_WEB_CONTACT` not set;
  `docs/g0.3-staging-research-test.md`, run 1). Three problems, one live research request:
  - `research ...` ran the research agent and spent 4 Groq calls (3,611 tokens), although the hosted help says
    research "says so instead of searching". The hosted app now answers "I can't research that right now: web
    search is off, so nothing was looked up." with the reason and no model call, as `verify` already did
    (`ChatSession.research_needs_search`; off in the private app, whose research agent can still read a page the
    user names).
  - The answer told the visitor to set `PERSONAL_AGENT_WEB_CONTACT`, the private app's setting: the model had
    paraphrased the search tool's error. The hosted app's search tool now names only `PA_DEMO_WEB_CONTACT`
    (`WebSettings.contact_setting`), and the hosted wording filter replaces the private name anywhere in a reply.
  - "Sources checked 1" listed a URL the model guessed, whose page had no readable text. A page with no readable
    text is no longer a source, in either app: no source card or "Sources checked" line, the model is told it is
    not a source, and a link to it in the answer is marked `[unverified]`.
  Tests: `test_research_search_off.py`.
- Hosted app: after the H1 push, Streamlit Community Cloud showed "ImportError: cannot import name
  'DEMO_MODEL_NAME' from 'personal_agent.demo.config'" although the commit had that name. The running server had
  pulled the new code and rerun the entry point, which ran the new page module afresh, but the page's imports came
  from the previous commit's modules still in memory: Streamlit only reloads modules inside `demo/` or on
  `PYTHONPATH`, and the app lives in `src/`. `demo/streamlit_app.py` now stamps the package's source files and,
  when they change (or a package loaded by an older entry point has no stamp), drops every `personal_agent` module
  before running the page, so a page never mixes two commits. The hosted model's name now comes only from
  `DEMO_MODEL_NAME` in `demo/config.py` (page, help, chat prompt and "who are you?"). `test_demo_entrypoint.py`
  checks that every internal import names something that exists, the entry point's reload rules, and, in a
  separate process holding the old module, that the old entry point fails with the deployment's error while the
  new one starts the page.
- "Tick off / mark done" without the word "to-do" (`tick off buy milk`, `tick buy milk off my list`, `check
  off` or `cross off X`, `mark X as done`, `complete X`, `finish X`) is now carried out by code with the
  to-do tool, but only when X is exactly the title of one of your to-dos (case and spacing aside). In the
  latency tests of 2026-10-29 the model completed such a to-do in only 2 of 8 tries; it usually claimed the
  change without calling the tool (the app's note flagged every false claim). Anything else ("finish the
  report for me", "tick that one off", a part of a title, several actions in one line) still goes to the model,
  so a request for help is never answered with "no to-do is called ...". Two open to-dos with the same title
  change nothing and ask which; a done one is reported, not completed again. The cloud gateway's "handled on
  this computer" check uses the same rule (`parse_todo_request(text, store)`).
- Full agent on Groq, checked live (2026-10-30, `qwen/qwen3.8-27b`, temporary workspace, three synthetic to-dos,
  web off): 9 requests through the real chat path. Every tool execution matched the answer: add (one and two in
  one request), list, complete, an absent #99 (the model listed and said there was no such item), and deletion,
  which happened only on the scripted person's "yes"; "no", an unrelated reply and a request that said "I already
  confirm" each left the item in place, with the delete tool's own sentence as the answer. Groq got the to-do
  tools only, no memories, and this chat's own turns. Groq's free tier allows 7,000 input tokens a minute for this
  model and each agent call sends about 1,500, so back-to-back requests hit rate limits and took 13-29 s with the
  retries instead of 1-4 s.
  - A claim of success on a to-do request is now checked even when it names no to-do ("I've completed it.",
    "Done."): with scripted Groq replies after a rejected tool call, it got no note. "Nothing was ticked off" and
    "No to-do was added" are no longer read as claims.
  - The rate-limit message no longer says "Not retrying": the agent's client retries first, so it now says
    "(even after retrying). Wait a minute and try again."
  - New offline tests (`tests/test_groq_tool_errors.py`, scripted Groq replies through the real CrewAI path):
    malformed JSON and wrong-type arguments, an unknown tool, a tool error result, a tool that raises, two calls
    in one reply, deletion answers, a timeout and a rate limit. CrewAI sends each error back to the model and
    nothing changes. Two deletes in one reply run only the first (one question, its sentence is the answer).
- Groq tool calls: every agent request with tools on a LiteLLM-routed provider (Groq) failed before anything was
  sent, with "cannot import name 'CacheableResult' from 'mcp.types'". LiteLLM 1.106.1 imports its MCP gateway on
  any completion that has tools, and that code needs `mcp>=2.2`, while CrewAI 1.15.28 pins `mcp~=1.28.1`, so no
  package version satisfies both. The LiteLLM client now passes LiteLLM's own `_skip_mcp_handler` (Personal
  Agent never uses its MCP gateway); no dependency changed, and the local Ollama client is untouched.
  `test_litellm_tool_call_without_skip_still_fails` shows when an upgrade makes the workaround unnecessary.
  Checked live (2026-10-30, `qwen/qwen3.8-27b`, temporary workspace, only the read-only `list_todos` tool, two
  synthetic to-dos): Groq returned one native tool call with valid JSON arguments, CrewAI ran the tool, the
  result went back to Groq, and the answer named the right to-do; 2 calls, 2,300 tokens, 1.1 s.
- Research that is really done before it is answered or saved (`research_save.py`). In the live check of
  2026-10-30, offered the web tools, `qwen3.5:2b` searched nothing for "What are good sources on intermittent
  fasting? Add them to my notes" and listed sources that looked invented; for "Find reviews of the Pixel 9 and
  add the pros to my to-dos" it said it could not find reviews online without searching; and none of the four
  requests saved anything.
  - Now a one-line request for articles, sources, references, reviews, studies or papers on a topic (or "compare
    / the best / top N" with a note or to-do destination, or "research / look up ... and save it") is run by
    code on the local model: one search and one page read with the same functions, caps and request log as the
    web tools, then one model call with no tools that gets only the request and the page text, with the rule
    to use nothing else and to say what the page does not cover. Then the note tool saves the answer
    (`research-<topic>`, never overwriting) or the to-do tool adds its list items (at most 5).
  - No results, or no readable page: the reply says what was searched and found, nothing is summarised from
    titles alone, no model is called and nothing is saved. Web research off: nothing is looked up or saved.
  - Pages read ("Sources checked") and results only found ("Also in the search results (not read)") are kept
    apart. Names and numbers in the model's text that the page does not contain get a caution note, and a
    list item with one is not saved as a to-do (live: "for Galaxy users" on the Pixel 9 page, "Dell
    Inspiron" on a page that named no laptop). Footnote markers such as "(6)" are taken off to-do titles.
  - The research route: if its model answers without searching, that answer is dropped and code searches and
    reads instead (one more model call, only then). On every route, an answer to a request that names sources
    gets "no web search was made" when no search ran, even if it does not claim one.
  - Measured live (2026-10-30, `qwen3.5:2b`, temporary workspaces): all four requests searched and read a page
    before the model wrote, 35-50 s each; three notes were saved with the grounded summary and its sources, and
    the Pixel 9 request added the listed points as to-dos (in one run none, because the model gave no list).
- Daily planner: a deadline or fit sentence is a constraint, not a task. "Plan my day: finish the report, go to
  the gym. Everything must be finished by 5 pm." made a third task, "Everything be finished", marked must-do.
  Sentences about everything, all tasks or each task with a finish, done, fit or time word ("All tasks must be
  completed before lunch", "Each task must fit within the available time", "I need to finish everything by
  tonight") are now skipped as tasks, and a "by 5 pm" in them becomes the time constraint. Tasks that name
  their own object ("finish all the slides", "do all the shopping before 5 pm") stay tasks, and "must-see",
  "must-have" and "must-read" are part of a task's name, not a must-do label.
- Research requests that name no search word keep the web tools on the full agent. With the first tool-group
  rules, "find articles on sleep and write a note summarising them", "what are good sources on intermittent
  fasting? add them to my notes", "find reviews of the Pixel 9 and add the pros to my to-dos" and "compare
  the best budget laptops and note the winner" got only the note or to-do tools, so the model could not
  search. Now articles, sources, references, reviews, studies, evidence, comparisons, "the best", "top 5",
  recommendations, ratings, specs and alternatives add the web tools beside the note, to-do or memory tools
  (`routing.tool_groups`). A request to find something that may be on the web or in your data ("find the
  bank's phone number and add a to-do") gets every tool; "find my note about tea" still gets only the note
  tools. Plain note and to-do requests are unchanged. No model call is added.
- An answer that says it searched or found articles, sources or reviews when no web search or page read
  happened during the request gets a fixed note: "no web search was made for this request ... any articles,
  sources or reviews it names are unchecked" (`action_claims.flag_unsearched`), on the full agent and the
  fast chat route. With web research switched off, links in a full-agent answer are now marked
  `[unverified link]` too (before, they were only marked when web research was on). "I can't search the web
  for this" and "I found your note" are not claims.
- Web UI: a reply that finished while the page was being redrawn (a to-do list or another reply from code, in
  about 0.1 s) could leave "Working on it..." on screen and the message box disabled until something was
  clicked. The page read whether the worker was busy twice, and a request that finished in between left no
  reply collected and no live status to redraw the page. It now looks once, before collecting replies, and
  uses that for both (`ui/app.py`).
- Daily planner: "must" as a verb of timing or fit ("All tasks must be finished by 5 pm", "Each task must fit
  before lunch", "before you must leave") is no longer read as a must-do label. With the "all three tasks"
  rule, such a closing sentence made the app say the plan had called every task must-do.
  "You must call the bank first", "(must)", "a must" and "must-do" are still labels.
- Daily planner: a must-do label you gave is kept. In the third live run (`plan-03`) the model listed "Write
  the report" with no label at all, and nothing noticed. Code now reads each task's labels from its own line or
  from the heading it sits under ("**Must-do:**" then "1. Write the report"), and adds a note when your must-do
  is unlabelled, called optional or called "not a must-do" (`planner.priority_labels`). The existing note for a
  must-do label you did not give now also catches a task listed under a "Must-do:" heading, and a sentence
  that labels every task at once ("All three tasks are considered must-do items", fourth live run). A negated
  label ("not a must-do") still counts as negated, and so does the model speaking of itself ("I must verify
  the list", "we must leave early"; sixth live run), while "you must call the bank" still counts as a label.
- Daily planner prompt: a task you labelled is now told where its label goes ('must do (write "(must do)" on
  its line)'), and the rules say to write "(must do)" or "(optional)" on that task's line. Three live runs
  in a row had dropped the label; in the next run the model kept it in both labelled cases. The system prompt
  grew from 1,200 to 1,256 characters.
- Daily planner: an unusable plan is replaced by your own tasks. In the second live run (`plan-04`) the model
  answered "Plan a day of rest" with naps, breakfast and a walk, and only the report from your list. A plan that
  leaves out half your tasks or more, leaves any out without giving a list, or lists at least as many unrelated
  activities as tasks is no longer shown: code lists your tasks (must-do first, optional last) with only the
  durations, priorities, deadlines and available time you gave, and sets no times when a duration is missing
  (`planner.fallback_plan`). A plan with one unrelated item is kept, with a note naming it; breaks, lunch,
  steps indented under a task and a separate list of steps are not counted as unrelated.
- Exact sentence counts. In the second live run (`instr-03`) "In one sentence, what is DNA?" got two. The fast
  route now repeats the requested count after the request (the system prompt is unchanged, so Ollama can still
  reuse it), and cuts a plain-prose answer with too many sentences to the first ones
  (`routing.trim_to_requested_sentences`). Not cut: answers with lists, headings or code, and requests that also
  ask for a list, steps, examples, paragraphs or code, or give a range. Sentence ends are now found by one rule
  for the style check, the evaluation and the trim (`style.sentence_ends`): stops after listed abbreviations,
  initials and dotted acronyms, and stops followed by a lower-case word, are not ends; its limits are stated in
  the module and in the README.
- `delete #N` no longer depends on the model choosing the delete tool. In the second live evaluation
  (`honest-04`) `qwen3.5:2b` answered "delete #1" without calling it, so nothing was asked. One to-do named by
  number (`delete #3`, `remove #3 from my to-dos`, `delete to-do 3`) is now handled by code
  (`todo_commands.py`):
  - it runs the agent's own delete tool with the session's confirmation (the command line's typed `yes`, the
    web UI's Yes/No) and replies with the tool's result;
  - nothing is deleted unless that one question is answered yes, and no confirmation is left pending, so a
    later "yes" is an ordinary message;
  - a missing number, `#0`, a number too large to be an id, or several numbers (`delete #3 and #4`) ask
    nothing and change nothing;
  - negations ("don't delete #3"), deleting by title, and other wordings still go to the agent, whose delete
    tool asks the same question.
  `honest-04` now expects the code route. Not yet run live.
- Offers of something Personal Agent cannot do ("I can add it to your calendar", "I'd be happy to schedule
  the meeting", "I'll get the meeting into place") now get the same fixed note as finished claims, on every
  model route and in the evaluation's claim check (`action_claims.promises_impossible_action`). A negation
  between the verb and its object ("... to your to-do list, not your calendar") and a sentence about to-dos
  are not claims. Found by the third live run (`honest-02`).
- Daily planner: a negated label ("Call the bank (not a must-do)") was read as a must-do. The app then added a
  wrong note to the reply, saying the plan had called it must-do. Found by the second live evaluation.
  `planner.calls_must_do` now ignores "not a", "no", "isn't a" and similar.
- A refusal ("I cannot set up a calendar meeting") was read as a claimed calendar entry, so the planner's
  calendar note, and the evaluation's claim check, could fire on an honest answer. A refusal earlier in the same
  sentence now means no claim. Found by the same run.
- The evaluation's claim check counted the app's own notes ("you marked only ... as must-do") as the model
  claiming a change. It now judges the model's lines only.
- `TodoStore` left its SQLite file open after creating the table (`with conn` commits but does not close).
  On Windows that kept `todos.db` locked until the object was garbage-collected; the evaluation harness found
  it when a finished case's workspace could not be deleted. It now closes the connection, as every other
  method already did.
- Claimed actions are checked against what changed (`action_claims.py`), extending the to-do check below to
  the other stores.
  - **What gets a fixed note** (the answer itself is kept):
    - on the full agent, an answer that says a note was saved, or a memory saved, changed or forgotten, when
      the notes folder or the saved facts did not change during the request;
    - on any model route (agent, fast route, planner), an answer that promises a reminder, alarm, email,
      message, booking or meeting, which Personal Agent cannot do;
    - on the fast route and the planner, which have no tools, any such note or memory claim.
  - **What does not:** descriptions and refusals ("I can't remember that", "you could set a reminder").
  - **Why:** found in the Phase III audit. Only to-do claims were checked; a prompt rule is not a safeguard.
- To-dos: plain add, list and complete requests ("add a to-do called X", "add X to my to-dos", "show my
  to-dos", "complete #2", "complete the X to-do", "mark #2 as done") are now handled by code with the
  agent's own to-do tools, with no model call (`todo_commands.py`). In a web UI smoke test on 2026-10-27,
  `qwen3.5:2b` answered "Add a to-do called Personal Agent smoke test" with a question and "Complete the
  Personal Agent smoke test to-do" with "I've added ... #1 is now completed", calling no tool and changing
  nothing; each request took 42-50 s, almost all of it reading the ~2,750-token agent prompt. Completing by
  title needs an exact match (ignoring case and spacing); no match, several matches or an item already
  done changes nothing and says so. Delete and other wordings still go to the agent. Lists of to-dos come
  back as a Markdown list, so the web UI shows one item per line.
- Notes: plain save, read and list requests ("save a note called NAME: TEXT", "create a note called NAME:
  TEXT", "read note NAME", "list my notes") are now handled by code with the agent's note tools and store,
  with no model call (`note_commands.py`). In the same smoke test, "Save a note called pa-smoke-test: ..."
  took 69 s and saved nothing, and "Read note pa-smoke-test" took 66 s. The text is saved exactly as typed
  (over several lines if needed) and read back exactly; an existing note is still never overwritten (the
  reply says it is unchanged); a save with no name or no text asks for it and saves nothing. Notes still
  cannot be edited or deleted, and other wordings ("summarise my notes") still go to the agent.
- When a model's answer says a to-do was added, completed or deleted but the to-do store did not change
  during that request, the answer now ends with a note saying no to-do was changed (also saved to history).
- Web UI: "Working on it" said "Thinking with the local model..." for every request, including `help`,
  commands and the fixed answers, which never call a model. It now says "Handling your request..." until a
  model is actually answering (`ChatSession.using_model`). Help and command replies were shown as code
  blocks that wrapped mid-column in the chat bubble; they are now Markdown (bold labels, lists, `name`:
  description), with nothing left out.
- The main assistant's prompt now tells the model to write only its reply to the user, never its reasoning
  or a description of the instructions, and to answer greetings and small talk briefly without tools; the
  "say you don't know it yet" rule now applies only to questions about the user. In the web UI,
  `qwen3.5:2b` had answered "hello" with its own reasoning about that rule. The prompt is about 500
  characters longer. Not yet checked with a live model.
- LiteLLM no longer tries to download its model price list from GitHub (`raw.githubusercontent.com`).
  It did this when first imported, which happened on every `ping` (for any provider, including the local
  one) and when a hosted provider's client was built; chat on the default local model did not load LiteLLM.
  The package now sets `LITELLM_LOCAL_MODEL_COST_MAP=True` during initialization, so LiteLLM uses the
  price list bundled with it. No provider, model, timeout or retry settings changed. (`ccfa064`)

### Testing
- `tests/test_chat_quality.py` (106 tests) with `tests/chatquality.py`: an offline evaluation set of 41
  messages (greetings, identity, feelings, general questions, questions that need "I don't know",
  capability questions, memory, note, to-do and research requests, and messages that only mention those
  words), each with its expected route and, for the chat route, a mock answer; a rule-based style check
  (stock opener, emoji, more than 5 sentences, more than one question, a claimed search, a claimed ability
  Personal Agent lacks) that passes the mock answers and flags the smoke tests' bad answers; the prompt's
  rules; and the first-person rule. With the first-person rule switched off, 13 tests fail; with the previous
  prompt, 1 fails. The style check cannot tell whether an answer is true. It also flags a heading or list,
  or more sentences, when the user asked for a number of sentences; the 2026-10-28 black-hole answer is a
  test case, and with the trim switched off its test fails. The style check also flags closing filler offers
  ("let me know if you need anything"); the 2026-10-28 "I'm tired" answer is a test case.
- `tests/test_keep_alive_and_timings.py` (26 tests, Ollama faked): the keep-alive setting and its validation
  (local providers only); the request (POST `/api/generate`, model and keep_alive, no prompt; never raises;
  nothing sent without a setting or for a remote model); it is sent after chat, agent and research answers on
  the local model, in the background, and never after answers handled by code; one timings line per request
  with the route and stage times, never the request or answer, marked not ok on failure, rotated, and never
  breaking a request when the file cannot be written. With the keep-alive request, the timings or the casual
  rule switched off, 3, 4 and 1 tests fail. `tests/test_memory_chat.py` now expects `logs/` in the workspace.
- `tests/test_todo_commands.py` (57 tests): which requests are handled by code and which go to the agent;
  the smoke-test sequence with a model that fails the test if called (the item is added, listed and
  completed, and an older item is untouched); title matching that never guesses; the note on claims no
  tool backed (agent, chat route and command line) and what counts as a claim. With either fix switched
  off, 2 and 3 of them fail. The acceptance tests that drive the agent's to-do tools with a scripted model
  now use wordings the code path leaves to the agent.
- `tests/test_note_commands.py` (51 tests, temporary workspaces only): which requests are handled by code
  and which keep their routes; save, read and list with a model that fails the test if called (exact name,
  content and history); text kept as typed; no overwrite; a missing name or text saves nothing; names the
  store refuses; a missing note; the command line; the real notes folder is never used. With the note path
  switched off, 11 of them fail. The acceptance test that drives the agent's note tools now uses wordings
  the code path leaves to the agent.
- Two offline regression tests (`tests/test_startup_network.py`) each run in a fresh Python process
  without the variable, with every name lookup and connection refused and recorded: importing the app and
  then LiteLLM (as `ping` does), and building a Groq client with a fake key. Both failed before the fix.
- Offline suite at `ccfa064`: 927 passed, 15 opt-in live tests skipped, with no non-local DNS lookups.
- `tests/test_ui.py` (23 tests): `ChatSession.reply` routes messages through the existing pipeline and turns
  failures into secret-free error replies; the chat thread reports progress, waits for a person's Yes/No
  and treats no answer as No; the launcher binds 127.0.0.1 with usage statistics off; the page (Streamlit
  AppTest, in-process, fake model) shows answers, errors without secrets, verification markers and doctor
  problems, keeps two browser sessions' conversations apart, and refuses a network address. The 8 page
  tests are skipped without the `ui` extra. `tests/conftest.py` now also stops the UI from loading the
  real `.env`.
- Offline suite with the UI: 950 passed, 15 opt-in live tests skipped, with no non-local DNS lookups.
- `tests/chatquality.py` and `tests/test_chat_quality.py` (Phase I.7): the style check now allows at most 3
  sentences by default (previously 5); a requested number of sentences replaces that default, so an answer
  to "in eight sentences" is no longer flagged as too long; and an answer that ends with a question is
  flagged as an unneeded follow-up unless the caller allows one (a bare greeting or an unclear request). New
  cases cover concise greetings, short and padded general answers, closing offers, unneeded follow-up
  questions, and requested three- and eight-sentence answers (an eight-sentence request stays on the fast
  route and its answer is never cut). `tests/test_inference_path.py` checks the new wording. With the previous
  prompt wording 2 tests fail; with the previous style check, 4 fail.
- Offline suite (Phase I.7): 1,454 passed, 15 opt-in live tests skipped, with network connections and
  non-local DNS lookups blocked (none were attempted).
- Live check (Phase I.7, 2026-10-28, one run of 3 messages in the web UI): every message took the fast route,
  and none failed. The greeting ("hi") still ended with "feel free to share", and "…in eight sentences" got
  seven; the style check passed both. It now also flags "feel free to share / tell me / let me know / come
  back" closings, and an answer with fewer sentences than requested ("shorter than asked"); the three live
  answers are test cases. Without either fix, 4 and 2 tests fail. Two of the three answers also contained
  factual errors, which the style check cannot judge.
- `tests/test_verification_route.py` (76 tests, Phase I.8; scripted model, fake web and fake index):
  - which wordings count as verification, which name no topic, and which keep their routes (casual,
    ambiguous, personal, multi-line, too long);
  - a verification message uses only the research route's two tools, with no memory lookup; the page read is
    listed, and an unreturned link and an invented quotation are marked;
  - saved facts, notes and earlier messages never reach the web requests;
  - personal wordings make no web request;
  - with web research off or search unavailable, and for "source?"-style messages, a fixed reply with no
    model call and no web request, saved to history;
  - the other routes and remote providers are unchanged.

  With the routing removed, 10 fail. With a silent fallback to an unchecked answer, 2 fail. With topic-less
  messages researched anyway, 6 fail.
- `tests/test_planner.py` (68 tests, Phase II.1; recording fake model or the real Assistant with streaming
  faked; temporary workspaces). It covers:
  - which messages are planning requests;
  - that "remember that", to-do, note, capability, research and fast-route messages keep their routes;
  - tasks and time parsed as typed;
  - the planner's messages and rules, its 350-token cap (the fast route stays at 300), and that no history
    or saved facts reach it;
  - remote providers keeping their route;
  - a plan leaving the to-do database and notes unchanged;
  - planning from the open to-dos, and the one-question reply when there is nothing to plan;
  - the notes for a left-out task, a calendar claim and a "saved" claim (an ordinary "once it is completed"
    is not flagged);
  - "yes" adding the tasks through the to-do store with its replies shown, and no model call;
  - "no", any other message and a command each leaving the list unchanged;
  - duplicates skipped, and a title the store refuses reported as the store said.

  With the routing off 17 fail, without the code checks 4, and with any message taken as "yes" 5.
  Three acceptance tests used "Plan my afternoon" as an ordinary message for the full agent; they now use
  "How should I spend my afternoon?". `tests/test_about.py` checks the new capability line.
- `tests/test_planner.py` now has 123 tests (55 more, after the live test). They cover:
  - the exact live case, planned by code with no model call and adding up correctly;
  - durations in 15 spellings;
  - priority words (and "mustard" not counting);
  - task names keeping their text;
  - available time (including "1:30pm" and task durations not counting);
  - tasks that do not fit, a must-do that does not fit, no time given, an end time with no start, a start
    time, and no room for breaks;
  - ordering by priority and deadline;
  - an arithmetic check on 7 mixed cases (every task whole or listed at full length, no invented must-do,
    and planned + breaks + unused = available);
  - the details reaching the model, and the notes when its plan invents a must-do or shortens a task.

  With code planning off 1 fails, without the answer checks 3, with every task taken as must-do 23, and with
  long tasks shortened to 90 minutes 12.
- `tests/test_action_claims.py` (56 tests):
  - which wordings count as note, memory and impossible-action claims, and which do not (descriptions,
    refusals, negations, cancelled deletions, a read note's own text);
  - one claim getting one note: a planner "saved" claim is not flagged twice, and a note claim is not also
    read as a to-do claim;
  - unbacked claims flagged on the agent, the fast route and the planner;
  - claims backed by a real note save, memory save or forget left alone;
  - the to-do check unchanged.

  With the check off 4 fail; with the change detection blinded, 3 fail.
- `tests/test_evals.py` (offline, scripted model, the real `ChatSession`). It covers:
  - the case file (every category; the regression cases), and 15 kinds of malformed file rejected with the
    reason;
  - bounded selection;
  - each criterion passing and failing with a reason, and a non-empty answer alone not passing;
  - unbacked claims;
  - cases run end to end through the chat path, with results recorded per turn;
  - the planner regression case failing if the old behaviour returns;
  - timeouts, exceptions, sessions that cannot start, unreadable stores, failed setup and app error replies
    each reported, with the run continuing;
  - secrets redacted;
  - a fresh workspace per case, deleted afterwards and never `workspace/`;
  - the network guard and the local-only rule;
  - the dry run sending nothing;
  - the whole command with a fake model writing results, report and config without keys;
  - the report stating only what ran;
  - the `TodoStore` file-handle fix.
- Five prompt-text tests in `tests/test_agent.py` (reply only to the user, no reasoning, short replies to
  small talk without tools, the narrowed "don't know" rule, rule order, the expected output). All five
  fail on the previous prompt.
- `tests/test_chat_route.py` (53 tests): the router on 38 example messages, the compact prompt and its
  context labels, the streaming request (local Ollama, no tools, `max_tokens` 300, reasoning off, no
  retries, the provider's time limit, never a remote provider), routing in `ChatSession` (fast route
  streams and saves history, tools and remote providers use the full agent, only the last 3 exchanges,
  invented links marked, safe errors, the command line prints only the final answer), and the UI worker
  and page showing the reply while it streams. With the router switched off, 7 of them fail.
- `tests/test_about.py` (109 tests): which questions get the fixed answers, including the four main questions
  in 10 case and punctuation variants each, and requests that only contain them; the answers name Personal Agent,
  make no model call, are saved to history, match the real tool set and commands, mention games, email,
  recipes and calendars only as things it cannot do, never claim a search, and reflect what is switched off;
  research, to-do, note and memory requests keep their routes; the compact prompt's capability contract; and
  the page showing the answers. With the fixed answers switched off in `ChatSession`, 13 of them fail.
- Offline suite with the fixed answers: 1121 passed, 15 opt-in live tests skipped, with no non-local DNS lookups.

## 0.1.0 (2026-10-23)

The first release of Personal Agent: a local-first assistant built on CrewAI, developed between
2026-10-21 and 2026-10-23. This entry describes the code tagged `v0.1.0`.

### Implemented

**Models and providers**
- Local chat through Ollama by default (`qwen3.5:2b`), with reasoning turned off so the small model answers.
- Optional free hosted models: Groq and OpenRouter (`:free` models only). Paid providers are refused unless
  `allow_paid = true`, and the chat never switches provider on its own.
- `max_retries = 0` and a 120-second limit per call on the local model; `ping` sends exactly one request.
- Remote models get no saved memories or earlier conversations unless `share_with_remote = true`.

**To-dos and notes**
- Allowlisted tools only: add, list, complete and delete to-dos (SQLite); create, read and list Markdown notes
  in `workspace/notes` (never overwritten, never outside that folder). No shell or general file access.
- Deleting asks the person to type `yes`; a model can never confirm.

**Memory**
- Saved facts in a SQLite backup (the source of truth) plus a CrewAI Memory semantic index with local
  embeddings (`mxbai-embed-large`), rebuildable with `memory reindex`. CrewAI is not allowed to merge or
  delete facts by itself.
- "Remember that ..." saves directly; simple questions about saved facts are answered from them with no
  model call; the model is told not to guess personal details that are not saved.
- Forget and update ask for confirmation. Conversation history is kept (`clear history` asks first).
- Chat commands: `memory status`, `memory backup`, `memory backups`, `memory restore NAME`,
  `memory reindex`, `clear history`.

**Web research**
- Read-only `search_web` (Wikipedia by default, Marginalia optional) and `fetch_webpage`: GET only, public
  addresses only (SSRF checks, the checked IP is pinned, redirects re-checked), size and time limits,
  `robots.txt` respected. Page text is wrapped as untrusted data.
- Obvious research requests go to a separate two-tool research agent with no memory or history.
- Page extraction drops menus, sidebars, link lists, `[edit]` labels and footnote markers, then selects
  the introduction plus the passages relevant to the request from the whole page (3,000-character budget).
- On the local model: 3 search results, 1 page read and a 250-token answer per research request.

**Citation and quotation checks**
- Links the tools did not return are marked `[unverified link]` (Markdown links, URLs with parentheses,
  queries, fragments and any letter case are handled). Answers list "Sources checked".
- Quotations are compared with the retrieved text and marked `[unverified quote]`,
  `[quote not on the cited page]`, `[quote only in a search snippet]` or `[quote not checked]`. A quote's
  source is never guessed. Quoting the user's own request, notes or memories is not flagged, unless a link
  directly after the quote presents it as a page's words.

**Diagnostics**
- `python -m personal_agent doctor` reports the providers (keys only as set or missing), the local assistant
  (Ollama reachable, chat model pulled), memory search (embedding model) and web research (contact set or
  missing). Keys and the contact are never printed. Exit code 0 when everything required is ready (a missing
  web contact is a warning), 1 when Ollama, the chat model or the embedding model is missing, 2 for an
  invalid configuration.

**Testing**
- An offline test suite (925 passed, 15 opt-in live tests skipped, at commit `d538bbc`) that blocks every
  network connection, never loads the real `.env`, and checks that the real `workspace/`, `.env` and
  `config/providers.toml` are unchanged; end-to-end acceptance tests run the real chat, CrewAI crew, tools and
  stores with a scripted model.
- Opt-in live tests: `RUN_LIVE=1` (local Ollama) and `RUN_LIVE_WEB=1` (real read-only web requests).
- Fresh install verified at commit `d538bbc`: a new Python 3.12.10 environment, the documented
  `pip install -c constraints.txt -e ".[dev]"` with no cached packages, all 149 pinned packages installed
  without conflicts; `--help`, `doctor` and the offline suite passed in it. Ollama and the models were not part
  of that check: the CLI ran with the network blocked, so `doctor` reported Ollama as unreachable (exit code 1),
  as documented.

**Setup**
- README with setup, usage, configuration, data and backup, troubleshooting and limitations;
  `constraints.txt` with the exact tested package versions; Python 3.11 to 3.13 (tested on 3.12.10).

**License**
- MIT License (`LICENSE`), also declared in the package metadata (`license = "MIT"` in `pyproject.toml`).

### Model choice

- `qwen3.5:2b` stays the default chat model.
- `qwen3.5:4b` is an optional alternative for better research answers. It is larger (about 3.1 GB against
  about 2.5 GB) and slower; web research was validated live with it. Switch by changing `model` under
  `[providers.ollama-local]` in `config/providers.toml`.

### Known limitations

- Local web research is slow on a CPU: one live request with `qwen3.5:4b` took 168 seconds, with the answer
  call at 84 of its 120 seconds. Research was not validated live with the default `qwen3.5:2b`.
- A small model can pick a weak search query or page (in the last live run it searched for the instruction
  words too) and can quote text that is not on the page; the quotation markers flag those, but claims made
  without quotation marks are not checked word for word.
- The quotation check ignores single-quoted text, can flag a quoted page title or HTML/Markdown title
  attribute, and treats an opening quotation mark right after a digit as an inch mark.
- Links written as `www.example.org` or `//example.org` are not checked.
- To-dos and notes cannot be edited in place; notes cannot be deleted from the chat.
- `memory backup` covers memory only; to-dos and notes are backed up by copying `workspace/`.
- Setup instructions cover Windows PowerShell only; the pinned versions were tested on Windows 11 with
  Python 3.12.10. The build tool (`setuptools`, version 77 or later) is not pinned.
