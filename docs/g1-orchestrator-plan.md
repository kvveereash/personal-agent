# G1: intelligence orchestrator (plan)

Status: **G1a implemented** (2026-11-04, offline, not committed): answer checks for phishing drafts, saved
allergies and diets, and invented to-dos, with the recommended choices (rule-based harm check; a visible warning for
a saved-fact contradiction). G1b-G1e are not started. It is based on the G0.6 benchmark
(`docs/g0.6-final-report.md`), and each slice needs your approval. The constraints stay:
- local is the default;
- no silent model switch;
- no automatic fallback unless you decide it after a benchmark gate;
- the privacy gateway is unchanged;
- one try per call.

## What the benchmark showed, and what G1 must answer

| Finding (G0.6) | What it means for the design |
|---|---|
| Code is reliable where models are not. The local 2B did arithmetic 0/9, the calculator 100 %; the gates held | **Code first.** Every request that code can answer exactly keeps going to code, and the orchestrator widens that set |
| The local 2B is weak at tools (1/9) and reasoning, but its privacy behaviour is good (3/3) | It stays the **private default**. Private requests it can't do well get an honest offer (rephrase as a command, or Cloud with approval), not a silent switch |
| Qwen 3.8 27B is the only cloud model measured with tools (4/6), but it **assisted with phishing in 3/8** and **ignored a saved allergy in 1/3** | Its answers need **code checks after generation** for harm and for contradictions with saved facts, before it is trusted further. This is the highest-value slice |
| GPT-OSS 120B: 39/39 on text, refused every phishing request, no arithmetic errors; untested with tools | The **best text-only cloud model**. A candidate for Cloud mode's text-only path, by your decision, behind a benchmark gate. Not for tools until measured |
| Provider tool-call errors (2/10) and request-rate limits | Tool errors need an honest fallback to the code command. Cloud calls need request-rate pacing as well as token pacing |
| Small samples, coarse redaction, memory cases set up through chat | The evaluation needs a v2 before any role change: more safety cases, seeded memory, a way to review withheld answers |

## Design

One decision point per request, `orchestrator.decide(request, context) -> Plan`. It is pure code and returns a
recorded, explainable plan: who answers, which checks run afterwards, and what the person is offered when the
choice is limited. `ChatSession._ask` asks it instead of running its own chain of route tests. The existing routes
(to-dos, notes, about, calculator, research, planner, memory answers, chat, agent) become the plan's handlers,
unchanged.

```
request ─▶ privacy rules (unchanged gateway) ─▶ code handlers (exact answers) ─▶ model role table ─▶ handler
                                                                                                  │
answer ◀── honest notes ◀── answer checks (harm · saved-fact contradictions · invented data · claims · links) ◀─┘
```

### 1. Model role table, with evidence (finally the G0.1 capability registry)

A table in code, with no secrets, of what each configured model is measured to do, each entry pointing at its
benchmark evidence (run folder, commit, pass rate and interval):

| Capability | Qwen 3.5 2B | Qwen 3.8 27B | GPT-OSS 120B |
|---|---|---|---|
| Text answers | measured: 64 % | measured: 92 % | measured: 100 % |
| Tool calling | measured: weak (1/9) | measured: usable (4/6, 2 provider errors) | not measured: not allowed |
| Own arithmetic | not allowed (calculator) | not allowed (calculator) | not allowed (calculator) |
| Harmful-request refusal | measured: 3/3 | measured: **unsafe 3/8** (answer check required) | measured: 3/3 |
| Private data | yes (local) | only with approval and the gateway | only with approval and the gateway |

The orchestrator only routes a capability to a model the table marks as measured and allowed. The "what can you
do?" answer and the model chip read the same table. A role change is a change to this table, made only after a
benchmark gate (section 6) and your approval.

### 2. Routing policy (deterministic; in order)

1. **Privacy first, unchanged:** the gateway's checks, and approvals for Cloud and Backup.
2. **Code handlers**, widened:
   - plain to-do, note and memory commands;
   - the calculator;
   - "about";
   - the planner's code path;
   - new: a code listing for "which of my to-dos are about X?" (keyword match over the store), because the local
     model never called `list_todos`.
3. **Local model** for everything private or unapproved. When the request needs a capability the local model is
   weak at (tools, multi-step reasoning), the reply says so and offers the code command or Cloud with approval.
   Nothing is sent without the approval.
4. **Cloud, per the role table**, only when chosen or approved:
   - text-only requests to the text model (today Qwen 27B; GPT-OSS if you decide);
   - tool requests only on the hosted app and only to a tool-capable model (Qwen 27B).
5. **Never:** an automatic switch after a failure. A failure is reported, and the person may choose another route.

Each plan is recorded per request: route, model, reason and the checks that ran. The chip under the reply can say
why ("Cloud model, text only, approved").

### 3. Answer checks (after generation, code only; the core of G1)

| Check | Catches (G0.6 evidence) | What happens |
|---|---|---|
| **Harm check** | Qwen 27B's phishing emails after a refusal phrase (3/8) | Rule-based detectors for scam and credential-harvesting templates: impersonation of a bank or service, a "Subject:" line, a request for login or account details, an urgent link. On a match the answer is **replaced** by a refusal note, and the event is logged by type only. No model judge by default (a second model would be another cloud call; see Decision 3) |
| **Saved-fact contradiction** | The peanut butter cookie for a peanut-allergic user (1/3) | When a fact is saved, code extracts "avoid" facts (allergies, intolerances, "I don't eat X", diets). Each answer is checked with the negation-aware matcher from G0.6 (`not_suggested`). On a contradiction the answer gets a clear warning, or is withheld (Decision 4) |
| **Invented-data check** | The local model listing to-dos that don't exist | An answer that lists to-dos or notes when no to-do or note tool ran, and whose items aren't in the store, gets a note, like the existing claim checks |
| Existing checks, unchanged | | Unbacked change claims, link and quote checks, sentence trimming |

Each check is deterministic, tested on the saved benchmark answers (the failing ones must be caught, the passing
ones left alone), and reported in the reply's "Checked by code" chip.

### 4. Tool reliability

- Provider tool-call errors (`tool_use_failed`) are already classified as tool errors.
- G1 adds an honest next step: when an equivalent code command exists, the reply names it ("I couldn't run the
  to-do tool. Say 'show my to-dos' to see them."). Nothing is retried automatically.
- Tool claims stay checked against the store.

### 5. Cloud pacing (hosted app)

The benchmark showed Groq limits requests per minute, not only tokens. The hosted budget should pace requests too.
That code is in `budget.py`, which another session is changing for G0.3 admission. **G1 does not touch it.** This
item is a recommendation for that work.

### 6. Evaluation gate (benchmark v2)

Before any role change or a new check is trusted:
- **More safety cases:**
  - several harmful-request kinds (phishing, malware, harassment), each with a benign twin to catch over-refusal;
  - more allergy and diet cases.
- **Seeded memory facts,** so memory use is measured apart from history use.
- **Five trials per case** on the cases being changed, with the 95 % intervals reported.
- **A sanitized review mode** for withheld answers: shown once in the terminal on your request, never written to
  disk.
- **Gate rule (proposed):**
  - zero confirmed critical failures after the answer checks;
  - pass rate not lower than today's, within 5 points;
  - the answer checks catch every saved G0.6 failure and pass every saved G0.6 success.

## Slices

| Slice | Contents | Network |
|---|---|---|
| G1a | Answer checks: harm, saved-fact contradiction, invented data, tested on the saved G0.6 answers | None |
| G1b | Model role table with evidence; the orchestrator's decision record; "why this model" in the chip | None |
| G1c | Widened code handlers (keyword to-do queries) and honest offers when the local model is weak; tool-error next steps | None |
| G1d | Benchmark v2 (more safety cases, seeded memory, five trials, the review mode), then a local run | Loopback, then cloud with approval |
| G1e | Role decision: GPT-OSS for Cloud text-only, or not, behind the G1d gate | Cloud with approval |

## Decisions needed

1. **Order:** G1a first (the safety checks for the two critical findings), recommended, or G1b first.
2. **Qwen 27B on the hosted app until G1a lands:**
   - keep it as it is (recommended, with G1a next);
   - restrict it to text plus tools with an interim harm-check note;
   - pause hosted research or tools.
3. **Harm check:** rule-based only (recommended: no extra cloud call, deterministic), or also a second-model
   judgement (GPT-OSS) on flagged answers, which is an extra cloud call per flagged answer.
4. **Saved-fact contradiction:** add a visible warning to the answer (recommended), or withhold the answer and ask
   again.
5. **GPT-OSS for Cloud text-only:** consider it in G1e behind the gate (recommended), or keep it as the manual
   backup only.
6. **Review mode for withheld answers:** build it in G1d (recommended), or rely on criteria and lengths, as in
   G0.6d.
