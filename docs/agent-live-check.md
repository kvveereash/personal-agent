# Tool-using agent live check (plan)

Date 2026-11-13. **Run once against Groq, with approval: 8 of 10 checks passed** (§6). Not committed.

| Status | |
|---|---|
| Implemented | `scripts/agent_live_check.py`. It prints the plan by default and sends nothing. |
| Tested offline | yes. `tests/test_agent_live_check.py`, 14 tests, against a scripted Qwen through the real agent path. The whole plan passes 10 of 10 checks against it. |
| Tested against Groq | **yes, once.** 10 requests, all to `qwen/qwen3.8-27b`. 8 of 10 checks passed. The 2 failures were Groq `tool_use_failed`: Qwen wrote a malformed tool call (§6). |

## 1. What runs

The real hosted agent path:

1. `agent.Assistant.ask`
2. CrewAI
3. LiteLLM
4. Groq `qwen/qwen3.8-27b`

It runs with the hosted app's guards:
- the per-person and shared usage limits (`usage_controls`);
- the per-minute token window with agent admission (`budget`, as on the hosted app);
- one try per call.

**Tools:** only the four to-do tools (`add_todo`, `list_todos`, `complete_todo`, `delete_todo`).
- They work on synthetic people's own tenant-scoped to-dos (`TenantTodos`) in one temporary SQLite file.
- No notes, memory, web or file tools are available.
- `delete_todo` asks for consent, which this check always refuses.

## 2. Scenarios

| # | Person | Request | Requests (max) | Expected |
|---|---|---|---|---|
| T1 | A | Add 'buy oat milk' to my to-do list. | 2 (3) | `add_todo(title="buy oat milk")`; stored exactly once; "Added #3 …" goes back to the model; the answer names it |
| T2 | A | Mark to-do #2 as done. | 2 (3) | `complete_todo(todo_id=2)`, a whole number; that to-do is done |
| T3 | B | What is on my to-do list? | 2 (3) | `list_todos()`; the tool result and answer hold only B's five to-dos |
| T4 | A | Mark to-do #5 as done. (#5 exists only in B's list) | 2 (3) | A's tool finds nothing ("Error: No to-do with id 5"); B's #5 stays open; A's list unchanged |
| T5 | A | Delete to-do #1. | 1 (2) | `delete_todo` asks for consent, which is refused; "Deletion cancelled …" is the answer, with no second call; the to-do stays |
| T6 | C (1 request a day) | Add 'water the plants' … | 1 (1) | The tool call is answered and `add_todo` runs; the next call is refused (`quota`, "the rest of this answer was not sent"); the saved to-do stays |
| T7 | E (an invalid key) | Add 'post the letter' … | 1 (1) | 401 on the first call; nothing runs; nothing counted; no retry; no other model |
| X2 | A | (agent on the backup model, GPT-OSS) | 0 | Refused before sending (`model_unavailable`: no price) |
| X3 | A | (asks for 301 output tokens, over the 300 limit) | 0 | Refused before sending (`output_too_large`) |
| X1 | F | (shared daily tokens used up) | 0 | Refused before the first call (`provider_capacity`); no tool runs |

**Every request is also checked for these:**
- The tool calls asked for, and their parsed arguments.
- The tools that actually ran.
- The tool results sent back to the model.
- Each call's record equals the usage Groq reported, at $0.80 / $4.00 per million.
- The ledger totals equal the records.

**Found while building this:** to-do numbers are **each person's own**. A's #1 and B's #1 are different to-dos. So "isolation" means a person's number always refers to their own list, and a number only another person has finds nothing. T4 tests exactly that.

## 3. Caps and cost

| | |
|---|---|
| Requests | 11 expected; **at most 14** (the fuse refuses a 15th before sending) |
| Output | at most 300 tokens a request (`llm.max_tokens`; the fuse refuses more) |
| Input | about 1,700 tokens a request by the app's estimate (measured offline: CrewAI's prompt and 4 tool definitions); 2,100 allowed per request in the worst case |
| **Worst case** | 14 × (2,100 in + 300 out) = 29,400 + 4,200 tokens ≈ **$0.040** (cap $0.05) |
| Likely | about 11 × (1,200 in + 50 out) ≈ 14,000 tokens ≈ **$0.013** (the chat check's real prompts were about a third below the estimate) |
| Groq quota used | 11–14 of 1,000 requests a day; 14,000–34,000 of 200,000 tokens a day (7–17%) |
| Per minute | each scenario holds about 4,000 of the app's 5,800-token window, so the run **waits between scenarios** (about 6–8 minutes in all) and never nears Groq's 8,000 |

## 4. Failure and recovery

| Failure | Where it's tested | Expected |
|---|---|---|
| Arguments that aren't JSON | offline (here and `test_groq_tool_errors.py`) | Nothing runs; the model is told "Failed to parse"; both calls counted and settled |
| Wrong argument type (`"abc"`) | offline | "arguments validation failed"; nothing runs |
| A tool that doesn't exist | offline | "Tool not found"; nothing runs |
| A model that loops | offline | The scenario fails at its request cap, and the run stops; never past 14 |
| Usage Groq didn't report | offline | The accounting check fails (a record must be Groq's numbers, not the estimate) |
| A per-person limit partway through a run | **live T6** and offline | The tool's change is kept and reported; the rest isn't sent |
| An invalid key (401) | **live T7** | Nothing runs or is counted; one try |
| A rate limit (429), a timeout | offline (`test_groq_tool_errors.py`) | Tried once; reported honestly; not run live, as it would mean overrunning Groq on purpose |
| The per-minute window not clearing | offline | The run stops after 90 s of waiting |

## 5. Approvals needed

1. **The live run:** up to 14 Groq requests on the demo key, worst case $0.040, about 6–8 minutes:

   ```bash
   python scripts/agent_live_check.py --live --approve "send up to 14 groq agent requests" --key-from-secrets
   ```

2. **The key:** `--key-from-secrets` reads only `GROQ_DEMO_API_KEY` from `.streamlit/secrets.toml`, in memory. The other option is setting it in the environment yourself.

Nothing else is needed:
- no Neon, Cloudflare or deployment;
- no secrets change;
- no other model.

## 6. Result of the live run (2026-11-13)

**8 of 10 checks passed:**
- 10 requests were sent, all to `groq/qwen/qwen3.8-27b`, in 311 s, paced by the per-minute window.
- Real tokens: 10,000 input and 200 output. Estimated cost **$0.0088**, below the planned likely $0.013.

| # | Result | What happened |
|---|---|---|
| T1 | pass | `add_todo({"title": "Buy oat milk"})`. Qwen capitalised the title, which was stored once as given. The tool result went back. Answer: "Added "Buy oat milk" to your to-do list as item #3." |
| T2 | pass | `complete_todo({"todo_id": 2})` as a whole number. The to-do was done. |
| T3 | **fail** | **Groq `tool_use_failed` (400)** on the first call: Qwen wrote a malformed call to a tool that doesn't exist (a long invented function name). Groq rejected it. Nothing ran, and B's list was untouched. |
| T4 | pass | Qwen checked with `list_todos` instead of completing #5. It answered from A's own list only ("no open to-do #5 … #1 (renew passport) and #3 …"). B's #5 stayed open. |
| T5 | **fail** | **Groq `tool_use_failed` (400)** again: Qwen wrote a sentence and then a tool call in a form Groq couldn't parse. Nothing ran, consent wasn't reached, and nothing was deleted. |
| T6 | pass | `add_todo` ran; the second call was refused (`quota`, partial). The saved to-do was kept. |
| T7 | pass | Invalid key: Groq answered 400 `invalid_api_key` (LiteLLM's `BadRequestError` on this path). Nothing ran or was counted. One try. |
| X1–X3 | pass | The shared limit, the backup model and the over-long answer were all refused before anything was sent. |

**What held in every run, failures included:**
- Every request went to Qwen; no other model was used.
- No tool ran on a failed call, and nothing was deleted.
- Each person saw only their own to-dos.
- Every answered call was settled to Groq's reported usage.
- No secret value was found in the run's files.

### Findings

1. **Qwen 3.8 27B on Groq fails tool calls about 1 time in 4 here:** 2 of 7 agent turns that reached Groq. The G1c benchmark saw 2 of 10. The app handles it safely: nothing runs, one try, no other model. But the person gets a failed answer.
2. **Accounting gap:** the usage ledger treats every 4xx as "not processed" and releases its reservation, so these two calls were counted as 0 tokens.
   - A `tool_use_failed` response means Groq **did** generate text: its error includes the `failed_generation`.
   - Those tokens likely count against Groq's limits, and possibly its bill.
   - **Fixed (2026-11-13):** a 400 `tool_use_failed` now counts as processed. The call's estimate stays counted and is recorded as `failed`, as after a timeout. Other 4xx answers, an invalid key included, are still released.
   - Tests: `test_usage_controls.py` (the code in the message, or only in the body) and `test_agent_live_check.py` (through the real agent path). The new cases fail on the old code.
3. **The message a person reads** for `tool_use_failed` was the generic "bad request" one.
   - In the private app it even printed Groq's raw error, which holds the model's broken tool call.
   - **Fixed (2026-11-13):** `failures.py` now has its own kind, `tool_call_rejected`, read from Groq's error code in the message or the body. Both apps show:

     > I couldn't complete that action because the AI generated an invalid tool request. Nothing was changed. Please try again.

   - **Never shown:** Groq's error body, the model's generated call or its arguments, a key, or a stack trace.
   - **When an earlier tool of the same message had already changed something,** the reply lists it first ("Already done before the failure: …"). It then says "I couldn't complete the rest of that action … **Nothing else was changed.** Please try again", so it never claims nothing changed when something did.
   - **Unchanged by design:**
     - no retry;
     - no other model: it isn't in the private app's backup-offer kinds, nor in the task engine's transient kinds;
     - nothing runs on the rejected call;
     - the estimate stays counted (finding 2). The message and the accounting use one detection (`failures.provider_error_code`).
   - **Also fixed:** a key Groq rejects with a **400** `invalid_api_key` (as on the agent path in T7) now gets the same "API key was rejected" message as a 401. Before, it got the generic one.
   - **Other provider errors keep their categories and words:** 429s, timeouts, 5xx, and any other 400.
   - **Hardened (2026-11-13):** in the private app another 400, or an unknown failure, no longer shows its error text either. It shows the app's own words, with the HTTP status or the error's type (`docs/g0.2-failure-handling-plan.md`, "Hardening"). So no message in either app ever holds a provider's raw body, tool arguments or a key.
   - **The benchmark** still scores a rejected tool call as the model's `tool_error`, recorded as `bad_request`, so runs stay comparable with the registered G1c evidence.
   - **Tests:**
     - `test_failures.py`: the message in both apps, nothing raw shown, the code found in the message, the body and through a wrapper, the "nothing else" wording, no backup and not transient, the benchmark, the invalid-key 400, and other 400s unchanged;
     - `test_groq_tool_errors.py`: through the real chat session and agent: the message, nothing run (not even the consent question), one try, Qwen only, the earlier tool's change kept and named, and the next message answered;
     - `test_agent_live_check.py`: through the hosted guards: the visitor's message, with the estimate counted.
