"""G0.3d: the hosted agent's conversation context, bounded to what one turn can afford.

The hosted app admits a whole agent turn to its shared per-minute token budget (budget.py, G0.3b): the first call's
estimate plus the hold for its second call, which resends the same prompt. So every character of history or saved
facts counts twice, and a session that fit when fresh was refused once its history grew (staging, 2026-11-05: "add
eggs" as a sixth message). This module chooses, by code and with no model call, how much of the stored context goes
into the agent's prompt:

- the current request is always sent in full (nothing here shortens it);
- saved facts that match the request come first, most relevant first, whole lines, within their own allowance:
  persistent memory is kept apart from the conversation and is never pushed out by it;
- then the newest whole exchanges (a user message and its reply), newest first, while they fit both the configured
  history allowance and the room this turn has left under the budget;
- a message that refers back to earlier ones ("delete the second one", "yes") is refused, before anything is sent,
  when not even the newest exchange fits: it is never sent without the exchange it depends on.

The room is worked out from the same figures budget.py uses (CHARS_PER_TOKEN, the output allowance, run_hold), the
exact size of the tool definitions this request is offered (G0.3c) and the agent prompt's fixed size. It decides only
what is sent. Admission is unchanged: budget.py still estimates the real first call, with this bounded context and
these tools, and refuses it honestly if it does not fit. There is no retry with less history or fewer tools.

Nothing here changes stored history: it reads the recent turns and saved facts and returns what to send.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from personal_agent import budget
from personal_agent.agent import TASK_DESCRIPTION, TASK_EXPECTED_OUTPUT, safe_input
from personal_agent.memory import NONE, Fact, MemoryContext, Turn, format_facts, format_history

# CrewAI's own text around our task in the agent's first call: the system message built from build_agent's role,
# backstory and goal (501 characters) and the wrapper around the task description and expected output (150).
# Measured from the first call's messages; tests/test_bounded_context.py rebuilds a real first call and pins this,
# so a change in CrewAI or in build_agent fails a test instead of drifting.
CREWAI_PROMPT_CHARS = 651
# Our task text with both context slots empty ("(none)") and no request.
TEMPLATE_CHARS = (len(TASK_DESCRIPTION.replace("{recent_conversation}", NONE).replace("{memory_context}", NONE)
                      .replace("{request}", "")) + len(TASK_EXPECTED_OUTPUT))
AGENT_PROMPT_CHARS = CREWAI_PROMPT_CHARS + TEMPLATE_CHARS
# Kept free under the ceiling, for anything the prediction cannot see. A shortfall is still caught by admission.
SAFETY_TOKENS = 25
# When the tool definitions cannot be measured: about the size of all 14 (6,350 characters measured for G0.3c), so
# the guess errs towards sending less history, never more.
FALLBACK_TOOL_CHARS = 6_400

CONTEXT_REFUSAL = ("That message refers back to earlier messages that are too long to send within the hosted app's "
                   "per-minute model budget, so nothing was sent. Say in full what you mean, for example by naming "
                   "the to-do, note or memory.")

# A message that only makes sense with the exchange before it: an answer to a question the assistant asked, or a
# pointer at something said earlier. Deliberately broad: it matters only when the newest exchange cannot be sent.
_REFERS_BACK = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|ok(?:ay)?|no|nope|please\s+do|do\s+it|go\s+ahead|both|neither|all\s+of\s+them)\b"
    r"|\b(?:it|its|that|this|those|these|them|they|above|earlier|previous|again|same)\b"
    r"|\b(?:first|second|third|fourth|fifth|last|latter|former|other|next)\s+(?:one|ones|item|items|option|options)\b",
    re.IGNORECASE)


@dataclass(frozen=True)
class Allowance:
    """The hosted app's limits for the agent's context (demo/config.py DemoLimits, PA_DEMO_* overridable)."""
    history_chars: int  # the formatted earlier exchanges, at most
    facts_chars: int  # the formatted saved facts, at most (kept apart from history)
    tokens_per_minute: int  # the shared budget's window (budget.py)
    output_tokens: int  # max_tokens on every agent call


@dataclass(frozen=True)
class Bounded:
    """What goes into the agent's prompt, and counts for the decision record (never any text)."""
    context: MemoryContext
    turns_available: int  # whole exchanges read from history (at most MemorySettings.history_turns)
    turns_included: int
    facts_available: int  # saved facts that matched the request (at most MemorySettings.max_facts)
    facts_included: int
    estimated_tokens: int  # the first call's estimate plus its hold, as budget.py will work them out
    refused: bool  # a message that refers back, and not even the newest exchange fits

    def record(self) -> dict:
        return {"turns_available": self.turns_available, "turns_included": self.turns_included,
                "facts_available": self.facts_available, "facts_included": self.facts_included,
                "estimated_tokens": self.estimated_tokens, "refused": self.refused}


def refers_back(request: str) -> bool:
    return bool(_REFERS_BACK.search(request or ""))


def first_call_ceiling(tokens_per_minute: int) -> int:
    """The largest first-call estimate whose turn (it plus budget.run_hold) fits the window: t + t - output allowance
    + RUN_STEP_MARGIN <= window."""
    return (int(tokens_per_minute) + budget.DEFAULT_OUTPUT_ALLOWANCE - budget.RUN_STEP_MARGIN) // 2


def tool_schema_chars(tools: Sequence) -> int:
    """The length of the tool definitions as the first call sends them (CrewAI's own converter, then json.dumps as
    budget.estimate_tokens measures them). No tools: 0."""
    if not tools:
        return 0
    from crewai.utilities.agent_utils import convert_tools_to_openai_schema
    schemas, _functions, _names = convert_tools_to_openai_schema(list(tools))
    return len(json.dumps(schemas, default=str)) if schemas else 0


def first_call_tokens(request: str, tool_chars: int, history: str, facts: str, output_tokens: int) -> int:
    """budget.estimate_tokens of the agent's first call with this context, worked out from lengths only."""
    chars = (AGENT_PROMPT_CHARS + len(safe_input(request or "")) + int(tool_chars)
             + len(safe_input(history)) - len(NONE) + len(safe_input(facts)) - len(NONE))
    return math.ceil(chars / budget.CHARS_PER_TOKEN) + int(output_tokens)


def turn_tokens(first: int) -> int:
    """The whole turn as G0.3b admits it: the first call plus its hold."""
    return first + budget.run_hold(first)


def _pairs(turns: Sequence[Turn]) -> list[list[Turn]]:
    """Whole exchanges, oldest first. recent_turns never starts with a reply; a trailing message without its reply
    stays on its own."""
    return [list(turns[i:i + 2]) for i in range(0, len(turns), 2)]


def bound(request: str, turns: Sequence[Turn], facts: Sequence[Fact], tool_chars: int,
          allowance: Allowance) -> Bounded:
    """The context for one agent turn: facts first, then the newest whole exchanges, within the allowance and the
    turn's room under the budget. Deterministic: the same inputs give the same context."""
    ceiling = first_call_ceiling(allowance.tokens_per_minute) - SAFETY_TOKENS

    def fits(history: str, facts_text: str) -> bool:
        return first_call_tokens(request, tool_chars, history, facts_text, allowance.output_tokens) <= ceiling

    kept_facts: list[Fact] = []
    for fact in facts:  # most relevant first: a fact that does not fit ends the list, so a lower one never jumps it
        text = format_facts(kept_facts + [fact])
        if len(text) > allowance.facts_chars or not fits(NONE, text):
            break
        kept_facts.append(fact)
    facts_text = format_facts(kept_facts)

    pairs = _pairs(turns)
    kept: list[list[Turn]] = []
    for pair in reversed(pairs):  # newest first; never a part of an exchange, never an older one past a gap
        text = format_history([t for p in [pair] + kept for t in p])
        if len(text) > allowance.history_chars or not fits(text, facts_text):
            break
        kept.insert(0, pair)
    history_text = format_history([t for p in kept for t in p])

    first = first_call_tokens(request, tool_chars, history_text, facts_text, allowance.output_tokens)
    return Bounded(
        context=MemoryContext(recent_conversation=history_text, memory_context=facts_text, facts=tuple(kept_facts)),
        turns_available=len(pairs), turns_included=len(kept),
        facts_available=len(facts), facts_included=len(kept_facts),
        estimated_tokens=turn_tokens(first),
        refused=bool(pairs) and not kept and refers_back(request),
    )


def refusal() -> budget.BudgetExhausted:
    """The honest refusal for a message whose earlier exchange cannot be sent: the budget's own "too large" refusal
    (so it is reported and recorded as one, with nothing sent), in words that say why and what to do."""
    exc = budget.BudgetExhausted(None)
    exc.args = (CONTEXT_REFUSAL,)
    return exc


__all__ = ["AGENT_PROMPT_CHARS", "Allowance", "Bounded", "CONTEXT_REFUSAL", "CREWAI_PROMPT_CHARS",
           "FALLBACK_TOOL_CHARS", "SAFETY_TOKENS",
           "bound", "first_call_ceiling", "first_call_tokens", "refers_back", "refusal", "tool_schema_chars",
           "turn_tokens"]
