"""G0.2a: every failed model call classified once, with one message per kind (docs/g0.2-failure-handling-plan.md).

Nothing here retries, waits or switches models: every kind's policy is "not tried again". The message says what
failed and, when it helps, how long to wait. classify() keeps no message text and no key: only the kind, the
provider's name, the limit type and the wait, read from Groq's 429 text and headers (diagnostics.py).

No message ever holds a provider's own error text, in either app (2026-11-13): only the app's own words, the
provider's configured name, an HTTP status, a limit type, a wait, and (private app, unknown failures) the error's type.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum

from personal_agent.config import ConfigError, ProviderConfig
from personal_agent.diagnostics import duration_s, parse_rate_limit, rate_headers

UNKNOWN_WAIT_S = 60  # a per-minute limit with no retry-after
_DAY_LIMITS = {"TPD", "RPD"}
_LIMIT_WORDS = {"TPM": "per-minute token limit", "RPM": "per-minute request limit",
                "TPD": "daily token limit", "RPD": "daily request limit"}


class FailureKind(StrEnum):
    RATE_MINUTE = "rate_minute"  # Groq 429 on TPM or RPM, or a 429 with no limit type
    RATE_DAY = "rate_day"  # Groq 429 on TPD or RPD
    BUDGET = "budget"  # the hosted app's own budget refused the call: nothing was sent
    TIMEOUT = "timeout"
    UNREACHABLE = "unreachable"
    AUTH = "auth"  # key rejected (401/403)
    MODEL_GONE = "model_gone"  # model not found or withdrawn (404)
    TOO_LARGE = "too_large"  # 413, or the request does not fit the model's context
    SERVER = "server"  # the provider's 5xx
    EMPTY = "empty"  # no answer text
    TOOL_CALL_REJECTED = "tool_call_rejected"  # Groq's 400 tool_use_failed: the model wrote a tool call Groq refused
    BAD_REQUEST = "bad_request"  # another 400
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProviderFailure:
    kind: FailureKind
    provider: str  # its name, never its key
    limit_type: str | None = None  # TPM, RPM, TPD or RPD
    retry_after_s: float | None = None
    status: int | None = None


def _chain(exc: BaseException) -> Iterator[BaseException]:
    seen = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def _status(exc: BaseException) -> int | None:
    for value in (getattr(exc, "status_code", None), getattr(getattr(exc, "response", None), "status_code", None)):
        if isinstance(value, int):
            return value
    return None


# Refusals made by the app itself before a call is sent; their own text is the message.
REFUSALS = frozenset({"BudgetExhausted", "UsageRefused"})

# Groq's error codes (its JSON error body's "code"), read from one exception: the body LiteLLM keeps, or the code in
# the message LiteLLM writes ('GroqException - {"error":{..."code":"tool_use_failed"}}'). Only the code is read.
TOOL_USE_FAILED, INVALID_API_KEY = "tool_use_failed", "invalid_api_key"
_CODE = re.compile(r'"code"\s*:\s*"([a-z_]{1,40})"')


def provider_error_code(exc: BaseException) -> str | None:
    """The provider's error code on this one exception (not its causes), or None."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, Mapping) else None
    if isinstance(error, Mapping) and isinstance(error.get("code"), str):
        return error["code"]
    found = _CODE.search(str(exc))
    return found.group(1) if found else None


# G0.2 (2026-11-13 agent live check): what a person reads when Groq refused the model's tool call. No tool ran on it,
# nothing is retried and no other model is tried. When an earlier tool of the same message had already changed
# something, failure_report lists it first, so the message then says nothing ELSE was changed.
TOOL_CALL_REJECTED_TEXT = ("I couldn't complete that action because the AI generated an invalid tool request. "
                           "Nothing was changed. Please try again.")
TOOL_CALL_REJECTED_AFTER_TEXT = ("I couldn't complete the rest of that action because the AI generated an invalid "
                                 "tool request. Nothing else was changed. Please try again.")


def classify(exc: BaseException, provider: ProviderConfig) -> ProviderFailure:
    """The one place that decides what kind of failure an exception is (the whole cause chain is read)."""
    for cur in _chain(exc):
        name, status = type(cur).__name__, _status(cur)
        if name in REFUSALS:  # G0.3's token budget, or a person's usage limits (usage_controls.py, G3.4)
            return ProviderFailure(FailureKind.BUDGET, provider.name, retry_after_s=getattr(cur, "wait_s", None))
        if name == "EmptyResponse":
            return ProviderFailure(FailureKind.EMPTY, provider.name)
        if name == "RateLimitError" or status == 429:
            detail = parse_rate_limit(str(cur))
            header_wait = duration_s(rate_headers(getattr(getattr(cur, "response", None), "headers", None))
                                     .get("retry-after"))
            wait = header_wait if header_wait is not None else detail.retry_after_s
            kind = FailureKind.RATE_DAY if detail.limit_type in _DAY_LIMITS else FailureKind.RATE_MINUTE
            return ProviderFailure(kind, provider.name, detail.limit_type, wait, 429)
        if name in {"ContextWindowExceededError", "LLMContextLengthExceededError"} or status == 413:
            return ProviderFailure(FailureKind.TOO_LARGE, provider.name, status=status)
        if name in {"APITimeoutError", "Timeout", "TimeoutError"} or "timed out" in str(cur).lower():
            return ProviderFailure(FailureKind.TIMEOUT, provider.name)
        if name in {"AuthenticationError", "PermissionDeniedError"} or status in {401, 403}:
            return ProviderFailure(FailureKind.AUTH, provider.name, status=status)
        code = provider_error_code(cur) if name == "BadRequestError" or status == 400 else None
        if code == TOOL_USE_FAILED:  # before the generic 400: the person gets a clear message, never Groq's body
            return ProviderFailure(FailureKind.TOOL_CALL_REJECTED, provider.name, status=status)
        if code == INVALID_API_KEY:  # Groq answers some rejected keys with 400 (the agent path, 2026-11-13)
            return ProviderFailure(FailureKind.AUTH, provider.name, status=status)
        if name == "NotFoundError" or status == 404:
            return ProviderFailure(FailureKind.MODEL_GONE, provider.name, status=status)
        if name in {"APIConnectionError", "ConnectError", "ConnectionError"}:
            return ProviderFailure(FailureKind.UNREACHABLE, provider.name)
        if isinstance(status, int) and status >= 500:
            return ProviderFailure(FailureKind.SERVER, provider.name, status=status)
        if name == "BadRequestError" or status == 400:
            return ProviderFailure(FailureKind.BAD_REQUEST, provider.name, status=status)
    return ProviderFailure(FailureKind.UNKNOWN, provider.name)


# --- G0.2b: what a failed request had already shown and done ---

@dataclass(frozen=True)
class DataSnapshot:
    """The person's data at one moment, to tell what a request changed before it failed: to-dos by id (title, done),
    note names, and saved memories by id (status, text)."""
    todos: dict
    notes: frozenset
    facts: dict


def completed_actions(before: DataSnapshot, after: DataSnapshot) -> list[str]:
    """What the request did to the person's data, in plain words, in a stable order."""
    done = []
    for todo_id, (title, finished) in sorted(after.todos.items()):
        if todo_id not in before.todos:
            done.append(f'added the to-do "{title}"')
        elif finished and not before.todos[todo_id][1]:
            done.append(f'completed the to-do "{title}"')
    done += [f'deleted the to-do "{before.todos[i][0]}"' for i in sorted(before.todos) if i not in after.todos]
    done += [f'saved the note "{name}"' for name in sorted(after.notes - before.notes)]
    for fact_id, (status, text) in sorted(after.facts.items()):
        if fact_id not in before.facts:
            done.append(f'remembered "{text[:80]}"')
        elif status != before.facts[fact_id][0] and status != "active":
            done.append(f"forgot memory #{fact_id}")
        elif text != before.facts[fact_id][1]:
            done.append(f"changed memory #{fact_id}")
    return done


CUT_OFF = "(Cut off: {error} The text above is incomplete and was not checked.)"
# Resending is safe: the agent's to-do and note tools refuse an exact repeat (tools.py), memory refuses a fact it
# already has, completing a completed to-do changes nothing, and a deleted or forgotten item is gone (and deleting
# or forgetting asks first anyway).
ALREADY_DONE = "Already done before the failure: {actions}. Sending the same message again will not do them twice."


def failure_report(error: str, streamed: str = "", done: tuple[str, ...] | list[str] = ()) -> str:
    """A failed request's reply: the text already shown, kept and marked as cut off; then what it already did, so the
    person knows not to do it again; then the failure itself."""
    parts = []
    if done:
        parts.append(ALREADY_DONE.format(actions="; ".join(done)))
        if error == TOOL_CALL_REJECTED_TEXT:  # something WAS changed before it: say nothing else was
            error = TOOL_CALL_REJECTED_AFTER_TEXT
    if streamed.strip():
        return "\n\n".join([streamed.rstrip(), *parts, CUT_OFF.format(error=error)])
    return "\n\n".join([*parts, error])


def _seconds(wait: float | None) -> int:
    return max(1, round(wait)) if wait is not None else UNKNOWN_WAIT_S


def message(failure: ProviderFailure, provider: ProviderConfig, exc: BaseException, hosted: bool = False) -> str:
    """What the person reads. The private app names the provider and the setting to check; the hosted app speaks
    to a visitor, who has no settings and should never see an internal provider name or a key name."""
    kind, name = failure.kind, provider.name
    limit = _LIMIT_WORDS.get(failure.limit_type or "", "")
    if kind is FailureKind.RATE_MINUTE:
        what = f" ({limit})" if limit else ""
        if hosted:
            return (f"The model is busy right now (rate limit{', ' + limit if limit else ''}), so this was not retried. "
                    f"Try again in about {_seconds(failure.retry_after_s)} s.")
        return f"{name}: rate limit reached{what}, not retried. Try again in about {_seconds(failure.retry_after_s)} s."
    if kind is FailureKind.RATE_DAY:
        if hosted:
            return f"Today's model limit for this demo is used up (rate limit, {limit}). Please try again tomorrow."
        return f"{name}: today's limit is used up (rate limit, {limit}), not retried. Try again tomorrow."
    if kind is FailureKind.BUDGET:
        return str(next(c for c in _chain(exc) if type(c).__name__ in REFUSALS))
    if kind is FailureKind.EMPTY:
        if hosted:
            return "The model returned an empty answer. Try rephrasing."
        return "The model returned an empty answer. Try rephrasing, or check reasoning_effort in config/providers.toml."
    if kind is FailureKind.TIMEOUT:
        if hosted:
            return f"The model gave no answer within {provider.timeout_s:.0f}s. Try again in a moment."
        return f"{name}: no answer within {provider.timeout_s:.0f}s (timeout_s in config/providers.toml)."
    if kind is FailureKind.AUTH:
        if hosted:
            return "The app's API key was rejected, so nothing was answered: the app is not configured correctly."
        return f"{name}: the API key was rejected. Check {provider.api_key_env} in .env."
    if kind is FailureKind.MODEL_GONE:
        if hosted:
            return "The model is not available right now."
        return f"{name}: model '{provider.model}' was not found or has been withdrawn. Check config/providers.toml."
    if kind is FailureKind.UNREACHABLE:
        if hosted:
            return "Could not reach the model right now. Try again in a moment."
        hint = " Is Ollama running? Start it with: ollama serve" if provider.is_local else ""
        return f"{name}: could not reach the model.{hint}"
    if kind is FailureKind.TOO_LARGE:
        return ("That request is too large for the model. Try a shorter message." if hosted else
                f"{name}: that request is too large for the model. Try a shorter message.")
    if kind is FailureKind.SERVER:
        code = f" (HTTP {failure.status})" if failure.status else ""
        return (f"The model's service had an error{code}, so this was not retried. Try again shortly." if hosted else
                f"{name}: the model's service had an error{code}, not retried. Try again shortly.")
    if kind is FailureKind.TOOL_CALL_REJECTED:  # both apps: never Groq's body (it holds the model's own reply)
        return TOOL_CALL_REJECTED_TEXT
    if kind is FailureKind.BAD_REQUEST:
        if hosted:
            return "The model could not handle that request."
        code = f" (HTTP {failure.status})" if failure.status else ""
        return f"{name}: the model could not handle that request{code}, not retried."
    # UNKNOWN. Never the exception's own text in either app (2026-11-13 hardening): a provider's error text can hold
    # its raw error body, the model's generated tool call and arguments, or request details. The private app may show
    # the app's own words for its configuration (ConfigError) or a failure already put into words by message() itself
    # (ProviderUnavailable, llm.single_request); otherwise only the error's type, as a hint for the owner.
    known = next((c for c in _chain(exc) if isinstance(c, ConfigError) or type(c).__name__ == "ProviderUnavailable"),
                 None)
    if known is not None and not hosted:
        return str(known)
    if hosted:
        return "Something went wrong while answering, so nothing was answered."
    return f"{name}: something went wrong while answering ({type(exc).__name__}), so nothing was answered."
