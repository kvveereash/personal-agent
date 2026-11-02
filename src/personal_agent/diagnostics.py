"""Safe facts about each remote model call, to tell a per-minute token limit from a daily quota or anything else.

Off unless enable() is called: the hosted app turns it on and writes one line per call to its server log, so a 429
can be traced to the calls before it. The private app never turns it on.

Each record holds only: the call type, the model name, the HTTP status, the outcome (ok or the exception's class
name), latency, token usage, the requested max_tokens, how many messages and tool definitions were sent and their
total length in characters, Groq's rate-limit headers, the retry wait, and the numbers from Groq's 429 text (which
limit, its size, how much was used and requested). Never: API keys, message or page text, prompts, notes,
memories, or Groq's error text itself (only the numbers parsed out of it). Header values are kept only when they
look like a number or a duration.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field

LOG_PREFIX = "pa-diagnostics"
RATE_HEADERS = ("x-ratelimit-limit-requests", "x-ratelimit-remaining-requests", "x-ratelimit-reset-requests",
                "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens", "retry-after")
_SAFE_VALUE = re.compile(r"^\d+(?:\.\d+)?(?:ms|s|m|h)?(?:\d+(?:\.\d+)?(?:ms|s|m|h))*$")  # 7999, 7.5s, 2m59.56s
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
# Groq's 429 text: "... on tokens per minute (TPM): Limit 8000, Used 6785, Requested 3927. Please try again in 20.1s."
_GROQ_LIMIT = re.compile(r"\((TPM|RPM|TPD|RPD)\):\s*Limit\s+(\d+),\s*Used\s+(\d+),\s*Requested\s+(\d+)")
_TRY_AGAIN = re.compile(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)")


def duration_s(text: str | None) -> float | None:
    """Seconds in a header or Groq duration ("20.1s", "2m59.56s", "250ms", "7"), or None."""
    text = (text or "").strip()
    if not text or not _SAFE_VALUE.match(text):
        return None
    if text.replace(".", "", 1).isdigit():
        return float(text)
    scale = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    return round(sum(float(n) * scale[unit] for n, unit in _DURATION_PART.findall(text)), 3)


def rate_headers(headers: Mapping | None) -> dict[str, str]:
    """Groq's rate-limit headers only (LiteLLM may prefix them with "llm_provider-"), values that look safe."""
    if not headers:
        return {}
    lowered = {str(k).lower(): str(v) for k, v in dict(headers).items()}
    out = {}
    for name in RATE_HEADERS:
        value = lowered.get(name, lowered.get("llm_provider-" + name))
        if value is not None and _SAFE_VALUE.match(value.strip()):
            out[name] = value.strip()
    return out


@dataclass(frozen=True)
class RateLimitDetail:
    """The numbers in Groq's 429 text. limit_type: TPM, RPM, TPD or RPD."""
    limit_type: str | None = None
    limit: int | None = None
    used: int | None = None
    requested: int | None = None
    retry_after_s: float | None = None


def parse_rate_limit(text: str) -> RateLimitDetail:
    match = _GROQ_LIMIT.search(text or "")
    wait = _TRY_AGAIN.search(text or "")
    if not match:
        return RateLimitDetail(retry_after_s=duration_s(wait.group(1)) if wait else None)
    kind, limit, used, requested = match.groups()
    return RateLimitDetail(kind, int(limit), int(used), int(requested), duration_s(wait.group(1)) if wait else None)


@dataclass(frozen=True)
class CallRecord:
    kind: str  # "agent" (a CrewAI step), "stream" (a streamed reply) or "single" (one plain request)
    model: str
    status: int | None
    outcome: str  # "ok", or the exception's class name
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    max_tokens: int | None = None
    messages: int | None = None  # how many messages were sent (a count, no text)
    message_chars: int | None = None  # their total length
    tools: int | None = None  # tool definitions sent
    limit_type: str | None = None
    limit: int | None = None
    used: int | None = None
    requested: int | None = None
    retry_after_s: float | None = None
    headers: dict[str, str] = field(default_factory=dict)

    def line(self) -> str:
        values = {k: v for k, v in asdict(self).items() if v is not None and v != {}}
        return f"{LOG_PREFIX} {json.dumps(values, sort_keys=True)}"


def _content_chars(message) -> int:
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):  # content parts
        return sum(len(part.get("text") or "") for part in content if isinstance(part, Mapping))
    return 0


class _Observation:
    def __init__(self, kind: str, params: Mapping):
        messages = params.get("messages") or []
        self.kind, self.model = kind, str(params.get("model") or "")
        self.max_tokens = params.get("max_tokens") if isinstance(params.get("max_tokens"), int) else None
        self.messages = len(messages)
        self.message_chars = sum(_content_chars(m) for m in messages)
        self.tools = len(params.get("tools") or []) or None
        self.prompt_tokens = self.completion_tokens = None
        self.headers: dict[str, str] = {}
        self.status, self.outcome, self.detail = 200, "ok", RateLimitDetail()

    def usage(self, usage) -> None:
        if usage is None:
            return
        get = usage.get if isinstance(usage, Mapping) else (lambda name: getattr(usage, name, None))
        prompt, completion = get("prompt_tokens"), get("completion_tokens")
        self.prompt_tokens = prompt if isinstance(prompt, int) else self.prompt_tokens
        self.completion_tokens = completion if isinstance(completion, int) else self.completion_tokens

    def response(self, response) -> None:
        """Usage and headers from a LiteLLM response or stream (headers are there for streams only, LiteLLM 1.106)."""
        hidden = getattr(response, "_hidden_params", None) or {}
        self.headers.update(rate_headers(hidden.get("additional_headers") or hidden.get("headers")))
        self.usage(getattr(response, "usage", None))

    def failed(self, exc: BaseException) -> None:
        status = getattr(exc, "status_code", None)
        self.status = status if isinstance(status, int) else None
        self.outcome = type(exc).__name__
        self.headers.update(rate_headers(getattr(getattr(exc, "response", None), "headers", None)))
        self.detail = parse_rate_limit(str(exc))

    def record(self, latency_s: float) -> CallRecord:
        retry = duration_s(self.headers.get("retry-after"))
        return CallRecord(
            kind=self.kind, model=self.model, status=self.status, outcome=self.outcome,
            latency_ms=round(latency_s * 1000), prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens, max_tokens=self.max_tokens, messages=self.messages,
            message_chars=self.message_chars, tools=self.tools, limit_type=self.detail.limit_type,
            limit=self.detail.limit, used=self.detail.used, requested=self.detail.requested,
            retry_after_s=retry if retry is not None else self.detail.retry_after_s, headers=dict(self.headers))


def _stderr_line(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


class Diagnostics:
    """The recent records (bounded), each also written as one line by emit (the server log on the hosted app)."""

    def __init__(self, emit: Callable[[str], None] | None = _stderr_line, keep: int = 50):
        self.emit = emit
        self._records: deque[CallRecord] = deque(maxlen=keep)
        self._lock = threading.Lock()

    def add(self, record: CallRecord) -> None:
        with self._lock:
            self._records.append(record)
        if self.emit is not None:
            try:
                self.emit(record.line())
            except Exception:  # a log that cannot be written must never break an answer
                pass

    def recent(self) -> list[CallRecord]:
        with self._lock:
            return list(self._records)


_active: Diagnostics | None = None
_current: ContextVar[_Observation | None] = ContextVar("pa_diagnostics_call", default=None)


def enable(diagnostics: Diagnostics | None = None) -> Diagnostics:
    """Turn recording on for this process (the hosted app). Calling it again keeps the recorder already on."""
    global _active
    if _active is None:
        _active = diagnostics or Diagnostics()
    return _active


def disable() -> None:
    global _active
    _active = None


def active() -> Diagnostics | None:
    return _active


@contextmanager
def observe(kind: str, params: Mapping) -> Iterator[_Observation | None]:
    """Record one model call made inside the block. params: the completion arguments (only the model name, the
    max_tokens value and the counts and lengths of messages and tools are read). Does nothing when off."""
    diagnostics = _active
    if diagnostics is None:
        yield None
        return
    observation = _Observation(kind, params)
    token = _current.set(observation)
    start = time.perf_counter()
    try:
        yield observation
    except BaseException as exc:
        observation.failed(exc)
        raise
    finally:
        _current.reset(token)
        diagnostics.add(observation.record(time.perf_counter() - start))


def note_usage(usage) -> None:
    """Token usage for the call being observed, from code that sees it but not the call (CrewAI's usage hook)."""
    observation = _current.get()
    if observation is not None:
        observation.usage(usage)
