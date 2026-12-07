"""Turn a ProviderConfig into a model client.

This is the only module that builds model clients (CrewAI's, LiteLLM's, and the OpenAI client
that streams the fast chat route from local Ollama), so a provider change never touches agent logic.
Answers from the remote path (the hosted app's models) come out without reasoning markers (reasoning.py).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache

from personal_agent import budget, decisions, diagnostics, usage_controls
from personal_agent.config import (OLLAMA_API_KIND, ConfigError, ProviderConfig, cloudflare_base_url,
                                   get_api_key)
from personal_agent.failures import classify
from personal_agent.failures import message as failure_message
from personal_agent.reasoning import strip_reasoning, visible_so_far


class ProviderUnavailable(Exception):
    """A free provider could not serve the request (quota, network, auth)."""


# --- benchmark-only instrumentation (benchmark.py, G0.6) ------------------------------------------------------
# Off unless benchmark.benchmark_run() turns it on for its own run; the app never does, so with no probe every hook
# below does nothing and what is sent, shown and kept is unchanged. While a probe is on it sees each model request
# just before it is sent (it may refuse it by raising: then nothing is sent), the token usage each request reports
# (for the local model, Ollama's prompt_eval_count and eval_count, which its OpenAI-compatible endpoint and LiteLLM
# report as prompt_tokens and completion_tokens), and each failure. It is one process-wide setting rather than a
# context variable because replies run in worker threads.

_probe = None
_probe_lock = threading.Lock()
# G2.10a: a task step measuring its model call (task_runners._model). Only then does a local stream ask Ollama for its
# usage and report it to the decision usage sink, so the task budget is charged measured tokens. Ordinary chat streams
# are unchanged (they ask for no usage: test_decision_tokens). Per thread: a background task never turns it on for chat.
_measuring = threading.local()


@contextmanager
def measured_usage() -> Iterator[None]:
    """Within the block, local streams on this thread report their measured tokens (decisions.note_usage)."""
    previous = getattr(_measuring, "on", False)
    _measuring.on = True
    try:
        yield
    finally:
        _measuring.on = previous


@contextmanager
def benchmark_probe(probe) -> Iterator:
    """Turn the probe on for the block (one at a time). For benchmark.py only."""
    global _probe
    with _probe_lock:
        if _probe is not None:
            raise RuntimeError("a benchmark probe is already on")
        _probe = probe
    try:
        yield probe
    finally:
        with _probe_lock:
            _probe = None


def probe_active() -> bool:
    return _probe is not None


# --- G2.13: the benchmark-only agent route for a gateway-only provider (Cloudflare) -------------------------------
# In the app a gateway-only provider never gets an agent, tools or memory (build_crewai_llm refuses it). Benchmark
# Track B measures exactly that, so benchmark.main may open this route for one run: only while its probe is on, only
# for the exact provider it names, and only around that run. The app never sets it; outside the block, and for any
# other provider or model, the refusal stands.
_agent_route: ProviderConfig | None = None


@contextmanager
def benchmark_agent_route(provider: ProviderConfig) -> Iterator[ProviderConfig]:
    """Let this gateway-only provider be an agent's model for the block. For benchmark.py's Track B only: a benchmark
    probe must already be on (it locks the model and audits every request); one route at a time."""
    global _agent_route
    if not provider.gateway_only:
        raise ConfigError(f"Provider '{provider.name}' needs no agent route: it is not gateway-only.")
    with _probe_lock:
        if _probe is None:
            raise RuntimeError("the benchmark agent route needs a benchmark probe on (benchmark.main)")
        if _agent_route is not None:
            raise RuntimeError("a benchmark agent route is already on")
        _agent_route = provider
    try:
        yield provider
    finally:
        with _probe_lock:
            _agent_route = None


# What Cloudflare's model pages say (read 2026-11-11), for LiteLLM's model map. LiteLLM 1.106.1 doesn't list "@cf/..."
# ids, so CrewAI would think they can't call functions and fall back to text ReAct prompts (no `tools` sent), while
# Groq's Qwen gets native tool calls: a Track B comparison would not be fair. Registered only when the benchmark route
# builds an agent; the gateway path (single_request) sends no tools and doesn't need it.
CLOUDFLARE_LITELLM_INFO = {
    "@cf/qwen/qwen3.8-27b": {"max_input_tokens": 262_144, "input_cost_per_token": 0.45e-6,
                             "output_cost_per_token": 3.2e-6, "supports_parallel_function_calling": True},
    "@cf/openai/gpt-oss-120b": {"max_input_tokens": 128_000, "input_cost_per_token": 0.35e-6,
                                "output_cost_per_token": 0.75e-6},
}


def _register_cloudflare_model(provider: ProviderConfig) -> None:
    import litellm

    info = {"litellm_provider": "openai", "mode": "chat", "supports_function_calling": True,
            "supports_tool_choice": True, **CLOUDFLARE_LITELLM_INFO[provider.model]}
    litellm.register_model({provider.model: info, provider.litellm_model: info})


# At the model's own sampling (temperature 1) qwen3.5:2b often skipped the tool and claimed success anyway; at 0.2
# far less often (2026-11-27). Tool use is still unreliable (docs/w9-zero-cost-demo.md, "Calibration"): what the
# reply says about the person's data comes from the stores (verified_reply.py).
OLLAMA_TEMPERATURE = 0.2


def _register_ollama_model(provider: ProviderConfig) -> None:
    """The demo's Ollama model for LiteLLM's model map, so the agent gets native tool calls. It costs nothing; the
    usage limits price it from the app's own settings (PA_USAGE_PRICE_*)."""
    import litellm

    info = {"litellm_provider": "openai", "mode": "chat", "supports_function_calling": True,
            "supports_tool_choice": True, "max_input_tokens": 8192, "max_output_tokens": 2000,
            "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}
    litellm.register_model({provider.model: info, provider.litellm_model: info})


def agent_route_allows(provider: ProviderConfig) -> bool:
    """True only inside benchmark_agent_route for exactly this provider (same name, kind, model and settings), with
    the benchmark probe still on."""
    return _probe is not None and _agent_route is not None and _agent_route == provider


def _probe_request(model: str, local: bool, messages, tools, kind: str) -> None:
    probe = _probe
    if probe is not None:
        probe.request(model=str(model or ""), local=local, messages=messages, tools=len(tools or []), kind=kind,
                      tool_specs=tools)


def _probe_usage(model: str, usage, finish_reason: str | None = None) -> None:
    probe = _probe
    if probe is None or usage is None:
        return
    get = usage.get if isinstance(usage, Mapping) else (lambda name: getattr(usage, name, None))
    prompt = get("prompt_tokens") if get("prompt_tokens") is not None else get("prompt_eval_count")
    completion = get("completion_tokens") if get("completion_tokens") is not None else get("eval_count")
    probe.usage(model=str(model or ""), prompt_tokens=prompt if isinstance(prompt, int) else None,
                completion_tokens=completion if isinstance(completion, int) else None, finish_reason=finish_reason)


def _probe_failure(model: str, exc: BaseException) -> None:
    probe = _probe
    if probe is not None:
        probe.failure(model=str(model or ""), exc=exc)


@cache
def _probed_native_class(base: type) -> type:
    """CrewAI's native client for the local model (OpenAI-compatible, to Ollama), with the probe's hooks. Used only
    for a client built while a probe is on."""

    class ProbedNativeLLM(base):
        def call(self, messages, *args, **kwargs):
            tools = kwargs.get("tools", args[0] if args else None)
            _probe_request(self.model, True, messages, tools, "agent")
            try:
                return super().call(messages, *args, **kwargs)
            except BaseException as exc:
                _probe_failure(self.model, exc)
                raise

        def _track_token_usage_internal(self, usage_data):
            _probe_usage(self.model, usage_data)
            super()._track_token_usage_internal(usage_data)

    return ProbedNativeLLM


def connection_kwargs(provider: ProviderConfig, env: Mapping[str, str] | None = None) -> dict:
    """Arguments shared by CrewAI's LLM class and litellm.completion."""
    kwargs: dict = {"model": provider.litellm_model, "timeout": provider.timeout_s}
    if provider.base_url:
        kwargs["base_url"] = provider.base_url
    elif provider.account_id_env:  # Cloudflare: the account's OpenAI-compatible endpoint (config.cloudflare_base_url)
        kwargs["base_url"] = cloudflare_base_url(provider, env)
    if provider.reasoning_effort:
        kwargs["reasoning_effort"] = provider.reasoning_effort
    if provider.reasoning_format:  # LiteLLM 1.106.1 passes it on only through extra_body (Qwen; check_model_settings)
        kwargs["extra_body"] = {"reasoning_format": provider.reasoning_format}
    if provider.api_key_env:
        key = get_api_key(provider, env)
        if not key:
            raise ConfigError(f"{provider.api_key_env} is not set. Add it to .env (see .env.example).")
        kwargs["api_key"] = key
    if provider.kind == OLLAMA_API_KIND:
        kwargs["api_key"] = "ollama"  # Ollama checks no key; the OpenAI client wants some text
        kwargs["temperature"] = OLLAMA_TEMPERATURE
        if "reasoning_effort" in kwargs:  # LiteLLM drops or refuses it for a model it doesn't know: sent as it is
            kwargs["extra_body"] = {"reasoning_effort": kwargs.pop("reasoning_effort")}
    return kwargs


def _cloudflare_messages(messages):
    """G2.14.2: an assistant message that only calls tools goes out with no "content" key (OpenAI accepts that). On
    2026-11-11 Cloudflare refused every agent follow-up step carrying such a message (HTTP 400), so for Cloudflare it
    gets an empty string instead. Copies; nothing else changes. Unverified against the live API until approved."""
    out = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls") and m.get("content") is None:
            m = {**m, "content": ""}
        out.append(m)
    return out


@cache
def _litellm_client_class():
    """CrewAI's LiteLLM client, minus its internal prompt-cache marker.

    CrewAI 1.15.28 tags agent messages with {"cache_breakpoint": True}. Its
    native clients (Ollama, OpenRouter) strip the tag before sending; its
    LiteLLM client does not, and Groq rejects the request with HTTP 400
    ("property 'cache_breakpoint' is unsupported"). Remove this class once
    test_upstream_litellm_client_still_sends_marker starts failing.
    """
    from crewai import LLM
    from crewai.llms.cache import CACHE_BREAKPOINT_KEY

    class LiteLLMWithoutCacheMarker(LLM):
        def _format_messages_for_provider(self, messages):
            # Copy each message: CrewAI reuses its message list across calls.
            cleaned = [
                {k: v for k, v in m.items() if k != CACHE_BREAKPOINT_KEY} if isinstance(m, dict) else m
                for m in messages
            ]
            formatted = super()._format_messages_for_provider(cleaned)
            if str(self.model).startswith("openai/@cf/"):  # Cloudflare only (the benchmark agent route, G2.14.2)
                formatted = _cloudflare_messages(formatted)
            return formatted

        # Each agent step is one litellm.completion inside this method (CrewAI 1.15.28). On the hosted app the
        # signed-in person's limits (usage_controls.py, G3.4) and then the shared token budget (budget.py) must allow
        # it before it is sent, and diagnostics.py records it; in the private app all are off and do nothing.
        def _handle_non_streaming_response(self, params, *args, **kwargs):
            _probe_request(params.get("model"), False, params.get("messages"), params.get("tools"), "agent")
            try:
                with usage_controls.guarded(params), budget.guarded(params), diagnostics.observe("agent", params):
                    result = super()._handle_non_streaming_response(params, *args, **kwargs)
            except BaseException as exc:
                _probe_failure(params.get("model"), exc)
                raise
            return strip_reasoning(result) if isinstance(result, str) else result  # reasoning is never shown

        def _track_token_usage_internal(self, usage_data):
            diagnostics.note_usage(usage_data)
            budget.note_usage(usage_data)
            usage_controls.note_usage(usage_data)
            _probe_usage(self.model, usage_data)
            super()._track_token_usage_internal(usage_data)

    return LiteLLMWithoutCacheMarker


def build_crewai_llm(provider: ProviderConfig, env: Mapping[str, str] | None = None):
    """The model object CrewAI agents use (Phase A onward)."""
    from crewai import LLM

    if provider.gateway_only and not agent_route_allows(provider):  # Cloudflare: never an agent in the app (G2.13)
        raise ConfigError(f"Provider '{provider.name}' is used only through cloud mode, never as an agent's model.")
    kwargs = {**connection_kwargs(provider, env), "max_retries": provider.max_retries}
    if provider.gateway_only:
        # CrewAI 1.15.28 gives an "openai/..." model with a base URL its native OpenAI client, which would skip every
        # hook below (benchmark probe, budget.guarded, diagnostics, the cache-marker fix). LiteLLM, as for Groq.
        kwargs["is_litellm"] = True
        _register_cloudflare_model(provider)  # native tool calls, as Groq's models get
        if "reasoning_effort" in kwargs:  # a registered non-OpenAI model loses it in LiteLLM's filter: send it as is
            kwargs["extra_body"] = {**kwargs.get("extra_body", {}), "reasoning_effort": kwargs.pop("reasoning_effort")}
    elif provider.kind == OLLAMA_API_KIND:
        kwargs["is_litellm"] = True  # the same: LiteLLM, so the hooks (limits, budget, usage) are never skipped
        _register_ollama_model(provider)
    llm = LLM(**kwargs)
    if type(llm) is LLM:  # CrewAI fell back to LiteLLM (e.g. Groq); native clients need no fix
        # LiteLLM 1.106.1 imports its MCP-gateway module on every completion that has tools, and that module needs
        # mcp>=2.2, while CrewAI 1.15.28 pins mcp~=1.28.1: every tool call failed with "cannot import name
        # 'CacheableResult' from 'mcp.types'" before anything was sent (live check with Groq, 2026-10-30).
        # Personal Agent never uses LiteLLM's MCP gateway, so the handler is skipped; CrewAI passes this through
        # to litellm.completion. Remove it once test_litellm_tool_call_without_skip_still_fails starts failing.
        llm = _litellm_client_class()(**kwargs, _skip_mcp_handler=True)
    elif _probe is not None and provider.is_local:  # benchmark only: the same client, with the probe's hooks
        llm.__class__ = _probed_native_class(type(llm))
    return llm


@dataclass
class PingResult:
    text: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None


PING_MAX_TOKENS = 512  # room for reasoning models to think and still answer


def ping(provider: ProviderConfig, prompt: str = "Reply with exactly: pong", env: Mapping[str, str] | None = None) -> PingResult:
    """Send exactly one request, never retried: a diagnostic must not spend extra free quota."""
    return single_request(provider, [{"role": "user", "content": prompt}], PING_MAX_TOKENS, env)


def single_request(provider: ProviderConfig, messages: list[dict], max_tokens: int,
                   env: Mapping[str, str] | None = None) -> PingResult:
    """Exactly these messages in one request, never retried, with no tools: ping, and the cloud gateway's only call
    (cloud_gateway.py). Failures are ProviderUnavailable with a message that holds no key."""
    import litellm

    kwargs = connection_kwargs(provider, env)
    kwargs["api_base"] = kwargs.pop("base_url", None)
    start = time.perf_counter()
    try:
        params = {**kwargs, "messages": messages, "max_tokens": max_tokens}
        _probe_request(kwargs["model"], provider.is_local, messages, None, "single")
        with usage_controls.guarded(params), budget.guarded(params), \
                diagnostics.observe("single", params) as seen:
            response = litellm.completion(
                messages=messages,
                num_retries=0,
                max_retries=0,
                max_tokens=max_tokens,
                **kwargs,
            )
            budget.note_usage(getattr(response, "usage", None))
            usage_controls.note_usage(getattr(response, "usage", None))
            budget.note_response(response)
            if seen is not None:
                seen.response(response)
        choices = getattr(response, "choices", None) or [None]
        _probe_usage(kwargs["model"], getattr(response, "usage", None), getattr(choices[0], "finish_reason", None))
    except Exception as exc:  # every failure classified once (failures.py), with its message; never retried
        _probe_failure(kwargs.get("model"), exc)
        raise ProviderUnavailable(failure_message(classify(exc, provider), provider, exc)) from exc
    latency = time.perf_counter() - start

    usage = getattr(response, "usage", None)
    return PingResult(
        text=(getattr(getattr(choices[0], "message", None), "content", None) or "").strip(),  # no choices: empty
        latency_s=latency,
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        completion_tokens=getattr(usage, "completion_tokens", None),
    )


KEEP_ALIVE_TIMEOUT_S = 60  # loading the model, if it was unloaded, can take ~15 s on a CPU


def keep_model_loaded(provider: ProviderConfig) -> bool:
    """Ask the local Ollama server to keep the chat model loaded for provider.keep_alive. Never raises.

    The chat requests go through Ollama's OpenAI-compatible endpoint, which does not document a
    keep_alive field, so after each one Ollama keeps the model for its default 5 minutes and then
    unloads it; reloading qwen3.5:2b cost 8-14 s (2026-10-28). A request to Ollama's own
    /api/generate with no prompt only loads the model and sets how long it stays: no text is
    generated. Local providers only; True when Ollama accepted it.
    """
    if not provider.is_local or not provider.keep_alive or not provider.base_url:
        return False
    import json
    import urllib.request

    keep_alive = provider.keep_alive
    body = {"model": provider.model, "keep_alive": int(keep_alive) if keep_alive.lstrip("-").isdigit() else keep_alive}
    request = urllib.request.Request(provider.base_url.rstrip("/") + "/api/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=KEEP_ALIVE_TIMEOUT_S) as response:
            response.read()
        return True
    except Exception:  # best effort: a missing keep-alive only makes the next answer slower
        return False


def stream_reply(provider: ProviderConfig, messages: list[dict], max_tokens: int,
                 on_text: Callable[[str], None] | None = None, env: Mapping[str, str] | None = None) -> str:
    """One streamed chat request, without tools, never retried: to the local Ollama server, or (the public
    demo's chat route only) to a remote provider through LiteLLM.

    Calls on_text with the text so far as it arrives and returns the whole text. Used by the
    fast chat route; the provider's timeout_s bounds the whole request, not each chunk.
    """
    if not provider.is_local:
        return _stream_remote(provider, messages, max_tokens, on_text, env)
    import openai

    client = openai.OpenAI(base_url=provider.base_url.rstrip("/") + "/v1", api_key="ollama",
                           timeout=provider.timeout_s, max_retries=0)
    extra = {"reasoning_effort": provider.reasoning_effort} if provider.reasoning_effort else {}
    measuring = getattr(_measuring, "on", False)
    if _probe is not None or measuring:  # benchmark or a task step: Ollama then reports the usage in the last chunk
        extra["stream_options"] = {"include_usage": True}
    deadline = time.monotonic() + provider.timeout_s
    parts: list[str] = []
    _probe_request(provider.model, True, messages, None, "stream")
    try:
        stream = client.chat.completions.create(model=provider.model, messages=messages, max_tokens=max_tokens,
                                                stream=True, **extra)
    except BaseException as exc:
        _probe_failure(provider.model, exc)
        raise
    try:
        for chunk in stream:
            if time.monotonic() > deadline:
                raise TimeoutError(f"{provider.name}: no answer within {provider.timeout_s:.0f}s (timed out)")
            _probe_usage(provider.model, getattr(chunk, "usage", None))
            if measuring:
                decisions.note_usage(getattr(chunk, "usage", None))  # the task's measured tokens; never raises
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                parts.append(delta)
                if on_text is not None:
                    on_text("".join(parts))
    finally:
        stream.close()
    return "".join(parts)


def _stream_remote(provider: ProviderConfig, messages: list[dict], max_tokens: int,
                   on_text: Callable[[str], None] | None, env: Mapping[str, str] | None) -> str:
    """The same streamed request to a remote provider (Groq in the public demo): exactly these messages, no
    tools, no retries; the key comes from the provider's own variable (connection_kwargs)."""
    if provider.gateway_only:
        raise ConfigError(f"Provider '{provider.name}' is used only through cloud mode, never for the chat stream.")
    kwargs = connection_kwargs(provider, env)
    kwargs["api_base"] = kwargs.pop("base_url", None)
    deadline = time.monotonic() + provider.timeout_s
    parts: list[str] = []
    params = {**kwargs, "messages": messages, "max_tokens": max_tokens}
    _probe_request(kwargs["model"], False, messages, None, "stream")
    try:
        return _stream_remote_call(provider, params, kwargs, max_tokens, deadline, parts, on_text)
    except BaseException as exc:
        _probe_failure(kwargs["model"], exc)
        raise


def _stream_remote_call(provider: ProviderConfig, params: dict, kwargs: dict, max_tokens: int, deadline: float,
                        parts: list[str], on_text: Callable[[str], None] | None) -> str:
    import litellm

    messages = params["messages"]
    # A local model can write a draft and close it with a bare "</think>" (reasoning.py): until the answer ends, no
    # part of it can be told from a draft, so none of it is shown before then. Groq (reasoning never in its text)
    # streams as before.
    held = provider.kind == OLLAMA_API_KIND
    showing = False  # something of this answer has been shown
    with usage_controls.guarded(params), budget.guarded(params), diagnostics.observe("stream", params) as seen:
        counting = (seen is not None or budget.active() is not None or _probe is not None
                    or usage_controls.current() is not None)
        extra = {"stream_options": {"include_usage": True}} if counting else {}  # usage in the last chunk
        stream = litellm.completion(messages=messages, max_tokens=max_tokens, stream=True, num_retries=0,
                                    max_retries=0, **kwargs, **extra)
        budget.note_response(stream)  # Groq's remaining tokens, when its headers came through
        if seen is not None:
            seen.response(stream)  # the rate-limit headers (no usage yet)
        for chunk in stream:
            if time.monotonic() > deadline:
                raise TimeoutError(f"{provider.name}: no answer within {provider.timeout_s:.0f}s (timed out)")
            if seen is not None:
                seen.usage(getattr(chunk, "usage", None))
            budget.note_usage(getattr(chunk, "usage", None))
            usage_controls.note_usage(getattr(chunk, "usage", None))
            decisions.note_usage(getattr(chunk, "usage", None))  # decision record: numbers only; never raises
            _probe_usage(kwargs["model"], getattr(chunk, "usage", None))
            delta = chunk.choices[0].delta.content if chunk.choices else None  # never "reasoning" fields
            if delta:
                parts.append(delta)
                if on_text is not None and not held:
                    shown = visible_so_far("".join(parts))
                    if shown or showing:  # "…": a draft already shown is taken back before the answer arrives
                        on_text(shown or "…")
                        showing = True
    answer = strip_reasoning("".join(parts))
    if held and on_text is not None and answer:
        on_text(answer)  # whole and checked, once
    return answer
