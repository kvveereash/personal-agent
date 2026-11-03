"""Turn a ProviderConfig into a model client.

This is the only module that builds model clients (CrewAI's, LiteLLM's, and the OpenAI client
that streams the fast chat route from local Ollama), so a provider change never touches agent logic.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache

from personal_agent import budget, diagnostics
from personal_agent.config import ConfigError, ProviderConfig, get_api_key


class ProviderUnavailable(Exception):
    """A free provider could not serve the request (quota, network, auth)."""


def connection_kwargs(provider: ProviderConfig, env: Mapping[str, str] | None = None) -> dict:
    """Arguments shared by CrewAI's LLM class and litellm.completion."""
    kwargs: dict = {"model": provider.litellm_model, "timeout": provider.timeout_s}
    if provider.base_url:
        kwargs["base_url"] = provider.base_url
    if provider.reasoning_effort:
        kwargs["reasoning_effort"] = provider.reasoning_effort
    if provider.reasoning_format:  # LiteLLM 1.106.1 passes it on only through extra_body (Qwen; check_model_settings)
        kwargs["extra_body"] = {"reasoning_format": provider.reasoning_format}
    if provider.api_key_env:
        key = get_api_key(provider, env)
        if not key:
            raise ConfigError(f"{provider.api_key_env} is not set. Add it to .env (see .env.example).")
        kwargs["api_key"] = key
    return kwargs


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
            return super()._format_messages_for_provider(cleaned)

        # Each agent step is one litellm.completion inside this method (CrewAI 1.15.28). On the hosted app the shared
        # token budget (budget.py) must allow it before it is sent, and diagnostics.py records it; in the private app
        # both are off and do nothing.
        def _handle_non_streaming_response(self, params, *args, **kwargs):
            with budget.guarded(params), diagnostics.observe("agent", params):
                return super()._handle_non_streaming_response(params, *args, **kwargs)

        def _track_token_usage_internal(self, usage_data):
            diagnostics.note_usage(usage_data)
            budget.note_usage(usage_data)
            super()._track_token_usage_internal(usage_data)

    return LiteLLMWithoutCacheMarker


def build_crewai_llm(provider: ProviderConfig, env: Mapping[str, str] | None = None):
    """The model object CrewAI agents use (Phase A onward)."""
    from crewai import LLM

    kwargs = {**connection_kwargs(provider, env), "max_retries": provider.max_retries}
    llm = LLM(**kwargs)
    if type(llm) is LLM:  # CrewAI fell back to LiteLLM (e.g. Groq); native clients need no fix
        # LiteLLM 1.106.1 imports its MCP-gateway module on every completion that has tools, and that module needs
        # mcp>=2.2, while CrewAI 1.15.28 pins mcp~=1.28.1: every tool call failed with "cannot import name
        # 'CacheableResult' from 'mcp.types'" before anything was sent (live check with Groq, 2026-10-30).
        # Personal Agent never uses LiteLLM's MCP gateway, so the handler is skipped; CrewAI passes this through
        # to litellm.completion. Remove it once test_litellm_tool_call_without_skip_still_fails starts failing.
        llm = _litellm_client_class()(**kwargs, _skip_mcp_handler=True)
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
        with budget.guarded(params), diagnostics.observe("single", params) as seen:
            response = litellm.completion(
                messages=messages,
                num_retries=0,
                max_retries=0,
                max_tokens=max_tokens,
                **kwargs,
            )
            budget.note_usage(getattr(response, "usage", None))
            budget.note_response(response)
            if seen is not None:
                seen.response(response)
    except litellm.RateLimitError as exc:
        raise ProviderUnavailable(f"{provider.name}: rate limit or free quota reached. Not retrying.") from exc
    except litellm.AuthenticationError as exc:
        raise ProviderUnavailable(f"{provider.name}: the API key was rejected. Check {provider.api_key_env} in .env.") from exc
    except (litellm.Timeout, litellm.APIConnectionError) as exc:
        hint = " Is Ollama running? Start it with: ollama serve" if provider.is_local else ""
        raise ProviderUnavailable(f"{provider.name}: could not reach the model ({type(exc).__name__}).{hint}") from exc
    except litellm.NotFoundError as exc:
        raise ProviderUnavailable(f"{provider.name}: model '{provider.model}' was not found. Check config/providers.toml.") from exc
    latency = time.perf_counter() - start

    usage = getattr(response, "usage", None)
    return PingResult(
        text=(response.choices[0].message.content or "").strip(),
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
    deadline = time.monotonic() + provider.timeout_s
    parts: list[str] = []
    stream = client.chat.completions.create(model=provider.model, messages=messages, max_tokens=max_tokens,
                                            stream=True, **extra)
    try:
        for chunk in stream:
            if time.monotonic() > deadline:
                raise TimeoutError(f"{provider.name}: no answer within {provider.timeout_s:.0f}s (timed out)")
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
    import litellm

    kwargs = connection_kwargs(provider, env)
    kwargs["api_base"] = kwargs.pop("base_url", None)
    deadline = time.monotonic() + provider.timeout_s
    parts: list[str] = []
    params = {**kwargs, "messages": messages, "max_tokens": max_tokens}
    with budget.guarded(params), diagnostics.observe("stream", params) as seen:
        counting = seen is not None or budget.active() is not None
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
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                parts.append(delta)
                if on_text is not None:
                    on_text("".join(parts))
    return "".join(parts)
