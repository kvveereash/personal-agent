"""Turn a ProviderConfig into a model client.

This is the only module that talks to LiteLLM/CrewAI model classes, so a
provider change never touches agent logic.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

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

    return LiteLLMWithoutCacheMarker


def build_crewai_llm(provider: ProviderConfig, env: Mapping[str, str] | None = None):
    """The model object CrewAI agents use (Phase A onward)."""
    from crewai import LLM

    kwargs = {**connection_kwargs(provider, env), "max_retries": provider.max_retries}
    llm = LLM(**kwargs)
    if type(llm) is LLM:  # CrewAI fell back to LiteLLM (e.g. Groq); native clients need no fix
        llm = _litellm_client_class()(**kwargs)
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
    import litellm

    kwargs = connection_kwargs(provider, env)
    kwargs["api_base"] = kwargs.pop("base_url", None)
    start = time.perf_counter()
    try:
        response = litellm.completion(
            messages=[{"role": "user", "content": prompt}],
            num_retries=0,
            max_retries=0,
            max_tokens=PING_MAX_TOKENS,
            **kwargs,
        )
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
