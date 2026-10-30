"""The demo's provider, settings and limits. Everything here is fixed in code or read from the host's secrets
(environment variables); nothing comes from config/providers.toml or .env."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

from personal_agent.config import MemorySettings, ProviderConfig, Settings, WebSettings

DEMO_KEY_ENV = "GROQ_DEMO_API_KEY"  # Streamlit Community Cloud secret; never GROQ_API_KEY
DEMO_MODEL = "qwen/qwen3.8-27b"
LIMIT_PREFIX = "PA_DEMO_"


class DemoConfigError(Exception):
    """The demo cannot start safely; the message says why (never a secret)."""


@dataclass(frozen=True)
class DemoLimits:
    """Staging limits (Phase 2.3). Each may be overridden by a secret or environment variable PA_DEMO_<NAME>."""
    max_messages_per_session: int = 20
    max_input_chars: int = 2000
    max_output_tokens: int = 600
    daily_budget: int = 50  # user messages per UTC day, across all visitors of this server
    max_concurrent: int = 2  # requests answered at the same time, across all visitors of this server
    sandbox_ttl_s: int = 2 * 60 * 60  # a visitor's copy is deleted after this long


# Upper bounds a misconfigured secret cannot exceed (a typo must not lift a limit).
_CEILINGS = {"max_messages_per_session": 200, "max_input_chars": 4000, "max_output_tokens": 2000,
             "daily_budget": 5000, "max_concurrent": 8, "sandbox_ttl_s": 24 * 60 * 60}


def load_limits(env: Mapping[str, str] | None = None) -> DemoLimits:
    """The limits, with PA_DEMO_* overrides. A value that is not a whole number from 1 to its ceiling stops the
    demo from starting (fail closed) instead of falling back to a default."""
    env = os.environ if env is None else env
    values = {}
    for f in fields(DemoLimits):
        raw = env.get(LIMIT_PREFIX + f.name.upper())
        if raw is None or str(raw).strip() == "":
            continue
        try:
            value = int(str(raw).strip())
        except ValueError:
            raise DemoConfigError(f"{LIMIT_PREFIX}{f.name.upper()} must be a whole number.") from None
        if not 1 <= value <= _CEILINGS[f.name]:
            raise DemoConfigError(f"{LIMIT_PREFIX}{f.name.upper()} must be from 1 to {_CEILINGS[f.name]}.")
        values[f.name] = value
    return DemoLimits(**values)


def demo_provider() -> ProviderConfig:
    """Groq through the demo's own key, one try per request (a rate limit is reported, not retried)."""
    return ProviderConfig(name="groq-demo", kind="groq", model=DEMO_MODEL, hosting="remote", cost="free",
                          timeout_s=30.0, max_retries=0, api_key_env=DEMO_KEY_ENV)


def demo_settings() -> Settings:
    """No local model, no memory, no web research, no cloud gateway: the provider is the only one there is."""
    provider = demo_provider()
    return Settings(active=provider, fallback=None, providers={provider.name: provider}, allow_paid=False,
                    memory=MemorySettings(engine="sqlite", local_provider=provider.name),
                    web=WebSettings(enabled=False), cloud=None)
