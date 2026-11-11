"""The demo's provider, settings and limits. Everything here is fixed in code or read from the host's secrets
(environment variables); nothing comes from config/providers.toml or .env."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

from personal_agent.config import (
    HOSTED_BACKUP_MODES,
    PROJECT_ROOT,
    WORKSPACE_DIR,
    ConfigError,
    MemorySettings,
    ProviderConfig,
    Settings,
    WebSettings,
    check_backup,
    check_model_settings,
    model_display_name,
)

DEMO_KEY_ENV = "GROQ_DEMO_API_KEY"  # Streamlit Community Cloud secret; never GROQ_API_KEY
DEMO_MODEL = "qwen/qwen3.8-27b"
DEMO_MODEL_NAME = model_display_name(DEMO_MODEL)  # what visitors read; DEMO_MODEL and the provider name stay internal
# A second Groq model on the same key, configured and never used: only PA_DEMO_BACKUP_MODE "off" is accepted.
DEMO_BACKUP_MODEL = "openai/gpt-oss-120b"
BACKUP_MODE_ENV = "PA_DEMO_BACKUP_MODE"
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
    # Model tokens per minute across all visitors (budget.py), below Groq's 8,000 for Qwen on the free plan.
    tokens_per_minute: int = 5_800
    # G0.3d: the agent's context, at most (bounded_context.py): the formatted earlier exchanges, and the saved facts
    # that match the request, kept apart. Each turn also sends only what its room under tokens_per_minute allows.
    history_context_chars: int = 2_000
    facts_context_chars: int = 600


# Upper bounds a misconfigured secret cannot exceed (a typo must not lift a limit).
_CEILINGS = {"max_messages_per_session": 200, "max_input_chars": 4000, "max_output_tokens": 2000,
             "daily_budget": 5000, "max_concurrent": 8, "sandbox_ttl_s": 24 * 60 * 60,
             "tokens_per_minute": 7_500,  # never at Groq's own 8,000: the estimate needs room
             "history_context_chars": 6_000, "facts_context_chars": 3_000}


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
    """Groq through the demo's own key, one try per request (a rate limit is reported, not retried).
    reasoning_effort "none" is set rather than left to Groq's default, so a change there cannot quietly add hidden
    reasoning tokens to every call (the pre-implementation checks found no difference from leaving it out)."""
    return _checked(ProviderConfig(name="groq-demo", kind="groq", model=DEMO_MODEL, hosting="remote", cost="free",
                                   timeout_s=30.0, max_retries=0, api_key_env=DEMO_KEY_ENV, reasoning_effort="none"))


def demo_backup_provider() -> ProviderConfig:
    """GPT-OSS 120B on the same key: configured so it is validated and testable, never sent a request (mode "off").
    It accepts only reasoning_effort low, medium or high, and its hidden reasoning counts against max_tokens."""
    return _checked(ProviderConfig(name="groq-demo-backup", kind="groq", model=DEMO_BACKUP_MODEL, hosting="remote",
                                   cost="free", timeout_s=30.0, max_retries=0, api_key_env=DEMO_KEY_ENV,
                                   reasoning_effort="low"))


def _checked(provider: ProviderConfig) -> ProviderConfig:
    try:
        check_model_settings(provider)
    except ConfigError as exc:  # a code error: the demo must not start with settings Groq would reject
        raise DemoConfigError(str(exc)) from None
    return provider


def load_backup_mode(env: Mapping[str, str] | None = None) -> str:
    """PA_DEMO_BACKUP_MODE: missing or "off". Anything else stops the demo (fail closed) instead of being ignored,
    because a mode that does nothing would be a claim the app cannot keep."""
    env = os.environ if env is None else env
    mode = (env.get(BACKUP_MODE_ENV) or "off").strip().lower()
    try:
        check_backup(demo_provider(), demo_backup_provider(), mode, BACKUP_MODE_ENV, HOSTED_BACKUP_MODES)
    except ConfigError as exc:
        raise DemoConfigError(str(exc)) from None
    return mode


WEB_CONTACT_ENV = "PA_DEMO_WEB_CONTACT"  # the hosted app's own contact for Wikimedia, never the owner's

# Hosted research, sized for Groq's 8,000 tokens per minute shared by every visitor (2026-11-02 staging: three
# research calls sent 6,785 input tokens in 22 s and the fourth was refused). Every search result and page read
# stays in the prompt and is sent again on each later call, so the hosted app shows three results, reads one page,
# keeps at most HOSTED_EVIDENCE_CHARS of it and allows one spare agent step. The private app keeps its own settings.
HOSTED_SEARCH_RESULTS = 3
HOSTED_PAGE_READS = 1
HOSTED_SEARCHES = 1
HOSTED_EVIDENCE_CHARS = 2000
HOSTED_RESEARCH_MAX_ITER = 4  # search, read, answer, and one spare step


def demo_settings(env: Mapping[str, str] | None = None) -> Settings:
    """The hosted app's settings, built in code. The provider is the only one there is (no local model, no cloud
    gateway). Memory is on in keyword-search mode (there is no Ollama for embeddings on the host) and is given to
    the model, because the visitor's memory already lives on the host. The backup model is configured and off. Web research is on with the hosted app's own
    Wikimedia contact (PA_DEMO_WEB_CONTACT); without it, search is off and the app says so. Research is smaller
    than in the private app (the HOSTED_* values above)."""
    env = os.environ if env is None else env
    provider = demo_provider()
    backup_mode = load_backup_mode(env)
    contact = (env.get(WEB_CONTACT_ENV) or "").strip()
    return Settings(active=provider, fallback=None, providers={provider.name: provider}, allow_paid=False,
                    memory=MemorySettings(engine="sqlite", local_provider=provider.name, share_with_remote=True),
                    web=WebSettings(enabled=True, contact=contact, contact_source="environment" if contact else "",
                                    contact_setting=WEB_CONTACT_ENV,
                                    max_results=HOSTED_SEARCH_RESULTS, research_results=HOSTED_SEARCH_RESULTS,
                                    max_searches_per_request=HOSTED_SEARCHES,
                                    max_fetches_per_request=HOSTED_PAGE_READS,
                                    local_research_fetches=HOSTED_PAGE_READS,
                                    max_text_chars=HOSTED_EVIDENCE_CHARS),
                    cloud=None, backup=demo_backup_provider(), backup_mode=backup_mode)


# --- G3.3 integration: where signed-in people's data lives ---

STORAGE_ENV, DATABASE_URL_ENV, DATABASE_PATH_ENV = "PA_STORAGE", "PA_DATABASE_URL", "PA_DATABASE_PATH"
STORAGE_MODES = ("folders", "database")


@dataclass(frozen=True)
class StorageConfig:
    """"folders" (the default): each visitor or person in their own folder, as before. "database": signed-in people's
    chat, memory, notes, to-dos and tasks in the shared database (sql_store.SqlStore): PostgreSQL when PA_DATABASE_URL
    is set (the optional psycopg driver), else a SQLite file (PA_DATABASE_PATH, default <demo root>/shared.db)."""
    mode: str = "folders"
    url: str | None = None
    path: Path | None = None

    @property
    def database(self) -> bool:
        return self.mode == "database"


def load_storage(root: Path, env: Mapping[str, str] | None = None) -> StorageConfig:
    env = os.environ if env is None else env
    mode = (env.get(STORAGE_ENV) or "folders").strip().lower()
    if mode not in STORAGE_MODES:
        raise DemoConfigError(f"{STORAGE_ENV} must be one of {STORAGE_MODES}")
    if mode == "folders":
        return StorageConfig()
    url = (env.get(DATABASE_URL_ENV) or "").strip()
    if url:
        if not url.startswith(("postgresql://", "postgres://")):
            raise DemoConfigError(f"{DATABASE_URL_ENV} must be a postgresql:// URL")  # the value is never shown
        return StorageConfig("database", url=url)
    path = Path(env.get(DATABASE_PATH_ENV) or (Path(root) / "shared.db")).resolve()
    for forbidden in (PROJECT_ROOT.resolve(), WORKSPACE_DIR.resolve()):
        if path == forbidden or forbidden in path.parents:
            raise DemoConfigError(f"{DATABASE_PATH_ENV} may not be inside the project or its workspace")
    return StorageConfig("database", path=path)
