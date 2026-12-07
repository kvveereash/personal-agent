"""The demo's provider, settings and limits. Everything here is fixed in code or read from the host's secrets
(environment variables); nothing comes from config/providers.toml or .env."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import urlsplit

from personal_agent.config import (
    HOSTED_BACKUP_MODES,
    OLLAMA_API_KIND,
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

# Which model the demo answers with: Groq (the default) or a model on Ollama on this computer or in the same Docker
# network. Ollama needs no key and no paid service; it is still limited exactly as Groq is (usage_controls.py).
PROVIDER_ENV = "PA_MODEL_PROVIDER"  # "groq" (default) or "ollama"
OLLAMA_URL_ENV = "PA_OLLAMA_BASE_URL"  # e.g. http://ollama:11434 (the compose service) or http://127.0.0.1:11434
OLLAMA_MODEL_ENV = "PA_OLLAMA_MODEL"  # e.g. qwen3.5:2b, already pulled; never a cloud model
OLLAMA_HOSTS = ("ollama", "localhost", "127.0.0.1")  # the compose service, or this computer: nothing further
OLLAMA_TIMEOUT_S = 180.0  # CPU inference: a tool turn took 29 to 66 s on the owner's laptop (2026-11-27)
_OLLAMA_MODEL = re.compile(r"[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)*:[a-z0-9][a-z0-9._-]*", re.IGNORECASE)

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


# With a local model the window is not Groq's: it bounds how much work waits for this machine's one model. Evidence
# (2026-11-27, qwen3.5:2b on the owner's laptop): one agent turn reserves 4,450 to 8,200 estimated tokens (with its
# held second call), and at most two requests run at once (PA_DEMO_MAX_CONCURRENT), so room for one guest and one
# signed-in agent turn together is 16,000. docs/w9-zero-cost-demo.md, "Calibration".
OLLAMA_TOKENS_PER_MINUTE_CEILING = 16_000


def load_limits(env: Mapping[str, str] | None = None) -> DemoLimits:
    """The limits, with PA_DEMO_* overrides. A value that is not a whole number from 1 to its ceiling stops the
    demo from starting (fail closed) instead of falling back to a default."""
    env = os.environ if env is None else env
    values = {}
    ceilings = dict(_CEILINGS)
    if provider_choice(env) == "ollama":
        ceilings["tokens_per_minute"] = OLLAMA_TOKENS_PER_MINUTE_CEILING
    for f in fields(DemoLimits):
        raw = env.get(LIMIT_PREFIX + f.name.upper())
        if raw is None or str(raw).strip() == "":
            continue
        try:
            value = int(str(raw).strip())
        except ValueError:
            raise DemoConfigError(f"{LIMIT_PREFIX}{f.name.upper()} must be a whole number.") from None
        if not 1 <= value <= ceilings[f.name]:
            raise DemoConfigError(f"{LIMIT_PREFIX}{f.name.upper()} must be from 1 to {ceilings[f.name]}.")
        values[f.name] = value
    return DemoLimits(**values)


def provider_choice(env: Mapping[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    choice = (env.get(PROVIDER_ENV) or "groq").strip().lower()
    if choice not in ("groq", "ollama"):
        raise DemoConfigError(f"{PROVIDER_ENV} must be groq or ollama.")
    return choice


def demo_provider(env: Mapping[str, str] | None = None) -> ProviderConfig:
    """The demo's one model: Groq through the demo's own key, or with PA_MODEL_PROVIDER = ollama a local Ollama
    model. One try per request (a rate limit is reported, not retried). reasoning_effort "none" is set rather than
    left to the provider's default, so a change there cannot quietly add hidden reasoning tokens to every call."""
    if provider_choice(env) == "ollama":
        return ollama_provider(env)
    return _checked(ProviderConfig(name="groq-demo", kind="groq", model=DEMO_MODEL, hosting="remote", cost="free",
                                   timeout_s=30.0, max_retries=0, api_key_env=DEMO_KEY_ENV, reasoning_effort="none"))


def ollama_provider(env: Mapping[str, str] | None = None) -> ProviderConfig:
    """The model on Ollama, marked "remote" on purpose: a "local" provider skips the usage limits (llm.py). Its
    address must be this computer or the compose service named ollama, and its model one that runs there: an
    Ollama "-cloud" model would send messages to Ollama's servers, so it is refused."""
    env = os.environ if env is None else env
    url = (env.get(OLLAMA_URL_ENV) or "").strip()
    model = (env.get(OLLAMA_MODEL_ENV) or "").strip()
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise DemoConfigError(f"{OLLAMA_URL_ENV} is not a usable address.") from None
    if parts.scheme != "http" or parts.hostname not in OLLAMA_HOSTS or port is None or parts.username \
            or parts.password or parts.query or parts.fragment or parts.path not in ("", "/"):
        raise DemoConfigError(f"{OLLAMA_URL_ENV} must be http://HOST:PORT with HOST one of "
                              f"{', '.join(OLLAMA_HOSTS)} (Ollama stays on this computer or its Docker network).")
    if not _OLLAMA_MODEL.fullmatch(model) or len(model) > 100:
        raise DemoConfigError(f"{OLLAMA_MODEL_ENV} must be a model name with its tag, e.g. qwen3.5:2b.")
    if model.lower().endswith("cloud") or ":cloud" in model.lower():
        raise DemoConfigError(f"{OLLAMA_MODEL_ENV} is a cloud model: the demo runs only models on its own machine.")
    return _checked(ProviderConfig(name="ollama-demo", kind=OLLAMA_API_KIND, model=model, hosting="remote",
                                   cost="free", timeout_s=OLLAMA_TIMEOUT_S, max_retries=0,
                                   base_url=f"http://{parts.netloc}/v1", reasoning_effort="none"))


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
    provider = demo_provider(env)
    backup = demo_backup_provider() if provider.kind == "groq" else None  # a local model has no backup
    try:
        check_backup(provider, backup, mode, BACKUP_MODE_ENV, HOSTED_BACKUP_MODES)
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


def demo_settings(env: Mapping[str, str] | None = None, provider: ProviderConfig | None = None) -> Settings:
    """The hosted app's settings, built in code. The provider is the only one there is (no local model, no cloud
    gateway). Memory is on in keyword-search mode (there is no Ollama for embeddings on the host) and is given to
    the model, because the visitor's memory already lives on the host. The backup model is configured and off. Web research is on with the hosted app's own
    Wikimedia contact (PA_DEMO_WEB_CONTACT); without it, search is off and the app says so. Research is smaller
    than in the private app (the HOSTED_* values above)."""
    env = os.environ if env is None else env
    provider = provider or demo_provider(env)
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
                    cloud=None, backup=demo_backup_provider() if provider.kind == "groq" else None,
                    backup_mode=backup_mode)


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


# --- W8a: where the shared limits live (shared_state.py; docs/w8-shared-infrastructure-plan.md) ---

WORKERS_ENV = "WEB_CONCURRENCY"  # how many server processes this deployment runs (uvicorn and most hosts read it)


def default_shared_state(storage: StorageConfig, usage_enabled: bool) -> str:
    """W8f: the Streamlit app's default when PA_SHARED_STATE is unset: "database" on PostgreSQL with per-person usage
    limits on (the hosted setup: every server and app on the database shares the limits, as the API does), "local"
    otherwise (as before W8). A PostgreSQL deployment without usage limits keeps "local" rather than being stopped by
    the new default; setting PA_SHARED_STATE = "database" there is refused (decision D2)."""
    return "database" if storage.url and usage_enabled else "local"


def load_shared_state(storage: StorageConfig, usage_enabled: bool, default: str = "local",
                      env: Mapping[str, str] | None = None) -> str:
    """PA_SHARED_STATE: "local" (the daily budget and the per-minute window in files, the concurrency limit in memory:
    one process, one disk) or "database" (all three in the shared database, so every worker, host and app on it counts
    against the same limits). `default` when unset. Refused, never guessed:
    - "database" without database storage (there is no database to share);
    - "database" without per-person usage controls (W8 decision D2: a deployment that shares limits also enforces
      the per-person and shared daily cost limits);
    - "local" when more than one worker is configured (each would keep its own limits)."""
    from personal_agent.shared_state import SHARED_STATE_ENV, load_mode

    env = os.environ if env is None else env
    try:
        mode = load_mode(env) or default
    except ValueError as exc:
        raise DemoConfigError(str(exc)) from None
    if mode == "database" and not storage.database:
        raise DemoConfigError(f"{SHARED_STATE_ENV} = \"database\" needs database storage (PA_STORAGE = \"database\")")
    if mode == "database" and not usage_enabled:
        raise DemoConfigError(f"{SHARED_STATE_ENV} = \"database\" needs per-person usage limits on "
                              f"({USAGE_ENV} = \"on\")")
    workers = (env.get(WORKERS_ENV) or "1").strip()
    if not workers.isdigit() or int(workers) < 1:
        raise DemoConfigError(f"{WORKERS_ENV} must be a whole number of at least 1")
    if mode == "local" and int(workers) > 1:
        raise DemoConfigError(f"{workers} workers can't share limits kept in one process: set {SHARED_STATE_ENV} = "
                              "\"database\"")
    return mode


# --- G3.4: per-person usage and cost limits (usage_controls.py; docs/g3-usage-controls.md) ---

USAGE_ENV = "PA_USAGE_CONTROLS"  # "off" (default) or "on"
USAGE_PREFIX = "PA_USAGE_"
# Groq's own daily limits for the hosted model (qwen/qwen3.8-27b) for the whole organisation: its rate-limits page,
# and the x-ratelimit-limit-requests header on the 2026-11-13 live check. The shared limits may never be set above
# them (Groq would refuse with a 429 before the app's own, clearer refusal). Raise these with the Groq plan.
GROQ_DAILY_REQUESTS = 1_000
GROQ_DAILY_TOKENS = 200_000
# The shared defaults: 80% of Groq's limits, leaving room for the account's other keys (local development, checks)
# and for estimates. The same idea as the per-minute window (5,800 of Groq's 8,000).
PROVIDER_DAILY_REQUESTS_DEFAULT = 800
PROVIDER_DAILY_TOKENS_DEFAULT = 160_000
DAILY_COST_USD_DEFAULT = 0.25  # at least the person's $0.06 / user_share 0.25; four full allowances cost ~$0.20
# Ranges a setting must fall in (a typo must not lift a limit). max_output_tokens starts at 350: the planner's calls
# ask for 350 tokens, and a call asking for more than the person's limit is refused.
_USAGE_RANGES = {
    "USER_DAILY_REQUESTS": (int, 1, 2_000), "USER_DAILY_INPUT_TOKENS": (int, 1, 2_000_000),
    "USER_DAILY_OUTPUT_TOKENS": (int, 1, 500_000), "USER_DAILY_COST_USD": (float, 0.0001, 50.0),
    "USER_MAX_CONCURRENT": (int, 1, 4), "USER_MAX_OUTPUT_TOKENS": (int, 350, 2_000),
    "PROVIDER_DAILY_REQUESTS": (int, 1, GROQ_DAILY_REQUESTS), "PROVIDER_DAILY_TOKENS": (int, 1, GROQ_DAILY_TOKENS),
    "PROVIDER_MAX_CONCURRENT": (int, 2, 16), "DAILY_COST_USD": (float, 0.0001, 500.0),
    "USER_SHARE": (float, 0.01, 0.5),
    "PRICE_INPUT_PER_M": (float, 0.0, 100.0), "PRICE_OUTPUT_PER_M": (float, 0.0, 100.0),
}
USAGE_SECRET_NAMES = (USAGE_ENV, *(USAGE_PREFIX + name for name in _USAGE_RANGES))


def load_usage(env: Mapping[str, str] | None = None, max_concurrent: int | None = None):
    """The hosted app's usage policy (usage_controls.UsagePolicy), or None when PA_USAGE_CONTROLS is off (the
    default). On: the hosted model's price (PA_USAGE_PRICE_INPUT_PER_M and _OUTPUT_PER_M, US dollars per million
    tokens) is required: a cost that can't be estimated can't be limited. Anything out of range or unfair (one
    person's allowance above PA_USAGE_USER_SHARE of a shared one) stops the app: fail closed, never a default."""
    from personal_agent.usage_controls import (Price, ProviderLimits, UsageConfigError, UsagePolicy, UserLimits,
                                               provider_of)

    env = os.environ if env is None else env
    mode = (env.get(USAGE_ENV) or "off").strip().lower()
    if mode not in ("off", "on"):
        raise DemoConfigError(f"{USAGE_ENV} must be off or on")
    if mode == "off":
        return None
    values: dict[str, float | int] = {}
    for name, (kind, low, high) in _USAGE_RANGES.items():
        raw = env.get(USAGE_PREFIX + name)
        if raw is None or str(raw).strip() == "":
            continue
        try:
            value = kind(str(raw).strip())
        except ValueError:
            raise DemoConfigError(f"{USAGE_PREFIX}{name} must be a {'whole ' if kind is int else ''}number") from None
        if not low <= value <= high:
            raise DemoConfigError(f"{USAGE_PREFIX}{name} must be from {low:g} to {high:g}")
        values[name] = value
    if "PRICE_INPUT_PER_M" not in values or "PRICE_OUTPUT_PER_M" not in values:
        raise DemoConfigError(f"{USAGE_ENV} is on, so {USAGE_PREFIX}PRICE_INPUT_PER_M and "
                              f"{USAGE_PREFIX}PRICE_OUTPUT_PER_M (the hosted model's US dollars per million tokens) "
                              "must be set")
    user_defaults = UserLimits()
    provider, model = provider_of(demo_provider(env).litellm_model)
    try:
        user = UserLimits(
            daily_requests=values.get("USER_DAILY_REQUESTS", user_defaults.daily_requests),
            daily_input_tokens=values.get("USER_DAILY_INPUT_TOKENS", user_defaults.daily_input_tokens),
            daily_output_tokens=values.get("USER_DAILY_OUTPUT_TOKENS", user_defaults.daily_output_tokens),
            daily_cost_usd=values.get("USER_DAILY_COST_USD", user_defaults.daily_cost_usd),
            max_concurrent=values.get("USER_MAX_CONCURRENT", user_defaults.max_concurrent),
            max_output_tokens=values.get("USER_MAX_OUTPUT_TOKENS", user_defaults.max_output_tokens))
        shared = ProviderLimits(
            daily_requests=values.get("PROVIDER_DAILY_REQUESTS", PROVIDER_DAILY_REQUESTS_DEFAULT),
            daily_tokens=values.get("PROVIDER_DAILY_TOKENS", PROVIDER_DAILY_TOKENS_DEFAULT),
            max_concurrent=values.get("PROVIDER_MAX_CONCURRENT", max_concurrent or DemoLimits().max_concurrent))
        price = Price(values["PRICE_INPUT_PER_M"], values["PRICE_OUTPUT_PER_M"])
        policy = UsagePolicy(user=user, providers={provider: shared}, prices={(provider, model): price},
                             daily_cost_usd=values.get("DAILY_COST_USD", DAILY_COST_USD_DEFAULT),
                             user_share=values.get("USER_SHARE", 0.25))
    except UsageConfigError as exc:
        raise DemoConfigError(f"usage limits: {exc}") from None
    _check_consistent(user, price)
    return policy


def _check_consistent(user, price) -> None:
    """Limits that would refuse every full-length answer are a mistake, not a policy: stop the app (fail closed).
    A person's daily output must hold at least one longest answer, and their daily cost at least that answer's cost."""
    if user.daily_output_tokens < user.max_output_tokens:
        raise DemoConfigError(f"usage limits: {USAGE_PREFIX}USER_DAILY_OUTPUT_TOKENS ({user.daily_output_tokens}) "
                              f"is below one answer's {USAGE_PREFIX}USER_MAX_OUTPUT_TOKENS "
                              f"({user.max_output_tokens}), so every full-length answer would be refused")
    longest = price.cost(0, user.max_output_tokens)
    if user.daily_cost_usd < longest:
        raise DemoConfigError(f"usage limits: {USAGE_PREFIX}USER_DAILY_COST_USD (${user.daily_cost_usd:g}) is "
                              f"below the cost of one longest answer (${longest:.4f}), so every full-length answer "
                              "would be refused")
