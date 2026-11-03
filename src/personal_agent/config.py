"""Load and validate model provider settings.

Agent code asks this module for the active ProviderConfig and never reads
provider details itself, so switching providers is a config change only.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "providers.toml"
# The agent's data lives here (git-ignored). Note tools cannot reach outside workspace/notes.
WORKSPACE_DIR = PROJECT_ROOT / "workspace"

SUPPORTED_KINDS = {"groq", "openrouter", "ollama"}
MAX_RETRIES_CAP = 2  # retries burn free quota, so keep them low
MAX_TIMEOUT_S = 300
REASONING_EFFORTS = {None, "none", "low", "medium", "high"}


class ConfigError(Exception):
    """Configuration is missing, malformed, or unsafe."""


@dataclass(frozen=True)
class ModelFamily:
    """What Groq accepts for one family of models (Groq's docs and the G0 pre-implementation checks, 2026-11-02).
    A setting the family does not accept is a 400 from Groq while someone waits; it is refused when the settings load
    instead (check_model_settings)."""
    name: str
    prefix: str  # of the Groq model id
    reasoning_efforts: frozenset[str]
    reasoning_formats: frozenset[str]  # empty: reasoning_format must never be sent
    vision: bool  # accepts images (nothing sends any yet; recorded for G1)


MODEL_FAMILIES = (
    ModelFamily("Qwen", "qwen/", frozenset({"none", "default", "low", "medium", "high"}),
                frozenset({"hidden", "parsed", "raw"}), vision=True),
    ModelFamily("GPT-OSS", "openai/gpt-oss-", frozenset({"low", "medium", "high"}), frozenset(), vision=False),
)
# What people read for a model id; any other model is shown as its id.
MODEL_NAMES = {"qwen/qwen3.8-27b": "Qwen 3.8 27B", "openai/gpt-oss-120b": "GPT-OSS 120B"}


def model_family(kind: str, model: str) -> ModelFamily | None:
    """The Groq model family, or None (another provider, or a Groq model with no known rules)."""
    if kind != "groq":
        return None
    return next((f for f in MODEL_FAMILIES if model.startswith(f.prefix)), None)


def model_display_name(model: str) -> str:
    return MODEL_NAMES.get(model, model)


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    kind: str
    model: str
    hosting: str  # "local" or "remote"
    cost: str  # "free" or "paid"
    timeout_s: float
    max_retries: int
    base_url: str | None = None
    api_key_env: str | None = None
    reasoning_effort: str | None = None  # "none" turns off thinking on reasoning models
    keep_alive: str = ""  # local only: how long Ollama keeps the model loaded after a request ("" = its default)
    reasoning_format: str | None = None  # Groq Qwen only ("hidden", "parsed", "raw"); never sent to GPT-OSS

    @property
    def litellm_model(self) -> str:
        return f"{self.kind}/{self.model}"

    @property
    def family(self) -> ModelFamily | None:
        return model_family(self.kind, self.model)

    @property
    def vision(self) -> bool:
        return self.family is not None and self.family.vision

    @property
    def is_local(self) -> bool:
        return self.hosting == "local"

    def label(self) -> str:
        where = "LOCAL" if self.is_local else "REMOTE"
        return f"{self.name} ({where}, {self.cost}) -> {self.litellm_model}"


@dataclass(frozen=True)
class MemorySettings:
    engine: str = "crewai"  # "crewai": CrewAI Memory + SQLite backup; "sqlite": keyword search on the backup only
    local_provider: str = "ollama-local"  # local model CrewAI Memory may use for analysis (must be local)
    embedding_model: str = "mxbai-embed-large"  # local Ollama embedding model; never downloaded automatically
    # How long Ollama keeps the embedding model in memory after each embedding ("" = Ollama's default,
    # 5m). "0" frees its RAM right away, at the cost of reloading it for the next memory lookup.
    embedding_keep_alive: str = ""
    # Let CrewAI use the local model to analyse/merge similar memories. Off: facts are never
    # merged or deleted by a model; similar facts are simply stored side by side.
    allow_analysis: bool = False
    min_relevance: float = 0.5  # CrewAI recall score (0-1) a fact needs to be used; ~0.33 means unrelated
    history_turns: int = 6  # recent user+assistant exchanges given to the model
    max_facts: int = 5  # saved facts retrieved per request
    max_context_chars: int = 3000  # cap on history + facts text added to each prompt
    history_retention: int = 200  # conversation turns kept on disk
    # Remote models get no saved facts, no memory tools and no earlier-session
    # history unless this is explicitly true.
    share_with_remote: bool = False


@dataclass(frozen=True)
class WebSettings:
    enabled: bool = True
    provider: str = "wikipedia"  # "wikipedia" (official MediaWiki API) or "marginalia" (shared "public" key)
    wikipedia_language: str = "en"
    # Wikimedia requires contact details (an email or URL) in the User-Agent. Empty: Wikipedia search is off.
    # The PERSONAL_AGENT_WEB_CONTACT environment variable overrides [web] contact.
    contact: str = ""
    contact_source: str = ""  # "environment", "config" or "" -- never the value itself
    # The hosted app's own name for the contact setting (PA_DEMO_WEB_CONTACT). Empty: the private app's wording,
    # which names PERSONAL_AGENT_WEB_CONTACT and config/providers.toml.
    contact_setting: str = ""
    max_results: int = 5
    max_searches_per_request: int = 2
    max_fetches_per_request: int = 3
    # The research route (Assistant.research). Every result and page read stays in the prompt for the
    # rest of the request, and a local model has a 4,096-token context and a 120 s timeout per call.
    research_results: int = 3  # search results shown to the research agent (never more than max_results)
    local_research_fetches: int = 1  # page reads per research request on a local model (1-2)
    timeout_s: float = 10.0
    max_page_bytes: int = 2_000_000
    max_text_chars: int = 3000  # evidence per page read (introduction + passages relevant to the request)
    min_seconds_between_requests: float = 1.0
    respect_robots_txt: bool = True


WEB_PROVIDERS = {"wikipedia", "marginalia"}
CONTACT_ENV = "PERSONAL_AGENT_WEB_CONTACT"


def _valid_contact(value: str, where: str) -> str:
    """Same rules for the config field and the environment variable. The value is never echoed."""
    value = value.strip()
    if len(value) > 200 or any(c in value for c in "()\r\n;"):
        raise ConfigError(f"{where} must be a plain email address or URL (max 200 characters).")
    return value
MEMORY_ENGINES = {"crewai", "sqlite"}
MAX_HISTORY_TURNS = 20
MAX_FACTS_PER_REQUEST = 10
MAX_CONTEXT_CHARS = 20_000
MAX_HISTORY_RETENTION = 5000


@dataclass(frozen=True)
class Settings:
    active: ProviderConfig
    fallback: ProviderConfig | None
    providers: dict[str, ProviderConfig]
    allow_paid: bool
    memory: MemorySettings = MemorySettings()
    web: WebSettings = WebSettings()
    # The remote model one message may be sent to, with the person's approval each time (cloud_gateway.py).
    # None: cloud mode is off. Never the default for chat: `active` stays the local model.
    cloud: ProviderConfig | None = None
    # A second remote model for the same company and key (check_backup). Configured only: with backup_mode "off"
    # nothing ever sends it a request.
    backup: ProviderConfig | None = None
    backup_mode: str = "off"


def get_api_key(provider: ProviderConfig, env: Mapping[str, str] | None = None) -> str | None:
    if not provider.api_key_env:
        return None
    env = os.environ if env is None else env
    return env.get(provider.api_key_env) or None


def key_status(provider: ProviderConfig, env: Mapping[str, str] | None = None) -> str:
    """Describe whether a key is present without revealing any part of it."""
    if not provider.api_key_env:
        return "not needed"
    return "set" if get_api_key(provider, env) else f"MISSING ({provider.api_key_env})"


def _parse_provider(name: str, raw: dict, allow_paid: bool) -> ProviderConfig:
    def require(field: str):
        if field not in raw:
            raise ConfigError(f"Provider '{name}' is missing '{field}'.")
        return raw[field]

    provider = ProviderConfig(
        name=name,
        kind=require("kind"),
        model=require("model"),
        hosting=require("hosting"),
        cost=require("cost"),
        timeout_s=float(raw.get("timeout_s", 60)),
        max_retries=int(raw.get("max_retries", 0)),
        base_url=raw.get("base_url"),
        api_key_env=raw.get("api_key_env"),
        reasoning_effort=raw.get("reasoning_effort"),
        keep_alive=_keep_alive(raw.get("keep_alive", ""), f"Provider '{name}': keep_alive"),
        reasoning_format=raw.get("reasoning_format"),
    )

    if provider.kind not in SUPPORTED_KINDS:
        raise ConfigError(f"Provider '{name}': unsupported kind '{provider.kind}'. Use one of {sorted(SUPPORTED_KINDS)}.")
    if provider.hosting not in {"local", "remote"}:
        raise ConfigError(f"Provider '{name}': hosting must be 'local' or 'remote'.")
    if provider.cost not in {"free", "paid"}:
        raise ConfigError(f"Provider '{name}': cost must be 'free' or 'paid'.")
    if provider.cost == "paid" and not allow_paid:
        raise ConfigError(f"Provider '{name}' is marked paid and allow_paid is false. Paid providers need your explicit approval.")
    if provider.kind == "openrouter" and provider.cost == "free" and not provider.model.endswith(":free"):
        # Without the ":free" suffix OpenRouter bills the request.
        raise ConfigError(f"Provider '{name}': OpenRouter free models must end in ':free' (got '{provider.model}').")
    if provider.hosting == "remote" and not provider.api_key_env:
        raise ConfigError(f"Provider '{name}' is remote and needs 'api_key_env'.")
    if provider.hosting == "local" and not provider.base_url:
        raise ConfigError(f"Provider '{name}' is local and needs 'base_url'.")
    if provider.keep_alive and provider.hosting != "local":
        raise ConfigError(f"Provider '{name}': keep_alive only applies to a local Ollama provider.")
    if not 0 < provider.timeout_s <= MAX_TIMEOUT_S:
        raise ConfigError(f"Provider '{name}': timeout_s must be between 0 and {MAX_TIMEOUT_S}.")
    if not 0 <= provider.max_retries <= MAX_RETRIES_CAP:
        raise ConfigError(f"Provider '{name}': max_retries must be between 0 and {MAX_RETRIES_CAP}.")
    check_model_settings(provider)
    return provider


def check_model_settings(provider: ProviderConfig) -> None:
    """reasoning_effort and reasoning_format as the model's family accepts them (MODEL_FAMILIES), so Groq never gets
    a pair it rejects. Also used for the hosted app's providers, which are built in code."""
    name, family = provider.name, provider.family
    if family is None:
        if provider.reasoning_effort not in REASONING_EFFORTS:
            raise ConfigError(f"Provider '{name}': reasoning_effort must be one of "
                              f"{sorted(e for e in REASONING_EFFORTS if e)}.")
        if provider.reasoning_format is not None:
            raise ConfigError(f"Provider '{name}': reasoning_format is only for Groq's Qwen models.")
        return
    effort, fmt = provider.reasoning_effort, provider.reasoning_format
    if effort is not None and effort not in family.reasoning_efforts:
        raise ConfigError(f"Provider '{name}': {family.name} models accept reasoning_effort "
                          f"{sorted(family.reasoning_efforts)}, not '{effort}'.")
    if fmt is not None and fmt not in family.reasoning_formats:
        if not family.reasoning_formats:
            raise ConfigError(f"Provider '{name}': {family.name} models do not accept reasoning_format.")
        raise ConfigError(f"Provider '{name}': {family.name} models accept reasoning_format "
                          f"{sorted(family.reasoning_formats)}, not '{fmt}'.")


def _keep_alive(value: object, field: str = "[memory] embedding_keep_alive") -> str:
    """Ollama keep_alive: a duration such as "30s"/"5m"/"1h", seconds, "0" (unload) or -1 (stay)."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ConfigError(f'{field} must be "" or a duration such as "0", "30s" or "5m".')
    value = str(value).strip()
    if value and not re.fullmatch(r"-?\d{1,6}(?:s|m|h)?", value):
        raise ConfigError(f'{field} must be "" or a duration such as "0", "30s" or "5m".')
    return value


def _fraction(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ConfigError("[memory] min_relevance must be a number from 0 to 1.")
    return float(value)


def _default_memory_provider(providers: dict[str, ProviderConfig], fallback: ProviderConfig | None) -> str | None:
    if fallback is not None and fallback.kind == "ollama":
        return fallback.name
    return next((p.name for p in providers.values() if p.is_local and p.kind == "ollama"), None)


def _parse_memory(raw: dict, providers: dict[str, ProviderConfig], fallback: ProviderConfig | None) -> MemorySettings:
    defaults = MemorySettings()

    def bounded_int(field: str, default: int, lower: int, upper: int) -> int:
        value = raw.get(field, default)
        if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
            raise ConfigError(f"[memory] {field} must be a whole number from {lower} to {upper}.")
        return value

    def text(field: str, default: str) -> str:
        value = raw.get(field, default)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"[memory] {field} must be a non-empty string.")
        return value.strip()

    def flag(field: str, default: bool) -> bool:
        value = raw.get(field, default)
        if not isinstance(value, bool):
            raise ConfigError(f"[memory] {field} must be true or false.")
        return value

    share = flag("share_with_remote", defaults.share_with_remote)
    engine = text("engine", defaults.engine)
    if engine not in MEMORY_ENGINES:
        raise ConfigError(f"[memory] engine must be one of {sorted(MEMORY_ENGINES)}.")
    if "local_provider" in raw:
        local_provider = text("local_provider", defaults.local_provider)
        if local_provider not in providers:
            raise ConfigError(f"[memory] local_provider '{local_provider}' is not defined.")
        if not providers[local_provider].is_local or providers[local_provider].kind != "ollama":
            raise ConfigError("[memory] local_provider must be a local Ollama provider: memory is never processed remotely.")
    else:
        local_provider = _default_memory_provider(providers, fallback) or ""
        if not local_provider:  # no local model at all: keyword search on the backup only
            engine = "sqlite"
    return MemorySettings(
        engine=engine,
        local_provider=local_provider,
        embedding_model=text("embedding_model", defaults.embedding_model),
        embedding_keep_alive=_keep_alive(raw.get("embedding_keep_alive", defaults.embedding_keep_alive)),
        allow_analysis=flag("allow_analysis", defaults.allow_analysis),
        min_relevance=_fraction(raw.get("min_relevance", defaults.min_relevance)),
        history_turns=bounded_int("history_turns", defaults.history_turns, 0, MAX_HISTORY_TURNS),
        max_facts=bounded_int("max_facts", defaults.max_facts, 0, MAX_FACTS_PER_REQUEST),
        max_context_chars=bounded_int("max_context_chars", defaults.max_context_chars, 0, MAX_CONTEXT_CHARS),
        history_retention=bounded_int("history_retention", defaults.history_retention, 2, MAX_HISTORY_RETENTION),
        share_with_remote=share,
    )


def _parse_web(raw: dict, env: Mapping[str, str]) -> WebSettings:
    d = WebSettings()

    def flag(field: str, default: bool) -> bool:
        value = raw.get(field, default)
        if not isinstance(value, bool):
            raise ConfigError(f"[web] {field} must be true or false.")
        return value

    def number(field: str, default, lower, upper, kind=(int,)):
        value = raw.get(field, default)
        if isinstance(value, bool) or not isinstance(value, kind) or not lower <= value <= upper:
            raise ConfigError(f"[web] {field} must be a number from {lower} to {upper}.")
        return value

    def text(field: str, default: str, allow_empty: bool = False) -> str:
        value = raw.get(field, default)
        if not isinstance(value, str) or (not allow_empty and not value.strip()) or len(value) > 200:
            raise ConfigError(f"[web] {field} must be {'a' if allow_empty else 'a non-empty'} string (max 200 characters).")
        return value.strip()

    provider = text("provider", d.provider)
    if provider not in WEB_PROVIDERS:
        raise ConfigError(f"[web] provider must be one of {sorted(WEB_PROVIDERS)}.")
    contact = raw.get("contact", d.contact)
    if not isinstance(contact, str):
        raise ConfigError("[web] contact must be a plain email address or URL (max 200 characters).")
    contact = _valid_contact(contact, "[web] contact")  # validated even when the environment overrides it
    source = "config" if contact else ""
    from_env = (env.get(CONTACT_ENV) or "").strip()
    if from_env:
        contact, source = _valid_contact(from_env, f"[web] contact from {CONTACT_ENV}"), "environment"
    return WebSettings(
        enabled=flag("enabled", d.enabled),
        provider=provider,
        wikipedia_language=text("wikipedia_language", d.wikipedia_language),
        contact=contact,
        contact_source=source,
        max_results=number("max_results", d.max_results, 1, 10),
        max_searches_per_request=number("max_searches_per_request", d.max_searches_per_request, 1, 5),
        max_fetches_per_request=number("max_fetches_per_request", d.max_fetches_per_request, 1, 5),
        research_results=number("research_results", d.research_results, 1, 10),
        local_research_fetches=number("local_research_fetches", d.local_research_fetches, 1, 2),
        timeout_s=float(number("timeout_s", d.timeout_s, 1, 30, (int, float))),
        max_page_bytes=number("max_page_bytes", d.max_page_bytes, 10_000, 10_000_000),
        max_text_chars=number("max_text_chars", d.max_text_chars, 500, 20_000),
        min_seconds_between_requests=float(number("min_seconds_between_requests", d.min_seconds_between_requests,
                                                  0, 10, (int, float))),
        respect_robots_txt=flag("respect_robots_txt", d.respect_robots_txt),
    )


def load_settings(path: Path | None = None, env: Mapping[str, str] | None = None) -> Settings:
    """Read providers.toml; AGENT_PROVIDER in the environment overrides `active`."""
    path = path or DEFAULT_CONFIG_PATH
    env = os.environ if env is None else env
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{path} is not valid TOML: {exc}") from exc

    settings = data.get("settings", {})
    allow_paid = settings.get("allow_paid", False) is True
    raw_providers = data.get("providers", {})
    if not raw_providers:
        raise ConfigError(f"No providers defined in {path}.")
    providers = {name: _parse_provider(name, raw, allow_paid) for name, raw in raw_providers.items()}

    active_name = env.get("AGENT_PROVIDER") or settings.get("active")
    if active_name not in providers:
        raise ConfigError(f"Active provider '{active_name}' is not defined. Choose one of {sorted(providers)}.")

    fallback = None
    fallback_name = settings.get("fallback")
    if fallback_name:
        if fallback_name not in providers:
            raise ConfigError(f"Fallback provider '{fallback_name}' is not defined.")
        fallback = providers[fallback_name]
        if not fallback.is_local or fallback.cost != "free":
            raise ConfigError("The fallback provider must be local and free.")

    cloud = None
    cloud_name = settings.get("cloud", "")
    if cloud_name:
        if not isinstance(cloud_name, str) or cloud_name not in providers:
            raise ConfigError(f"Cloud provider '{cloud_name}' is not defined.")
        cloud = providers[cloud_name]
        if cloud.is_local:
            raise ConfigError("The cloud provider must be a remote provider ([settings] cloud).")

    backup = None
    backup_name = settings.get("cloud_backup", "")
    backup_mode = settings.get("backup_mode", "off")
    if backup_name:
        if not isinstance(backup_name, str) or backup_name not in providers:
            raise ConfigError(f"Backup provider '{backup_name}' is not defined ([settings] cloud_backup).")
        if cloud is None:
            raise ConfigError("[settings] cloud_backup needs a cloud provider ([settings] cloud) to back up.")
        backup = providers[backup_name]
    check_backup(cloud, backup, backup_mode, "[settings] backup_mode")

    return Settings(
        active=providers[active_name],
        fallback=fallback,
        providers=providers,
        allow_paid=allow_paid,
        memory=_parse_memory(data.get("memory", {}), providers, fallback),
        web=_parse_web(data.get("web", {}), env),
        cloud=cloud,
        backup=backup,
        backup_mode=backup_mode,
    )


# "off": configured, never used. "manual" (private app only, G0.4b): the person chooses the backup for one message
# and approves that message each time; nothing ever switches to it on its own. Automatic fallback ("auto") does not
# exist: it would need the G0.6 benchmark and your decision.
BACKUP_MODES = {"off", "manual"}
HOSTED_BACKUP_MODES = {"off"}  # the hosted app has no cloud gateway, so nothing to choose the backup from


def check_backup(primary: ProviderConfig | None, backup: ProviderConfig | None, mode: object, setting: str,
                 modes: set[str] = frozenset(BACKUP_MODES)) -> None:
    """A backup model goes to the same company through the same key as the model it backs up, so choosing it never
    sends anything to someone new. modes: what this app accepts (the hosted app: "off" only)."""
    if mode not in modes:
        allowed = " or ".join(f'"{m}"' for m in sorted(modes, key=["off", "manual"].index))
        raise ConfigError(f"{setting} must be {allowed}: there is no automatic fallback, and the backup can only be "
                          "chosen by you for one message at a time" +
                          (" (in the private app)." if modes == HOSTED_BACKUP_MODES else "."))
    if mode == "manual" and backup is None:
        raise ConfigError(f'{setting} = "manual" needs a backup model ([settings] cloud_backup).')
    if backup is None:
        return
    name = backup.name
    if primary is None:
        raise ConfigError(f"Backup provider '{name}' has no model to back up.")
    if backup.is_local or backup.cost != "free":
        raise ConfigError(f"Backup provider '{name}' must be remote and free.")
    if backup.model == primary.model and backup.kind == primary.kind:
        raise ConfigError(f"Backup provider '{name}' must be a different model from '{primary.name}'.")
    if backup.kind != primary.kind or backup.api_key_env != primary.api_key_env:
        raise ConfigError(f"Backup provider '{name}' must use the same provider and key as '{primary.name}' "
                          f"(kind '{primary.kind}', api_key_env '{primary.api_key_env}'), so it sends nothing to "
                          "anyone new.")
