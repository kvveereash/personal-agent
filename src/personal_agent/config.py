"""Load and validate model provider settings.

Agent code asks this module for the active ProviderConfig and never reads
provider details itself, so switching providers is a config change only.
"""

from __future__ import annotations

import os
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

    @property
    def litellm_model(self) -> str:
        return f"{self.kind}/{self.model}"

    @property
    def is_local(self) -> bool:
        return self.hosting == "local"

    def label(self) -> str:
        where = "LOCAL" if self.is_local else "REMOTE"
        return f"{self.name} ({where}, {self.cost}) -> {self.litellm_model}"


@dataclass(frozen=True)
class Settings:
    active: ProviderConfig
    fallback: ProviderConfig | None
    providers: dict[str, ProviderConfig]
    allow_paid: bool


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
    if not 0 < provider.timeout_s <= MAX_TIMEOUT_S:
        raise ConfigError(f"Provider '{name}': timeout_s must be between 0 and {MAX_TIMEOUT_S}.")
    if not 0 <= provider.max_retries <= MAX_RETRIES_CAP:
        raise ConfigError(f"Provider '{name}': max_retries must be between 0 and {MAX_RETRIES_CAP}.")
    if provider.reasoning_effort not in REASONING_EFFORTS:
        raise ConfigError(f"Provider '{name}': reasoning_effort must be one of {sorted(e for e in REASONING_EFFORTS if e)}.")
    return provider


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

    return Settings(active=providers[active_name], fallback=fallback, providers=providers, allow_paid=allow_paid)
