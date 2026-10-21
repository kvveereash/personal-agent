"""Health check that costs nothing: reads config and probes the local Ollama server only."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from importlib import metadata

from personal_agent.config import ProviderConfig, Settings, key_status


def ollama_models(base_url: str, timeout_s: float = 2.0) -> list[str] | None:
    """Names of pulled models, or None if the server is not reachable."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_s) as resp:
            data = json.load(resp)
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    return [m.get("name", "") for m in data.get("models", [])]


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def _provider_line(provider: ProviderConfig, env: Mapping[str, str] | None) -> str:
    if provider.is_local:
        models = ollama_models(provider.base_url)
        if models is None:
            status = "Ollama not reachable"
        elif provider.model in models:
            status = "ready"
        else:
            status = f"model not pulled (run: ollama pull {provider.model})"
    else:
        status = f"key {key_status(provider, env)}"
    return f"  {provider.label()}  [{status}]"


def report(settings: Settings, env: Mapping[str, str] | None = None) -> str:
    lines = [
        f"Python   {sys.version.split()[0]}",
        f"crewai   {_package_version('crewai')}",
        f"litellm  {_package_version('litellm')}",
        "",
        f"Active provider:   {settings.active.label()}",
        f"Local fallback:    {settings.fallback.label() if settings.fallback else 'none'}",
        f"Paid providers:    {'ALLOWED' if settings.allow_paid else 'blocked'}",
        "",
        "Providers:",
    ]
    lines += [_provider_line(p, env) for p in settings.providers.values()]
    return "\n".join(lines)
