"""Health check that costs nothing: reads config and probes the local Ollama server only.

The report separates what the local assistant needs (Ollama and the chat model) from what one
feature needs (the embedding model, for semantic memory search) and from optional web research
(the contact Wikipedia asks for). Keys and the contact are reported as set or missing, never shown.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import metadata

from personal_agent.config import CONTACT_ENV, ProviderConfig, Settings, WebSettings, key_status
from personal_agent.semantic import model_is_installed

Models = Callable[[str], "list[str] | None"]  # base_url -> pulled model names, or None if unreachable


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


def _provider_line(provider: ProviderConfig, env: Mapping[str, str] | None, models_at: Models) -> str:
    if provider.is_local:
        models = models_at(provider.base_url)
        if models is None:
            status = "Ollama not reachable"
        elif model_is_installed(provider.model, models):
            status = "ready"
        else:
            status = f"model not pulled (run: ollama pull {provider.model})"
    else:
        status = f"key {key_status(provider, env)}"
    return f"  {provider.label()}  [{status}]"


def _local_section(chat: ProviderConfig | None, models_at: Models, problems: list[str]) -> list[str]:
    lines = ["Local assistant (required):"]
    if chat is None or not chat.is_local:
        problems.append("no local chat model is configured")
        return lines + ["  No local chat model is configured (set fallback in config/providers.toml)."]
    models = models_at(chat.base_url)
    if models is None:
        problems.append(f"Ollama is not reachable at {chat.base_url}")
        return lines + [f"  Ollama at {chat.base_url}: NOT REACHABLE - start the Ollama app or run: ollama serve",
                        "  -> NOT ready: the local assistant cannot answer until Ollama is running."]
    lines.append(f"  Ollama at {chat.base_url}: reachable")
    if not model_is_installed(chat.model, models):
        problems.append(f"chat model {chat.model} is not pulled")
        return lines + [f"  Chat model {chat.model}: not pulled - run: ollama pull {chat.model}",
                        "  -> NOT ready: the local assistant needs this model."]
    return lines + [f"  Chat model {chat.model}: ready",
                    "  -> ready: chat, to-dos and notes work."]


def _memory_section(settings: Settings, models_at: Models, problems: list[str]) -> list[str]:
    mem = settings.memory
    lines = ["Memory search (required):"]
    if mem.engine != "crewai":
        return lines + [f'  Semantic search not used ([memory] engine = "{mem.engine}"): keyword search only.']
    local = settings.providers.get(mem.local_provider)
    models = models_at(local.base_url) if local is not None else None
    if models is None:  # already reported as a problem above
        return lines + [f"  Embedding model {mem.embedding_model}: unknown (Ollama not reachable)."]
    if model_is_installed(mem.embedding_model, models):
        return lines + [f"  Embedding model {mem.embedding_model}: ready (semantic search on)"]
    problems.append(f"embedding model {mem.embedding_model} is not pulled")
    return lines + [f"  Embedding model {mem.embedding_model}: not pulled - run: ollama pull {mem.embedding_model}",
                    "  Until then memory works with keyword search only."]


def _web_section(web: WebSettings, warnings: list[str]) -> list[str]:
    lines = ["Web research (optional):"]
    if not web.enabled:
        return lines + ["  Off ([web] enabled = false). Nothing else is affected."]
    if web.provider != "wikipedia":
        return lines + [f"  Search ({web.provider}): ready - no contact details needed."]
    if web.contact:  # the value itself is never shown
        where = {"environment": f"from {CONTACT_ENV}", "config": "from [web] contact in providers.toml"}
        return lines + [f"  Search (wikipedia): ready - contact set ({where.get(web.contact_source, 'set')})"]
    warnings.append(f"web search is off until {CONTACT_ENV} is set")
    return lines + [
        f"  Search (wikipedia): OFF - contact details missing. Set {CONTACT_ENV} to an email or URL",
        "  (in .env, or for your Windows user with setx), or contact under [web] in config/providers.toml.",
        "  Without it only web search is off: reading a page you name still works, and chat, to-dos,",
        "  notes and memory are not affected.",
    ]


@dataclass
class Diagnosis:
    text: str
    problems: list[str] = field(default_factory=list)  # required local components that are not ready
    warnings: list[str] = field(default_factory=list)  # optional features that are off

    @property
    def exit_code(self) -> int:
        """0: the local assistant is ready (warnings allowed). 1: something required is missing."""
        return 1 if self.problems else 0


def _backup_line(settings: Settings) -> str:
    if settings.backup is None:
        return "none"
    if settings.backup_mode == "manual":
        return (f"{settings.backup.label()}, mode manual (only a message you choose for it and approve; never "
                "automatic)")
    return f"{settings.backup.label()}, mode {settings.backup_mode} (never sent a request)"


def diagnose(settings: Settings, env: Mapping[str, str] | None = None) -> Diagnosis:
    cache: dict[str, list[str] | None] = {}

    def models_at(base_url: str) -> list[str] | None:  # one request per Ollama server
        if base_url not in cache:
            cache[base_url] = ollama_models(base_url)
        return cache[base_url]

    chat = settings.active if settings.active.is_local else settings.fallback
    problems: list[str] = []
    warnings: list[str] = []
    lines = [
        f"Python   {sys.version.split()[0]}",
        f"crewai   {_package_version('crewai')}",
        f"litellm  {_package_version('litellm')}",
        "",
        f"Active provider:   {settings.active.label()}",
        f"Local fallback:    {settings.fallback.label() if settings.fallback else 'none'}",
        f"Backup model:      {_backup_line(settings)}",
        f"Paid providers:    {'ALLOWED' if settings.allow_paid else 'blocked'}",
        "",
        "Providers:",
    ]
    lines += [_provider_line(p, env, models_at) for p in settings.providers.values()]
    for section in (_local_section(chat, models_at, problems), _memory_section(settings, models_at, problems),
                    _web_section(settings.web, warnings)):
        lines += [""] + section
    if problems:
        result = f"Result: NOT ready (exit code 1): {'; '.join(problems)}."
    else:
        result = "Result: ready (exit code 0)."
    if warnings:
        result += f" Warning: {'; '.join(warnings)}."
    lines += ["", result]
    return Diagnosis("\n".join(lines), problems, warnings)


def report(settings: Settings, env: Mapping[str, str] | None = None) -> str:
    return diagnose(settings, env).text
