"""The default local Ollama endpoint is the IPv4 loopback address, not the name "localhost". Offline.

On Windows "localhost" resolves to ::1 first while Ollama listens on 127.0.0.1 only, so every
connection waited ~2.0 s for the refused IPv6 attempt before falling back (measured 2026-10-28: GET
/api/tags median 2.079 s via localhost against 0.029 s via 127.0.0.1). One setting, base_url under
[providers.ollama-local], serves the chat, the embeddings, the keep-alive request and the health check.
"""

import ipaddress
from pathlib import Path
from urllib.parse import urlsplit

from personal_agent.chat import default_index_factory
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.llm import connection_kwargs

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]


def host(url: str) -> str:
    return urlsplit(url).hostname or ""


def test_the_default_local_provider_uses_the_ipv4_loopback_address():
    assert LOCAL.base_url == "http://127.0.0.1:11434"


def test_every_local_provider_in_the_default_config_is_a_loopback_ip_not_a_name():
    local = [p for p in SETTINGS.providers.values() if p.is_local]
    assert local
    for provider in local:
        address = ipaddress.ip_address(host(provider.base_url))  # a name such as "localhost" raises ValueError
        assert address.is_loopback, provider.name


def test_the_chat_memory_and_fallback_all_use_that_endpoint():
    assert SETTINGS.active is LOCAL and SETTINGS.fallback is LOCAL
    assert SETTINGS.providers[SETTINGS.memory.local_provider] is LOCAL
    assert connection_kwargs(LOCAL)["base_url"] == "http://127.0.0.1:11434"


def test_the_memory_index_embeds_through_the_same_endpoint(tmp_path):
    index = default_index_factory(tmp_path, LOCAL, SETTINGS.memory)
    assert index.base_url == "http://127.0.0.1:11434"
    assert index._embedder.base_url == "http://127.0.0.1:11434"


def test_remote_providers_are_unchanged():
    for provider in SETTINGS.providers.values():
        if not provider.is_local and provider.base_url:
            assert urlsplit(provider.base_url).scheme == "https", provider.name
            assert host(provider.base_url) not in ("localhost", "127.0.0.1", "::1"), provider.name
    assert SETTINGS.providers["openrouter"].base_url == "https://openrouter.ai/api/v1"


def test_a_custom_config_keeps_its_own_local_address(tmp_path: Path):
    # Only the shipped default changed: a config that names localhost (or another port) still loads as written.
    path = tmp_path / "providers.toml"
    path.write_text('[settings]\nactive = "mine"\n\n[providers.mine]\nkind = "ollama"\nmodel = "tiny"\n'
                    'hosting = "local"\ncost = "free"\nbase_url = "http://localhost:11500"\n', encoding="utf-8")
    assert load_settings(path, env={}).active.base_url == "http://localhost:11500"
