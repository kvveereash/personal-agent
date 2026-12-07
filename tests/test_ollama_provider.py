"""The demo on a local Ollama model (PA_MODEL_PROVIDER = ollama; demo/config.ollama_provider). Offline; the model is a
fake in place of litellm.completion. Checked: the settings fail closed and only this computer or the compose service is
reachable; no Groq key or paid service is needed; the model is marked remote, never local, so every limit applies; the
agent's tool calls work and every model call is counted (person, pool, provider "ollama", per-minute window); limits
refuse with nothing sent; reasoning never reaches the page; the words say where messages are processed."""

from __future__ import annotations

import pytest
from test_api_w3 import no_outgoing_http  # noqa: F401
from test_api_w4 import groq_stream, groq_text, model, tool_calls  # noqa: F401
from test_guest_mode import OWN, environment, google, guests_of, make, rows, send, start  # noqa: F401

from personal_agent.api.config import ApiConfigError, load_config
from personal_agent.demo.config import DEMO_KEY_ENV, DemoConfigError, demo_provider, load_limits
from personal_agent.demo.session import DemoChatSession

OLLAMA = {"PA_MODEL_PROVIDER": "ollama", "PA_OLLAMA_BASE_URL": "http://127.0.0.1:11434",
          "PA_OLLAMA_MODEL": "qwen3.5:2b", "PA_DEMO_TOKENS_PER_MINUTE": "16000", "PA_GUEST_TOKENS_PER_MINUTE": "8000"}
ADD = ("add_todo", '{"title": "call the bank"}')
ASK = "Put 'call the bank' on my to-do list when you get a moment."  # not an everyday command: the agent's


@pytest.mark.parametrize("change,needle", [
    ({"PA_MODEL_PROVIDER": "openai"}, "groq or ollama"),
    ({"PA_OLLAMA_BASE_URL": ""}, "PA_OLLAMA_BASE_URL"),
    ({"PA_OLLAMA_BASE_URL": "https://ollama:11434"}, "PA_OLLAMA_BASE_URL"),
    ({"PA_OLLAMA_BASE_URL": "http://api.example.com:11434"}, "PA_OLLAMA_BASE_URL"),
    ({"PA_OLLAMA_BASE_URL": "http://10.0.0.8:11434"}, "PA_OLLAMA_BASE_URL"),
    ({"PA_OLLAMA_BASE_URL": "http://host.docker.internal:11434"}, "PA_OLLAMA_BASE_URL"),
    ({"PA_OLLAMA_BASE_URL": "http://u:p@ollama:11434"}, "PA_OLLAMA_BASE_URL"),
    ({"PA_OLLAMA_BASE_URL": "http://ollama:11434/api"}, "PA_OLLAMA_BASE_URL"),
    ({"PA_OLLAMA_BASE_URL": "http://ollama"}, "PA_OLLAMA_BASE_URL"),
    ({"PA_OLLAMA_MODEL": ""}, "PA_OLLAMA_MODEL"),
    ({"PA_OLLAMA_MODEL": "qwen3.5"}, "PA_OLLAMA_MODEL"),
    ({"PA_OLLAMA_MODEL": "gpt-oss:120b-cloud"}, "cloud model"),
    ({"PA_OLLAMA_MODEL": "glm-4.6:cloud"}, "cloud model"),
    ({"PA_DEMO_BACKUP_MODE": "manual"}, "off"),
])
def test_unsafe_ollama_settings_are_refused(tmp_path, change, needle):
    env = {**environment(tmp_path, google=False), **OLLAMA, **change}
    with pytest.raises(ApiConfigError, match=needle):
        load_config(env)


@pytest.mark.parametrize("url", ["http://ollama:11434", "http://127.0.0.1:11434/", "http://localhost:11500"])
def test_the_model_is_marked_remote_so_that_it_is_limited(url):
    provider = demo_provider({**OLLAMA, "PA_OLLAMA_BASE_URL": url})
    assert provider.hosting == "remote" and not provider.is_local and provider.max_retries == 0
    assert provider.api_key_env is None and provider.base_url.endswith("/v1") and provider.reasoning_effort == "none"
    from personal_agent.usage_controls import provider_of

    assert provider_of(provider.litellm_model) == ("ollama", "qwen3.5:2b")
    assert provider_of("openai/gpt-oss-120b")[0] == "openai" and provider_of("openai/ft:gpt-x:org:a:b")[0] == "openai"


def test_no_groq_key_or_paid_service_is_needed_and_the_limits_are_priced_for_it(tmp_path):
    env = {**environment(tmp_path), **OLLAMA}
    env.pop(DEMO_KEY_ENV, None)
    cfg = load_config(env)
    assert cfg.local_model and cfg.model_name == "qwen3.5:2b" and cfg.provider_name == "Ollama"
    assert set(cfg.usage.providers) == {"ollama"} and ("ollama", "qwen3.5:2b") in cfg.usage.prices
    groq = environment(tmp_path)
    groq.pop(DEMO_KEY_ENV, None)
    with pytest.raises(ApiConfigError, match=DEMO_KEY_ENV):
        load_config(groq)


def test_only_a_local_model_may_have_the_wider_window_and_it_keeps_a_whole_owner_turn(tmp_path):
    assert load_limits(OLLAMA).tokens_per_minute == 16000
    with pytest.raises(DemoConfigError, match="7500"):
        load_limits({"PA_DEMO_TOKENS_PER_MINUTE": "16000"})
    with pytest.raises(DemoConfigError, match="16000"):
        load_limits({**OLLAMA, "PA_DEMO_TOKENS_PER_MINUTE": "16001"})
    with pytest.raises(ApiConfigError, match="at least 7500"):  # 16,000 - 8,501 leaves less than an agent turn
        load_config({**environment(tmp_path), **OLLAMA, "PA_GUEST_TOKENS_PER_MINUTE": "8501"})
    assert load_config({**environment(tmp_path), **OLLAMA, "PA_GUEST_TOKENS_PER_MINUTE": "8500"}).guest is not None


def test_the_hosted_app_never_runs_a_model_marked_local(tmp_path):
    from dataclasses import replace

    local = replace(demo_provider(OLLAMA), hosting="local")
    with pytest.raises(ValueError, match="limited"):
        DemoChatSession(tmp_path, lambda q: True, lambda t: None, load_limits({}), None, None, None, provider=local)


def local_world(make, **extra):
    return make(**{**OLLAMA, **extra})


def test_a_tool_turn_runs_and_every_model_call_is_counted(make):
    cfg, app, fake = local_world(make)
    guest = start(app)
    assert len(guests_of(cfg)) == 1
    fake.script[:] = [tool_calls(ADD), groq_text('Added "call the bank" to your list.')]
    status, done = send(guest, ASK)
    assert status == 200 and done["kind"] == "answer", done
    assert "call the bank" in [t["title"] for t in guest.get("/api/todos").json()["todos"]]
    assert [c["model"] for c in fake.sent] == ["openai/qwen3.5:2b"] * 2
    assert all((c.get("api_base") or c.get("base_url")) == "http://127.0.0.1:11434/v1" and c["api_key"] == "ollama"
               and c["extra_body"] == {"reasoning_effort": "none"} for c in fake.sent)
    totals = dict((scope, requests) for scope, requests in
                  rows(cfg, "SELECT scope, requests FROM pa_usage_totals WHERE scope IN ('user','provider','pool')"))
    assert totals == {"user": 2, "provider": 2, "pool": 2}
    assert rows(cfg, "SELECT key FROM pa_usage_totals WHERE scope = 'provider'") == [("ollama",)]
    usage = guest.get("/api/usage").json()
    assert usage["today"]["requests"] == 2 and "Ollama" in usage["provider"]
    assert rows(cfg, "SELECT COUNT(*) FROM pa_token_state") == [(1,)]  # the per-minute window counted them too


def test_limits_refuse_with_nothing_sent_and_the_owner_is_still_answered(make):
    cfg, app, fake = local_world(make, PA_GUEST_DAILY_MODEL_REQUESTS="1")
    guest, alice = start(app), google(app, cfg)
    assert send(guest, "hello there")[1]["kind"] == "answer"
    status, done = send(guest, "hello again")
    assert done["kind"] == "error" and "daily limit" in done["text"] and len(fake.sent) == 1
    object.__setattr__(cfg.guest.policy.pool, "daily_requests", 1)  # the guests together have used their share
    other = start(app)
    assert "the demo's requests" in send(other, "hello")[1]["text"] and len(fake.sent) == 1
    assert send(alice, "hello there")[1]["kind"] == "answer" and len(fake.sent) == 2


@pytest.mark.parametrize("route", ["chat", "tool"])
def test_reasoning_never_reaches_the_page_or_the_history(make, route):
    cfg, app, fake = local_world(make)
    guest = start(app)
    leaked = "secret draft </think> The answer."
    if route == "chat":
        fake.script[:] = [groq_stream(["secret draft ", "</thi", "nk> ", "The answer."])]
        message = "tell me something short"
    else:
        fake.script[:] = [tool_calls(ADD), groq_text(leaked)]
        message = ASK
    r = guest.post("/api/chat/messages", json={"text": message}, headers=OWN)
    # nothing of the draft in any event: not even shown for a moment
    assert r.status_code == 200 and "</think>" not in r.text and "</thi" not in r.text and "secret" not in r.text
    done = r.text.strip().split("event: done")[-1]
    # the tool turn's reply is written from what was saved (verified_reply.py), the chat's is the model's answer
    expected = "The answer." if route == "chat" else 'added the to-do \\"call the bank\\"'
    assert expected in done, done
    history = str(guest.get("/api/chat/history").json()) + str(guest.get("/api/chat").json())
    assert "think" not in history and "secret draft" not in history


@pytest.mark.parametrize("message,claim,hint", [
    ("tick the milk off when you can", "I've ticked it off for you!", '"complete #3"'),
    ("jot that down", "Done, I've written that down.", '"add call the bank to my to-dos"'),
])
def test_a_claim_on_the_route_without_tools_never_reaches_the_page(make, message, claim, hint):
    cfg, app, fake = local_world(make)
    guest = start(app)
    fake.script[:] = [groq_stream([claim[:5], claim[5:]])]
    r = guest.post("/api/chat/messages", json={"text": message}, headers=OWN)
    assert r.status_code == 200 and len(fake.sent) == 1 and not fake.sent[0].get("tools")  # the no-tools route
    assert claim not in r.text and claim[:12] not in r.text and "event: delta" not in r.text
    done = r.text.strip().split("event: done")[-1]
    assert "Nothing was changed" in done and hint.replace('"', '\\"') in done, done
    assert claim not in str(guest.get("/api/chat/history").json())


def test_a_local_models_answer_is_shown_only_once_checked(make):
    cfg, app, fake = local_world(make)
    guest = start(app)
    fake.script[:] = [groq_stream(["Two short ", "tips: rest, walk."])]
    r = guest.post("/api/chat/messages", json={"text": "tell me something short"}, headers=OWN)
    assert r.status_code == 200 and "event: delta" not in r.text and "event: replace" not in r.text
    assert "Two short tips: rest, walk." in r.text.split("event: done")[-1]


def test_the_words_say_where_messages_are_processed(make):
    cfg, app, _model = local_world(make)
    guest = start(app)
    account = guest.get("/api/account").json()
    assert account["local_model"] is True and "own computer" in account["where"] and account["model"] == "qwen3.5:2b"
    help_text = send(guest, "help")[1]["text"]
    assert "qwen3.5:2b on this demo's own computer" in help_text and "cloud" not in help_text and "Groq" not in help_text
    personal = send(guest, "my card number is 4111 1111 1111 1111")[1]["text"]
    assert personal.startswith("Not sent") and "Groq" not in personal and "cloud" not in personal
