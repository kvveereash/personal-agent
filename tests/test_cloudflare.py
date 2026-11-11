"""Cloudflare Workers AI: an optional cloud-mode provider, selected explicitly and reached only through the privacy
gateway (docs/cloudflare-workers-ai.md). Offline: the real LiteLLM -> OpenAI SDK path runs, but every HTTP request
goes to an httpx.MockTransport that records it (the suite blocks sockets anyway). The workspace is pytest's tmp,
seeded with synthetic "private" data only; the token and account ID are fakes."""
import dataclasses
import json

import httpx
import litellm
import pytest
from memfakes import FakeIndex
from test_cloud_gateway import GENERIC, PRIVATE, SECRET_WORDS, LocalModel

import personal_agent.__main__ as entry
import personal_agent.chat as chat
from personal_agent import config
from personal_agent.cloud_gateway import CLOUD_SYSTEM_PROMPT, NOT_APPROVED_REPLY
from personal_agent.config import (
    CLOUDFLARE_MODELS,
    DEFAULT_CONFIG_PATH,
    ConfigError,
    ProviderConfig,
    cloudflare_base_url,
    key_status,
    load_settings,
    missing_credentials,
    model_display_name,
)
from personal_agent.failures import FailureKind, classify
from personal_agent.llm import ProviderUnavailable, build_crewai_llm, connection_kwargs, single_request, stream_reply

TOKEN = "cf_FAKE_TOKEN_0123456789abcdefFAKE"
ACCOUNT = "0123456789abcdef0123456789abcdef"
CF_ENV = {"CLOUDFLARE_API_TOKEN": TOKEN, "CLOUDFLARE_ACCOUNT_ID": ACCOUNT}
QWEN, OSS = "@cf/qwen/qwen3.8-27b", "@cf/openai/gpt-oss-120b"
ENDPOINT = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/v1/chat/completions"


def settings(**env):
    return load_settings(DEFAULT_CONFIG_PATH, env={**CF_ENV, **env})


def cf_provider(**changes) -> ProviderConfig:
    return dataclasses.replace(settings().providers["cloudflare"], **changes)


def completion_body(text="Vector databases store embeddings and find similar items quickly.", model=QWEN, **extra):
    return {"id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 41, "completion_tokens": 17, "total_tokens": 58}, **extra}


@pytest.fixture
def http(monkeypatch):
    """Every request LiteLLM makes goes here. http.responses: what to answer, in order (an httpx.Response, a dict
    for a 200 JSON body, or an exception to raise); http.requests: what was sent."""
    requests, responses = [], []

    def handler(request: httpx.Request):
        requests.append(request)
        step = responses.pop(0) if responses else completion_body()
        if isinstance(step, BaseException):
            raise step
        return step if isinstance(step, httpx.Response) else httpx.Response(200, json=step)

    litellm.in_memory_llm_clients_cache.flush_cache()  # no client from another test, with another transport
    monkeypatch.setattr(litellm, "client_session", httpx.Client(transport=httpx.MockTransport(handler)))
    yield type("Http", (), {"requests": requests, "responses": responses})
    litellm.in_memory_llm_clients_cache.flush_cache()


def body(request: httpx.Request) -> dict:
    return json.loads(request.content)


# --- 1. configuration: optional, explicit, and never the default ---

def test_the_defaults_are_unchanged():
    s = load_settings(DEFAULT_CONFIG_PATH, env={})
    assert s.active.name == "ollama-local" and s.active.is_local
    assert s.cloud.name == "groq" and s.backup.name == "groq-backup" and s.backup_mode == "manual"
    assert s.fallback.name == "ollama-local" and s.allow_paid is False
    cf = s.providers["cloudflare"]
    assert (cf.kind, cf.model, cf.hosting, cf.max_retries) == ("cloudflare", QWEN, "remote", 0)
    assert (cf.api_key_env, cf.account_id_env, cf.base_url) == ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", None)


def test_cloudflare_uses_the_openai_compatible_endpoint_of_the_account():
    cf = cf_provider()
    assert cf.litellm_model == f"openai/{QWEN}" and cf.gateway_only
    kwargs = connection_kwargs(cf, CF_ENV)
    assert kwargs["base_url"] == f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/v1"
    assert kwargs["api_key"] == TOKEN and kwargs["reasoning_effort"] == "low"
    assert not any(p.gateway_only for p in settings().providers.values() if p.kind != "cloudflare")


@pytest.mark.parametrize("env,missing", [
    ({}, ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"]),
    ({"CLOUDFLARE_API_TOKEN": TOKEN}, ["CLOUDFLARE_ACCOUNT_ID"]),
    ({"CLOUDFLARE_ACCOUNT_ID": ACCOUNT}, ["CLOUDFLARE_API_TOKEN"]),
    ({"CLOUDFLARE_ACCOUNT_ID": "   ", "CLOUDFLARE_API_TOKEN": TOKEN}, ["CLOUDFLARE_ACCOUNT_ID"]),
])
def test_missing_credentials_are_named_never_shown(env, missing):
    cf = cf_provider()
    assert missing_credentials(cf, env) == missing
    status = key_status(cf, env)
    assert status == f"MISSING ({', '.join(missing)})" and TOKEN not in status and ACCOUNT not in status
    with pytest.raises(ConfigError) as err:
        connection_kwargs(cf, env)
    assert any(m in str(err.value) for m in missing) and TOKEN not in str(err.value) and ACCOUNT not in str(err.value)
    assert key_status(cf, CF_ENV) == "set" and missing_credentials(cf, CF_ENV) == []


@pytest.mark.parametrize("account", ["../../other", "abc/def", "abc?x=1", "abc def", "a" * 65, "abc#frag"])
def test_the_account_id_can_only_be_a_path_segment(account):
    with pytest.raises(ConfigError, match="letters and digits only") as err:
        cloudflare_base_url(cf_provider(), {"CLOUDFLARE_ACCOUNT_ID": account})
    assert account not in str(err.value)


def test_cloudflare_model_chooses_one_of_the_verified_models_only():
    assert settings(CLOUDFLARE_MODEL=OSS).providers["cloudflare"].model == OSS
    assert settings(CLOUDFLARE_MODEL="").providers["cloudflare"].model == QWEN
    s = settings(CLOUDFLARE_MODEL=OSS)
    assert s.providers["groq"].model == "qwen/qwen3.8-27b" and s.providers["groq-backup"].model == "openai/gpt-oss-120b"
    for bad in ("@cf/meta/llama-3.2-1b-instruct", "qwen/qwen3.8-27b", "@cf/qwen/qwen3.8-27b-typo"):
        with pytest.raises(ConfigError, match="CLOUDFLARE_MODEL must be one of"):
            settings(CLOUDFLARE_MODEL=bad)
    assert set(CLOUDFLARE_MODELS) == {QWEN, OSS}
    assert model_display_name(QWEN) == "Qwen 3.8 27B (Cloudflare)" and model_display_name("qwen/qwen3.8-27b") == "Qwen 3.8 27B"


def _toml(tmp_path, provider_lines: str, settings_lines: str = 'active = "local"') -> object:
    path = tmp_path / "providers.toml"
    path.write_text(f"""[settings]
{settings_lines}
[providers.local]
kind = "ollama"
model = "qwen3.5:2b"
hosting = "local"
cost = "free"
base_url = "http://127.0.0.1:11434"
[providers.cf]
{provider_lines}
""", encoding="utf-8")
    return path


CF_LINES = ('kind = "cloudflare"\nmodel = "@cf/qwen/qwen3.8-27b"\nhosting = "remote"\ncost = "free"\n'
            'api_key_env = "CLOUDFLARE_API_TOKEN"\naccount_id_env = "CLOUDFLARE_ACCOUNT_ID"\n')


@pytest.mark.parametrize("change,error", [
    ('model = "@cf/meta/llama-3.2-1b-instruct"', "model must be one of"),
    ('base_url = "https://example.invalid/v1"', "leave base_url out"),
    ("max_retries = 1", "max_retries must be 0"),
    ('hosting = "local"\nbase_url = "http://127.0.0.1:1"', "Cloudflare Workers AI is remote"),
])
def test_unsafe_cloudflare_settings_are_refused(tmp_path, change, error):
    key = change.split(" = ")[0]
    lines = "\n".join(line for line in CF_LINES.splitlines() if not line.startswith(key)) + "\n" + change
    with pytest.raises(ConfigError, match=error):
        load_settings(_toml(tmp_path, lines), env={})


def test_cloudflare_needs_both_variables_and_account_id_env_is_cloudflare_only(tmp_path):
    with pytest.raises(ConfigError, match="needs api_key_env and account_id_env"):
        load_settings(_toml(tmp_path, CF_LINES.replace('account_id_env = "CLOUDFLARE_ACCOUNT_ID"\n', "")), env={})
    groq = 'kind = "groq"\nmodel = "qwen/qwen3.8-27b"\nhosting = "remote"\ncost = "free"\napi_key_env = "G"\n'
    with pytest.raises(ConfigError, match="account_id_env is only for Cloudflare"):
        load_settings(_toml(tmp_path, groq + 'account_id_env = "X"\n'), env={})


# --- 2. explicit selection, gateway only, no fallback ---

def test_cloudflare_is_never_the_chat_model(tmp_path):
    with pytest.raises(ConfigError, match="used only through cloud mode"):
        settings(AGENT_PROVIDER="cloudflare")
    with pytest.raises(ConfigError, match="used only through cloud mode"):
        load_settings(_toml(tmp_path, CF_LINES, 'active = "cf"'), env={})


def test_cloud_mode_uses_cloudflare_only_when_selected():
    assert settings().cloud.name == "groq"  # credentials alone select nothing
    s = settings(AGENT_CLOUD_PROVIDER="cloudflare")
    assert s.cloud.name == "cloudflare" and s.active.name == "ollama-local"
    # Groq's GPT-OSS backup would send to another company than the one chosen: no backup behind Cloudflare
    assert s.backup is None and s.backup_mode == "off"
    with pytest.raises(ConfigError, match="not defined"):
        settings(AGENT_CLOUD_PROVIDER="cloudflare-typo")
    with pytest.raises(ConfigError, match="must be a remote provider"):
        settings(AGENT_CLOUD_PROVIDER="ollama-local")
    s = settings(AGENT_CLOUD_PROVIDER="groq")  # choosing the usual cloud keeps its backup
    assert s.cloud.name == "groq" and s.backup.name == "groq-backup" and s.backup_mode == "manual"


def test_cloudflare_cannot_back_up_groq(tmp_path):
    lines = 'active = "local"\ncloud = "g"\ncloud_backup = "cf"\nbackup_mode = "manual"'
    path = _toml(tmp_path, CF_LINES, lines)
    path.write_text(path.read_text(encoding="utf-8") + '[providers.g]\nkind = "groq"\nmodel = "qwen/qwen3.8-27b"\n'
                    'hosting = "remote"\ncost = "free"\napi_key_env = "GROQ_API_KEY"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="must use the same provider and key"):
        load_settings(path, env={})


def test_no_agent_or_chat_stream_ever_uses_cloudflare(http):
    with pytest.raises(ConfigError, match="never as an agent's model"):
        build_crewai_llm(cf_provider(), CF_ENV)
    with pytest.raises(ConfigError, match="never for the chat stream"):
        stream_reply(cf_provider(), [{"role": "user", "content": "hi"}], 10, env=CF_ENV)
    assert not http.requests


@pytest.mark.parametrize("command", ["chat", "eval"])
def test_the_command_line_refuses_cloudflare_as_chat_or_eval_model(command, monkeypatch, capsys, http):
    monkeypatch.setattr(entry, "load_dotenv", lambda *a, **k: None)
    for name, value in CF_ENV.items():
        monkeypatch.setenv(name, value)
    assert entry.main([command, "--provider", "cloudflare"]) == 2
    err = capsys.readouterr().err
    assert "only through cloud mode" in err and "AGENT_CLOUD_PROVIDER=cloudflare" in err
    assert TOKEN not in err and ACCOUNT not in err and not http.requests


# --- 3. the request and its parsing (LiteLLM's real OpenAI-compatible path) ---

def test_one_request_with_exactly_these_messages(http):
    messages = [{"role": "system", "content": CLOUD_SYSTEM_PROMPT}, {"role": "user", "content": GENERIC}]
    result = single_request(cf_provider(), messages, 600, CF_ENV)
    assert result.text.startswith("Vector databases") and (result.prompt_tokens, result.completion_tokens) == (41, 17)
    [request] = http.requests
    assert str(request.url) == ENDPOINT and request.method == "POST"
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    sent = body(request)
    assert sent["model"] == QWEN and sent["messages"] == messages and sent["max_tokens"] == 600
    assert not {"tools", "tool_choice", "functions", "user", "metadata", "stream"} & set(sent)
    assert set(sent) <= {"model", "messages", "max_tokens", "reasoning_effort"}


def test_the_gpt_oss_model_is_sent_as_chosen(http):
    single_request(settings(CLOUDFLARE_MODEL=OSS).providers["cloudflare"], [{"role": "user", "content": "hi"}], 50,
                   CF_ENV)
    assert body(http.requests[0])["model"] == OSS


def test_usage_may_be_missing(http):
    reply = completion_body()
    del reply["usage"]
    http.responses.append(reply)
    result = single_request(cf_provider(), [{"role": "user", "content": "hi"}], 50, CF_ENV)
    assert result.text and result.prompt_tokens in (None, 0)


ERRORS = [
    (httpx.Response(401, json={"errors": [{"code": 10000, "message": "Authentication error"}], "success": False}),
     FailureKind.AUTH, "the API key was rejected. Check CLOUDFLARE_API_TOKEN"),
    (httpx.Response(403, json={"errors": [{"message": "forbidden"}]}), FailureKind.AUTH, "the API key was rejected"),
    (httpx.Response(404, json={"errors": [{"message": "No such model"}]}), FailureKind.MODEL_GONE, "was not found"),
    (httpx.Response(429, json={"errors": [{"message": "Too many requests"}]}), FailureKind.RATE_MINUTE, "rate limit"),
    (httpx.Response(500, json={"errors": [{"message": "Internal error"}]}), FailureKind.SERVER, "service had an error"),
    (httpx.Response(503, text="upstream unavailable"), FailureKind.SERVER, "service had an error"),
    (httpx.ReadTimeout("read timed out"), FailureKind.TIMEOUT, "no answer within 60s"),
    # LiteLLM 1.106.1 reports a refused connection as its InternalServerError (status 500): failures.py classifies
    # it as a server error, as for every provider. Either way it is one try, reported, never retried elsewhere.
    (httpx.ConnectError("connection refused"), FailureKind.SERVER, "service had an error"),
]


@pytest.mark.parametrize("step,kind,says", ERRORS)
def test_failures_are_classified_once_never_retried_and_hold_no_secret(http, step, kind, says):
    http.responses.append(step)
    with pytest.raises(ProviderUnavailable) as err:
        single_request(cf_provider(), [{"role": "user", "content": "hi"}], 50, CF_ENV)
    assert says in str(err.value)
    assert classify(err.value.__cause__, cf_provider()).kind is kind
    assert len(http.requests) == 1  # one try, no retry, no other model
    assert TOKEN not in str(err.value)


@pytest.mark.parametrize("reply", [
    httpx.Response(200, text="<html>not json</html>"),
    httpx.Response(200, json={"result": {"response": "native /ai/run shape"}, "success": True}),
    httpx.Response(200, json={"choices": [], "object": "chat.completion"}),
])
def test_a_malformed_response_is_a_reported_failure_or_an_empty_answer(http, reply):
    http.responses.append(reply)
    try:
        result = single_request(cf_provider(), [{"role": "user", "content": "hi"}], 50, CF_ENV)
    except ProviderUnavailable as exc:
        assert TOKEN not in str(exc)
    else:  # LiteLLM may build an empty message from a body it cannot read: then the text is empty, never invented
        assert result.text == ""  # the chat then reports "the model returned an empty answer"
    assert len(http.requests) == 1


# --- 4. the privacy gateway with Cloudflare chosen ---

@pytest.fixture
def cf_cloud(tmp_path, monkeypatch, http):
    """A chat session whose cloud model is Cloudflare (explicitly selected), seeded with synthetic private data."""
    for name, value in CF_ENV.items():
        monkeypatch.setenv(name, value)
    base = load_settings(DEFAULT_CONFIG_PATH, env={**CF_ENV, "AGENT_CLOUD_PROVIDER": "cloudflare"})
    s_settings = dataclasses.replace(base, web=dataclasses.replace(base.web, enabled=False))
    local = s_settings.providers["ollama-local"]
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [local.model])
    LocalModel.calls = []
    asked, answers = [], []

    def read(prompt):
        asked.append(prompt)
        return answers.pop(0) if answers else ""

    s = chat.ChatSession(s_settings, local, chat.make_confirm(read, lambda _t: None), lambda _t: None,
                         assistant_factory=LocalModel, workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    s.keep_warm = lambda provider: False
    s.todos.add(PRIVATE["todo"])
    s.notes.create(PRIVATE["note_name"], PRIVATE["note"])
    assert s.service.remember(PRIVATE["fact"], "personal").fact is not None
    s.reply(PRIVATE["turn"])  # an earlier local turn
    LocalModel.calls = []
    s.http, s.asked, s.answers, s.workspace = http, asked, answers, tmp_path
    yield s
    s.close()


def test_cloudflare_gets_only_the_approved_message_and_the_generic_instruction(cf_cloud):
    cf_cloud.answers[:] = ["yes"]
    reply = cf_cloud.reply(GENERIC, cloud=True)
    assert reply.kind == "answer"
    assert reply.text.endswith(f"(Answered in the cloud by cloudflare, {QWEN}; only this message was sent.)")
    [question] = cf_cloud.asked
    assert f"cloudflare ({QWEN})" in question  # the person approves this provider and this model
    [request] = cf_cloud.http.requests
    sent = body(request)
    assert sent["messages"] == [{"role": "system", "content": CLOUD_SYSTEM_PROMPT},
                                {"role": "user", "content": GENERIC}]
    assert "tools" not in sent and "tool_choice" not in sent
    raw = request.content.decode("utf-8").lower()
    for word in SECRET_WORDS + ["list_todos", "remember_fact", str(cf_cloud.workspace).lower()]:
        assert word.lower() not in raw, word
    assert not LocalModel.calls


@pytest.mark.parametrize("message", ["What is on my to-do list?", "Remember that my PIN is 4321",
                                     "Tell Zubin about the wedding plans", "Email me at someone@example.com"])
def test_private_messages_never_reach_cloudflare(cf_cloud, message):
    cf_cloud.answers[:] = ["yes"]
    reply = cf_cloud.reply(message, cloud=True)
    assert reply.kind == "command" and "Kept on this computer" in reply.text
    assert not cf_cloud.http.requests and not cf_cloud.asked


def test_nothing_is_sent_without_a_yes(cf_cloud):
    cf_cloud.answers[:] = ["no"]
    assert cf_cloud.reply(GENERIC, cloud=True).text == NOT_APPROVED_REPLY
    assert not cf_cloud.http.requests


def test_a_missing_account_id_sends_nothing(cf_cloud, monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID")
    reply = cf_cloud.reply(GENERIC, cloud=True)
    assert reply.kind == "error" and "CLOUDFLARE_ACCOUNT_ID is not set, so nothing was sent to cloudflare" in reply.text
    assert not cf_cloud.http.requests and not cf_cloud.asked


def test_both_missing_are_named(cf_cloud, monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID")
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN")
    reply = cf_cloud.reply(GENERIC, cloud=True)
    assert "CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID are not set" in reply.text and not cf_cloud.http.requests


@pytest.mark.parametrize("step", [httpx.Response(500, json={"errors": [{"message": "boom"}]}),
                                  httpx.ReadTimeout("read timed out"),
                                  httpx.Response(401, json={"errors": [{"message": "bad token"}]})])
def test_a_cloudflare_failure_never_falls_back(cf_cloud, step):
    cf_cloud.answers[:] = ["yes"]
    cf_cloud.http.responses.append(step)
    reply = cf_cloud.reply(GENERIC, cloud=True)
    assert reply.kind == "error" and "It was not answered on this computer instead." in reply.text
    assert "backup" not in reply.text.lower()  # no Groq backup is offered behind Cloudflare
    assert len(cf_cloud.http.requests) == 1 and not LocalModel.calls
    assert TOKEN not in reply.text and ACCOUNT not in reply.text


def test_a_response_without_choices_is_an_empty_answer_never_a_crash(cf_cloud):
    cf_cloud.answers[:] = ["yes"]
    cf_cloud.http.responses.append(httpx.Response(200, json={"choices": [], "object": "chat.completion"}))
    reply = cf_cloud.reply(GENERIC, cloud=True)
    assert reply.kind == "error" and "the model returned an empty answer" in reply.text
    assert len(cf_cloud.http.requests) == 1 and not LocalModel.calls


def test_an_error_quoting_the_account_id_is_redacted(cf_cloud):
    cf_cloud.answers[:] = ["yes"]
    cf_cloud.http.responses.append(httpx.Response(400, json={"error": f"bad request for account {ACCOUNT}"}))
    reply = cf_cloud.reply(GENERIC, cloud=True)
    assert reply.kind == "error" and ACCOUNT not in reply.text and TOKEN not in reply.text
    logs = (cf_cloud.workspace / "logs" / "timings.jsonl").read_text(encoding="utf-8")
    assert ACCOUNT not in logs and TOKEN not in logs and GENERIC not in logs


def test_backup_is_off_behind_cloudflare(cf_cloud):
    reply = cf_cloud.reply(f"/backup {GENERIC}")
    assert reply.kind == "command" and "no backup model" in reply.text.lower()
    assert not cf_cloud.http.requests


def test_cloudflare_answers_get_no_model_recommendation_or_permission(cf_cloud):
    """Cloudflare's model ids have no profile (model_profiles): nothing measured on Groq is assumed for them."""
    from personal_agent.model_profiles import profile_for
    assert profile_for(QWEN) is None and profile_for(OSS) is None
    assert profile_for("qwen/qwen3.8-27b") is not None


def test_the_doctor_reports_cloudflare_without_any_value(monkeypatch):
    from personal_agent.doctor import diagnose
    monkeypatch.setattr("personal_agent.doctor.ollama_models", lambda *_: None)
    text = diagnose(settings(), env=CF_ENV).text
    line = next(line for line in text.splitlines() if "cloudflare" in line)
    assert "[key set]" in line and TOKEN not in text and ACCOUNT not in text
    text = diagnose(settings(), env={}).text
    assert "MISSING (CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID)" in text


# --- 5. the smoke-test script (scripts/cloudflare_smoke.py), offline ---

def _smoke():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cloudflare_smoke", config.PROJECT_ROOT / "scripts" /
                                                  "cloudflare_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clear_cf_env(monkeypatch):
    for name in ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_MODEL", "AGENT_CLOUD_PROVIDER",
                 "AGENT_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


def test_the_smoke_test_sends_nothing_without_credentials(monkeypatch, capsys, http):
    smoke = _smoke()
    monkeypatch.setattr(smoke, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(litellm, "suppress_debug_info", litellm.suppress_debug_info)  # restored after the test
    _clear_cf_env(monkeypatch)
    assert smoke.main([]) == 3
    out = json.loads(capsys.readouterr().out)
    assert out["status"].startswith("skipped") and out["credentials_missing"] == ["CLOUDFLARE_API_TOKEN",
                                                                                 "CLOUDFLARE_ACCOUNT_ID"]
    assert smoke.main(["--dry-run", "--model", "both"]) == 0
    assert json.loads(capsys.readouterr().out)["plan"]["models"] == [QWEN, OSS]
    assert not http.requests
    with pytest.raises(SystemExit):
        smoke.main(["--out", str(config.PROJECT_ROOT / "benchmarks" / "results" / "x.json")])
    with pytest.raises(SystemExit):
        smoke.main(["--max-tokens", "5000"])


def test_the_smoke_test_checks_everything_and_never_executes_the_tool(monkeypatch, capsys, http, tmp_path):
    smoke = _smoke()
    monkeypatch.setattr(smoke, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(litellm, "suppress_debug_info", litellm.suppress_debug_info)  # restored after the test
    _clear_cf_env(monkeypatch)
    for name, value in CF_ENV.items():
        monkeypatch.setenv(name, value)
    raw = []

    def direct(request: httpx.Request):  # the script's own OpenAI-client requests (bad model, tool call)
        raw.append(request)
        sent = body(request)
        if sent["model"] == smoke.MISSING_MODEL:
            return httpx.Response(400, json={"errors": [{"message": "No such model"}]})
        assert sent["tools"] == [smoke.TOOL] and sent["tool_choice"] == "auto"
        return httpx.Response(200, json=completion_body(text=None, model=sent["model"]) | {"choices": [{
            "index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}}]})

    def client(provider, token, timeout):
        import openai
        return openai.OpenAI(base_url=cloudflare_base_url(provider), api_key=token, max_retries=0,
                             http_client=httpx.Client(transport=httpx.MockTransport(direct)))

    monkeypatch.setattr(smoke, "_openai_client", client)
    http.responses[:] = [httpx.Response(401, json={"errors": [{"message": "Authentication error"}]}),
                         completion_body(), httpx.ReadTimeout("read timed out")]
    from personal_agent import cloudflare_ledger as cfl
    ledger = cfl.Ledger(tmp_path / "ledger.jsonl")
    assert smoke.main(["--model", "qwen"], usage_check=(ledger, lambda day: {})) == 0
    text = capsys.readouterr().out
    assert TOKEN not in text and ACCOUNT not in text
    [result] = json.loads(text)["results"]
    checks = result["checks"]
    assert checks["auth_rejected"]["kind"] == "auth" and checks["generation"]["usage_reported"]
    assert checks["timeout"]["ok"] and checks["bad_model"]["status"] == 400
    tool = checks["tool_call"]
    assert tool["ok"] and tool["name"] == "get_weather" and tool["arguments"] == {"city": "Paris"}
    assert tool["executed"] is False and "get_weather" not in dir(smoke)  # the tool has no implementation at all
    assert http.requests[0].headers["authorization"] == f"Bearer {smoke.INVALID_TOKEN}"
    assert body(http.requests[1])["messages"][1]["content"] == smoke.SYNTHETIC_MESSAGE
    assert result["usage"]["estimated_neurons"] > 0 and len(http.requests) == 3 and len(raw) == 2
    # G2.14.1: the ledger: rejected requests (401, 400) at 0, the timeout at its worst case, the rest as reported
    requests = [e for e in ledger.entries() if e["kind"] == "request"]
    assert [(e["rejected"], e["estimated"]) for e in requests] == [(True, False), (False, False), (False, True),
                                                                   (True, False), (False, False)]
    assert [e["kind"] for e in ledger.entries()][-1] == "release"


def test_config_module_has_no_credentials():
    source = (config.PROJECT_ROOT / "config" / "providers.toml").read_text(encoding="utf-8")
    assert "api.cloudflare.com" not in source or "{account_id}" in source
    example = (config.PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for line in example.splitlines():
        if line.startswith("CLOUDFLARE_"):
            assert line.endswith("="), line  # empty placeholders only
