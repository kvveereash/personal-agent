"""G0.4a: the backup model (GPT-OSS 120B on Groq) is configured, validated and testable, and never used (mode "off").
Model settings are checked per family when they load, the hosted Qwen sends reasoning_effort "none" explicitly,
each model has its own per-minute budget window, and every reply says which model wrote it. Offline: LiteLLM is
faked, budget files and visitor folders are in pytest's tmp (docs/g0.4-backup-model-plan.md)."""
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import litellm
import pytest
from test_cloud_gateway import GENERIC, cloud  # noqa: F401  (cloud is a fixture)
from test_demo import env, make  # noqa: F401  (env is a fixture)
from test_hosted_parity import stream_of

from personal_agent import budget
from personal_agent.budget import TokenBudget
from personal_agent.chat import ChatSession
from personal_agent.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    ProviderConfig,
    check_backup,
    check_model_settings,
    load_settings,
    model_display_name,
    model_family,
)
from personal_agent.demo.config import (
    BACKUP_MODE_ENV,
    DEMO_BACKUP_MODEL,
    DEMO_MODEL,
    DemoConfigError,
    demo_backup_provider,
    demo_provider,
    demo_settings,
    load_backup_mode,
)
from personal_agent.demo.session import MODEL_LABEL
from personal_agent.llm import build_crewai_llm, connection_kwargs, stream_reply

SRC = Path(__file__).resolve().parents[1] / "src" / "personal_agent"


def groq(model="qwen/qwen3.8-27b", name="p", **extra):
    return ProviderConfig(**{"name": name, "kind": "groq", "model": model, "hosting": "remote", "cost": "free",
                             "timeout_s": 30.0, "max_retries": 0, "api_key_env": "GROQ_API_KEY", **extra})


# --- 1. model settings per family ---

@pytest.mark.parametrize("model,effort,fmt", [
    ("qwen/qwen3.8-27b", None, None), ("qwen/qwen3.8-27b", "none", None), ("qwen/qwen3.8-27b", "default", "parsed"),
    ("qwen/qwen3.8-27b", "high", "hidden"), ("openai/gpt-oss-120b", None, None), ("openai/gpt-oss-120b", "low", None),
    ("openai/gpt-oss-120b", "high", None), ("llama-3.3-70b", None, None),  # a Groq model with no family rules
])
def test_accepted_model_settings(model, effort, fmt):
    check_model_settings(groq(model, reasoning_effort=effort, reasoning_format=fmt))


@pytest.mark.parametrize("model,effort,fmt,says", [
    ("openai/gpt-oss-120b", "none", None, "GPT-OSS models accept reasoning_effort ['high', 'low', 'medium']"),
    ("openai/gpt-oss-120b", "default", None, "not 'default'"),
    ("openai/gpt-oss-120b", "low", "hidden", "GPT-OSS models do not accept reasoning_format"),
    ("qwen/qwen3.8-27b", "max", None, "Qwen models accept reasoning_effort"),
    ("qwen/qwen3.8-27b", None, "json", "Qwen models accept reasoning_format ['hidden', 'parsed', 'raw']"),
    ("llama-3.3-70b", None, "parsed", "reasoning_format is only for Groq's Qwen models"),
])
def test_rejected_model_settings(model, effort, fmt, says):
    with pytest.raises(ConfigError, match=re.escape(says)):
        check_model_settings(groq(model, reasoning_effort=effort, reasoning_format=fmt))


def test_other_providers_keep_their_rules():
    ollama = ProviderConfig(name="o", kind="ollama", model="qwen3.5:2b", hosting="local", cost="free", timeout_s=120,
                            max_retries=0, base_url="http://127.0.0.1:11434", reasoning_effort="none")
    check_model_settings(ollama)
    assert ollama.family is None and model_family("openrouter", "qwen/qwen3.8-27b") is None
    with pytest.raises(ConfigError, match="reasoning_effort must be one of"):
        check_model_settings(ProviderConfig(**{**ollama.__dict__, "reasoning_effort": "default"}))


def test_a_wrong_pair_in_providers_toml_stops_loading(tmp_path):
    path = tmp_path / "providers.toml"
    path.write_text('[settings]\nactive = "b"\n[providers.b]\nkind = "groq"\nmodel = "openai/gpt-oss-120b"\n'
                    'hosting = "remote"\ncost = "free"\napi_key_env = "GROQ_API_KEY"\nreasoning_effort = "none"\n',
                    encoding="utf-8")
    with pytest.raises(ConfigError, match="GPT-OSS models accept reasoning_effort"):
        load_settings(path, env={})


def test_images_are_recorded_per_family():
    assert groq("qwen/qwen3.8-27b").vision is True and groq("openai/gpt-oss-120b").vision is False


def test_readable_model_names():
    assert model_display_name("qwen/qwen3.8-27b") == "Qwen 3.8 27B"
    assert model_display_name("openai/gpt-oss-120b") == "GPT-OSS 120B"
    assert model_display_name("qwen3.5:2b") == "qwen3.5:2b"


# --- what is sent ---

def test_connection_arguments_follow_the_family(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_FAKE")
    gpt = connection_kwargs(groq("openai/gpt-oss-120b", reasoning_effort="low"))
    assert gpt["reasoning_effort"] == "low" and "extra_body" not in gpt and "reasoning_format" not in gpt
    qwen = connection_kwargs(groq(reasoning_effort="none", reasoning_format="hidden"))
    assert qwen["reasoning_effort"] == "none" and qwen["extra_body"] == {"reasoning_format": "hidden"}
    assert "extra_body" not in connection_kwargs(groq())  # nothing set, nothing sent


def reply(text="ok"):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": text}}],
                                 usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12})


def test_the_hosted_qwen_sends_reasoning_effort_none_on_every_call_type(monkeypatch):
    monkeypatch.setenv("GROQ_DEMO_API_KEY", "gsk_FAKE_DEMO")
    sent = []
    monkeypatch.setattr(litellm, "completion", lambda **k: sent.append(k) or reply())
    build_crewai_llm(demo_provider()).call([{"role": "user", "content": "hi"}])  # agent steps
    monkeypatch.setattr(litellm, "completion", lambda **k: sent.append(k) or stream_of("Hi"))
    stream_reply(demo_provider(), [{"role": "user", "content": "hi"}], 50)  # chat, planner, research by code
    assert [k["reasoning_effort"] for k in sent] == ["none", "none"]
    assert all("reasoning_format" not in k and "extra_body" not in k for k in sent)


# --- 2. the backup in the settings: same company and key, mode "off" only ---

def test_the_private_app_offers_the_backup_by_manual_choice_only():
    """G0.4b: backup_mode "manual". Local stays the default and Qwen the cloud model; the backup only for a message
    the person chooses for it (test_manual_backup.py)."""
    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    assert settings.backup.name == "groq-backup" and settings.backup.model == "openai/gpt-oss-120b"
    assert settings.backup_mode == "manual" and settings.active.is_local  # local stays the default
    assert settings.cloud.model == "qwen/qwen3.8-27b"  # Qwen stays the cloud model
    assert (settings.backup.kind, settings.backup.api_key_env) == (settings.cloud.kind, settings.cloud.api_key_env)
    assert settings.backup.reasoning_effort == "low"


def test_the_hosted_app_has_the_backup_configured_and_off():
    settings = demo_settings({})
    assert settings.active.model == DEMO_MODEL and settings.backup.model == DEMO_BACKUP_MODEL
    assert settings.backup_mode == "off" and settings.backup.api_key_env == settings.active.api_key_env
    assert list(settings.providers) == ["groq-demo"]  # the backup is not one of the providers anything picks from
    assert demo_backup_provider().reasoning_effort == "low" and demo_provider().reasoning_effort == "none"


@pytest.mark.parametrize("mode", ["auto", "on", "", None, True])
def test_there_is_no_automatic_mode(mode):
    with pytest.raises(ConfigError, match='must be "off" or "manual": there is no automatic fallback'):
        check_backup(groq(), groq("openai/gpt-oss-120b", name="b"), mode, "backup_mode")


@pytest.mark.parametrize("mode", ["off", "manual"])
def test_the_private_app_accepts_off_and_manual(mode):
    check_backup(groq(), groq("openai/gpt-oss-120b", name="b"), mode, "backup_mode")


def test_manual_mode_needs_a_backup_model():
    with pytest.raises(ConfigError, match="needs a backup model"):
        check_backup(groq(), None, "manual", "backup_mode")


@pytest.mark.parametrize("backup,says", [
    (groq("openai/gpt-oss-120b", name="b", api_key_env="OTHER_KEY"), "same provider and key"),
    (ProviderConfig(name="b", kind="openrouter", model="openai/gpt-oss-120b:free", hosting="remote", cost="free",
                    timeout_s=30, max_retries=0, api_key_env="GROQ_API_KEY"), "same provider and key"),
    (groq("qwen/qwen3.8-27b", name="b"), "different model"),
    (ProviderConfig(name="b", kind="groq", model="openai/gpt-oss-120b", hosting="remote", cost="paid", timeout_s=30,
                    max_retries=0, api_key_env="GROQ_API_KEY"), "remote and free"),
])
def test_a_backup_must_go_to_the_same_company_through_the_same_key(backup, says):
    with pytest.raises(ConfigError, match=says):
        check_backup(groq(), backup, "off", "backup_mode")


def test_a_backup_needs_a_cloud_model_to_back_up(tmp_path):
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace('cloud = "groq"\n', 'cloud = ""\n', 1)
    path = tmp_path / "providers.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="needs a cloud provider"):
        load_settings(path, env={})


@pytest.mark.parametrize("value", [None, "off", " OFF "])
def test_the_hosted_backup_mode_secret_accepts_only_off(value):
    assert load_backup_mode({} if value is None else {BACKUP_MODE_ENV: value}) == "off"


@pytest.mark.parametrize("value", ["auto", "manual", "on", "of"])
def test_any_other_hosted_backup_mode_stops_the_demo(value):
    with pytest.raises(DemoConfigError, match=f'{BACKUP_MODE_ENV} must be "off"'):
        load_backup_mode({BACKUP_MODE_ENV: value})


def test_the_hosted_page_checks_the_backup_mode_before_anything_runs():
    from personal_agent.demo import app as hosted

    assert BACKUP_MODE_ENV in hosted.SECRET_NAMES
    setup = inspect.getsource(hosted.DemoProfile.setup)
    assert setup.index("load_backup_mode()") < setup.index("st.stop()")  # inside the fail-closed block


# --- the backup is never used ---

def groq_error(status):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    if status == 429:
        return litellm.RateLimitError("rate limited", llm_provider="groq", model=DEMO_MODEL,
                                      response=httpx.Response(429, request=request))
    if status == 503:
        return litellm.ServiceUnavailableError("down", llm_provider="groq", model=DEMO_MODEL,
                                               response=httpx.Response(503, request=request))
    return litellm.Timeout("timed out", model=DEMO_MODEL, llm_provider="groq")


@pytest.mark.parametrize("status", [429, 503, "timeout"])
def test_a_failing_primary_never_reaches_the_backup(env, status):
    s = make(env)
    env["replies"].append(groq_error(status))
    result = s.reply("Tell me a fun fact about octopuses")
    assert result.kind == "error"
    assert [k["model"] for k in env["sent"]] == [f"groq/{DEMO_MODEL}"]  # one try, the primary only
    s.close()


def test_only_manual_mode_lets_anything_reach_the_backup():
    """Besides config.py, which defines and checks it: the hosted settings and doctor read the backup, and the chat
    session and the private web UI take it only with backup_mode "manual" (for a message the person chooses)."""
    readers = sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py")
                     if re.search(r"\.backup_mode\b|settings\.backup\b|demo_backup_provider\(", p.read_text("utf-8")))
    assert readers == ["chat.py", "demo/config.py", "doctor.py", "ui/app.py"]
    for name in ("chat.py", "ui/app.py"):
        assert 'settings.backup if' in (SRC / name).read_text("utf-8")
        assert 'backup_mode == "manual" else None' in (SRC / name).read_text("utf-8")


def test_doctor_reports_how_the_backup_may_be_used():
    from personal_agent.doctor import _backup_line

    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    line = _backup_line(settings)
    assert "groq-backup" in line and "openai/gpt-oss-120b" in line
    assert "mode manual (only a message you choose for it and approve; never automatic)" in line
    off = settings.__class__(**{**settings.__dict__, "backup_mode": "off"})
    assert "mode off (never sent a request)" in _backup_line(off)
    assert _backup_line(demo_settings({}).__class__(**{**demo_settings({}).__dict__, "backup": None})) == "none"


# --- 3. each model has its own per-minute budget window ---

def test_another_model_gets_its_own_window(tmp_path):
    primary = TokenBudget(tmp_path / "tokens.json", 5_800, primary_model=f"groq/{DEMO_MODEL}")
    assert primary.for_model(f"groq/{DEMO_MODEL}") is primary and primary.for_model(None) is primary
    backup_window = primary.for_model(f"groq/{DEMO_BACKUP_MODEL}")
    assert backup_window.path.name == "tokens-groq-openai-gpt-oss-120b.json" and backup_window.limit == 5_800
    primary.reserve(5_000)
    backup_window.reserve(5_000)  # the primary's spending does not count against the backup
    assert primary.used() == 5_000 and backup_window.used() == 5_000


def test_guarded_calls_count_against_their_own_model(tmp_path):
    primary = budget.enable(TokenBudget(tmp_path / "tokens.json", 5_800, primary_model="groq/a"))
    with budget.guarded({"model": "groq/b", "messages": [], "max_tokens": 600}):
        pass
    assert primary.used() == 0 and primary.for_model("groq/b").used() == 600


def test_without_a_primary_model_there_is_one_window(tmp_path):
    window = TokenBudget(tmp_path / "tokens.json")
    assert window.for_model("groq/anything") is window  # the G0.3 behaviour, unchanged


def test_the_hosted_budget_names_its_primary_model():
    from personal_agent.demo import app as hosted

    assert "primary_model=demo_provider().litellm_model" in inspect.getsource(hosted._token_budget)


# --- 4. every reply says which model wrote it ---

def session_like(route, provider=None, cloud=None, label="", used=None):
    return SimpleNamespace(_route=route, provider=provider or groq(), cloud=cloud, model_label=label,
                           _cloud_used=used)


def test_answered_by_names_the_model_or_nothing():
    local = ProviderConfig(name="o", kind="ollama", model="qwen3.5:2b", hosting="local", cost="free",
                           timeout_s=120, max_retries=0, base_url="http://127.0.0.1:11434")
    assert ChatSession.answered_by(session_like("code", local)) == ""
    assert ChatSession.answered_by(session_like("chat", local)) == "qwen3.5:2b"
    assert ChatSession.answered_by(session_like("cloud", local, cloud=groq())) == "Qwen 3.8 27B"
    assert ChatSession.answered_by(session_like("research", groq(), label=MODEL_LABEL)) == MODEL_LABEL


def test_the_private_app_cannot_load_with_an_automatic_mode(tmp_path):
    """There is no automatic fallback: asking for one stops loading rather than being ignored."""
    text, changed = re.subn(r'^backup_mode = "manual"', 'backup_mode = "auto"',
                            DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"), flags=re.M)
    assert changed == 1  # the setting itself, not the comment above it
    path = tmp_path / "providers.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="there is no automatic fallback"):
        load_settings(path, env={})


@pytest.mark.parametrize("error", [
    litellm.RateLimitError("rate limited", llm_provider="groq", model="qwen/qwen3.8-27b"),
    litellm.Timeout("timed out", model="qwen/qwen3.8-27b", llm_provider="groq"),
])
def test_a_failed_approved_cloud_message_never_reaches_the_backup(cloud, error):
    """The private app's cloud path with the real providers.toml (backup configured, off): the approval names only
    the cloud model, one request goes to it, and its failure is reported, never passed to GPT-OSS."""
    assert cloud.cloud.model == "qwen/qwen3.8-27b"
    cloud.answers[:] = ["yes"]
    cloud.replies[:] = [error]
    result = cloud.reply(GENERIC, cloud=True)
    assert result.kind == "error"
    assert [k["model"] for k in cloud.sent] == ["groq/qwen/qwen3.8-27b"]
    assert "qwen/qwen3.8-27b" in cloud.asked[-1] and "gpt-oss" not in " ".join(cloud.asked).lower()


def test_an_approved_cloud_answer_names_the_cloud_model(cloud):
    cloud.answers[:] = ["yes"]
    result = cloud.reply(GENERIC, cloud=True)
    assert result.kind == "answer" and cloud.answered_by() == "Qwen 3.8 27B"
    assert [k["model"] for k in cloud.sent] == ["groq/qwen/qwen3.8-27b"]


def test_the_hosted_app_names_its_model_after_a_model_answer_and_not_after_code(env):
    s = make(env)
    s.reply("help")
    assert s.answered_by() == ""
    env["replies"].append(stream_of("Octopuses have three hearts."))
    s.reply("Tell me a fun fact about octopuses")
    assert s.answered_by() == MODEL_LABEL == "Qwen 3.8 27B on Groq"
    s.close()
