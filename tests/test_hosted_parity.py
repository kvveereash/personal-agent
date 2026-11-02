"""Phase H1 of hosted parity (docs/hosted-parity.md): the hosted app's own memory, history, memory commands,
planner, research and "Download my data", each on one visitor's folder only. Offline: litellm.completion and the
web are faked, and every visitor folder is a pytest temporary folder (never the real workspace)."""
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
from test_demo import DEMO_KEY, env, groq_reply, make  # noqa: F401  (env is a fixture)
from test_research import ARTICLE, make_session
from test_research_route import FakeLLM

from personal_agent.agent import CHAT_SYSTEM_PROMPT
from personal_agent.config import PROJECT_ROOT, WORKSPACE_DIR
from personal_agent.demo.config import WEB_CONTACT_ENV, demo_settings
from personal_agent.demo.export import FILE_NAME, export_zip
from personal_agent.demo.sandbox import new_sandbox
from personal_agent.demo.session import (
    HOSTED_CHAT_PROMPT,
    HOSTED_HELP,
    NO_CLOUD_MODE,
    NO_REINDEX,
    RESEARCH_OFF_HELP,
    STORAGE,
    DemoChatSession,
)
from personal_agent.research import UNVERIFIED

PRIVATE_WORDS = ("providers.toml", "[memory]", "[web]", "PERSONAL_AGENT_WEB_CONTACT", "workspace/", "workspace\\",
                 "local backup", ".env", "Ollama")


def calls(env):
    return len(env["sent"])


def hosted_only(s, text):
    """Nothing in the text points at the host's folders or the private app's configuration."""
    for path in (str(s.box), Path(s.box).as_posix(), str(env_root(s)), str(PROJECT_ROOT), str(WORKSPACE_DIR)):
        assert path not in text, path
    for word in PRIVATE_WORDS:
        assert word not in text, word


def env_root(s):
    return Path(s.box).parent


# --- settings ---

def test_the_hosted_settings_turn_on_memory_and_research_and_nothing_local(monkeypatch):
    monkeypatch.delenv(WEB_CONTACT_ENV, raising=False)
    settings = demo_settings()
    assert settings.memory.engine == "sqlite" and settings.memory.share_with_remote is True
    assert settings.web.enabled is True and settings.web.contact == ""
    assert list(settings.providers) == ["groq-demo"] and settings.fallback is None and settings.cloud is None
    assert demo_settings({WEB_CONTACT_ENV: " demo@example.org "}).web.contact == "demo@example.org"


# --- memory: the visitor's own, with every confirmation ---

def test_remember_recall_and_forget_on_the_visitors_own_memory(env):
    s = make(env, answers=[False, True])  # the visitor says No, then Yes
    reply = s.reply("remember that I prefer green tea").text
    assert reply.startswith("Remembered #1 [general] I prefer green tea") and "hosted storage" in reply
    assert s.reply("what tea do I prefer?").text == "You told me you prefer green tea."
    assert "I prefer green tea" in s.reply("what do you remember about me?").text
    assert calls(env) == 0  # saved and recalled by code
    [forget] = [t for t in s.assistant.tools_factory("forget memory #1") if t.name == "forget_memory"]
    assert forget.run(memory_id=1).startswith("Forget cancelled")  # the visitor said No
    assert [f.content for f in s.service.list()] == ["I prefer green tea"]
    forget.run(memory_id=1)  # Yes
    assert s.service.list() == []
    assert (Path(s.box) / "memory_backup.db").exists()
    s.close()


def test_saved_facts_and_history_reach_the_model_for_this_visitor(env):
    s = make(env)
    s.reply("remember that I prefer green tea")
    env["replies"][:] = [groq_reply("Green tea has some caffeine, so earlier is better.")]
    s.reply("should I drink my green tea before bed?")
    [request] = env["sent"]
    prompt = json.dumps(request["messages"])
    assert "I prefer green tea" in prompt  # the visitor's own fact, shared with Groq by design here
    assert "remember that I prefer green tea" in prompt  # and the visitor's own history
    s.close()


def test_memory_commands_speak_about_hosted_storage_not_the_host(env):
    s = make(env, answers=[True, True])
    s.reply("remember that I prefer green tea")
    status = s.reply("memory status").text
    assert status.startswith("Memory:   1 saved, 0 forgotten") and STORAGE in status
    assert "keyword search" in status
    backup = s.reply("memory backup").text
    assert backup.startswith("Backup saved: memory_backup-")
    name = s.reply("memory backups").text.strip()
    assert name.startswith("memory_backup-") and name.endswith(".db")
    assert s.reply("memory reindex").text == NO_REINDEX
    s.service.forget(1)
    restored = s.reply(f"memory restore {name}").text  # asks first; the visitor says yes
    assert restored.startswith(f"Restored {name}") and "stay forgotten" in restored
    assert s.service.list() == []  # a forgotten fact stays forgotten after a restore
    cleared = s.reply("clear history").text
    assert cleared.startswith("Conversation history cleared")
    for text in (status, backup, name, restored, cleared):
        hosted_only(s, text)
    assert calls(env) == 0  # every command is code: free
    s.close()


def test_the_startup_notes_are_in_hosted_words_too(env, monkeypatch):
    monkeypatch.delenv(WEB_CONTACT_ENV, raising=False)
    written = []
    box = new_sandbox(env["root"])
    s = DemoChatSession(box, lambda q: False, written.append, *make_limits(env))
    s.box = box
    assert written and all("hosted" in w or "Web search is off on this server" in w for w in written)
    for line in written:
        hosted_only(s, line)
    s.close()


def make_limits(env):
    from personal_agent.demo.config import DemoLimits
    from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota

    limits = DemoLimits()
    return (limits, SessionQuota(limits.max_messages_per_session),
            DailyLedger(env["root"] / "usage.json", limits.daily_budget), Concurrency(limits.max_concurrent))


# --- cross-visitor isolation ---

def test_two_visitors_never_share_memory_or_history(env):
    first, second = make(env), make(env)
    first.reply("remember that my favourite colour is teal")
    assert "teal" not in second.reply("what do you remember about me?").text
    assert second.service.list() == []
    assert [turn.content for turn in second.service.recent_turns(5)][0] == "what do you remember about me?"
    env["replies"][:] = [groq_reply("Teal is a calm colour.")]
    second.reply("tell me about the colour teal and my favourite colour")
    [request] = env["sent"]
    assert "favourite colour is teal" not in json.dumps(request["messages"])  # not the first visitor's fact
    assert Path(first.box) != Path(second.box)
    assert not (Path(second.box) / "memory_backup.db").samefile(Path(first.box) / "memory_backup.db")
    first.close(), second.close()


def test_a_backup_name_cannot_reach_another_visitors_folder(env):
    first, second = make(env, answers=[True]), make(env, answers=[True])
    first.reply("remember that I like rain")
    first.reply("memory backup")
    other = f"../{Path(first.box).name}/backups/{first.service.list_backups()[0]}"
    reply = second.reply(f"memory restore {other}").text
    assert reply.startswith(("Error:", "Not sent:")) and second.service.list() == []
    assert first.service.list_backups() and [f.content for f in first.service.list()] == ["I like rain"]
    hosted_only(second, reply)
    first.close(), second.close()


# --- planner and fast chat on Groq ---

def stream_of(*parts):
    return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))]) for p in parts])


def test_a_plan_with_durations_is_built_by_code(env):
    s = make(env)
    reply = s.reply("plan my day: gym 1 hour, groceries 30 minutes, report due 5pm 2 hours").text
    assert "gym" in reply.lower() and "groceries" in reply.lower() and calls(env) == 0
    s.close()


def test_a_plan_without_durations_streams_from_groq_and_is_checked(env, monkeypatch):
    sent = []

    def fake(**kwargs):
        sent.append(kwargs)
        return stream_of("1. Gym. 2. Groceries. I have set a reminder for you.")

    monkeypatch.setattr(litellm, "completion", fake)
    s = make(env)
    reply = s.reply("plan my day: gym, groceries").text
    [request] = sent
    assert request["stream"] is True and "tools" not in request and request["api_key"] == DEMO_KEY
    assert request["max_tokens"] <= 600
    assert "Gym" in reply and "Groceries" in reply
    assert "set a reminder" not in reply or "cannot" in reply.lower() or "can't" in reply.lower()
    s.close()


def test_plain_questions_use_the_private_rules_with_the_hosted_location(env, monkeypatch):
    sent = []
    monkeypatch.setattr(litellm, "completion", lambda **k: sent.append(k) or stream_of("Octopuses have three hearts."))
    s = make(env)
    assert s.reply("Tell me a fun fact about octopuses").text == "Octopuses have three hearts."
    assert sent[0]["messages"][0] == {"role": "system", "content": HOSTED_CHAT_PROMPT}
    assert HOSTED_CHAT_PROMPT != CHAT_SYSTEM_PROMPT and "in the cloud" in HOSTED_CHAT_PROMPT
    # every rule after the first sentence is the private app's, word for word
    assert HOSTED_CHAT_PROMPT.split(". ", 1)[1] == CHAT_SYSTEM_PROMPT.split(". ", 1)[1]
    s.close()


# --- research: real results only, checked, and honest when search is off ---

def research_session(env, research=None):
    box = new_sandbox(env["root"])
    s = DemoChatSession(box, lambda q: False, lambda _t: None, *make_limits(env),
                        research_factory=(lambda _web: research) if research is not None else None)
    s.keep_warm = lambda provider: False
    s.box = box
    return s


def test_research_searches_reads_and_checks_its_sources(env):
    research, web = make_session()
    s = research_session(env, research)
    s.assistant.llm = FakeLLM([
        'Thought: search.\nAction: search_web\nAction Input: {"query": "crewai"}',
        f'Thought: read.\nAction: fetch_webpage\nAction Input: {{"url": "{ARTICLE}"}}',
        f"Thought: done.\nFinal Answer: CrewAI orchestrates AI agents ({ARTICLE}). "
        "It is used by NASA (https://invented.example/nasa).",
    ])
    reply = s.reply("Research what CrewAI is.").text
    assert f"({ARTICLE})" in reply and f"Sources checked:\n- Test page: {ARTICLE}" in reply
    assert f"https://invented.example/nasa {UNVERIFIED}" in reply  # an invented source is marked, not trusted
    assert "<<<MEMORY" not in s.assistant.llm.prompts[0]
    assert s._sources and all(page.url == ARTICLE for page in s._sources)  # the page's source cards
    hosted_only(s, reply)
    s.close()


def test_without_the_contact_search_is_off_and_says_so(env, monkeypatch):
    monkeypatch.delenv(WEB_CONTACT_ENV, raising=False)
    s = make(env)
    reply = s.reply("verify that the Moon has no air").text
    assert reply.startswith("I can't verify that right now: web search is off, so nothing was looked up.")
    assert "Web search is off on this server" in reply and calls(env) == 0
    hosted_only(s, reply)
    s.close()


# --- help and the export ---

def test_help_lists_the_hosted_features_and_is_free(env, monkeypatch):
    monkeypatch.setenv(WEB_CONTACT_ENV, "demo@example.org")
    s = make(env)
    text = s.reply("help").text
    assert text == HOSTED_HELP.format(messages=20, chars=2000)
    for feature in ("remember that", "forget memory", "research ", "verify that", "plan my day", "memory status",
                    "memory backup", "memory restore", "clear history", "Download my data"):
        assert feature in text, feature
    assert "/cloud" not in text and "exit" not in text and "memory reindex" not in text
    assert WEB_CONTACT_ENV not in text  # search can run: no "off" note
    assert s.quota.used == 0
    s.close()


def test_without_the_contact_help_says_research_is_off(env, monkeypatch):
    monkeypatch.delenv(WEB_CONTACT_ENV, raising=False)
    s = make(env)
    text = s.reply("help").text
    assert text == HOSTED_HELP.format(messages=20, chars=2000) + RESEARCH_OFF_HELP
    assert f"web search is off on this server until its {WEB_CONTACT_ENV} setting is set" in text
    hosted_only(s, text)
    assert s.quota.used == 0 and calls(env) == 0
    s.close()


# --- "who are you?" and "what can you do?": built by code from what this session really has ---

def _capabilities(s) -> dict[str, str]:
    """The capability answer as {"Chat": line, "To-dos": line, ...}."""
    lines = s.reply("what can you do?").text.splitlines()
    return {line.split(":**", 1)[0].removeprefix("- **"): line for line in lines if line.startswith("- **")}


@pytest.mark.parametrize("contact", ["", "demo@example.org"])
def test_hosted_capabilities_follow_the_hosted_session(env, monkeypatch, contact):
    if contact:
        monkeypatch.setenv(WEB_CONTACT_ENV, contact)
    else:
        monkeypatch.delenv(WEB_CONTACT_ENV, raising=False)
    s = make(env)
    found = _capabilities(s)
    text = "\n".join(found.values())
    # the planner runs on Groq here (remote_routes), so planning is offered, not called local-only
    assert s.remote_routes and "say \"plan my day: ...\"" in found["Daily planning"]
    assert "only with the local model" not in text
    # a readable model name, never the internal provider or model id
    assert "Qwen 3.8 27B on Groq" in found["Chat"]
    for internal in ("groq-demo", "qwen/qwen3.8-27b"):
        assert internal not in text
    # memory is the visitor's own and the model may use it, so the line offers the memory tools
    assert "remember facts you tell me" in found["Memory"] and "uses keywords" in found["Memory"]
    # web search follows the hosted secret, and names it (not the private app's setting) when it is off
    if contact:
        assert "start a message with \"research ...\" and I search Wikipedia" in found["Web research (read-only)"]
        assert WEB_CONTACT_ENV not in text
    else:
        assert f"off until this server's {WEB_CONTACT_ENV} setting is set" in found["Web research (read-only)"]
    hosted_only(s, text)
    assert calls(env) == 0  # built by code: no model call, no cost
    s.close()


def test_hosted_capabilities_cannot_drift_from_the_enabled_tools_and_commands(env, monkeypatch):
    """Every command this session accepts is named in the answer, and every tool group the model can be given has a
    line saying it works; a capability that has no tool or route here is not offered."""
    monkeypatch.setenv(WEB_CONTACT_ENV, "demo@example.org")
    s = make(env)
    text = s.reply("what can you do?").text
    for command in s.commands:
        shown = "memory restore NAME" if command == "memory restore" else command
        assert f"`{shown}`" in text, command
    log = s.research.new_request("research tea")
    from personal_agent.tools import build_tools

    tools = {t.name for t in build_tools(s.todos, s.notes, facts=s.service, research=s.research, research_log=log)}
    found = _capabilities(s)
    assert {"add_todo", "complete_todo", "delete_todo"} <= tools and "add, list, complete and delete" in found["To-dos"]
    assert {"create_note", "read_note", "list_notes"} <= tools and "create, read and list notes" in found["Notes"]
    assert {"remember_fact", "forget_memory"} <= tools and "search, list, change and forget" in found["Memory"]
    assert {"search_web", "fetch_webpage"} <= tools and "I search Wikipedia" in found["Web research (read-only)"]
    assert not any(word in text.lower() for word in ("upload", "image", "run code", "python"))  # nothing it lacks
    s.close()


def test_who_are_you_names_the_readable_model_on_the_hosted_app(env):
    s = make(env)
    text = s.reply("who are you?").text
    assert "running on Qwen 3.8 27B on Groq, a hosted model in the cloud" in text
    assert "groq-demo" not in text and calls(env) == 0
    hosted_only(s, text)
    s.close()


def test_cloud_command_says_everything_already_runs_in_the_cloud(env):
    s = make(env)
    text = s.reply("/cloud Explain vector databases").text
    assert text == NO_CLOUD_MODE and calls(env) == 0
    hosted_only(s, text)
    s.close()


def test_download_my_data_holds_only_this_visitors_data(env):
    first, second = make(env, answers=[True]), make(env)
    first.reply("remember that I prefer green tea")
    first.reply('add "call the plumber" to my to-dos')
    first.reply("save a note called plans: visit the lakeside cabin in May")
    first.reply("remember that my cat is called Miso")
    first.service.forget(2)
    second.reply("remember that the second visitor likes jazz")
    data = export_zip(first.box)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        assert {"README.txt", "todos.json", "memory.json", "history.json", "notes/plans.md"} <= names
        todos = json.loads(archive.read("todos.json"))
        facts = json.loads(archive.read("memory.json"))
        history = json.loads(archive.read("history.json"))
        everything = b"".join(archive.read(n) for n in names).decode("utf-8")
    assert "call the plumber" in [t["title"] for t in todos]
    assert [f["content"] for f in facts] == ["I prefer green tea"]  # the forgotten fact is not exported
    assert history[0] == {"role": "user", "content": "remember that I prefer green tea",
                          "created_at": history[0]["created_at"]}
    assert "jazz" not in everything and "Miso" not in json.dumps(facts)
    assert str(first.box) not in everything and str(env["root"]) not in everything
    assert not any(n.endswith(".db") for n in names)  # readable files, never the raw databases
    assert FILE_NAME.endswith(".zip")
    first.close(), second.close()


def test_the_export_does_not_create_memory_for_a_new_visitor(env):
    box = new_sandbox(env["root"])
    with zipfile.ZipFile(io.BytesIO(export_zip(box))) as archive:
        assert json.loads(archive.read("memory.json")) == [] and json.loads(archive.read("history.json")) == []
    assert not (box / "memory_backup.db").exists()


@pytest.mark.parametrize("text", ["remember that my email is jo@example.com", "remember my password is hunter2"])
def test_personal_data_is_still_refused_before_memory(env, text):
    s = make(env)
    assert s.reply(text).text.startswith("Not sent:")
    assert s.service.list() == [] and calls(env) == 0
    s.close()
