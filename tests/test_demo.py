"""The public demo (Phase 2.3, personal_agent.demo; since Phase H1 the hosted app): made-up seed data per visitor,
Groq through the demo key only, memory and web research kept inside the visitor's own folder (never the real
workspace or the owner's settings), and limits that refuse rather than guess. litellm.completion is faked (no
network); every demo folder is a pytest temporary folder (never the real workspace). The H1 features themselves
are tested in test_hosted_parity.py."""
import threading
from datetime import datetime, timezone
from pathlib import Path

import litellm
import pytest

import personal_agent.demo.sandbox as sandbox_module
from personal_agent.chat import ChatUnavailable
from personal_agent.config import PROJECT_ROOT, WORKSPACE_DIR
from personal_agent.demo.config import (
    DEMO_KEY_ENV,
    WEB_CONTACT_ENV,
    DemoConfigError,
    DemoLimits,
    demo_provider,
    demo_settings,
    load_limits,
)
from personal_agent.demo.limits import Concurrency, DailyLedger, LimitUnavailable, SessionQuota
from personal_agent.demo.sandbox import demo_root, new_sandbox, remove_sandbox, sweep
from personal_agent.demo.session import (
    BUDGET_USED,
    BUSY,
    SESSION_USED,
    UNVERIFIED,
    DemoChatSession,
)
from personal_agent.tools import MEMORY_TOOL_NAMES, WEB_TOOL_NAMES

DEMO_KEY = "gsk_FAKE_DEMO_KEY_0123456789"
DEV_KEY = "gsk_FAKE_DEV_KEY_9876543210"
OWNER_CONTACT = "owner@example.org"  # the private app's Wikimedia contact: the hosted app must never use it
TODO_AND_NOTE_TOOLS = {"add_todo", "list_todos", "complete_todo", "delete_todo", "create_note", "read_note",
                       "list_notes"}
# Every tool the hosted app may ever give the model (H1): the private app's allowlist, nothing more.
HOSTED_TOOLS = TODO_AND_NOTE_TOOLS | MEMORY_TOOL_NAMES | WEB_TOOL_NAMES


def groq_reply(text="Done."):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": text}}],
                                 usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


@pytest.fixture
def env(tmp_path, monkeypatch):
    """The demo key, a dev key that must never be used, a demo root in tmp, and a fake Groq that records requests."""
    monkeypatch.setenv(DEMO_KEY_ENV, DEMO_KEY)
    monkeypatch.setenv("GROQ_API_KEY", DEV_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "demo-tmp"))
    sent, replies = [], []

    def fake_completion(**kwargs):
        sent.append(kwargs)
        step = replies.pop(0) if replies else groq_reply()
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(litellm, "completion", fake_completion)
    root = demo_root()
    return {"root": root, "sent": sent, "replies": replies}


def make(env, limits=DemoLimits(), quota=None, ledger=None, concurrency=None, answers=None):
    answers = answers if answers is not None else []
    box = new_sandbox(env["root"])
    s = DemoChatSession(box, lambda q: (answers.pop(0) if answers else False), lambda _t: None, limits,
                        quota or SessionQuota(limits.max_messages_per_session),
                        ledger or DailyLedger(env["root"] / "usage.json", limits.daily_budget),
                        concurrency or Concurrency(limits.max_concurrent))
    s.keep_warm = lambda provider: False
    s.box = box
    return s


def titles(s):
    return [t.title for t in s.todos.list(include_done=True)]


# --- configuration: fixed in code, overridable only within bounds ---

def test_the_staging_limits_are_the_defaults():
    assert load_limits({}) == DemoLimits(20, 2000, 600, 50, 2, 7200)


def test_limits_can_be_set_by_secrets_within_bounds():
    limits = load_limits({"PA_DEMO_DAILY_BUDGET": "10", "PA_DEMO_MAX_MESSAGES_PER_SESSION": " 5 "})
    assert limits.daily_budget == 10 and limits.max_messages_per_session == 5


@pytest.mark.parametrize("name,value", [("PA_DEMO_DAILY_BUDGET", "lots"), ("PA_DEMO_DAILY_BUDGET", "0"),
                                        ("PA_DEMO_MAX_INPUT_CHARS", "99999"), ("PA_DEMO_MAX_CONCURRENT", "-1")])
def test_a_bad_limit_stops_the_demo_instead_of_using_a_default(name, value):
    with pytest.raises(DemoConfigError, match=name):
        load_limits({name: value})


def test_the_demo_uses_only_its_own_key_and_model():
    # The owner's key and Wikimedia contact are in this environment and must not be picked up.
    owner_env = {"GROQ_API_KEY": DEV_KEY, "PERSONAL_AGENT_WEB_CONTACT": OWNER_CONTACT}
    provider, settings = demo_provider(), demo_settings(owner_env)
    assert provider.api_key_env == DEMO_KEY_ENV == "GROQ_DEMO_API_KEY" and provider.model == "qwen/qwen3.8-27b"
    assert not provider.is_local and provider.max_retries == 0
    assert list(settings.providers) == ["groq-demo"] and settings.fallback is None and settings.cloud is None
    # Web research is on since H1, with the hosted app's own contact only; without it search stays off.
    assert settings.web.enabled is True and settings.web.contact == "" and settings.web.contact_source == ""
    hosted = demo_settings({**owner_env, WEB_CONTACT_ENV: "demo@example.org"})
    assert hosted.web.contact == "demo@example.org" and hosted.web.contact_source == "environment"
    # Memory is keyword search on the visitor's own backup: no local model, no embeddings.
    assert settings.memory.engine == "sqlite" and settings.memory.local_provider == "groq-demo"


def test_without_the_demo_key_nothing_starts_even_with_the_dev_key(env, monkeypatch):
    monkeypatch.delenv(DEMO_KEY_ENV)
    with pytest.raises(ChatUnavailable, match=DEMO_KEY_ENV):
        make(env)


# --- the sandbox: never the project, its workspace, or around them ---

@pytest.mark.parametrize("base", [PROJECT_ROOT, WORKSPACE_DIR, PROJECT_ROOT / "src", WORKSPACE_DIR / "notes"])
def test_the_demo_root_may_not_be_near_the_project(base):
    with pytest.raises(DemoConfigError):
        demo_root({"PA_DEMO_ROOT": str(base)})


def test_a_folder_beside_the_project_is_allowed(tmp_path):
    assert demo_root({"PA_DEMO_ROOT": str(tmp_path)}) == (tmp_path / "personal-agent-demo").resolve()


def test_a_new_sandbox_holds_only_the_made_up_seed(env):
    box = new_sandbox(env["root"])
    assert box.parent == env["root"] and box.name.startswith("visitor-")
    from personal_agent.notes import NoteStore
    from personal_agent.todos import TodoStore

    assert [t.title for t in TodoStore(box / "todos.db").list(include_done=True)][:2] == [
        "Water the office plants", "Book a meeting room for the Friday demo"]
    assert NoteStore(box / "notes").list() == ["book-club", "trip-ideas"]
    assert not (box / "memory_backup.db").exists()


def test_removal_only_touches_visitor_folders_in_the_root(env, tmp_path):
    outside = tmp_path / "visitor-elsewhere"
    outside.mkdir()
    with pytest.raises(DemoConfigError):
        remove_sandbox(outside, env["root"])
    with pytest.raises(DemoConfigError):
        remove_sandbox(env["root"], env["root"])
    assert outside.exists()


def test_the_sweeper_deletes_only_old_copies(env):
    old, new = new_sandbox(env["root"]), new_sandbox(env["root"])
    import os
    os.utime(old, (1, 1))
    assert sweep(env["root"], ttl_s=3600) == 1
    assert not old.exists() and new.exists()


# --- what a demo session can do ---

def test_memory_and_web_stay_in_the_visitors_folder_and_tools_stay_allowlisted(env):
    s = make(env)
    assert s.service is not None and s.research is not None
    assert sorted(s.commands) == ["clear history", "memory backup", "memory backups", "memory reindex",
                                  "memory restore", "memory status"]  # memory commands only: no others
    for request in ("what is the weather", "remember that I like tea", "search the web for cats", "show my notes"):
        assert {t.name for t in s.assistant.tools_factory(request)} <= HOSTED_TOOLS, request
    assert {t.name for t in s.assistant.tools_factory("summarise everything")} <= HOSTED_TOOLS
    assert s.reply("remember that I like tea").text.startswith("Remembered #1")
    # the memory file is created in the visitor's own folder, and nothing is written to the real workspace
    memory_file = (s.box / "memory_backup.db").resolve()
    assert memory_file.exists() and memory_file.is_relative_to(env["root"].resolve())
    assert not memory_file.is_relative_to(PROJECT_ROOT.resolve())
    cloud = s.reply("/cloud Explain vector databases").text
    assert "Nothing was sent" in cloud and "providers.toml" not in cloud  # no private-app config hints
    verify = s.reply("verify that the sky is blue").text  # no contact secret set: search is off and says so
    assert "web search is off" in verify and "PA_DEMO_WEB_CONTACT" in verify
    assert "PERSONAL_AGENT_WEB_CONTACT" not in verify and "providers.toml" not in verify
    assert env["sent"] == []  # all of this was code: no model call
    s.close()


def test_the_made_up_todos_and_notes_work_by_code(env):
    s = make(env, answers=[True, False])  # the visitor clicks Yes, then No
    assert "Water the office plants" in s.reply("show my to-dos").text
    assert s.reply("add a to-do called call the plumber").text.startswith("Added #5")
    assert s.reply("complete #1").text.startswith("Completed #1")
    assert "trip-ideas" in s.reply("list my notes").text
    assert "lakeside cabin" in s.reply("read note trip ideas").text
    assert s.reply("delete #2").text.startswith("Deleted #2")  # the visitor said yes
    assert "was not deleted" in s.reply("delete #3").text  # the visitor said no
    assert "Book a meeting room for the Friday demo" not in titles(s) and "Read chapter 3 of the onboarding guide" in titles(s)
    assert env["sent"] == []  # all of this was code: no model call, no cost
    s.close()


def test_agent_requests_use_the_demo_key_and_the_output_limit(env):
    s = make(env)
    env["replies"][:] = [groq_reply("You have three open to-dos.")]
    s.reply("I wonder what is still open for me today?")
    [request] = env["sent"]
    assert request["api_key"] == DEMO_KEY and request["api_key"] != DEV_KEY
    assert request["max_tokens"] == 600 and request["model"] == "groq/qwen/qwen3.8-27b"
    sent_tools = {t["function"]["name"] for t in request["tools"]}
    assert sent_tools <= HOSTED_TOOLS  # nothing beyond the allowlist
    # G0.3c: no group named, about the person, a sign of the day: read-only lookup and the web tools, not all 14
    assert sent_tools == {"list_todos", "list_notes", "list_memories"} | WEB_TOOL_NAMES
    s.close()


# --- limits: refused messages reach no model and cost nothing ---

def test_input_length_and_personal_data_are_refused_before_anything(env):
    s = make(env, limits=DemoLimits(max_input_chars=50))
    assert "too long for the demo" in s.reply("x" * 51).text
    assert "an email address" in s.reply("mail jo@example.com the list").text
    assert "a password, key or other credential" in s.reply("my password is hunter2").text
    assert s.quota.used == 0 and env["sent"] == [] and DailyLedger(env["root"] / "usage.json", 50).remaining() == 50
    s.close()


def test_the_session_quota_survives_a_reset(env):
    quota = SessionQuota(3)
    first = make(env, quota=quota)
    for _ in range(3):
        first.reply("show my to-dos")
    assert first.reply("show my to-dos").text == SESSION_USED.format(limit=3)
    first.close()
    second = make(env, quota=quota)  # "Reset demo data": a new copy, the same count
    assert second.reply("show my to-dos").text == SESSION_USED.format(limit=3)
    second.close()


def test_the_app_wide_concurrency_limit_says_busy(env):
    concurrency = Concurrency(1)
    assert concurrency.acquire()  # another visitor's request is running
    s = make(env, concurrency=concurrency)
    assert s.reply("show my to-dos").text == BUSY and s.quota.used == 0
    concurrency.release()
    assert "Water the office plants" in s.reply("show my to-dos").text
    s.close()


def test_the_daily_budget_is_shared_by_every_session(env):
    ledger = DailyLedger(env["root"] / "usage.json", 3)
    a, b = make(env, ledger=ledger), make(env, ledger=ledger)
    a.reply("show my to-dos"), b.reply("show my to-dos"), a.reply("list my notes")
    assert b.reply("show my to-dos").text == BUDGET_USED and ledger.remaining() == 0
    a.close(), b.close()


@pytest.mark.parametrize("break_it", ["corrupt", "not_a_file"])
def test_an_unreadable_budget_stops_the_demo(env, break_it):
    path = env["root"] / "usage.json"
    if break_it == "corrupt":
        path.write_text("{not json", encoding="utf-8")
    else:
        path.mkdir()
    s = make(env, ledger=DailyLedger(path, 50))
    assert s.reply("show my to-dos").text == UNVERIFIED and s.quota.used == 0
    s.close()


def test_the_budget_starts_again_each_utc_day(tmp_path):
    day = {"now": datetime(2026, 10, 30, 23, 0, tzinfo=timezone.utc)}
    ledger = DailyLedger(tmp_path / "usage.json", 1, now=lambda: day["now"])
    assert ledger.reserve() and not ledger.reserve()
    day["now"] = datetime(2026, 10, 31, 0, 1, tzinfo=timezone.utc)
    assert ledger.reserve()


def test_the_ledger_never_overspends_under_concurrent_requests(tmp_path):
    ledger = DailyLedger(tmp_path / "usage.json", 25)
    results = []
    threads = [threading.Thread(target=lambda: results.append(ledger.reserve())) for _ in range(60)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 25 and ledger.remaining() == 0


def test_a_lock_that_cannot_be_taken_fails_closed(tmp_path, monkeypatch):
    ledger = DailyLedger(tmp_path / "usage.json", 5)
    monkeypatch.setattr(ledger._lock, "acquire", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("locked")))
    with pytest.raises(LimitUnavailable):
        ledger.reserve()


# --- several visitors at once: each sees only their own copy ---

def test_simultaneous_sessions_never_see_each_others_data(env):
    limits = DemoLimits(max_concurrent=8)
    ledger, concurrency = DailyLedger(env["root"] / "usage.json", 50), Concurrency(8)
    sessions = [make(env, limits=limits, ledger=ledger, concurrency=concurrency) for _ in range(4)]
    barrier = threading.Barrier(4)

    def visit(i, s):
        barrier.wait()
        s.reply(f"add a to-do called visitor {i} picnic plan")
        s.reply("delete #1")  # declined by default: nothing deleted

    threads = [threading.Thread(target=visit, args=(i, s)) for i, s in enumerate(sessions)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i, s in enumerate(sessions):
        own = [t for t in titles(s) if t.startswith("visitor ")]
        assert own == [f"visitor {i} picnic plan"], own
        assert "Water the office plants" in titles(s)
    assert len({s.box for s in sessions}) == 4
    assert ledger.remaining() == 50 - 8
    for s in sessions:
        s.close()


def test_two_workers_in_parallel_keep_their_copies_apart(env):
    from personal_agent.ui.worker import ChatWorker

    limits = DemoLimits(max_concurrent=4)
    ledger, concurrency = DailyLedger(env["root"] / "usage.json", 50), Concurrency(4)
    boxes = [new_sandbox(env["root"]) for _ in range(2)]
    workers = [ChatWorker(lambda c, w, box=box: DemoChatSession(box, c, w, limits, SessionQuota(20), ledger,
                                                                 concurrency)) for box in boxes]
    for i, worker in enumerate(workers):
        assert worker.ready.wait(30) and worker.submit(f"add a to-do called only in copy {i}")
    for worker in workers:
        deadline = threading.Event()
        while worker.busy and not deadline.wait(0.05):
            pass
    results = [w.results() for w in workers]
    assert all(r and r[0].reply.text.startswith("Added #5") for r in results)
    from personal_agent.todos import TodoStore

    for i, box in enumerate(boxes):
        mine = [t.title for t in TodoStore(box / "todos.db").list() if t.title.startswith("only in copy")]
        assert mine == [f"only in copy {i}"]
    for worker in workers:
        worker.stop()


# --- the provider fails: reported, the demo key never shown ---

@pytest.mark.parametrize("error,says", [
    (litellm.RateLimitError("Rate limit reached for " + DEMO_KEY, model="groq/x", llm_provider="groq"),
     "The model is busy right now (rate limit), so this was not retried."),
    (litellm.Timeout("timed out", model="groq/x", llm_provider="groq"), "no answer within 30s"),
    (litellm.AuthenticationError("bad key " + DEMO_KEY, model="groq/x", llm_provider="groq"), "API key was rejected"),
])
def test_api_failures_are_reported_without_the_key(env, error, says):
    s = make(env)
    env["replies"][:] = [error] * 5
    reply = s.reply("I wonder what is still open for me today?")
    assert reply.kind == "error" and says in reply.text
    assert DEMO_KEY not in reply.text and DEV_KEY not in reply.text
    assert len(env["sent"]) == 1  # one try: no provider retries, and CrewAI's rate-limit retry is off in the demo
    s.close()


# --- the page ---

APP = Path(__file__).resolve().parents[1] / "demo" / "streamlit_app.py"


@pytest.fixture
def page(env):
    pytest.importorskip("streamlit", reason="the demo needs streamlit")
    from streamlit import config
    from streamlit.testing.v1 import AppTest

    config.set_option("server.address", "127.0.0.1")
    opened = []

    def open_page():
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.run()
        opened.append(at)
        return at

    yield open_page
    for at in opened:
        worker = at.session_state["worker"] if "worker" in at.session_state else None
        if worker is not None:
            worker.stop()


def _wait_idle(at):
    worker = at.session_state["worker"]
    assert worker.ready.wait(30)
    done = threading.Event()
    while worker.busy and not done.wait(0.05):
        pass
    at.run()
    assert not at.exception, at.exception


def test_the_page_shows_the_notice_and_answers_from_its_own_copy(page, env):
    at = page()
    _wait_idle(at)
    [notice] = [i.value for i in at.info if i.value.startswith("Hosted demo:")]
    assert "sent to Groq" in notice and "Wikipedia" in notice and "sensitive personal information" in notice
    assert len(notice) <= 160  # one quiet line under the greeting, not a block of text
    at.chat_input[0].set_value("show my to-dos").run()
    _wait_idle(at)
    assert any("Water the office plants" in m.value for m in at.markdown)
    box = at.session_state["sandbox"]
    assert Path(box).parent == env["root"]
    page_text = " ".join(str(e.value) for kind in ("markdown", "caption", "info", "error") for e in getattr(at, kind))
    assert DEMO_KEY not in page_text and DEV_KEY not in page_text


def test_reset_gives_a_fresh_copy_and_keeps_the_count(page, env):
    at = page()
    _wait_idle(at)
    at.chat_input[0].set_value("add a to-do called test the reset").run()
    _wait_idle(at)
    old_box = Path(at.session_state["sandbox"])
    [reset] = [b for b in at.sidebar.button if "Reset demo data" in b.label]
    reset.click().run()
    _wait_idle(at)
    new_box = Path(at.session_state["sandbox"])
    assert new_box != old_box and not old_box.exists()
    at.chat_input[0].set_value("show my to-dos").run()
    _wait_idle(at)
    assert not any("test the reset" in m.value for m in at.markdown)
    assert at.session_state["quota"].used == 2


def test_the_page_stops_without_the_demo_key(page, env, monkeypatch):
    monkeypatch.delenv(DEMO_KEY_ENV)
    at = page()
    assert any("GROQ_DEMO_API_KEY secret is missing" in e.value for e in at.error)
    assert "worker" not in at.session_state


def test_the_page_stops_when_the_demo_folder_is_unsafe(page, monkeypatch):
    monkeypatch.setenv("PA_DEMO_ROOT", str(WORKSPACE_DIR))
    at = page()
    assert any("not configured safely" in e.value for e in at.error)
    assert "worker" not in at.session_state


def test_the_private_app_does_not_load_the_demo():
    text = (PROJECT_ROOT / "src" / "personal_agent" / "ui" / "app.py").read_text(encoding="utf-8")
    assert "personal_agent.demo" not in text
    assert sandbox_module.ROOT_NAME == "personal-agent-demo"


def test_crewai_still_retries_rate_limits_outside_the_demo():
    """Documents what both apps switch off (agent.one_try_per_call). If this fails after an upgrade, CrewAI changed
    its retry: check that every model call is still tried once."""
    from crewai.llms.retry import run_with_rate_limit_retry

    calls = []

    def limited():
        calls.append(1)
        raise litellm.RateLimitError("limit", model="groq/x", llm_provider="groq")

    with pytest.raises(litellm.RateLimitError):
        run_with_rate_limit_retry(limited, sleep=lambda _s: None)
    assert len(calls) == 3


# --- the demo page is the private app's page (ui/page.py) with the demo's profile ---------------------------

def _all_text(at) -> str:
    return " ".join(str(e.value) for kind in ("markdown", "caption", "info", "error", "warning", "success", "title",
                                              "header") for e in getattr(at, kind))


def _send(at, text):
    at.chat_input[0].set_value(text).run()
    _wait_idle(at)


def test_the_demo_has_the_private_apps_layout_and_only_its_own_features(page, env):
    at = page()
    _wait_idle(at)
    text = _all_text(at)
    assert at.title[0].value == "Welcome to Personal Agent" and "Personal Agent" in at.sidebar.header[0].value
    assert "Qwen 3.8 27B \u00b7 Cloud" in text and "Cloud model ready" in text
    assert "Hosted demo: your messages" in text and "sent to Groq" in text
    keys = {b.key for b in at.button} | {b.key for b in at.sidebar.button}
    assert {"nav_new", "nav_help", "nav_status", "nav_backups", "chats_toggle", "chats_search", "help",
            "demo_reset", "card_todo", "card_research", "card_note", "card_remember"} <= keys
    # nothing that does not work here: no local model health check, no pre-H1 cards
    assert not keys & {"health_refresh", "card_list", "card_ask"}
    assert len(at.segmented_control) == 0  # no Local/Cloud switch: everything runs in the cloud
    assert "Local model ready" not in text and "on this computer" not in text


def test_a_card_fills_the_message_box_and_help_lists_only_what_works(page, env):
    at = page()
    _wait_idle(at)
    at.button(key="card_todo").click().run()
    assert at.chat_input[0].value == "Add to my to-dos: "
    at.button(key="help").click().run()
    _wait_idle(at)
    help_text = _all_text(at).replace("\\", "")  # the page escapes Markdown characters such as "_"
    assert "show my to-dos" in help_text and "read note trip ideas" in help_text
    assert "memory status" in help_text and "forget memory" in help_text  # memory works here since H1
    # no contact secret in this test: help says research is off, naming the hosted setting
    assert "PA_DEMO_WEB_CONTACT" in help_text and "PERSONAL_AGENT_WEB_CONTACT" not in help_text
    assert "/cloud" not in help_text and "providers.toml" not in help_text  # nothing from the private app
    assert at.session_state["quota"].used == 0  # help is free


def test_new_chat_keeps_the_visitors_data_and_lists_the_old_chat(page, env):
    at = page()
    _wait_idle(at)
    _send(at, "add a to-do called bring the snacks")
    box = at.session_state["sandbox"]
    at.sidebar.button(key="nav_new").click().run()
    _wait_idle(at)
    assert at.session_state["sandbox"] == box and at.session_state["chat_id"] == 2
    assert any("bring the snacks" in b.label for b in at.sidebar.button if (b.key or "").startswith("chatrow_btn"))
    _send(at, "show my to-dos")
    assert any("bring the snacks" in m.value for m in at.markdown)


def test_plain_questions_stream_from_groq_with_the_demo_prompt_and_no_tools(page, env, monkeypatch):
    from types import SimpleNamespace

    from personal_agent.demo.session import HOSTED_CHAT_PROMPT

    gate = threading.Event()
    streamed = []

    def chunk(text):
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])

    def fake_stream(**kwargs):
        streamed.append(kwargs)
        yield chunk("Octopuses have ")
        gate.wait(10)  # the page draws the partial reply while it waits
        yield chunk("three hearts.")

    monkeypatch.setattr(litellm, "completion", fake_stream)
    at = page()
    _wait_idle(at)
    at.chat_input[0].set_value("Tell me a fun fact about octopuses").run()
    worker = at.session_state["worker"]
    try:
        deadline = threading.Event()
        while (worker.progress() is None or not worker.progress().text) and not deadline.wait(0.05):
            pass
        at.run()
        [stream] = [m.value for m in at.markdown if 'class="pa-stream"' in m.value]
        assert "Octopuses" in stream and 'class="pa-caret"' in stream
    finally:
        gate.set()
    _wait_idle(at)
    assert any("Octopuses have three hearts." in m.value for m in at.markdown)
    assert any("Cloud model" in m.value for m in at.markdown)  # the reply's chip
    [request] = streamed
    assert request["stream"] is True and "tools" not in request and request["api_key"] == DEMO_KEY
    assert request["messages"][0] == {"role": "system", "content": HOSTED_CHAT_PROMPT}
    assert request["model"] == "groq/qwen/qwen3.8-27b"


def test_delete_shows_the_approval_card_and_no_keeps_the_todo(page, env):
    at = page()
    _wait_idle(at)
    worker = at.session_state["worker"]
    at.chat_input[0].set_value("delete #2").run()
    done = threading.Event()
    while worker.pending_confirmation() is None and not done.wait(0.05):
        pass
    at.run()
    [card] = [m.value for m in at.markdown if "Needs your OK" in m.value]
    assert "Delete to-do #2 [ ] Book a meeting room for the Friday demo?" in card
    at.button(key="confirm_no").click().run()
    _wait_idle(at)
    assert any("was not deleted" in m.value for m in at.markdown)
    from personal_agent.todos import TodoStore

    assert "Book a meeting room for the Friday demo" in [t.title for t in TodoStore(
        Path(at.session_state["sandbox"]) / "todos.db").list()]


def test_two_visitors_on_the_page_have_separate_copies(page, env):
    first, second = page(), page()
    _wait_idle(first), _wait_idle(second)
    _send(first, "add a to-do called only for the first visitor")
    _send(second, "show my to-dos")
    assert first.session_state["sandbox"] != second.session_state["sandbox"]
    assert not any("only for the first visitor" in m.value for m in second.markdown)


def test_the_hosted_theme_file_matches_the_private_theme():
    import tomllib

    from personal_agent.ui.theme import OPTIONS

    data = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    flat = {}
    for table, values in data.items():
        for key, value in values.items():
            if isinstance(value, dict):
                for sub, v in value.items():
                    flat[f"{table}.{key}.{sub}"] = v
            else:
                flat[f"{table}.{key}"] = value
    assert {k: str(v).lower() if isinstance(v, bool) else v for k, v in flat.items()} == OPTIONS


def test_g28_each_visitor_has_their_own_tasks(page, env):
    first, second = page(), page()
    services = []
    for at in (first, second):
        _wait_idle(at)
        next(b for b in at.sidebar.button if b.label == "Tasks").click().run()
        assert not at.exception, at.exception
        services.append(at.session_state["task_service"])
    a, b = services
    assert (a.app, b.app) == ("hosted", "hosted") and a.store.owner != b.store.owner
    assert a.store.db_path.parent == Path(first.session_state["sandbox"])  # inside the visitor's own sandbox
    assert a.store.db_path != b.store.db_path
