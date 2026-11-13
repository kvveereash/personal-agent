"""The web UI: the one-message adapter (ChatSession.reply), the worker thread, the launcher and
the Streamlit page. The model is faked, memory uses FakeIndex, and the page runs in-process
with Streamlit's AppTest (no server), so nothing touches the network or the real workspace.
Only the page tests need Streamlit (the `ui` extra); without it they are skipped.
"""

import os
import re
import threading
import time
from types import SimpleNamespace

import pytest
from memfakes import FakeIndex

import personal_agent.chat as chat
from personal_agent.__main__ import main
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.ui import launch
from personal_agent.ui import worker as backend

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]
FAKE_KEY = "gsk_FAKE_UI_SECRET_1234567890"


class FakeAssistant:
    """Records requests; answers 'fake answer: <request>'. `fail` raises instead; `gate` blocks."""

    fail: Exception | None = None
    gate: threading.Event | None = None
    asked: list = []

    def __init__(self, provider, tools_factory):
        self.provider = provider
        self.tools_factory = tools_factory

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        FakeAssistant.asked.append(request)
        if FakeAssistant.gate is not None:
            FakeAssistant.gate.wait(10)
        if FakeAssistant.fail is not None:
            raise FakeAssistant.fail
        return f"fake answer: {request}"


@pytest.fixture(autouse=True)
def fresh_fakes(monkeypatch):
    FakeAssistant.fail, FakeAssistant.gate, FakeAssistant.asked = None, None, []
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])  # Ollama "running", no request


def session(tmp_path, confirm=lambda q: False, write=None, **kwargs):
    return chat.ChatSession(SETTINGS, LOCAL, confirm, write or (lambda _t: None), assistant_factory=FakeAssistant,
                            workspace=tmp_path, index_factory=lambda *_: FakeIndex(), **kwargs)


def factory(tmp_path):
    return lambda confirm, write: session(tmp_path, confirm, write)


def wait(predicate, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return False


# --- ChatSession: one message at a time, through the existing pipeline ---------------------------------

def test_a_message_reaches_the_existing_pipeline(tmp_path):
    s = session(tmp_path)
    result = s.reply("summarise our plan")
    assert (result.kind, result.text) == ("answer", "fake answer: summarise our plan")
    assert FakeAssistant.asked == ["summarise our plan"]
    assert s.service.count_turns() == 2  # the question and the answer, saved like the CLI does
    s.close()


def test_help_commands_and_remember_that_are_handled_by_code(tmp_path):
    s = session(tmp_path)
    assert s.reply("help").kind == "help"
    assert s.reply("memory status").kind == "command"
    saved = s.reply("remember that I prefer tea")
    assert saved.kind == "answer" and "tea" in saved.text
    assert FakeAssistant.asked == []  # none of these reached the model
    s.close()


def test_too_long_and_failed_requests_become_safe_error_replies(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    s = session(tmp_path)
    assert s.reply("x" * (chat.MAX_REQUEST_CHARS + 1)).kind == "error"
    FakeAssistant.fail = ConnectionError("refused")
    down = s.reply("hello")
    assert down.kind == "error" and "Is Ollama running?" in down.text
    FakeAssistant.fail = RuntimeError(f"upstream said {FAKE_KEY}")
    leaked = s.reply("hello again")
    # 2026-11-13 hardening: the error's own text is never shown, so the key never reaches the reply at all
    assert leaked.kind == "error" and "(RuntimeError), so nothing was answered." in leaked.text
    for leak in (FAKE_KEY, "upstream said", "[REDACTED]", "Traceback", 'File "'):
        assert leak not in leaked.text
    s.close()


def test_preflight_failure_raises_before_anything_is_built(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: None)
    with pytest.raises(chat.ChatUnavailable, match="Ollama is not reachable"):
        chat.ChatSession(SETTINGS, LOCAL, lambda q: False,
                         assistant_factory=lambda *a, **k: pytest.fail("assistant must not be built"),
                         workspace=tmp_path)
    assert not (tmp_path / "todos.db").exists()


def test_the_cli_output_is_unchanged(tmp_path):
    inputs = iter(["hi", "help", "exit"])
    out = []
    code = chat.run_chat(SETTINGS, LOCAL, read=lambda _p: next(inputs), write=out.append,
                         assistant_factory=FakeAssistant, workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    assert code == 0
    assert out.index("agent> (thinking...)") < out.index("agent> fake answer: hi")
    assert chat.HELP in out and out[-1] == "Goodbye."


# --- ChatWorker: its own thread, progress, confirmations, isolation ------------------------------------

def test_worker_answers_on_its_own_thread_and_reports_progress(tmp_path):
    FakeAssistant.gate = threading.Event()
    w = backend.ChatWorker(factory(tmp_path))
    assert w.ready.wait(10) and w.unavailable is None
    assert w.submit("slow question")
    assert w.busy and not w.submit("second question")  # one request at a time
    assert wait(lambda: w.progress() is not None and FakeAssistant.asked == ["slow question"])
    progress = w.progress()
    assert progress.request == "slow question" and "Thinking" in progress.stage
    FakeAssistant.gate.set()
    assert wait(lambda: not w.busy)
    [result] = w.results()
    assert result.reply.text == "fake answer: slow question" and result.seconds >= 0
    w.stop()


def test_confirmation_waits_for_the_person_and_no_means_no(tmp_path):
    w = backend.ChatWorker(factory(tmp_path))
    assert w.ready.wait(10)
    w.submit("hi")
    assert wait(lambda: not w.busy)
    w.results()
    w.submit("clear history")  # the existing command asks before deleting
    assert wait(lambda: w.pending_confirmation() is not None)
    assert "Delete all 2 saved conversation turns?" in w.pending_confirmation()
    w.answer_confirmation(False)
    assert wait(lambda: not w.busy)
    assert w.results()[0].reply.text.startswith("Not cleared")
    w.submit("clear history")
    assert wait(lambda: w.pending_confirmation() is not None)
    w.answer_confirmation(True)
    assert wait(lambda: not w.busy)
    assert w.results()[0].reply.text == "Conversation history cleared (2 turns deleted)."
    w.stop()


def test_an_unanswered_confirmation_counts_as_no(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "CONFIRM_TIMEOUT_S", 0.2)
    w = backend.ChatWorker(factory(tmp_path))
    assert w.ready.wait(10)
    w.submit("hi")
    assert wait(lambda: not w.busy)
    w.results()
    w.submit("clear history")
    assert wait(lambda: not w.busy)
    assert w.results()[0].reply.text.startswith("Not cleared")
    w.stop()


def test_worker_reports_a_chat_that_cannot_start(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: None)
    w = backend.ChatWorker(factory(tmp_path))
    assert w.ready.wait(10)
    assert "Ollama is not reachable" in w.unavailable
    assert not w.submit("hello")


def test_research_progress_names_the_search_and_the_page(tmp_path):
    w = backend.ChatWorker(factory(tmp_path))
    assert w.ready.wait(10)
    log = w._session.research.new_request("research python")
    w._session.active_log = log
    assert w._stage(model=True).startswith("Thinking")  # nothing searched yet
    assert w._done(model=True) == ()
    log.queries.append("python uses")
    assert w._stage(model=True) == "Searched the web for: python uses"
    log.pages.append(SimpleNamespace(url="https://en.wikipedia.org/wiki/Python"))
    assert w._done(model=True) == ("Searched the web for: python uses", "Read https://en.wikipedia.org/wiki/Python")
    assert w._done(model=False) == ()  # handled by code: no research steps
    w._session.active_log = None
    w.stop()


def test_the_model_flag_is_set_only_while_a_model_answers(tmp_path, monkeypatch):
    s = session(tmp_path)
    seen = {}

    def record(name, result):
        def call(*args, **kwargs):
            seen[name] = s.using_model
            return result
        return call

    s.assistant.ask = record("agent", "agent answer")
    s.assistant.chat = record("chat", "chat answer")
    s.assistant.research = record("research", "research answer")
    s.commands["memory status"] = record("command", "status")
    monkeypatch.setattr(chat, "about_reply", record("about", "I'm Personal Agent."))
    requests = ["help", "memory status", "who are you?", "remember that I prefer tea", "hello", "summarise our plan"]
    for request in requests + (["research python"] if s.research is not None else []):
        s.reply(request)
        assert s.using_model is False  # reset after every request
    expected = {"command": False, "about": False, "chat": True, "agent": True}
    assert seen == (expected | {"research": True} if s.research is not None else expected)
    s.close()


def test_progress_mentions_the_model_only_while_it_is_used(tmp_path):
    w = backend.ChatWorker(factory(tmp_path))
    assert w.ready.wait(10)
    gate = threading.Event()
    w._session.commands["memory status"] = lambda _arg: gate.wait(10) and "status"
    w.submit("memory status")  # handled by code: no model
    assert wait(lambda: w.progress() is not None)
    progress = w.progress()
    assert progress.stage == "Handling your request..." and not progress.model
    gate.set()
    assert wait(lambda: not w.busy)
    w.results()
    FakeAssistant.gate = threading.Event()
    w.submit("summarise our plan")  # the full agent
    assert wait(lambda: FakeAssistant.asked == ["summarise our plan"])
    progress = w.progress()
    assert progress.stage == "Thinking with the local model..." and progress.model
    FakeAssistant.gate.set()
    assert wait(lambda: not w.busy)
    w.stop()


def test_two_workers_never_share_a_session(tmp_path):
    a, b = backend.ChatWorker(factory(tmp_path / "a")), backend.ChatWorker(factory(tmp_path / "b"))
    assert a.ready.wait(10) and b.ready.wait(10)
    assert a._session.session_id != b._session.session_id
    a.submit("only in a")
    assert wait(lambda: not a.busy)
    assert [r.request for r in a.results()] == ["only in a"] and b.results() == []
    a.stop()
    b.stop()


# --- launcher -------------------------------------------------------------------------------------------

def test_the_ui_listens_on_localhost_without_usage_statistics():
    cmd = launch.streamlit_command(8600)
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--server.port") + 1] == "8600"
    assert cmd[cmd.index("--browser.gatherUsageStats") + 1] == "false"
    assert cmd[cmd.index("run") + 1] == str(launch.APP) and launch.APP.exists()


def test_run_ui_starts_streamlit_and_explains_how_to_stop(monkeypatch):
    monkeypatch.setattr(launch.importlib.util, "find_spec", lambda name: object())  # installed or not
    seen, out = [], []
    assert launch.run_ui(8600, call=lambda cmd, env: seen.append((cmd, env)) or 0, out=out.append) == 0
    assert seen[0][0] == launch.streamlit_command(8600)
    assert seen[0][1]["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"
    assert "http://127.0.0.1:8600" in out[0] and "Ctrl+C" in out[0]


def test_run_ui_without_streamlit_explains_the_install(monkeypatch):
    monkeypatch.setattr(launch.importlib.util, "find_spec", lambda name: None)
    out = []
    assert launch.run_ui(call=lambda *a, **k: pytest.fail("must not start"), out=out.append) == 1
    assert '-e ".[dev,ui]"' in out[0]


def test_ui_subcommand_passes_the_port(monkeypatch):
    seen = []
    monkeypatch.setattr(launch, "run_ui", lambda port: seen.append(port) or 0)
    assert main(["ui", "--port", "8600"]) == 0
    assert seen == [8600]


# --- the Streamlit page (AppTest, in-process) -----------------------------------------------------------

@pytest.fixture
def streamlit_test():
    pytest.importorskip("streamlit", reason="the web UI needs the ui extra")
    from streamlit import config
    from streamlit.testing.v1 import AppTest

    return AppTest, config


@pytest.fixture
def page(tmp_path, monkeypatch, streamlit_test):
    """A function that opens a fresh browser session on the page, with fake backends."""
    AppTest, st_config = streamlit_test
    st_config.set_option("server.address", "127.0.0.1")
    monkeypatch.setattr(backend, "start_worker", lambda settings: backend.ChatWorker(factory(tmp_path)))
    monkeypatch.setattr(backend, "check_health", lambda settings: backend.Health(True, (), ()))
    opened = []

    def open_page():
        at = AppTest.from_file(str(launch.APP), default_timeout=30)
        at.run()
        assert not at.exception, at.exception
        assert at.session_state["worker"].ready.wait(10)
        at.run()  # the first run happened while the chat was still starting
        opened.append(at)
        return at

    yield open_page
    for at in opened:
        at.session_state["worker"].stop()
    st_config.set_option("server.address", None)


def send(at, text):
    at.chat_input[0].set_value(text).run()
    worker = at.session_state["worker"]
    assert wait(lambda: not worker.busy)
    at.run()
    assert not at.exception, at.exception


def texts(at):
    return [el.value for kind in ("markdown", "error", "warning", "code", "caption", "info", "success")
            for el in getattr(at, kind)]


def test_page_shows_the_conversation_and_readiness(page):
    at = page()
    assert at.title[0].value == "Welcome to Personal Agent"
    assert any("Local model ready" in s.value for s in at.sidebar.success)
    send(at, "hello there")
    users = [m for m in at.chat_message if m.name == "user"]
    bots = [m for m in at.chat_message if m.name == "assistant"]
    assert users[0].markdown[0].value == "hello there"
    assert bots[0].markdown[0].value == "fake answer: hello there"
    assert FakeAssistant.asked == ["hello there"]


def test_page_shows_errors_safely(page, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    at = page()
    FakeAssistant.fail = RuntimeError(f"boom {FAKE_KEY}")
    send(at, "hello")
    errors = [e.value for e in at.error]
    # 2026-11-13 hardening: the page shows the app's words and the error's type, never the error's own text
    assert errors and "(RuntimeError), so nothing was answered." in errors[0]
    assert not any(FAKE_KEY in t or "boom" in t or "Traceback" in t for t in texts(at))
    FakeAssistant.fail = ConnectionError("refused")
    send(at, "again")
    assert any("Is Ollama running?" in e.value for e in at.error)


def test_page_shows_verification_markers(page):
    at = page()
    send(at, "tell me about https://example.org/made-up")  # the answer echoes a link no tool returned
    assert any("unverified link" in w.value for w in at.warning)


def test_page_reports_problems_from_doctor(page, monkeypatch):
    problem = "Ollama is not reachable at http://localhost:11434."
    monkeypatch.setattr(backend, "check_health", lambda settings: backend.Health(False, (problem,), ()))
    at = page()
    assert any("Ollama is not reachable" in e.value for e in at.sidebar.error)


def test_exit_explains_how_to_stop_instead_of_asking_the_model(page):
    at = page()
    at.chat_input[0].set_value("exit").run()
    bots = [m for m in at.chat_message if m.name == "assistant"]
    assert "Ctrl+C" in bots[-1].markdown[0].value and "`python -m personal_agent ui`" in bots[-1].markdown[0].value
    assert FakeAssistant.asked == []


def unescape(text):
    return re.sub(r"\\(.)", r"\1", text)


def test_page_shows_help_and_command_replies_as_readable_text(page):
    at = page()
    send(at, "help")
    send(at, "memory status")
    assert not at.code  # no monospace code blocks: they wrapped mid-column in the chat bubble
    help_md, status_md = [m.markdown[0].value for m in at.chat_message if m.name == "assistant"]
    assert "**Examples:**" in help_md and "**Commands:**" in help_md
    assert '- `add "buy milk" to my to-dos`' in help_md and "- `complete #1`" in help_md
    assert "- `memory restore NAME`: restore a saved copy \\(asks you first; " in help_md
    for line in chat.HELP.splitlines():  # nothing in the help text is lost
        for cell in re.split(r"\s+\|\s+|\s{2,}", line.strip()):
            assert cell.removesuffix(":") in unescape(help_md), cell
    assert status_md.startswith("**Backup:** ") and "**Semantic:** " in status_md and "**Backups:** " in status_md
    assert str(at.session_state["worker"]._session.service.backup.db_path) in unescape(status_md)  # a Windows path survives


def test_page_does_not_say_thinking_for_requests_handled_by_code(page):
    at = page()
    worker = at.session_state["worker"]
    gate = threading.Event()
    worker._session.commands["memory status"] = lambda _arg: gate.wait(10) and "status"
    try:
        at.chat_input[0].set_value("memory status").run()
        assert wait(lambda: worker.progress() is not None)
        at.run()
        assert any("Handling your request..." in m.value for m in at.markdown)
        assert not any("Thinking" in t or "120 s limit" in t for t in texts(at))
    finally:
        gate.set()
    assert wait(lambda: not worker.busy)
    at.run()
    FakeAssistant.gate = threading.Event()
    try:
        at.chat_input[0].set_value("summarise our plan").run()
        assert wait(lambda: FakeAssistant.asked == ["summarise our plan"])
        at.run()
        assert any("Thinking with the local model..." in m.value for m in at.markdown)
        assert any("120 s limit" in c.value for c in at.caption)
    finally:
        FakeAssistant.gate.set()
    assert wait(lambda: not worker.busy)


def test_the_agent_shows_its_research_steps_safely(page):
    at = page()
    worker = at.session_state["worker"]
    FakeAssistant.gate = threading.Event()
    try:
        at.chat_input[0].set_value("summarise our plan").run()
        assert wait(lambda: FakeAssistant.asked == ["summarise our plan"])
        log = worker._session.research.new_request("summarise our plan")
        log.queries.append("<img src=x onerror=alert(1)> costs $5")  # web-derived text is data, not HTML
        worker._session.active_log = log
        at.run()
        [panel] = [m.value for m in at.markdown if 'class="pa-steps"' in m.value]
        assert panel.count('class="pa-step-done"') == 1  # the finished search is not repeated as current
        assert '<li class="pa-step-now"><span class="pa-step-title">Thinking with the local model...</span></li>' in panel
        log.pages.append(SimpleNamespace(url="https://en.wikipedia.org/wiki/Python"))
        at.run()
        [panel] = [m.value for m in at.markdown if 'class="pa-steps"' in m.value]
        assert ('<li class="pa-step-done"><span class="pa-step-title">Searched the web</span><span class="pa-step-meta">'
                '&lt;img src=x onerror=alert(1)&gt; costs &#36;5</span><span class="pa-step-pill">Done</span></li>') in panel
        assert ('<li class="pa-step-done"><span class="pa-step-title">Read a page</span><span class="pa-step-meta">'
                'en.wikipedia.org/wiki/Python</span><span class="pa-step-pill">Done</span></li>') in panel
        assert '<li class="pa-step-now"><span class="pa-step-title">Writing the answer from 1 page(s) read</span></li>' in panel
        assert '<span class="pa-shimmer">Researching</span>' in panel
        assert "<img" not in panel and 'class="pa-timer"' in panel
    finally:
        worker._session.active_log = None
        FakeAssistant.gate.set()
    assert wait(lambda: not worker.busy)


def test_a_reply_that_finishes_mid_redraw_still_appears(page, monkeypatch):
    """A request that finishes between the page's look at the worker and the end of the redraw (a 0.1 s reply
    from code, 2026-10-29) must not leave "Working on it..." and a disabled message box until the next click."""
    at = page()
    worker = at.session_state["worker"]
    FakeAssistant.gate = threading.Event()
    try:
        at.chat_input[0].set_value("summarise our plan").run()
        assert wait(lambda: FakeAssistant.asked == ["summarise our plan"])
    finally:
        FakeAssistant.gate.set()
    assert wait(lambda: not worker.busy)  # done: its result is queued and not yet shown
    looks, collected, real_results = [], [], worker.results

    def busy(self):  # the redraw's first look sees the request running; every later look sees it done
        looks.append(1)
        return len(looks) == 1

    def results():  # and the result is queued just after the redraw collected (none of) them
        collected.append(1)
        return [] if len(collected) == 1 else real_results()

    monkeypatch.setattr(backend.ChatWorker, "busy", property(busy))
    monkeypatch.setattr(worker, "results", results)
    at.run()
    assert not at.exception, at.exception
    replies = [m.markdown[0].value for m in at.chat_message if m.name == "assistant" and m.markdown]
    assert replies[-1] == "fake answer: summarise our plan"
    assert not at.chat_input[0].disabled
    assert "Working on it..." not in texts(at)


def test_two_browser_sessions_do_not_share_history(page):
    first, second = page(), page()
    send(first, "only in the first session")
    second.run()
    assert any("only in the first session" in t for t in texts(first))
    assert not any("only in the first session" in t for t in texts(second))
    assert first.session_state["worker"] is not second.session_state["worker"]


def test_page_refuses_to_run_on_a_network_address(page, streamlit_test):
    AppTest, st_config = streamlit_test
    st_config.set_option("server.address", "0.0.0.0")
    at = AppTest.from_file(str(launch.APP), default_timeout=30)
    at.run()
    assert any("only runs on this computer" in e.value for e in at.error)
    assert "worker" not in at.session_state


def test_page_never_loads_the_real_env_file(page):
    before = dict(os.environ)
    page()
    assert {k: v for k, v in os.environ.items() if k.endswith("_API_KEY")} == \
        {k: v for k, v in before.items() if k.endswith("_API_KEY")}


# --- the page's layout: welcome cards, shortcuts, this chat's questions ---------------------------------

def test_welcome_cards_fill_the_message_box_without_sending(page):
    at = page()
    assert [b.label for b in at.button if b.key.startswith("card_")] == [
        "Add a to-do", "Research a topic", "Save a note", "Remember something"]
    at.button(key="card_remember").click().run()
    assert at.chat_input[0].value == "Remember that "  # put in the box for the person to finish
    assert FakeAssistant.asked == [] and not [m for m in at.chat_message if m.name == "user"]
    send(at, "remember that I prefer tea")
    assert not at.title and not [b for b in at.button if b.key.startswith("card_")]  # the welcome is gone


def test_shortcuts_run_commands_without_the_model(page):
    at = page()
    at.sidebar.button(key="nav_status").click().run()
    worker = at.session_state["worker"]
    assert wait(lambda: not worker.busy)
    at.run()
    at.button(key="help").click().run()
    assert wait(lambda: not worker.busy)
    at.run()
    users = [m.markdown[0].value for m in at.chat_message if m.name == "user"]
    bots = [m.markdown[0].value for m in at.chat_message if m.name == "assistant"]
    assert users == ["memory status", "help"]
    assert bots[0].startswith("**Backup:**") and "**Commands:**" in bots[1]
    assert FakeAssistant.asked == []


def test_memory_shortcuts_need_the_memory_commands(page, monkeypatch):
    monkeypatch.setattr(backend.ChatWorker, "has_command", lambda self, name: False)
    at = page()
    keys = [b.key for b in at.sidebar.button]
    assert "nav_help" in keys and "nav_status" not in keys and "nav_backups" not in keys


def chat_rows(at):
    return [b.label for b in at.button if b.key and b.key.startswith("chatrow_btn_")]


def test_the_sidebar_lists_this_tabs_chats_by_their_first_question(page):
    at = page()
    assert at.button(key="chats_toggle").label == "Chats (0)"
    assert any("Your chats in this tab appear here" in c.value for c in at.sidebar.caption)
    send(at, "first question")
    send(at, "a follow-up in the same chat")
    assert at.button(key="chats_toggle").label == "Chats (1)"
    assert chat_rows(at) == ["first question"]  # one chat, named by its first question
    assert at.button(key="chatrow_btn_0").disabled  # the open chat: highlighted, nothing to open


def test_new_chat_keeps_the_old_chat_and_it_opens_again(page):
    """2026-10-30: "when I create a new chat the old chat is gone". It stays in Chats, and opens as it was."""
    at = page()
    send(at, "first chat question")
    at.button(key="nav_new").click().run()
    assert at.session_state["worker"].ready.wait(10)
    at.run()
    assert at.title[0].value == "Welcome to Personal Agent"  # a fresh screen
    assert chat_rows(at) == ["first chat question"]  # the old chat is still there
    send(at, "second chat question")
    assert chat_rows(at) == ["second chat question", "first chat question"]  # newest first
    at.button(key="chatrow_btn_1").click().run()  # open the first chat again
    users = [m.markdown[0].value for m in at.chat_message if m.name == "user"]
    bots = [m.markdown[0].value for m in at.chat_message if m.name == "assistant"]
    assert users == ["first chat question"] and bots == ["fake answer: first chat question"]
    assert at.button(key="chatrow_btn_1").disabled and not at.button(key="chatrow_btn_0").disabled
    send(at, "back in the first chat")  # a new message goes into the chat that is open
    assert [m.markdown[0].value for m in at.chat_message if m.name == "user"] == [
        "first chat question", "back in the first chat"]
    at.button(key="chatrow_btn_0").click().run()
    assert [m.markdown[0].value for m in at.chat_message if m.name == "user"] == ["second chat question"]


def test_chats_cannot_be_switched_while_a_reply_runs(page):
    at = page()
    send(at, "first chat question")
    at.button(key="nav_new").click().run()
    assert at.session_state["worker"].ready.wait(10)
    at.run()
    worker = at.session_state["worker"]
    FakeAssistant.gate = threading.Event()
    try:
        at.chat_input[0].set_value("summarise our plan").run()
        assert wait(lambda: FakeAssistant.asked[-1:] == ["summarise our plan"])
        at.run()
        assert all(b.disabled for b in at.button if b.key and b.key.startswith("chatrow_btn_"))
        assert at.button(key="nav_new").disabled
    finally:
        FakeAssistant.gate.set()
    assert wait(lambda: not worker.busy)
    at.run()
    assert [m.markdown[0].value for m in at.chat_message if m.name == "assistant"] == ["fake answer: summarise our plan"]


def test_chat_titles_are_plain_text(page):
    at = page()
    send(at, "remember that my file is plan_v2.txt")  # underscores are not markup and must stay
    assert [unescape(label) for label in chat_rows(at)] == ["remember that my file is plan_v2.txt"]
    assert chat_rows(at)[0] == "remember that my file is plan\\_v2\\.txt"  # escaped, so Markdown leaves it as typed


def test_search_finds_chats_by_anything_said_in_them(page):
    at = page()
    send(at, "add a to-do called buy milk")
    at.button(key="nav_new").click().run()
    assert at.session_state["worker"].ready.wait(10)
    at.run()
    send(at, "show my to-dos")
    at.button(key="chats_search").click().run()
    at.text_input(key="chats_filter").input("MILK").run()  # the second chat's reply lists the milk to-do too
    assert chat_rows(at) == ["show my to\\-dos", "add a to\\-do called buy milk"]
    at.text_input(key="chats_filter").input("called buy").run()
    assert chat_rows(at) == ["add a to\\-do called buy milk"]
    at.text_input(key="chats_filter").input("weather").run()
    assert chat_rows(at) == [] and any("No chat matches." in c.value for c in at.sidebar.caption)


def test_the_chats_section_folds(page):
    at = page()
    send(at, "first question")
    at.button(key="chats_toggle").click().run()
    assert chat_rows(at) == []
    at.button(key="chats_toggle").click().run()
    assert chat_rows(at) == ["first question"]


def test_new_chat_starts_fresh_and_keeps_saved_data(page):
    at = page()
    assert at.button(key="nav_new").disabled  # nothing to keep yet
    send(at, "add a to-do called water the plants")
    old = at.session_state["worker"]
    at.button(key="nav_new").click().run()
    new = at.session_state["worker"]
    assert new is not old and not at.session_state["messages"]
    assert new.ready.wait(10)
    at.run()
    send(at, "show my to-dos")
    assert any("water the plants" in m.value for m in at.markdown)  # the to-do list itself was not touched
    old.stop()


def test_the_sidebar_rows_glide_and_respect_reduced_motion():
    from personal_agent.ui import theme

    css = theme.CSS
    for i in range(8):
        assert f".st-key-chats:has(.st-key-chatrow_{i}:hover)::before {{ transform: translateY({i * 33}px); }}" in css
    assert ".st-key-chats:has([class*=\"st-key-chatrow_\"]:hover)::before { opacity: 1; }" in css
    reduced = css.split("@media (prefers-reduced-motion: reduce)")[1].split("@media")[0]
    assert ".st-key-chats::before" in reduced
    assert "st-key-recent" not in css


def test_the_mark_is_a_local_ai_sparkle_icon():
    # The avatar and sidebar mark use Material Symbols, the icon font Streamlit serves locally.
    from personal_agent.ui import theme

    css = " ".join(theme.CSS.split())
    assert 'content: "auto_awesome";' in css and 'font-family: "Material Symbols Rounded";' in css
    assert 'content: "PA"' not in css
    assert not re.search(r"https?://|@import|<link|url\(", theme.CSS)  # nothing loaded from elsewhere


def test_the_message_box_names_the_model(page):
    at = page()
    assert any("Model: qwen3.5:2b (on this computer)" in c.value for c in at.caption)


# --- components after beautifului.dev: reply chips, loading state, approval card, source tiles ----------

def chips(at):
    return [m.value for m in at.markdown if 'class="pa-chips"' in m.value]


def test_a_reply_shows_how_it_was_made_and_how_long_it_took(page):
    at = page()
    send(at, "help")
    send(at, "hello there")
    code_chips, agent_chips = chips(at)
    assert ">Handled by code</span>" in code_chips and 'class="pa-chip pa-chip-time"' in code_chips
    assert ">Agent with tools</span>" in agent_chips and re.search(r">\d+\.\d s</span>", agent_chips)
    assert "Checked by code" not in code_chips + agent_chips
    assert [m for m in at.chat_message if m.name == "user"][0].markdown[0].value == "help"  # no chips on my words


def test_a_model_reply_names_its_model_and_a_code_reply_does_not(page):
    """G0.4a: the model that wrote an answer is shown under it, so a change of model is never silent."""
    at = page()
    send(at, "help")
    send(at, "hello there")
    code_chips, agent_chips = chips(at)
    assert 'class="pa-chip pa-chip-model"' not in code_chips
    model = re.search(r'class="pa-chip pa-chip-model">.*?</span>([^<]+)</span>', agent_chips)
    assert model and model.group(1).strip()


def test_a_reply_that_code_corrected_says_so(page, monkeypatch):
    two = "DNA carries genetic instructions. It is a double helix."
    monkeypatch.setattr(FakeAssistant, "chat", lambda self, request, **kwargs: two, raising=False)
    at = page()
    send(at, "In one sentence, what is DNA?")
    [row] = chips(at)
    assert ">Local model</span>" in row and ">Checked by code</span>" in row
    assert 'title="kept the first 1 of 2 sentences"' in row
    bot = [m for m in at.chat_message if m.name == "assistant"][-1]
    assert bot.markdown[0].value == "DNA carries genetic instructions."


def test_the_result_carries_the_route_and_the_corrections(tmp_path):
    worker = backend.ChatWorker(factory(tmp_path))
    try:
        assert worker.ready.wait(10) and worker.submit("help")
        assert wait(lambda: not worker.busy)
        [result] = worker.results()
        assert result.route == "code" and result.corrections == ()
    finally:
        worker.stop()


def test_checked_sources_become_tiles_with_safe_text(page, monkeypatch):
    """The pages the research tools really read become tiles; the list itself is built by the app's own check
    (research.finalize_answer), as in a real research reply. Page titles are web text: data, not HTML."""
    from personal_agent.web import Page

    def ask(self, request, **kwargs):
        log = at.session_state["worker"]._session.active_log
        for page_read in (Page("https://en.wikipedia.org/wiki/Python_(programming_language)", "Python (programming language)"),
                          Page("https://www.example.org/a?b=1&c=2", "<img src=x onerror=alert(1)> $5")):
            log.pages.append(page_read)
            log.allow(page_read.url)
        return "Python is a programming language [https://en.wikipedia.org/wiki/Python_(programming_language)]."

    monkeypatch.setattr(FakeAssistant, "ask", ask)
    at = page()
    send(at, "summarise our plan")
    [block] = [m.value for m in at.markdown if 'class="pa-sources-block"' in m.value]
    assert '<span class="pa-count">2</span>' in block
    assert 'href="https://en.wikipedia.org/wiki/Python_(programming_language)"' in block
    assert '<span class="pa-source-site">en.wikipedia.org</span>' in block
    assert '<span class="pa-source-site">example.org</span>' in block  # "www." dropped
    assert 'href="https://www.example.org/a?b=1&amp;c=2"' in block
    assert "&lt;img src=x onerror=alert(1)&gt; &#36;5" in block and "<img" not in block
    assert 'rel="noopener noreferrer"' in block
    assert block.count('<div class="pa-ctx">') == 2  # one context card per page read
    assert '<span class="pa-ctx-title">Python (programming language)</span>' in block
    assert re.search(r'<span class="pa-ctx-badge pa-tone-[0-2]">E</span><span class="pa-source-site">en\.wikipedia\.org', block)
    assert not any("Sources checked:" in m.value for m in at.markdown)  # shown once, as cards


def test_a_source_line_the_tools_never_returned_is_never_a_tile(page, monkeypatch):
    """A "Sources checked" list written by the model: its links are marked unverified, so they stay text."""
    answer = "Python is a language.\n\nSources checked:\n- Python: https://en.wikipedia.org/wiki/Python\n"
    monkeypatch.setattr(FakeAssistant, "ask", lambda self, request, **kwargs: answer)
    at = page()
    send(at, "summarise our plan")
    assert not any('class="pa-sources-block"' in m.value for m in at.markdown)
    assert any("unverified link" in t for t in texts(at))


def test_the_loading_state_shows_dots_only_while_a_model_answers(page):
    at = page()
    worker = at.session_state["worker"]
    FakeAssistant.gate = threading.Event()
    try:
        at.chat_input[0].set_value("summarise our plan").run()
        assert wait(lambda: FakeAssistant.asked == ["summarise our plan"])
        at.run()
        [panel] = [m.value for m in at.markdown if 'class="pa-activity"' in m.value]
        assert 'class="pa-dots"' in panel and '<span class="pa-shimmer">' in panel and 'class="pa-timer"' in panel
    finally:
        FakeAssistant.gate.set()
    assert wait(lambda: not worker.busy)
    at.run()
    gate = threading.Event()
    worker._session.commands["memory status"] = lambda _arg: gate.wait(10) and "status"
    try:
        at.chat_input[0].set_value("memory status").run()
        assert wait(lambda: worker.progress() is not None)
        at.run()
        [panel] = [m.value for m in at.markdown if 'class="pa-activity"' in m.value]
        assert 'class="pa-dots"' not in panel  # handled by code: no waiting-for-the-model dots
    finally:
        gate.set()
    assert wait(lambda: not worker.busy)


def test_a_confirmation_is_an_approval_card_and_no_means_no(page):
    at = page()
    worker = at.session_state["worker"]
    send(at, "add a to-do called water the plants")
    at.chat_input[0].set_value("delete #1").run()
    assert wait(lambda: worker.pending_confirmation() is not None)
    at.run()
    [card] = [m.value for m in at.markdown if "Needs your OK" in m.value]
    assert '<div class="pa-approval-question">Delete to-do #1 [ ] water the plants?</div>' in card
    assert any("No answer within 5 minutes counts as No." in c.value for c in at.caption)
    at.button(key="confirm_no").click().run()
    assert wait(lambda: not worker.busy)
    at.run()
    bot = [m for m in at.chat_message if m.name == "assistant"][-1]
    assert "cancelled" in bot.markdown[0].value
    assert [t.title for t in worker._session.todos.list()] == ["water the plants"]


def test_the_new_parts_are_styled_and_respect_reduced_motion():
    from personal_agent.ui import theme

    for selector in (".pa-chip", ".pa-chip-checked", ".pa-dots", "a.pa-ctx-chip", ".pa-ctx-head", ".pa-step-pill",
                     ".pa-word", ".pa-caret", ".st-key-approval", "@keyframes pa-sweep", "@keyframes pa-word-in",
                     "@keyframes pa-spin"):
        assert selector in theme.CSS, selector
    reduced = theme.CSS.split("@media (prefers-reduced-motion: reduce)")[1].split("@media")[0]
    assert ".pa-dots i" in reduced and ".pa-shimmer" in reduced
    assert ".pa-word" in reduced and ".pa-caret" in reduced and ".pa-step-now::before" in reduced
    assert 'content: "\\2713"' in theme.CSS  # the check mark, not a stray character


def test_streaming_words_resolve_and_only_new_words_animate(page, monkeypatch):
    """The fast route's reply as it streams: escaped text, word by word; on each refresh only the words that
    arrived since the last one animate."""
    first, second = threading.Event(), threading.Event()

    def chat(self, request, on_text=None, **kwargs):
        on_text("Hello <b>there</b>")
        first.wait(10)
        on_text("Hello <b>there</b> friend, $5\nnext")
        second.wait(10)
        return "Hello there friend, $5 next"

    monkeypatch.setattr(FakeAssistant, "chat", chat, raising=False)
    at = page()
    worker = at.session_state["worker"]
    try:
        at.chat_input[0].set_value("why is the sky blue?").run()
        assert wait(lambda: (worker.progress() or SimpleNamespace(text="")).text == "Hello <b>there</b>")
        at.run()
        [stream] = [m.value for m in at.markdown if 'class="pa-stream"' in m.value]
        assert stream.count('class="pa-word"') == 2 and "&lt;b&gt;there&lt;/b&gt;" in stream and "<b>" not in stream
        assert 'class="pa-caret"' in stream
        first.set()
        assert wait(lambda: "friend" in worker.progress().text)
        at.run()
        [stream] = [m.value for m in at.markdown if 'class="pa-stream"' in m.value]
        assert stream.startswith('<div class="pa-stream">Hello &lt;b&gt;there&lt;/b&gt; <span class="pa-word"')
        assert stream.count('class="pa-word"') == 3  # "friend, ", "$5\n" and "next" only
        assert "&#36;5<br>" in stream and 'style="animation-delay:35ms"' in stream
    finally:
        first.set()
        second.set()
    assert wait(lambda: not worker.busy)
    at.run()
    bot = [m for m in at.chat_message if m.name == "assistant"][-1]
    assert bot.markdown[0].value == "Hello there friend, \\$5 next"  # the finished reply, as Markdown


def test_context_cards_show_the_page_excerpt_and_size(page, monkeypatch):
    """The full card (2026-10-30): the page's own description as the excerpt and how much text was fetched,
    from the request's research log; web text stays text."""
    from personal_agent.web import Page

    def ask(self, request, **kwargs):
        log = at.session_state["worker"]._session.active_log
        found = Page("https://en.wikipedia.org/wiki/Rayleigh_scattering", "Rayleigh scattering",
                     description="Scattering of light by <b>particles</b> much smaller than its wavelength.",
                     text="x" * 4812)
        log.pages.append(found)
        log.allow(found.url)
        return "Short wavelengths scatter more [https://en.wikipedia.org/wiki/Rayleigh_scattering]."

    monkeypatch.setattr(FakeAssistant, "ask", ask)
    at = page()
    send(at, "summarise our plan")
    [block] = [m.value for m in at.markdown if "Sources checked" in m.value and 'class="pa-ctx"' in m.value]
    assert '<span class="pa-ctx-size">4,812 characters</span>' in block
    assert ('<p class="pa-ctx-excerpt">Scattering of light by &lt;b&gt;particles&lt;/b&gt; much smaller than its '
            'wavelength.</p>') in block and "<b>" not in block
    result_sources = at.session_state["messages"][-1]["sources"]
    assert result_sources == [{"title": "Rayleigh scattering", "url": "https://en.wikipedia.org/wiki/Rayleigh_scattering",
                               "chars": 4812, "excerpt": "Scattering of light by <b>particles</b> much smaller than its wavelength."}]


def test_saved_memories_given_to_the_model_become_cards(page):
    at = page()
    send(at, "remember that I prefer green tea")
    send(at, "suggest a tea for this afternoon")
    [block] = [m.value for m in at.markdown if "Saved memories used" in m.value]
    assert '<span class="pa-count">1</span>' in block
    assert '<p class="pa-ctx-excerpt">I prefer green tea</p>' in block
    assert re.search(r"Saved memory #\d+</span><span class=\"pa-ctx-size\">18 characters</span>", block)
    assert "Memory #" in block and "<a " not in block  # a memory chip is a label, not a link


def test_nothing_from_one_request_carries_over_to_a_command(page):
    """A command answered without the model (help) shows no sources, memories or corrections of the request
    before it."""
    at = page()
    send(at, "remember that I prefer green tea")
    send(at, "suggest a tea for this afternoon")
    send(at, "help")
    last = at.session_state["messages"][-1]
    assert last["route"] == "code" and last["facts"] == [] and last["sources"] == [] and last["corrections"] == []


# --- cloud mode (cloud_gateway.py): chosen per message, checked, approved on the page, never left on ----------

def _groq_reply(text="Vector databases store embeddings and find similar items."):
    import litellm

    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": text}}])


@pytest.fixture
def fake_groq(monkeypatch):
    import litellm

    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    sent = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: sent.append(kwargs) or _groq_reply())
    return sent


def _mode(at):
    return at.segmented_control(key="mode")


def test_local_is_the_default_and_the_choice_goes_back_to_local(page, fake_groq):
    at = page()
    assert _mode(at).value == "Local (private)"
    _mode(at).set_value("Cloud").run()
    assert any("only this message goes to groq" in c.value for c in at.caption)
    at.chat_input[0].set_value("Explain vector databases in three sentences.").run()
    worker = at.session_state["worker"]
    assert wait(lambda: worker.pending_confirmation() is not None)
    at.run()
    question = worker.pending_confirmation()
    assert '"Explain vector databases in three sentences."' in question  # the exact text is shown first
    assert not fake_groq  # nothing sent before the person's "yes"
    worker.answer_confirmation(True)
    assert wait(lambda: not worker.busy)
    at.run()
    assert [m["messages"][1]["content"] for m in fake_groq] == ["Explain vector databases in three sentences."]
    bots = [m for m in at.chat_message if m.name == "assistant"]
    assert "Vector databases store embeddings" in bots[-1].markdown[0].value
    assert any("Cloud model, this message only" in m.value for m in at.markdown)
    assert _mode(at).value == "Local (private)"  # the next message is local again
    assert FakeAssistant.asked == []  # the local model was not used


def test_a_personal_message_in_cloud_mode_stays_local_and_can_be_answered_here(page, fake_groq):
    at = page()
    _mode(at).set_value("Cloud").run()
    at.chat_input[0].set_value("What should I tell my sister about the move?").run()
    worker = at.session_state["worker"]
    assert wait(lambda: not worker.busy)
    at.run()
    assert not fake_groq and worker.pending_confirmation() is None
    assert any("Kept on this computer: nothing was sent to the cloud" in m.value for m in at.markdown)
    # its chip says it was not sent (browser check, 2026-10-30: it said "Cloud model, this message only")
    assert any("Not sent to the cloud" in m.value for m in at.markdown)
    assert not any("Cloud model, this message only" in m.value for m in at.markdown)
    assert FakeAssistant.asked == []  # not answered locally behind the person's back
    [button] = [b for b in at.button if b.key == "answer_locally"]
    button.click().run()
    assert wait(lambda: not worker.busy)
    at.run()
    assert FakeAssistant.asked == ["What should I tell my sister about the move?"] and not fake_groq


def test_a_declined_cloud_message_sends_nothing(page, fake_groq):
    at = page()
    _mode(at).set_value("Cloud").run()
    at.chat_input[0].set_value("Write a haiku about autumn.").run()
    worker = at.session_state["worker"]
    assert wait(lambda: worker.pending_confirmation() is not None)
    worker.answer_confirmation(False)
    assert wait(lambda: not worker.busy)
    at.run()
    assert not fake_groq and any("Not sent: you did not approve" in m.value for m in at.markdown)
    assert not any(FAKE_KEY in t for t in texts(at))


def test_g28_the_tasks_view_opens_beside_the_chat_and_back(page):
    at = page()
    next(b for b in at.sidebar.button if b.label == "Tasks").click().run()
    assert not at.exception, at.exception
    assert any(h.value == "Tasks" for h in at.header) and "No tasks yet." in texts(at)
    service = at.session_state["task_service"]
    assert service.app == "private" and service.store.owner == "local"
    next(b for b in at.button if b.label == "Back to chat").click().run()
    assert at.session_state["view"] == "chat" and not any(h.value == "Tasks" for h in at.header)
