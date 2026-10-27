"""The web UI: the one-message adapter (ChatSession.reply), the worker thread, the launcher and
the Streamlit page. The model is faked, memory uses FakeIndex, and the page runs in-process
with Streamlit's AppTest (no server), so nothing touches the network or the real workspace.
Only the page tests need Streamlit (the `ui` extra); without it they are skipped.
"""

import os
import re
import threading
import time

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
    assert leaked.kind == "error" and FAKE_KEY not in leaked.text and "[REDACTED]" in leaked.text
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
    log.queries.append("python uses")
    assert w._stage(model=True) == "Searched the web for: python uses"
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
    assert errors and "[REDACTED]" in errors[0]
    assert not any(FAKE_KEY in t for t in texts(at))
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
        assert any("Handling your request..." in i.value for i in at.info)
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
        assert any("Thinking with the local model..." in i.value for i in at.info)
        assert any("120 s limit" in c.value for c in at.caption)
    finally:
        FakeAssistant.gate.set()
    assert wait(lambda: not worker.busy)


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


def test_this_chat_lists_the_questions_newest_first(page):
    at = page()
    assert any("This chat (0)" in m.value for m in at.markdown)
    send(at, "first question")
    send(at, "second question")
    assert any("This chat (2)" in m.value for m in at.markdown)
    panel = [m.value for m in at.markdown if m.value in ("first question", "second question")]
    assert panel[-2:] == ["second question", "first question"]  # after the conversation itself
    assert any(c.value == "fake answer: second question" for c in at.caption)


def test_the_message_box_names_the_model(page):
    at = page()
    assert any("Model: qwen3.5:2b (on this computer)" in c.value for c in at.caption)
