"""What the web API runs a chat on: the one-message adapter (ChatSession.reply) and the worker thread. The model is
faked and memory uses FakeIndex, so nothing touches the network or the real workspace.
"""

import threading
import time
from types import SimpleNamespace

import pytest
from memfakes import FakeIndex

import personal_agent.chat as chat
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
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


# --- components after beautifului.dev: reply chips, loading state, approval card, source tiles ----------


def test_the_result_carries_the_route_and_the_corrections(tmp_path):
    worker = backend.ChatWorker(factory(tmp_path))
    try:
        assert worker.ready.wait(10) and worker.submit("help")
        assert wait(lambda: not worker.busy)
        [result] = worker.results()
        assert result.route == "code" and result.corrections == ()
    finally:
        worker.stop()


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
