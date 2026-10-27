"""Runs one ChatSession on its own thread for the web UI.

Streamlit reruns the page script on a new thread for every interaction, and a local
research request can take minutes. So each browser session gets one ChatWorker: a
single thread that builds the ChatSession, owns it, and answers one request at a time,
while the page only submits requests and reads progress and results. Confirmations
(delete, forget, restore, clear history) pause the worker until the person clicks Yes
or No in the page; no answer within CONFIRM_TIMEOUT_S means no.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from personal_agent.chat import ChatSession, ChatUnavailable, Reply, describe_error
from personal_agent.config import Settings
from personal_agent.doctor import diagnose

CONFIRM_TIMEOUT_S = 300

SessionFactory = Callable[[Callable[[str], bool], Callable[[str], None]], ChatSession]  # (confirm, write)


@dataclass(frozen=True)
class Result:
    request: str
    reply: Reply
    seconds: float
    notes: tuple[str, ...]  # warnings the chat wrote while answering (e.g. history not saved)


@dataclass(frozen=True)
class Progress:
    request: str
    seconds: float
    stage: str
    text: str = ""  # the reply so far, while the fast chat route streams it
    model: bool = False  # a model is answering (help, commands and the fixed answers need none)


class ChatWorker:
    def __init__(self, session_factory: SessionFactory):
        self._factory = session_factory
        self._jobs: queue.Queue[str | None] = queue.Queue()
        self._results: queue.Queue[Result] = queue.Queue()
        self._lock = threading.Lock()
        self._session: ChatSession | None = None
        self._job: tuple[str, float] | None = None
        self._partial = ""
        self._pending: tuple[str, threading.Event] | None = None
        self._answer = False
        self._notes: list[str] = []
        self.startup_notes: list[str] = []
        self.unavailable: str | None = None
        self.ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="personal-agent-chat", daemon=True)
        self._thread.start()

    # --- called from the page -------------------------------------------------------------------------
    @property
    def provider(self):
        return self._session.provider if self._session is not None else None

    def has_command(self, name: str) -> bool:
        """Whether `name` is a command handled by code in this chat (the memory commands need memory)."""
        session = self._session
        return session is not None and name in session.commands

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._job is not None or not self._jobs.empty()

    def submit(self, request: str) -> bool:
        """Queue one request. Refused (False) while another one runs or the chat is unavailable."""
        if not self.ready.is_set() or self.unavailable or self.busy:
            return False
        with self._lock:
            self._job = (request, time.monotonic())
        self._jobs.put(request)
        return True

    def results(self) -> list[Result]:
        out = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                return out

    def progress(self) -> Progress | None:
        with self._lock:
            job = self._job
        if job is None:
            return None
        request, started = job
        with self._lock:
            partial = self._partial
        session = self._session
        model = session is not None and session.using_model
        stage = "Writing the reply..." if partial else self._stage(model)
        return Progress(request, time.monotonic() - started, stage, partial, model)

    def pending_confirmation(self) -> str | None:
        with self._lock:
            return self._pending[0] if self._pending else None

    def answer_confirmation(self, yes: bool) -> None:
        with self._lock:
            if self._pending:
                self._answer = yes
                self._pending[1].set()

    def stop(self) -> None:
        self.answer_confirmation(False)
        self._jobs.put(None)

    # --- on the worker thread -------------------------------------------------------------------------
    def _write(self, text: str) -> None:
        with self._lock:
            (self._notes if self.ready.is_set() else self.startup_notes).append(text)

    def _confirm(self, question: str) -> bool:
        event = threading.Event()
        with self._lock:
            self._pending, self._answer = (question, event), False
        answered = event.wait(CONFIRM_TIMEOUT_S)
        with self._lock:
            self._pending = None
            return self._answer if answered else False

    def _stream(self, text: str) -> None:
        with self._lock:
            self._partial = text

    def _stage(self, model: bool) -> str:
        session = self._session
        if session is None or not model:  # not started yet, or handled by code (help, commands, fixed answers)
            return "Handling your request..."
        log = session.active_log  # set while the web tools may be used
        if log is not None and log.pages:
            return f"Writing the answer from {len(log.pages)} page(s) read: {log.pages[-1].url}"
        if log is not None and log.queries:
            return f"Searched the web for: {log.queries[-1]}"
        return "Thinking with the local model..." if session.provider.is_local else "Thinking..."

    def _run(self) -> None:
        try:
            self._session = self._factory(self._confirm, self._write)
        except ChatUnavailable as exc:
            self.unavailable = str(exc)
        except Exception as exc:  # never show a raw traceback; the type is enough to report
            self.unavailable = f"The chat could not start ({type(exc).__name__})."
        finally:
            self.ready.set()
        if self._session is None:
            return
        try:
            while (request := self._jobs.get()) is not None:
                started = time.monotonic()
                try:
                    result = self._session.reply(request, on_text=self._stream)
                except Exception as exc:  # a command handler failed: report it, keep the session
                    result = Reply("error", describe_error(exc, self._session.provider, self._session.secrets))
                with self._lock:  # the result is queued before the page can see the worker as idle
                    notes, self._notes = tuple(self._notes), []
                    self._results.put(Result(request, result, time.monotonic() - started, notes))
                    self._job, self._partial = None, ""
        finally:
            self._session.close()


@dataclass(frozen=True)
class Health:
    ready: bool
    problems: tuple[str, ...]
    warnings: tuple[str, ...]


def start_worker(settings: Settings) -> ChatWorker:
    """A ChatWorker for the active provider (AGENT_PROVIDER or `active` in providers.toml)."""
    provider = settings.active
    return ChatWorker(lambda confirm, write: ChatSession(settings, provider, confirm, write))


def check_health(settings: Settings) -> Health:
    """The `doctor` checks, as ready / problems / warnings only: keys and the contact never appear."""
    diagnosis = diagnose(settings)
    return Health(diagnosis.exit_code == 0, tuple(diagnosis.problems), tuple(diagnosis.warnings))
