"""Interactive chat loop and the checks that run before any model request."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache
from datetime import datetime
from pathlib import Path

from personal_agent.about import Status, about_kind, about_reply
from personal_agent.action_claims import (
    MALFORMED_FINAL,
    DataState,
    check_action_results,
    flag_unbacked_actions,
    flag_unsearched,
    has_real_outcome,
    is_malformed_final,
    retract_unbacked,
    unbacked_claim_checks,
)
from personal_agent.answer_checks import _forms, avoid_facts, check_answer
from personal_agent.calculator import calculation_reply
from personal_agent.capabilities import PRIVATE, gateway_matchers, help_body, resolve, route_steps
from personal_agent import allergy_guard, bounded_context, decisions, everyday_commands
from personal_agent.decisions import DECISIONS_FILE, NOTE_ACTIONS, DecisionLog, Recorder
from personal_agent.cloud_gateway import (
    BACKUP_OFF_REPLY,
    BACKUP_PREFIX,
    CLOUD_MAX_TOKENS,
    NOT_APPROVED_REPLY,
    OFF_REPLY,
    PrivateContext,
    Verdict,
    answered_note,
    approval_question,
    backup_answered_note,
    backup_approval_question,
    backup_failed_reply,
    backup_hint,
    check,
    cloud_messages,
    failed_reply,
    kept_local_reply,
    strip_prefix,
    text_only_problem,
)
from personal_agent.config import (CONTACT_ENV, WORKSPACE_DIR, ConfigError, MemorySettings, ProviderConfig, Settings,
                                   missing_credentials, model_display_name, secret_values)
from personal_agent.doctor import ollama_models
from personal_agent.failures import DataSnapshot, FailureKind, classify, completed_actions, failure_report
from personal_agent.failures import message as failure_message
from personal_agent.llm import connection_kwargs, keep_model_loaded, single_request
from personal_agent.memory import BackupStore, MemoryContext, MemoryStoreError, fit_context, looks_like_secret
from personal_agent.memory_answers import answer_from_memory
from personal_agent.memory_service import MemoryService
from personal_agent.note_commands import parse_note_request, run_note_request
from personal_agent.notes import NoteStore
from personal_agent.planner import (
    DECLINED_REPLY,
    NO_TASKS_REPLY,
    PLAN_FALLBACK_INTRO,
    add_offer,
    available_time,
    check_plan,
    confirmation,
    is_planning_request,
    plan_tasks,
    structured_plan,
)
from personal_agent.research import (
    SNIPPET_QUOTE,
    UNCHECKED_QUOTE,
    UNVERIFIED,
    UNVERIFIED_QUOTE,
    VERIFY_NO_TOPIC,
    WRONG_PAGE_QUOTE,
    RequestLog,
    ResearchSession,
    coverage_note,
    finalize_answer,
    is_research_request,
    verification_request,
)
from personal_agent.research_save import (
    MAX_TODO_CHARS,
    NOTE,
    TODOS,
    UNSUPPORTED_NOTE,
    ResearchTask,
    asks_for_sources,
    note_name,
    nothing_found_reply,
    off_reply,
    parse_research_task,
    research_query,
    todo_items,
    unread_reply,
    unread_results,
    unsupported_terms,
)
from personal_agent.routing import (
    CHAT_MAX_CONTEXT_CHARS,
    CHAT_MAX_TURNS,
    follow_requested_format,
    is_bare_greeting,
    is_chat_request,
    requested_sentences,
    minimal_tool_groups,
    tool_groups,
    trim_to_requested_sentences,
)
from personal_agent.style import sentence_count
from personal_agent.semantic import SemanticUnavailable
from personal_agent.todo_commands import TodoRequest, flag_unbacked_claim, parse_todo_request, run_todo_request
from personal_agent import verified_reply
from personal_agent.todos import TodoStore

HELP = "Type a question or a request and press Enter.\n" + help_body(PRIVATE)  # capabilities.py

CONFIRM_WORDS = {"y", "yes"}

# Fixed replies for an explicit request to check facts or give sources that cannot go to web research
# (see ChatSession._verify_answer). Nothing was checked, and they say so.
VERIFY_NO_TOPIC_REPLY = (
    'Tell me what to check, for example "verify why the sky is blue". I can\'t check an earlier answer on its '
    "own: web research only sees the message you send, never the conversation.")
VERIFY_OFF_REPLY = (
    "I can't verify that: web research is switched off (enabled = false under [web] in "
    "config/providers.toml), so nothing was looked up.")
RESEARCH_OFF_REPLY = "I can't research that right now: web search is off, so nothing was looked up. {reason}"

# One JSON line per request with how long each stage took, so slow answers can be explained from data:
# the route, the memory lookup ("context_s"), the model call ("model_s"), everything else ("other_s") and
# the total. Never the request or the answer. The file is renamed to timings.1.jsonl when it gets large.
TIMINGS_FILE = Path("logs") / "timings.jsonl"
CODE_ROUTES = ("code", "calc")  # answered by code, with no model: "calc" is arithmetic (calculator.py)
MAX_TIMINGS_BYTES = 1_000_000
# After these failures of the usual cloud model, the reply offers the backup (manual mode only): it has its own
# per-minute budget and may answer. An offer the person may take with a new approval, never a switch.
BACKUP_OFFER_KINDS = {FailureKind.RATE_MINUTE, FailureKind.RATE_DAY, FailureKind.TIMEOUT, FailureKind.SERVER,
                      FailureKind.MODEL_GONE}

EXIT_WORDS = {"exit", "quit"}
MAX_REQUEST_CHARS = 4000
MAX_ERROR_CHARS = 300

Command = Callable[[str], str]  # receives the text after the command words

# "Remember that <fact>" typed by the user is saved by code, not by the model:
# small local models do not reliably choose the remember_fact tool.
_REMEMBER_THAT = re.compile(r"remember that\s+(?P<fact>.+)", re.IGNORECASE)
# "Remember that time/day ..." asks to recall something; it is not a fact to save.
_RECOLLECTION_WORDS = {"time", "times", "day", "night", "moment", "one", "thing", "place", "trip", "when"}


def parse_remember_that(user_input: str) -> str | None:
    """The fact from an unambiguous "Remember that <fact>" request, else None.

    Only the user's own typed line is ever passed here (see run_chat), never
    retrieved memories, tool output or model text. The line must START with the
    phrase, so quoting it ('He said "remember that ..."') does not count.
    """
    text = (user_input or "").replace("\ufeff", "").strip()
    match = _REMEMBER_THAT.fullmatch(text)
    if not match or "\n" in text or "\r" in text:
        return None
    fact = match.group("fact").strip().rstrip(".!").strip()
    words = fact.split()
    if fact.endswith("?") or len(words) < 2 or words[0].lower().strip(",:") in _RECOLLECTION_WORDS:
        return None
    return fact


def preflight(provider: ProviderConfig, env: Mapping[str, str] | None = None) -> str | None:
    """Return a problem description, or None if the provider looks usable.

    Remote providers are checked offline only (the key exists). The local
    provider gets one request to the Ollama server on this machine.
    """
    try:
        connection_kwargs(provider, env)
    except ConfigError as exc:
        return str(exc)
    if provider.is_local:
        models = ollama_models(provider.base_url)
        if models is None:
            return f"Ollama is not reachable at {provider.base_url}. Start it with: ollama serve"
        if provider.model not in models:
            return f"Model '{provider.model}' is not pulled. Run: ollama pull {provider.model}"
    return None


def redact(text: str, secrets: Iterable[str | None]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


def describe_error(exc: BaseException, provider: ProviderConfig, secrets: Iterable[str | None] = (),
                   hosted: bool = False) -> str:
    """A short, secret-free explanation of a failed request: its kind and words come from failures.py (one
    classification for the command line, the web UI and the hosted app). hosted: a visitor's words, with no
    internal provider or key name."""
    text = failure_message(classify(exc, provider), provider, exc, hosted=hosted)
    text = redact(text, secrets)
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 3] + "..."


def chat_loop(
    ask: Callable[[str], str],
    provider: ProviderConfig,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
    secrets: Iterable[str | None] = (),
    commands: Mapping[str, Command] | None = None,
    cloud: Callable[[str], Reply] | None = None,
    record: Callable[[str, Callable[[], Reply]], Reply] | None = None,
    note: Callable[..., None] | None = None,
) -> int:
    """The command line. cloud: ChatSession.cloud_reply, for a line starting with "/cloud". record and note:
    ChatSession.recorded and note_decision, so each message gets its decision record (none without them)."""
    secrets = list(secrets)
    commands = commands or {}
    record = record or (lambda _entry, run: run())
    write(f"Personal agent  |  model: {provider.label()}")
    if not provider.is_local:
        write(f"Note: every request uses {provider.name}'s free quota.")
    write(HELP)
    while True:
        try:
            # PowerShell 5.1 prefixes piped input with a byte-order mark.
            request = read("\nyou> ").replace("\ufeff", "").strip()
        except (EOFError, KeyboardInterrupt):
            write("\nGoodbye.")
            return 0
        if not request:
            continue
        command = " ".join(request.lower().split())
        if command in EXIT_WORDS:
            write("Goodbye.")
            return 0
        message = strip_prefix(request)
        if message is not None and cloud is not None:  # "/cloud ...": the privacy gateway, never the local agent
            write(record("cloud", lambda: cloud(message)).line())
            continue
        write(record("chat", lambda: reply(request, ask, provider, secrets, commands,
                                           before_model=lambda: write("agent> (thinking...)"), note=note)).line())


@dataclass(frozen=True)
class Reply:
    kind: str  # "help", "command" (handled by code), "answer" (from the agent) or "error"
    text: str

    def line(self) -> str:
        """As the CLI prints it."""
        return {"answer": "agent> ", "error": "error> "}.get(self.kind, "") + self.text


def reply(
    request: str,
    ask: Callable[[str], str],
    provider: ProviderConfig,
    secrets: Iterable[str | None] = (),
    commands: Mapping[str, Command] | None = None,
    before_model: Callable[[], None] = lambda: None,
    hosted: bool = False,
    note: Callable[..., None] | None = None,
) -> Reply:
    """One request: help, a command handled by code, the length limit, or the agent. Never raises
    for a failed request: a failed request must not end the session (CLI) or the page (web UI). note: told what
    was decided, for the decision record (ChatSession.note_decision); never changes the reply."""
    command = " ".join(request.lower().split())
    if command == "help":
        _tell(note, "command", "help")
        return Reply("help", HELP)
    handler = _match_command(command, request, commands or {})
    if handler is not None:  # handled by code, never sent to the model
        _tell(note, "command", _command_name(command, commands or {}))
        return Reply("command", handler())
    if len(request) > MAX_REQUEST_CHARS:
        _tell(note, "reason", "refused_too_long")
        return Reply("error", f"Request is too long ({len(request)} characters, limit {MAX_REQUEST_CHARS}).")
    before_model()
    try:
        return Reply("answer", ask(request))
    except KeyboardInterrupt:
        _tell(note, "cancelled")
        return Reply("error", "Cancelled.")
    except Exception as exc:
        _tell(note, "failed", exc, provider)
        return Reply("error", describe_error(exc, provider, secrets, hosted=hosted))


def _tell(note: Callable[..., None] | None, *event) -> None:
    """Tell the decision record; a failure here never reaches the reply."""
    if note is not None:
        try:
            note(*event)
        except Exception:
            pass


def _command_name(command: str, commands: Mapping[str, Command]) -> str | None:
    for name in sorted(commands, key=len, reverse=True):  # longest name wins
        if command == name or command.startswith(name + " "):
            return name
    return None


def _match_command(command: str, request: str, commands: Mapping[str, Command]):
    name = _command_name(command, commands)
    if name is None:
        return None
    argument = " ".join(request.split())[len(name):].strip()
    return lambda: commands[name](argument)


def make_confirm(read: Callable[[str], str], write: Callable[[str], None]) -> Callable[[str], bool]:
    """Ask the human, not the model. Anything but 'y'/'yes' (or no answer) means no."""

    def confirm(question: str) -> bool:
        try:
            answer = read(f"confirm> {question} Type 'yes' to confirm: ")
        except (EOFError, KeyboardInterrupt):
            write("")
            decisions.note_confirmation("interrupted")  # for the decision record: not the same as "No"
            return False
        return answer.replace("\ufeff", "").strip().lower() in CONFIRM_WORDS

    return confirm


def default_index_factory(workspace: Path, local_provider: ProviderConfig, memory: MemorySettings):
    """The shared CrewAI Memory index: local Ollama embeddings and a local, gated analysis model only."""
    from personal_agent.llm import build_crewai_llm
    from personal_agent.semantic import SemanticIndex

    return SemanticIndex(
        workspace,
        base_url=local_provider.base_url,
        embedding_model=memory.embedding_model,
        llm_factory=lambda: build_crewai_llm(local_provider),
        allow_analysis=memory.allow_analysis,
        min_score=memory.min_relevance,
        keep_alive=memory.embedding_keep_alive,
    )


def build_memory_service(settings: Settings, workspace: Path, write, index_factory=None) -> MemoryService | None:
    """One MemoryService per chat session. Returns None only if the backup file is unreadable."""
    mem = settings.memory
    try:
        backup = BackupStore(workspace / "memory_backup.db", history_retention=mem.history_retention)
    except MemoryStoreError as exc:
        write(f"warning> Memory disabled: {exc}")
        return None
    backups_dir = workspace / "backups"
    if mem.engine != "crewai":
        return MemoryService(backup, None, backups_dir, disabled_reason='engine = "sqlite" in [memory]')
    try:
        index = (index_factory or default_index_factory)(workspace, settings.providers[mem.local_provider], mem)
    except SemanticUnavailable as exc:
        return MemoryService(backup, None, backups_dir, disabled_reason=str(exc))
    return MemoryService(backup, index, backups_dir)


class ChatUnavailable(Exception):
    """The chosen provider cannot be used (preflight failed); nothing was built."""


class ChatSession:
    """One chat, built once: the stores, memory, web research and the assistant.

    `ask` answers one request; `reply` adds the CLI's help, code-handled commands and
    error handling. The CLI loop (run_chat) and the web UI both use this, so neither
    duplicates any routing, memory, research or confirmation logic. `confirm` asks the
    human, never the model.
    """

    # G1c.3b.8: personal food suggestions for this session (None: allergy_guard.PERSONAL_FOOD_SUGGESTIONS, off). Only
    # a benchmark session turns them on (benchmark.benchmark_conditions), on its own instance, so a model is scored as
    # before the release restriction; no other session is affected.
    food_suggestions: bool | None = None

    def __init__(
        self,
        settings: Settings,
        provider: ProviderConfig,
        confirm: Callable[[str], bool],
        write=print,
        assistant_factory=None,
        workspace: Path = WORKSPACE_DIR,
        index_factory=None,
        research_factory=None,
        memory: bool = True,
        storage=None,
    ):
        """memory=False: no memory at all (no backup file, history, facts, memory tools or commands), as the public
        demo needs (demo/session.py)."""
        problem = preflight(provider)
        if problem:
            raise ChatUnavailable(problem)

        if assistant_factory is None:
            from personal_agent.agent import Assistant as assistant_factory
        from personal_agent.tools import build_tools

        self.provider = provider
        # The remote model one approved message may go to (cloud_gateway.py); None when cloud mode is off. Never
        # used unless the person chooses it for a message.
        self.cloud = settings.cloud
        # The backup cloud model, only with backup_mode "manual": the person may choose it for one approved message
        # (G0.4b). Nothing ever switches to it on its own. None with "off".
        self.backup = settings.backup if settings.backup_mode == "manual" else None
        self._cloud_used: ProviderConfig | None = None  # the model the cloud route sent this request to
        # Four routes run on the local model only: research run by code, the daily planner, the fast chat route
        # and the research route's fallback when its model never searched. They may run on a remote model only in
        # a session whose data already lives there: the hosted app (demo/session.py), never the private app.
        self.remote_routes = False
        # How "who are you?" and "what can you do?" name the model and the web-search setting (about.py). The hosted
        # app sets a readable model name and its own contact secret; the private app keeps the provider and config.
        self.model_label = ""
        self.search_setting = CONTACT_ENV
        self.write = write
        self._recorder: Recorder | None = None  # this message's decision record, while one is open
        # Every confirmation (the tools, "delete #N", the memory commands, the cloud approval) is recorded with how
        # it ended; the answer itself is passed back unchanged.
        confirm = self._recorded_confirm(confirm)
        self.confirm = confirm  # asked before anything is deleted: by the agent's tools and by "delete #N"
        # G3.3: a signed-in person's stores in the shared database (tenant_storage.TenantStorage), or this folder's
        self.workspace = workspace
        if storage is not None:
            self.todos = todos = storage.todos
            self.notes = notes = storage.notes
        else:
            self.todos = todos = TodoStore(workspace / "todos.db")
            self.notes = notes = NoteStore(workspace / "notes")
        self.mem = settings.memory
        # Saved facts and earlier sessions go to the model only if it runs locally,
        # or the user explicitly turned on sharing with remote models.
        self.persistent = provider.is_local or self.mem.share_with_remote
        if storage is not None:  # keyword memory in the shared database: no semantic index, no backup files
            self.service = MemoryService(storage.memory, None, workspace / "backups",
                                         disabled_reason="keyword search in the app's database") if memory else None
        else:
            self.service = build_memory_service(settings, workspace, write, index_factory) if memory else None
        self.session_id = uuid.uuid4().hex
        _announce_memory(provider, self.persistent, self.service, write)

        self.research = None
        if settings.web.enabled:
            self.research = (research_factory or ResearchSession)(settings.web)
            _announce_research(self.research, write)
        self.active_log = None  # this request's RequestLog: read by the web tools (and shown as progress)
        self.using_model = False  # True only while a model is answering (shown as progress in the web UI)
        self.timings_path = workspace / TIMINGS_FILE
        self._timings: dict[str, float] = {}
        # One decision record per message (decisions.py): how it was handled, never what was said.
        self.decisions = DecisionLog(workspace / DECISIONS_FILE)
        self.decisions.prune()
        self._decision_before = None  # the stores before this message (failures.DataSnapshot), for the record
        self._route = "code"
        # What code changed in this request's model answer (a trimmed answer, a replaced plan), for the
        # evaluation to report: the model's own words are judged as well as the final answer.
        self._corrections: list[str] = []
        # What this request's answer was built from, for the UI's context cards: the pages the research tools
        # read, and the saved facts given to the model.
        self._sources: list = []
        self._context_facts: list = []
        # Research answers say when they rest on less than the search found (coverage_note). Off in the private app,
        # whose answers are unchanged; the hosted app reads one page per request and turns it on.
        self.coverage_notes = False
        # A research request when search cannot run gets RESEARCH_OFF_REPLY instead of the research agent. Off in the
        # private app, whose research agent can still read a page the user names; the hosted app turns it on, as its
        # help promises ("research and verify say so instead of searching").
        self.research_needs_search = False
        # Failure messages in a visitor's words, with no internal provider or key name (failures.py). The hosted
        # app turns it on.
        self.hosted = False
        # After each local model answer: keep the model loaded (provider.keep_alive), in the background.
        self.keep_warm: Callable[[ProviderConfig], bool] = keep_model_loaded
        self._warm_thread: threading.Thread | None = None
        # Tasks from the last plan that the reply offered to add to the to-do list. Only the very next message
        # can accept the offer; anything else (a command included) withdraws it.
        self._plan_offer: list[str] | None = None
        self._asked = False

        self._shared_facts = self.service if self.persistent else None
        # G0.3c: the hosted app (demo/session.py) turns this on: its agent gets the smallest tool set a request can
        # need (routing.minimal_tool_groups), never every tool. The private app keeps routing.tool_groups.
        self.minimal_tools = False
        # The hosted app turns this on for a local model: replies about the person's data come from what actually
        # changed (verified_reply.py), not from the model's account of it
        self.verify_changes = False
        # The hosted app turns this on for a guest account: requests in everyday words are carried out by code
        # (everyday_commands.py). Off for everyone else, whose messages are taken exactly as before.
        self.everyday_commands = False
        # True only while a message that holds no model slot is answered (demo/session.py): _ask then runs the code
        # steps alone
        self.code_only = False
        self._tools_run: list[str] = []
        self._tool_unchanged: list[str] = []  # writing tools' answers when they changed nothing
        # G0.3d: the hosted app sets a bounded_context.Allowance: its agent's history and saved facts are sized to
        # what the turn can afford under the shared token budget. None (the private app): fit_context as before.
        self.context_allowance: bounded_context.Allowance | None = None
        self._actions: list = []  # G0.3e: this request's ActionResults (reset by ask())
        self._request_text = ""  # G1c.3a: the message being answered, for the allergy guard (set by ask())
        self._build_tools = build_tools
        self.assistant = assistant_factory(
            provider,
            # only the tool groups the request names (routing.tool_groups): fewer definitions to read per call
            tools_factory=self._agent_tools,
        )
        self.secrets = [s for p in settings.providers.values() for s in secret_values(p)]  # keys, Cloudflare account
        self.commands = _memory_commands(self.service, confirm) if self.service is not None else {}

    def reply(self, request: str, before_model: Callable[[], None] = lambda: None,
              on_text: Callable[[str], None] | None = None, cloud: bool = False, backup: bool = False) -> Reply:
        """One message. on_text receives the reply so far when the fast chat route streams it. cloud: the person
        chose the cloud for this message (or typed "/cloud ..."): it goes through the privacy gateway instead.
        backup: the person chose the backup cloud model for it (or typed "/backup ..."): the same gateway."""
        message = request if backup else strip_prefix(request, BACKUP_PREFIX)
        if message is not None:
            return self.recorded("backup", lambda: self.cloud_reply(message, backup=True))
        message = request if cloud else strip_prefix(request)
        if message is not None:
            return self.recorded("cloud", lambda: self.cloud_reply(message))
        return self.recorded("chat", lambda: self._chat_reply(request, before_model, on_text))

    def _chat_reply(self, request: str, before_model: Callable[[], None],
                    on_text: Callable[[str], None] | None) -> Reply:
        self._asked = False
        # a command answered here never reaches ask(): nothing from the previous request may carry over to it
        self._route, self._corrections, self._sources, self._context_facts = "code", [], [], []
        before, shown = self._snapshot(), [""]
        self._decision_before = before

        def streamed(text: str) -> None:  # what the person has already seen of a streamed reply
            shown[0] = text
            on_text(text)

        result = reply(request, lambda r: self.ask(r, streamed if on_text is not None else None), self.provider,
                       self.secrets, self.commands, before_model, hosted=self.hosted, note=self.note_decision)
        if not self._asked:  # help, a command or a refused message: a pending plan offer lapses
            self._plan_offer = None
        elif result.kind == "error":  # a model request failed: keep what was shown, say what was already done
            after = self._snapshot()
            done = completed_actions(before, after) if before is not None and after is not None else []
            self._decide("partial", bool(done) or bool(shown[0]))
            # known, not assumed: both looks at the stores worked, nothing changed and nothing of a reply was shown
            self.nothing_done = before is not None and after is not None and not done and not shown[0]
            text = failure_report(result.text, redact(shown[0], self.secrets), [redact(d, self.secrets) for d in done])
            result = Reply("error", text)
        return result

    # --- decision records (decisions.py, G1b.6) ---

    def recorded(self, entry: str, run: Callable[[], Reply]) -> Reply:
        """One message with its decision record: entry is "chat", "cloud" or "backup". A record already open (a
        caller that recorded first) is reused. Recording never changes, delays on error, or fails the reply."""
        if self._recorder is not None:  # opened by an outer caller (the hosted app): one record, never two
            self._decide("set_entry", entry)
            return run()
        try:
            recorder = Recorder(self.session_id, "hosted" if self.hosted else "private", entry)
            self._timings = {}  # a command never reaches ask(), which resets them: no stages from the last message
        except Exception:
            recorder = None
        self._recorder, result, self._decision_before = recorder, None, None
        try:
            with decisions.code_tools(self._code_tool_watch if recorder is not None else None):
                result = run()
            return result
        except KeyboardInterrupt:
            self._decide("cancelled")
            raise
        except Exception as exc:  # left the handling (a command handler, say): the caller reports it; its class here
            self._decide("escaped", exc)
            raise
        finally:
            if recorder is not None and self._decision_before is not None:
                self._decide("stores", self._decision_before, self._snapshot())
            self._recorder, self._decision_before = None, None
            if recorder is not None:
                try:
                    recorder.selection(self._available_models())  # G1c.2: advisory, after the reply is final
                    recorder.timings(self._timings)
                    self.decisions.write(recorder.finish(self._route, result.kind if result is not None else None))
                except Exception:
                    pass

    def note_decision(self, event: str, *details) -> None:
        """What chat.reply() decided (help or a command, the length limit, Ctrl-C, a failure), for the record."""
        try:
            if event == "command":
                self._decide("command", details[0])
            elif event == "reason":
                self._decide("reason", details[0])
            elif event == "cancelled":
                self._decide("cancelled")
            elif event == "failed":
                exc, provider = details
                self._decide("failure", exc, classify(exc, provider).kind.value)
                refusal = decisions.budget_refusal(exc)
                partway = any(getattr(c, "partial", False) is True for c in decisions.causes(exc))
                if refusal is not None:  # the hosted token budget: which refusal, as a code
                    self._decide("failure_detail", decisions.budget_detail(refusal))
                    if not partway:
                        self._decide("refused")  # its first call was refused: nothing was sent
                if partway:  # a refusal partway through an answer (G0.3 budget)
                    self._decide("partial", True)
        except Exception:
            pass

    def _recorded_confirm(self, confirm: Callable[[str], bool]) -> Callable[[str], bool]:
        """confirm, with each question's outcome and wait recorded. The answer is returned exactly as given, and
        anything confirm raises passes through: recording never changes a confirmation."""
        def recorded_confirm(question: str):
            recorder = self._recorder
            if recorder is None:
                return confirm(question)
            decisions.reset_confirmation_note()
            started = time.monotonic()
            answer = confirm(question)
            try:
                recorder.confirmation(answer, decisions.take_confirmation_note(), time.monotonic() - started)
            except Exception:
                pass
            return answer
        return recorded_confirm

    def _agent_tools(self, request: str) -> list:
        """The tools the full agent is offered for this request, by name in the decision record (G0.3c)."""
        groups = minimal_tool_groups(request) if self.minimal_tools else tool_groups(request)
        tools = self._build_tools(self.todos, self.notes, self.confirm, facts=self._shared_facts, request=request,
                                  research=self.research, research_log=self.active_log, groups=groups,
                                  on_tool=self._watch_tool, full_fallback=not self.minimal_tools,
                                  actions=self._actions,
                                  **({"unchanged": self._tool_unchanged} if self.verify_changes else {}))
        self._decide("offered", [t.name for t in tools])
        return tools

    def _available_models(self) -> tuple[tuple[str, str], ...]:
        """The models this session can reach, by role, for the advisory model selection (G1c.2): its own provider,
        and the Cloud and Backup models the person may choose for a message. Never raises."""
        try:
            models = [("local" if self.provider.is_local else "session", self.provider.model)]
            if self.cloud is not None:
                models.append(("cloud", self.cloud.model))
            if self.backup is not None:
                models.append(("backup", self.backup.model))
            return tuple(models)
        except Exception:
            return ()

    def _watch_tool(self, name: str):
        """A tool the model runs: noted by name (verified_reply), then recorded as before (_tool_watch)."""
        self._tools_run.append(name)
        return self._tool_watch(name)

    def _tool_watch(self, name: str):
        """For a tool the model runs (tools._Tool.on_run): a context manager, or None with no record open."""
        recorder = self._recorder
        return recorder.tool_watch(name) if recorder is not None else None

    def _code_tool_watch(self, name: str):
        """For a tool code runs itself (to-dos, notes, research saves, the plan offer)."""
        recorder = self._recorder
        return recorder.tool_watch(name, by_code=True) if recorder is not None else None

    def _noted(self, code: str, before: str, after: str) -> str:
        """after, with a check code for the record when the check changed the answer."""
        if after != before:
            self._decide("check_code", code)
        return after

    def _finalized(self, answer: str, log) -> str:
        """research.finalize_answer, with codes for the links and quotations it marked."""
        out = finalize_answer(answer, log)
        if out.count(UNVERIFIED) > answer.count(UNVERIFIED):
            self._decide("check_code", "links_unverified")
        if any(out.count(m) > answer.count(m) for m in (UNVERIFIED_QUOTE, SNIPPET_QUOTE, WRONG_PAGE_QUOTE,
                                                         UNCHECKED_QUOTE)):
            self._decide("check_code", "quotes_flagged")
        return out

    def _decide(self, method: str, *args) -> None:
        """One fact for this message's record, when one is open. Recorder methods never raise."""
        recorder = self._recorder
        if recorder is not None:
            try:
                getattr(recorder, method)(*args)
            except Exception:
                pass

    def _checked(self, answer: str, actions: Sequence = ()) -> str:
        """A model's answer after the G1a answer checks (answer_checks.py): a phishing template replaced, a warning
        when it goes against a saved fact (an allergy, a food the person can't eat), a note for listed to-dos that
        do not exist. Code-made answers are never checked. What changed is recorded as a correction."""
        if self._route in CODE_ROUTES:
            return answer
        saved = self._saved_facts()
        # G1c.3a: the allergy guard first, on every model route and whatever model answered. A clear conflict with an
        # allergy the person stated (a saved memory or this message) is taken out, or the whole answer replaced; it is
        # never shown with a warning after it. Runs here, on this computer: nothing is sent anywhere.
        allergies = allergy_guard.stated_allergies((text for _id, text in saved), self._request_text)
        titles = [r.title for r in actions if r.title and (r.saved or r.changed)]
        # G1c.3b.4: a raw tool error as the last message must not hide what the tools really did
        malformed = bool(actions) and has_real_outcome(actions) and is_malformed_final(answer)
        if malformed:
            answer = MALFORMED_FINAL
        # G1c.3b.7 release restriction: with an allergy known, a request to choose or approve food gets a fixed
        # statement, not the model's answer; what the tools did is still reported below
        # G1c.3b.8: the route step (_route_food_choice) takes these first; this second check covers any route a request
        # reaches another way (the cloud answer, a future route)
        restricted = allergy_guard.restricted_answer(self._request_text, allergies, self._recent_exchange,
                                                     self.food_suggestions)
        if restricted is not None:  # code's own words, checked against the guard by the tests: shown as they are
            answer = restricted
            self._decide("check_code", "allergy_recommendation_restricted")
            guarded = allergy_guard.Guarded(answer)
        else:
            guarded = allergy_guard.guard(answer, allergies, request=self._request_text, saved_titles=titles,
                                          verified=[r.changed for r in actions if r.changed]
                                          + [r.saved for r in actions if r.saved])
        answer = guarded.text
        # G1c.3b.2: after the guard, so the tools' own results are never read as a suggestion, and what they really did
        # is still reported when the sentence that said so was taken out. A model's claim is never repeated.
        answer, action_codes = check_action_results(answer, actions, confirm_all=guarded.dropped or malformed
                                                    or restricted is not None)
        for code in action_codes:
            self._decide("check_code", code)
        listed = [r.title for r in actions if r.saved and r.title and r.saved in answer]
        title_note = allergy_guard.saved_title_note(listed, allergies)
        if title_note is not None:
            answer = f"{answer}\n\n{title_note}"
            self._decide("check_code", "allergy_saved_title_noted")
        covered = {form for a in allergies for term in a.clear for form in (_forms(term) or (term,))}
        # The G1a note stays for what the guard does not cover: an intolerance, a food someone avoids, a diet
        facts = [f for f in avoid_facts(saved) if not set(f.terms) <= covered]
        try:
            titles = [t.title for t in self.todos.list(include_done=True)]
        except Exception:
            titles = None  # an unreadable store: no claim that a to-do is missing
        result = check_answer(answer, facts=facts, todo_titles=titles,
                              check_todos=self._route not in ("plan", "research")  # those list new tasks on purpose
                              and "allergy_conflict_replaced" not in guarded.codes)
        self._corrections.extend(guarded.corrections + result.corrections)
        self._decide("checks", guarded.codes + result.codes)
        return result.text

    def _saved_facts(self) -> list[tuple[int | None, str]]:
        """The active saved facts as (id, text), for the checks on this computer; [] when there are none or the store
        can't be read (the other checks still run)."""
        if self.service is None:
            return []
        try:
            return [(f.id, f.content) for f in self.service.backup.all_facts() if f.status == "active"]
        except (sqlite3.Error, MemoryStoreError):
            return []

    def _allergy_applies(self, request: str) -> bool:
        """Whether a stated allergy (saved, or in this message) applies to this request: then nothing is streamed, so
        no unchecked text reaches the screen before the guard has run (G1c.3a)."""
        return bool(allergy_guard.stated_allergies((text for _id, text in self._saved_facts()), request))

    def _checked_save(self, request: str, answer: str, actions: Sequence = ()) -> str:
        """The checked answer, saved to history as shown: history never keeps a draft the person did not see."""
        answer = self._checked(answer, actions)
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _snapshot(self) -> DataSnapshot | None:
        """The to-dos, note names and saved memories now (None if a store cannot be read: then nothing is claimed)."""
        try:
            todos = {t.id: (t.title, t.done) for t in self.todos.list(include_done=True)}
            facts = {}
            if self.service is not None:
                facts = {f.id: (f.status, f.content) for f in self.service.backup.all_facts()}
            return DataSnapshot(todos, frozenset(self.notes.list()), facts)
        except Exception:  # an unreadable store must never turn a reply into a crash
            return None

    def _context(self, request: str, turns: int, max_chars: int) -> MemoryContext:
        """Recent history and related saved facts for the model, as labelled data."""
        context = MemoryContext()
        if self.service is not None:
            with self._stage("context"):
                try:
                    recent = self.service.recent_turns(turns, session_id=None if self.persistent else self.session_id)
                    found = self.service.search(request, self.mem.max_facts) if self.persistent else []
                    context = fit_context(recent, found, max_chars)
                    self._context_facts = list(context.facts)
                except (sqlite3.Error, MemoryStoreError) as exc:  # answer without memory rather than fail
                    self.write(f"warning> Memory lookup skipped: {type(exc).__name__}.")
        return context

    def _bounded_context(self, request: str) -> MemoryContext:
        """The hosted agent's context (G0.3d, bounded_context.py): the same recent turns and matching facts as
        _context reads, cut at whole exchanges to fit the configured allowance and this turn's room under the token
        budget, with the tools this request is offered. Counts go to the decision record, never text. Raises the
        budget's "too large" refusal, before anything is sent, when the message refers back and not even the newest
        exchange fits. Stored history is only read."""
        if self.service is None:
            return MemoryContext()
        with self._stage("context"):
            recent, found = [], []
            try:
                recent = self.service.recent_turns(self.mem.history_turns,
                                                   session_id=None if self.persistent else self.session_id)
                found = self.service.search(request, self.mem.max_facts) if self.persistent else []
            except (sqlite3.Error, MemoryStoreError) as exc:  # answer without memory rather than fail
                self.write(f"warning> Memory lookup skipped: {type(exc).__name__}.")
            bounded = bounded_context.bound(request, recent, found, self._tool_schema_chars(request),
                                            self.context_allowance)
        self._context_facts = list(bounded.context.facts)
        self._decide("context", bounded.record())
        if bounded.refused:
            raise bounded_context.refusal()
        return bounded.context

    def _tool_schema_chars(self, request: str) -> int:
        """The size of the tool definitions the agent will be offered for this request: the same groups and builder
        as _agent_tools, built here only to be measured (a refusing confirm, no watcher, nothing recorded)."""
        try:
            groups = minimal_tool_groups(request) if self.minimal_tools else tool_groups(request)
            log = RequestLog(request=request) if self.research is not None else None
            tools = self._build_tools(self.todos, self.notes, lambda _question: False, facts=self._shared_facts,
                                      request=request, research=self.research, research_log=log, groups=groups,
                                      full_fallback=not self.minimal_tools)
            return bounded_context.tool_schema_chars(tools)
        except Exception:  # unmeasurable: assume every tool, so less history is sent (admission still decides)
            return bounded_context.FALLBACK_TOOL_CHARS

    def ask(self, request: str, on_text: Callable[[str], None] | None = None) -> str:
        """One request, routed (see _ask), with one line of stage timings written to TIMINGS_FILE."""
        self._timings, self._route, self._corrections = {}, "code", []
        self._sources, self._context_facts = [], []
        self._actions = []  # G0.3e: what add_todo and create_note actually stored or refused in this request
        self._tools_run = []
        self._tool_unchanged = []
        self._request_text = request  # G1c.3a: an allergy stated in this message counts for the allergy guard
        if on_text is not None and (self.verify_changes or self._allergy_applies(request)):
            # shown only after the allergy guard and, for a local model, after the checks on what it claims: never
            # streamed unchecked (its answer only arrives whole anyway)
            on_text = None
        started, ok = time.monotonic(), False
        try:
            answer = self._ask(request, on_text)
            ok = True
            return answer
        finally:
            self._log_timings(time.monotonic() - started, ok)

    @contextmanager
    def _stage(self, name: str):
        usage = None
        if name == "model":  # every model call runs in this stage: record which model it goes to, and its tokens
            cloud = self._cloud_used if self._route == "cloud" else None
            self._decide("model", cloud if cloud is not None else self.provider)
            usage = self._usage_begin()
        started = time.monotonic()
        try:
            yield
        finally:
            self._timings[name] = self._timings.get(name, 0.0) + time.monotonic() - started
            if usage is not None:
                self._usage_end(usage)

    def _model_counters(self):
        """The CrewAI model object's cumulative token counters (agent, research crew), or None."""
        try:
            summary = getattr(getattr(self.assistant, "llm", None), "get_token_usage_summary", None)
            return summary() if callable(summary) else None
        except Exception:
            return None

    def _usage_begin(self):
        """Before a model stage, while a record is open: the counters now, and this thread's usage sink opened."""
        if self._recorder is None:
            return None
        return self._model_counters(), decisions.begin_usage()

    def _usage_end(self, usage) -> None:
        """After it: the counters' difference plus what the sink collected (the remote stream, the cloud), as one
        stage's tokens. Never an estimate: a stage that reported nothing is recorded as such."""
        before, previous = usage
        collected = decisions.end_usage(previous)
        try:
            prompt, completion, calls = decisions.counters_delta(before, self._model_counters()) \
                if before is not None else (0, 0, 0)
            self._decide("usage", prompt + collected["prompt"], completion + collected["completion"],
                         calls + collected["calls"])
        except Exception:
            pass

    def _log_timings(self, total: float, ok: bool) -> None:
        cloud = self._cloud_used or self.cloud  # the model the cloud route sent to: the backup when chosen
        line = {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "route": self._route,
                "model": (cloud.model if self._route == "cloud" and cloud else
                          self.provider.model if self._route not in CODE_ROUTES else None), "ok": ok,
                **{f"{name}_s": round(seconds, 3) for name, seconds in self._timings.items()},
                "other_s": round(max(0.0, total - sum(self._timings.values())), 3), "total_s": round(total, 3)}
        if self._recorder is not None:  # the same id as this message's decision record
            line = {"id": self._recorder.id, **line}
        try:
            self.timings_path.parent.mkdir(parents=True, exist_ok=True)
            if self.timings_path.exists() and self.timings_path.stat().st_size > MAX_TIMINGS_BYTES:
                self.timings_path.replace(self.timings_path.with_name("timings.1.jsonl"))
            with self.timings_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
        except OSError:
            pass  # timings are for diagnosis only; never fail a request over them

    def _ask(self, request: str, on_text: Callable[[str], None] | None = None) -> str:
        """One request, routed by the capability registry (G1b.5): its top-level route steps are tried in order
        (capabilities.route_steps) and the first that takes the request answers it; "agent" takes anything left.
        The order, the matchers and the handlers are the hand-written chain this replaced, step for step. Routing is
        code only: no model chooses the route, and the privacy gateway, confirmations and answer checks are
        unchanged."""
        self._asked = True
        offer, self._plan_offer = self._plan_offer, None  # any message withdraws a pending plan offer
        for step in route_steps():
            if self.code_only and step not in CODE_STEPS:
                continue  # this message holds no model slot: nothing that may ask a model is run for it
            try:
                answer = getattr(self, _ROUTE_METHODS[step])(request, on_text, offer)
            except BaseException:  # the step that raised was handling the message: named in its record, then on
                self._decide("step", step)
                raise
            if answer is not NOT_MINE:
                self._decide("step", step)
                return answer
        if self.code_only:  # instant_step() said code would answer, and it didn't: nothing was done
            return INSTANT_MISSED
        raise AssertionError("the agent step takes every request")  # route_steps() always ends with it

    def instant_step(self, request: str) -> str | None:
        """The route step that would answer this message by code alone, with no model call; None when a model may be
        needed. It reads, never writes, and asks the same matchers in the same order as _ask. A message then run with
        code_only is held to CODE_STEPS, so even a wrong answer here could not send a model call."""
        command = " ".join((request or "").lower().split())
        if command == "help" or _match_command(command, request, self.commands) is not None:
            return None  # reply() answers these before any route step, as it always has
        for step in route_steps():
            if step in CODE_STEPS:
                if self._takes(step, request):
                    return step
            elif self._may_ask_the_model(step, request):
                return None
        return None

    def _takes(self, step: str, request: str) -> bool:
        """Whether this code step would answer the message (its own matcher, reading only)."""
        if step == "plan_offer":
            return bool(self._plan_offer) and confirmation(request) is not None
        if step == "remember":
            return parse_remember_that(request) is not None or self._everyday_takes("memory_save", request)
        if step == "about":
            return about_kind(request) is not None
        if step == "calculator":
            return calculation_reply(request) is not None
        if step == "todos":
            return parse_todo_request(request, self.todos) is not None or self._everyday_takes("todos", request)
        if step == "notes":
            return parse_note_request(request) is not None or self._everyday_takes("notes", request)
        if step == "food_choice":
            return self._food_restriction(request) is not None
        if step == "memory_answer" and self.service is not None:
            return self._everyday_takes("memory", request) or answer_from_memory(request, self.service) is not None
        return False

    def _everyday_takes(self, area: str, request: str) -> bool:
        if not self.everyday_commands:
            return False
        command = everyday_commands.parse(request)
        return command is not None and command.area == area and everyday_commands.takes(
            command, todos=self.todos, memory=self.service)

    def _may_ask_the_model(self, step: str, request: str) -> bool:
        if step == "verify":
            return verification_request(request) is not None
        if step == "research_task":
            return self._research_task(request) is not None
        if step == "research":
            return self.research is not None and is_research_request(request)
        if step == "planner":
            return self._planner(request) is not None
        return True  # the chat and the agent take whatever reaches them

    # --- the top-level route steps (capabilities.TOP_LEVEL_ROUTES), in their order ---

    def _route_plan_offer(self, request, on_text, offer):
        answer_to_offer = confirmation(request) if offer else None
        if answer_to_offer is None:
            return NOT_MINE
        # "yes" / "no" right after a plan offered to add its tasks
        answer = self._add_planned(offer) if answer_to_offer == "yes" else DECLINED_REPLY
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _everyday(self, area: str, request: str):
        """A guest's request in everyday words, carried out by code when it belongs to this route step."""
        if not self.everyday_commands:
            return NOT_MINE
        command = everyday_commands.parse(request)
        if command is None or command.area != area:
            return NOT_MINE
        answer = everyday_commands.run(command, todos=self.todos, notes=self.notes, memory=self.service,
                                       confirm=self.confirm)
        if answer is None:  # it turned out not to be about stored data: the usual routes go on
            return NOT_MINE
        if command.capability:
            self._decide("capability", command.capability)
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _route_remember(self, request, on_text, offer):
        fact = parse_remember_that(request)
        if fact is None:
            return self._everyday("memory_save", request)
        # explicit save: handled by code, no model call
        if self.service is None:
            return "Not saved: memory is unavailable (see the warning when the chat started)."
        answer = self.service.remember(fact, "general", source="user typed 'remember that'").message
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _route_about(self, request, on_text, offer):
        kind = about_kind(request)
        if kind is None:
            return NOT_MINE
        # "who are you?" / "what can you do?": a fixed, accurate answer, no model call
        self._decide("capability", f"about.{kind}")
        answer = about_reply(kind, self._status())
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _route_calculator(self, request, on_text, offer):
        answer = calculation_reply(request)
        if answer is None:
            return NOT_MINE
        # plain arithmetic: worked out exactly by code (calculator.py), no model call
        self._route = "calc"
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _route_todos(self, request, on_text, offer):
        todo = parse_todo_request(request, self.todos)
        if todo is None or (todo.action == "complete" and todo.todo_id is None):  # a guest: part of a title counts
            answer = self._everyday("todos", request)
            if answer is not NOT_MINE:
                return answer
        if todo is None:
            return NOT_MINE
        # a plain add, list, complete or "delete #N" (confirmed): the to-do tools, no model
        self._decide("capability", f"todos.{todo.action}")
        answer = run_todo_request(todo, self.todos, self.confirm)
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _route_notes(self, request, on_text, offer):
        note = parse_note_request(request)
        if note is None or note.action == "missing_name":  # a guest: a note without a name gets one
            answer = self._everyday("notes", request)
            if answer is not NOT_MINE:
                return answer
        if note is None:
            return NOT_MINE
        # a plain save, read or list of notes: the note tools and store, no model call
        self._decide("capability", NOTE_ACTIONS.get(note.action, ""))
        answer = run_note_request(note, self.notes)
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _route_food_choice(self, request, on_text, offer):
        """G1c.3b.8: with an allergy known (saved, or stated in this message), a request to suggest, choose, rank or
        approve food gets code's fixed statement here, before any model is asked or anything is streamed."""
        answer = self._food_restriction(request)
        if answer is None:
            return NOT_MINE
        self._decide("capability", "food.choice_restricted")
        self._decide("checks", ("allergy_recommendation_restricted",))
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _food_restriction(self, request: str) -> str | None:
        allergies = allergy_guard.stated_allergies((text for _id, text in self._saved_facts()), request)
        if not allergies:
            return None
        return allergy_guard.restricted_answer(request, allergies, self._recent_exchange, self.food_suggestions)

    def _recent_exchange(self) -> str:
        """The last exchange of this conversation, read locally (for "which should I choose?"); "" if none."""
        if self.service is None:
            return ""
        try:
            return "\n".join(t.content for t in self.service.recent_turns(1, session_id=self.session_id))
        except Exception:  # an unreadable history: the request is judged on its own words
            return ""

    def _route_verify(self, request, on_text, offer):
        verify = verification_request(request)
        if verify is None:
            return NOT_MINE
        # "verify ...", "... cite sources": checked on the web, or a fixed reply
        return self._verify_answer(request, verify)

    def _research_task(self, request):
        return parse_research_task(request) if self.provider.is_local or self.remote_routes else None

    def _planner(self, request):
        """The planner's model call when this is a planning request it can take, else None."""
        plan = getattr(self.assistant, "plan", None)
        if plan is None or not (self.provider.is_local or self.remote_routes) or not is_planning_request(request):
            return None
        return plan

    def _route_research_task(self, request, on_text, offer):
        task = self._research_task(request)
        if task is None:
            return NOT_MINE
        # articles, sources, reviews...: code searches and reads first, then saves (if asked)
        return self._researched(request, task, on_text)

    def _route_research(self, request, on_text, offer):
        research = self.research
        if research is None or not is_research_request(request):
            return NOT_MINE
        if self.research_needs_search and (reason := research.unavailable_reason()) is not None:
            answer = RESEARCH_OFF_REPLY.format(reason=reason)  # no model call: there is nothing to research with
            self._decide("reason", "research_search_off")
            _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
            return answer
        with self._model_call("research"):
            return self._research_answer(request)

    def _route_planner(self, request, on_text, offer):
        plan = self._planner(request)
        if plan is None:
            return NOT_MINE
        return self._plan_answer(request, plan, on_text)

    def _route_memory_answer(self, request, on_text, offer):
        service = self.service
        if service is None:
            return NOT_MINE
        answer = self._everyday("memory", request)
        if answer is not NOT_MINE:
            return answer
        # simple question about saved facts: answered from them, no model call
        try:
            direct = answer_from_memory(request, service)
        except (sqlite3.Error, MemoryStoreError):
            direct = None  # fall through to the agent
        if direct is None:
            return NOT_MINE
        _save_exchange(service, self.session_id, request, direct, self.secrets, self.write)
        return direct

    def _route_chat(self, request, on_text, offer):
        chat = getattr(self.assistant, "chat", None)
        if chat is None or not (self.provider.is_local or self.remote_routes) or not is_chat_request(request):
            return NOT_MINE
        with self._model_call("chat"):
            return self._chat_answer(request, chat, on_text)

    def _route_agent(self, request, on_text, offer):
        """The fallback: the full agent with the tool groups the request names. Takes every request."""
        research = self.research
        if self.context_allowance is None:
            context = self._context(request, self.mem.history_turns, self.mem.max_context_chars)
        else:  # the hosted app (G0.3d): refused here, before anything is sent, when a follow-up's exchange won't fit
            context = self._bounded_context(request)
        self.active_log = research.new_request(request) if research is not None else None
        if self.active_log is not None and context.memory_context != MemoryContext().memory_context:
            self.active_log.user_texts.append(context.memory_context)  # the user's saved facts, not web text
        changes, before = self.todos.changes, self._data_state()
        stored = self._snapshot() if self.verify_changes else None
        try:
            with self._model_call("agent"), self._stage("model"):
                answer = self.assistant.ask(
                    request, recent_conversation=context.recent_conversation, memory_context=context.memory_context
                )
        finally:
            log, self.active_log = self.active_log, None
            self._sources = list(log.pages) if log is not None else []
            if log is not None:
                self._decide("web_counts", log)
        if self.verify_changes:
            verified = verified_reply.compose(request, answer, stored, self._snapshot(), self._actions,
                                              self._tool_unchanged, self._tools_run, self._listing)
            if verified is not None:
                return self._verified_save(request, verified)
        # links the tools never returned are marked unverified, and with web research off every link is
        answer = self._finalized(answer, log if log is not None else RequestLog(request=request))
        answer = self._noted("unsearched_sources_flagged", answer,
                             flag_unsearched(answer, searched=log is not None and log.used,  # "I found these articles"
                                             research_asked=asks_for_sources(request)))  # sources named, no search
        about_todos = "todos" in (tool_groups(request) or ())  # a to-do request: "I've completed it" counts too
        # G1c.3b.4: a sentence claiming what nothing backs is taken out; the fixed note says what is true
        after = self._data_state()  # "I've saved a note" / "I'll remember that" with no tool call, or a reminder
        notes_changed, memory_changed = after.notes != before.notes, after.facts != before.facts
        checks = unbacked_claim_checks(self.todos.changes != changes, notes_changed, memory_changed)
        answer = self._noted("unbacked_claim_flagged", answer, retract_unbacked(
            answer, flag_unbacked_claim(answer, changed=self.todos.changes != changes,  # "added", no tool
                                        about_todos=about_todos), checks))
        answer = self._noted("unbacked_action_flagged", answer, retract_unbacked(
            answer, flag_unbacked_actions(answer, notes_changed=notes_changed, memory_changed=memory_changed,
                                          anything_changed=self.todos.changes != changes or notes_changed
                                          or memory_changed), checks))
        # G0.3e: the answer against what the writing tools themselves reported (a refused title, a saved title the
        # answer misstates) is checked inside _checked, after the allergy guard and so that the claim checks above read
        # only the model's words.
        return self._checked_save(request, answer, self._actions)

    def _verified_save(self, request: str, reply: str) -> str:
        """A reply written by verified_reply, through the same safety checks (allergies included) and saved as shown.
        Refused titles are already in it, so the checks are not given them again."""
        self._decide("check_code", "reply_from_verified_data")
        self._corrections.append("written from what was actually saved")
        return self._checked_save(request, reply, [r for r in self._actions if not r.rejected])

    def _listing(self, kind: str) -> str:
        """The current to-dos, notes or memories, written by code (verified_reply)."""
        if kind == "todo":
            items, title, none = [t.line() for t in self.todos.list()], "Your open to-dos:", "You have no open to-dos."
        elif kind == "note":
            items, title, none = self.notes.list(), "Your notes:", "You have no notes."
        elif self.service is None:
            return "Memory isn't available here."
        else:
            items = [f.line() for f in self.service.list()]
            title, none = "Your saved memories:", "You have no saved memories."
        return f"{title}\n" + "\n".join(f"- {item}" for item in items) if items else none

    def _data_state(self) -> DataState:
        """The notes (name, size, change time) and saved facts as they are now, to see what a request changed."""
        notes = self.notes.snapshot()
        facts: tuple = ()
        if self.service is not None:
            try:
                facts = tuple((f.id, f.status, f.content, f.updated_at) for f in self.service.backup.all_facts())
            except (sqlite3.Error, MemoryStoreError):
                facts = ("unreadable",)
        return DataState(notes, facts)

    @contextmanager
    def _model_call(self, route: str):
        self.using_model, self._route = True, route
        try:
            yield
        finally:
            self.using_model = False
            if self.provider.is_local and self.provider.keep_alive:  # Ollama's default would unload it after 5 min
                self._warm_thread = threading.Thread(target=self.keep_warm, args=(self.provider,), daemon=True,
                                                     name="personal-agent-keep-alive")
                self._warm_thread.start()

    def answered_by(self) -> str:
        """The model behind this request's answer, in readable words; "" when code answered. Shown under each reply, so
        a change of model is never silent. Same rule as the timings log: the cloud model on the cloud route, else this
        session's provider."""
        if self._route in CODE_ROUTES:
            return ""
        if self._route == "cloud":
            used = self._cloud_used or self.cloud
            return model_display_name(used.model) if used is not None else ""
        return self.model_label or model_display_name(self.provider.model)

    def _status(self) -> Status:
        """What this chat can do right now, for the fixed identity and capability answers."""
        research = self.research
        return Status(
            model=self.provider.model, local=self.provider.is_local, provider_name=self.provider.name,
            memory=self.service is not None, memory_in_chat=self.service is not None and self.persistent,
            keyword_only=self.service is not None and self.service.index_reason() is not None,
            research=research is not None, search_name=research.settings.provider if research else "",
            search_off=research is not None and research.unavailable_reason() is not None,
            label=self.model_label, planning=self.remote_routes and getattr(self.assistant, "plan", None) is not None,
            search_setting=self.search_setting,
        )

    def _chat_answer(self, request: str, chat, on_text) -> str:
        """Small talk or a general question on the local model: the compact prompt with no tools,
        a shorter context, and the reply streamed (routing.py decides which requests qualify)."""
        if is_bare_greeting(request):  # a greeting starts fresh: no earlier messages, saved facts or lookup
            context = MemoryContext()
        else:
            context = self._context(request, CHAT_MAX_TURNS, min(CHAT_MAX_CONTEXT_CHARS, self.mem.max_context_chars))
        with self._stage("model"):
            answer = chat(request, recent_conversation=context.recent_conversation,
                          memory_context=context.memory_context, on_text=on_text)
        shaped = follow_requested_format(request, answer)  # "in three sentences": no headings or lists after them
        if shaped != answer:
            self._corrections.append("dropped headings or lists after the requested sentences")
            self._decide("check_code", "extra_structure_dropped")
        answer = trim_to_requested_sentences(request, shaped)  # "in one sentence": the first one only
        if self.verify_changes and verified_reply.asks_to_change(request):  # this route has no tools: nothing can
            same = self._snapshot()  # have changed, whatever the model says
            return self._verified_save(request, verified_reply.compose(request, answer, same, same, [], [], [],
                                                                       self._listing))
        if answer != shaped:
            self._corrections.append(f"kept the first {requested_sentences(request)} of {sentence_count(shaped)} "
                                     "sentences")
            self._decide("check_code", "sentences_trimmed")
        # nothing was retrieved, so any link in the answer is marked unverified, and any claim of research noted
        finalized = self._finalized(answer, RequestLog(request=request))
        answer = self._noted("unsearched_sources_flagged", finalized,
                             flag_unsearched(finalized, searched=False, research_asked=asks_for_sources(request)))
        # this route has no tools: no claim of a finished action can be true, and none stays above its note
        checks = unbacked_claim_checks(False, False, False, about_todos=False)
        answer = self._noted("unbacked_claim_flagged", answer,
                             retract_unbacked(answer, flag_unbacked_claim(answer, changed=False), checks))
        answer = self._noted("unbacked_action_flagged", answer,
                             retract_unbacked(answer, flag_unbacked_actions(answer, anything_changed=False), checks))
        return self._checked_save(request, answer)

    def _plan_answer(self, request: str, plan, on_text) -> str:
        """The daily planner (planner.py): the tasks named in the request, or else the open to-dos. Built by code
        when every task has a duration; otherwise ordered by the local model and checked by code. Changes
        nothing; a fixed reply when there is nothing to plan."""
        tasks, from_todos = plan_tasks(request), False
        if not tasks:
            tasks, from_todos = [t.title for t in self.todos.list()], True
        if not tasks:
            answer = NO_TASKS_REPLY
        else:
            answer = structured_plan(request, tasks)  # every task has a duration: code plans, no model call
            if answer is None:
                with self._model_call("plan"), self._stage("model"):
                    answer = plan(request, tasks, available_time(request), from_todos, on_text=on_text)
                # left-out tasks, invented must-dos, changed durations, the duration total, calendar or "saved"
                # claims, and promised reminders: checked and noted by code
                planned = check_plan(answer, tasks, request)
                if planned != answer:
                    self._decide("check_code", "plan_replaced" if planned.startswith(PLAN_FALLBACK_INTRO)
                                 else "plan_notes_added")
                answer = self._noted("unbacked_action_flagged", planned, flag_unbacked_actions(planned, stores=False))
                if answer.startswith(PLAN_FALLBACK_INTRO):
                    self._corrections.append("the model's plan was replaced by the tasks as given")
            known = {t.title.casefold() for t in self.todos.list()}
            new = [t for t in tasks if " ".join(t.split()).casefold() not in known]
            if new:
                answer += f"\n\n{add_offer(new)}"
                self._plan_offer = new
        return self._checked_save(request, answer)

    def _add_planned(self, tasks: list[str]) -> str:
        """The confirmed offer: each task through the same add tool the plain to-do commands use, and the
        store's own replies shown."""
        known = {t.title.casefold(): t for t in self.todos.list()}
        lines = []
        for task in tasks:
            existing = known.get(" ".join(task.split()).casefold())
            if existing is not None:
                lines.append(f"Already on your list: {existing.line()}")
            else:
                lines.append(run_todo_request(TodoRequest("add", title=task), self.todos))
        return "\n".join(f"- {line}" for line in lines)

    def _verify_answer(self, request: str, kind: str) -> str:
        """An explicit request to check facts or give sources: the research agent when it can run, otherwise
        a fixed reply saying nothing was checked. Never the fast route or the full agent, whose answers are
        not checked against anything."""
        if kind == VERIFY_NO_TOPIC:
            answer = VERIFY_NO_TOPIC_REPLY
            self._decide("reason", "verify_no_topic")
        elif self.research is None:
            answer = VERIFY_OFF_REPLY
            self._decide("reason", "verify_off")
        elif (reason := self.research.unavailable_reason()) is not None:
            answer = f"I can't verify that right now: web search is off, so nothing was looked up. {reason}"
            self._decide("reason", "verify_search_off")
        else:
            with self._model_call("research"):
                return self._research_answer(request)
        return self._checked_save(request, answer)

    def _research_answer(self, request: str) -> str:
        """Obvious research request: the 2-tool research agent only. No memory search, no
        conversation history in the prompt, no fallback to the full agent or another provider."""
        from personal_agent.tools import build_research_tools

        log = self.research.new_request(request)
        web = self.research.settings
        # Every result and page stays in the prompt: fewer results, and on a local model (4,096-token
        # context, 120 s per call) fewer page reads. Remote models keep max_fetches_per_request.
        fetches = web.local_research_fetches if self.provider.is_local else None
        tools = build_research_tools(self.research, log, max_fetches=fetches, max_results=web.research_results,
                                     on_tool=self._tool_watch)
        self._decide("offered", [t.name for t in tools])
        self.active_log = log
        try:
            with self._stage("model"):
                answer = self.assistant.research(request, tools)
        finally:
            self.active_log = None
            self._sources = list(log.pages)
            self._decide("web_counts", log)
        if (not log.used and (self.provider.is_local or self.remote_routes)
                and (query := research_query(request)) is not None):
            # The model answered without searching: that answer is not research. Search and read by code instead
            # (one more model call, only in this case).
            return self._researched(request, ResearchTask(query, None), None, route_set=True)
        finalized = self._finalized(answer, log)
        answer = self._noted("unsearched_sources_flagged", finalized,
                             flag_unsearched(finalized, searched=log.used, research_asked=True))
        answer = self._with_coverage(answer, log)
        return self._checked_save(request, answer)  # history kept

    def _with_coverage(self, answer: str, log) -> str:
        """The answer plus coverage_note when this session reports research coverage (the hosted app does)."""
        note = coverage_note(log) if self.coverage_notes else ""
        if note:
            self._decide("check_code", "coverage_noted")
        return f"{answer}\n\n{note}" if note else answer

    def _researched(self, request: str, task: ResearchTask, on_text=None, route_set: bool = False) -> str:
        """Research run by code (research_save.py): search, read a page, then one model call writes only from that
        page, and the note or to-do tools save the result when the request asks. Without a page read the model
        writes nothing and nothing is saved; the reply says what was searched, found and read."""
        from personal_agent.tools import AddTodoTool, CreateNoteTool

        research = self.research
        reason = research.unavailable_reason() if research is not None else None
        if research is None or reason is not None:
            answer = off_reply(task, reason)
            _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
            return answer
        web = research.settings
        fetches = min(web.local_research_fetches if self.provider.is_local else web.max_fetches_per_request,
                      web.max_fetches_per_request)
        log = research.new_request(request)
        self.active_log = log  # the UI shows the search and the page read as they happen
        page = summary = None
        try:
            with self._model_call("research") if not route_set else nullcontext():
                found = research.search(task.query, log, web.research_results)  # what search_web runs
                for url, _snippet in list(log.search_snippets):
                    if log.pages or log.fetches >= fetches:
                        break
                    text = research.fetch(url, log)  # what fetch_webpage runs: robots.txt, size and type checks
                    if log.pages:
                        page = text
                if page is not None:
                    with self._stage("model"):
                        summary = self.assistant.summarise(request, task.destination, page, on_text)
        finally:
            self.active_log = None
            self._sources = list(log.pages)
            self._decide("web_counts", log)
        if not log.search_snippets:
            answer = nothing_found_reply(task, found)
        elif summary is None:
            answer = unread_reply(task, log.search_snippets)
        else:
            changes, before = self.todos.changes, self._data_state()
            answer = self._finalized(summary, log)  # links and quotations checked; "Sources checked:" = pages read
            unsupported = unsupported_terms(summary, page)  # names and numbers the page does not contain
            if unsupported:
                answer += "\n\n" + UNSUPPORTED_NOTE.format(", ".join(unsupported))
                self._decide("check_code", "unsupported_terms_noted")
            extra = unread_results(log.search_snippets, {p.url for p in log.pages})
            saved = []
            if task.destination == NOTE:
                taken = {name.casefold() for name in self.notes.list()}
                content = f"{answer}\n\nRequest: {request}\nSearched the web for: {task.query}"
                saved.append(CreateNoteTool(store=self.notes)._run(name=note_name(task.query, taken), content=content))
            elif task.destination == TODOS:
                items, too_long = todo_items(summary)
                kept = [i for i in items if not unsupported_terms(i, page)]  # nothing the page does not say is saved
                if len(kept) < len(items):
                    saved.append(f"Not added ({len(items) - len(kept)}): a name or number in it is not in the page.")
                if too_long:
                    saved.append(f"Not added ({too_long}): longer than {MAX_TODO_CHARS} characters.")
                if not items and not too_long:
                    saved.append("The page gave no list of points to add, so no to-do was added.")
                for item in kept:
                    saved.append(AddTodoTool(store=self.todos)._run(title=item))
            after = self._data_state()
            # The claim checks read the model's text only: the lines code wrote ("no to-do was added") are facts.
            checked = flag_unbacked_actions(flag_unbacked_claim(summary, changed=self.todos.changes != changes),
                                            notes_changed=after.notes != before.notes)
            claim_notes = checked[len(summary):].strip()
            if claim_notes:
                self._decide("check_code", "unbacked_claim_flagged")
            answer = "\n\n".join(part for part in (answer, extra, "\n".join(saved), claim_notes) if part)
            answer = self._with_coverage(answer, log)
        return self._checked_save(request, answer)

    # --- cloud mode: one approved message to the cloud model (cloud_gateway.py) ---

    def cloud_reply(self, message: str, backup: bool = False) -> Reply:
        """The privacy gateway for one message: the checks, the person's approval of the exact text, then one
        stateless request with no tools. A failure is reported as such: nothing falls back to the local model, and
        nothing switches between the cloud model and the backup. backup: the backup model the person chose."""
        self._timings, self._route, self._corrections, self._sources, self._context_facts = {}, "cloud", [], [], []
        self._plan_offer, self._cloud_used = None, None  # a pending plan offer is withdrawn by any other message
        self._request_text = message  # the allergy guard reads an allergy stated in it; nothing else is sent
        started, result = time.monotonic(), None
        try:
            result = self._cloud(message, backup)
            return result
        finally:
            self._log_timings(time.monotonic() - started, result is not None and result.kind == "answer")

    def cloud_verdict(self, message: str) -> Verdict:
        """Whether the message may be offered for the cloud: cloud_gateway.check with what only this computer
        knows (how the app would route it, and what the stores hold)."""
        return check(message, self._private_context(message), handled_locally=self._handled_locally(message))

    def _cloud(self, message: str, backup: bool = False) -> Reply:
        provider = self.backup if backup else self.cloud
        if provider is None:
            self._decide("reason", "backup_off" if backup else "cloud_off")
            return Reply("command", BACKUP_OFF_REPLY if backup else OFF_REPLY)
        display = model_display_name(provider.model)
        if backup and not provider.vision and (problem := text_only_problem(message, display)):
            self._decide("reason", "backup_text_only")
            return Reply("command", problem)
        # G1c.3b.8: the same restriction as the local routes, decided here on this computer before the gateway: a
        # food choice with an allergy known is never sent, so neither the allergy nor the question leaves
        allergies = allergy_guard.stated_allergies((text for _id, text in self._saved_facts()), message)
        restricted = allergy_guard.restricted_answer(message, allergies, self._recent_exchange, self.food_suggestions)
        if restricted is not None:
            self._decide("checks", ("allergy_recommendation_restricted",))
            _save_exchange(self.service, self.session_id, message, restricted, self.secrets, self.write)
            return Reply("answer", restricted)
        verdict = self.cloud_verdict(message)
        if not verdict.allowed:
            self._decide("reason", "cloud_kept_local")
            return Reply("command", kept_local_reply(verdict.reasons))
        if missing := missing_credentials(provider):  # names only (Cloudflare also needs its account ID)
            self._decide("reason", "cloud_key_missing")
            return Reply("error", f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set, so nothing "
                                  f"was sent to {provider.name}. To answer it here, send it again in Local mode.")
        question = (backup_approval_question(message, provider.name, provider.model, display) if backup else
                    approval_question(message, provider.name, provider.model))
        if not self.confirm(question):
            self._decide("reason", "cloud_not_approved")
            return Reply("command", NOT_APPROVED_REPLY)
        self._decide("reason", "backup_sent" if backup else "cloud_sent")
        self._cloud_used, self.using_model = provider, True
        try:
            with self._stage("model"):
                result = single_request(provider, cloud_messages(message), CLOUD_MAX_TOKENS)
                decisions.note_usage_counts(result.prompt_tokens, result.completion_tokens)  # for the record
        except Exception as exc:  # rate limit, timeout, rejected key, anything: reported, never retried elsewhere
            self.note_decision("failed", exc, provider)
            detail = describe_error(exc, provider, self.secrets, hosted=self.hosted)
            if backup:
                return Reply("error", backup_failed_reply(detail, display))
            offer = (backup_hint(model_display_name(self.backup.model))
                     if self.backup is not None and classify(exc, provider).kind in BACKUP_OFFER_KINDS else "")
            return Reply("error", failed_reply(detail) + offer)
        finally:
            self.using_model = False
        if not result.text:
            self._decide("failure_kind", FailureKind.EMPTY.value)
            empty = "the model returned an empty answer."
            return Reply("error", backup_failed_reply(empty, display) if backup else failed_reply(empty))
        answer = self._finalized(result.text, RequestLog(request=message))  # links it gave are marked unverified
        checks = unbacked_claim_checks(False, False, False, about_todos=False)  # it has no tools: no action
        answer = self._noted("unbacked_claim_flagged", answer,
                             retract_unbacked(answer, flag_unbacked_claim(answer, changed=False), checks))
        answer = self._noted("unbacked_action_flagged", answer,
                             retract_unbacked(answer, flag_unbacked_actions(answer, anything_changed=False), checks))
        note = (backup_answered_note(provider.name, provider.model, display) if backup else
                answered_note(provider.name, provider.model))
        answer = f"{self._checked(answer)}\n\n{note}"
        _save_exchange(self.service, self.session_id, message, answer, self.secrets, self.write)  # kept locally only
        return Reply("answer", answer)

    def _handled_locally(self, message: str) -> bool:
        """Whether this computer would answer it with its own commands or a route for the person's data: help, the
        exit words and this session's own commands, or any capability the registry marks as recognised by a matcher
        (capabilities.gateway_matchers: remember-that, about, the calculator, to-dos, notes, verify, research and the
        planner). The same decisions as before G1b (test_local_only_registry.py)."""
        command = " ".join(message.lower().split())
        if command == "help" or command in EXIT_WORDS or _match_command(command, message, self.commands):
            return True
        return any(matcher(message, self.todos) if takes_todos else matcher(message)
                   for matcher, takes_todos in _gateway_matchers())

    def _private_context(self, message: str) -> PrivateContext:
        """What the stores hold, for the overlap check, read locally. If they cannot be read, the message counts
        as matching them: the check fails closed."""
        texts: list[tuple[str, str]] = []
        semantic = None
        try:
            texts += [("your to-dos", t.title) for t in self.todos.list(include_done=True)]
            for name in self.notes.list():
                texts.append(("your notes", f"{name.replace('-', ' ')}\n{self.notes.read(name)}"))
            if self.service is not None:
                texts += [("your saved memories", f.content) for f in self.service.backup.all_facts()]
                texts += [("this chat", t.content) for t in self.service.recent_turns(50, session_id=self.session_id)]
                if self.service.grounded_facts(message, 1):
                    semantic = "your saved memories"
        except Exception:
            semantic = "your local data (it could not be checked)"
        return PrivateContext(tuple(texts), semantic)

    def close(self) -> None:
        if self.service is not None:
            self.service.close()


def run_chat(
    settings: Settings,
    provider: ProviderConfig,
    read=input,
    write=print,
    assistant_factory=None,
    workspace: Path = WORKSPACE_DIR,
    index_factory=None,
    research_factory=None,
) -> int:
    try:
        session = ChatSession(settings, provider, make_confirm(read, write), write, assistant_factory,
                              workspace, index_factory, research_factory)
    except ChatUnavailable as exc:
        write(f"Cannot start chat with {provider.name}: {exc}")
        fallback = settings.fallback
        if fallback and not provider.is_local:  # suggest local for remote failures, never the reverse
            write(f"To use the local model instead: python -m personal_agent chat --provider {fallback.name}")
        return 1
    try:
        return chat_loop(session.ask, provider, read=read, write=write, secrets=session.secrets,
                         commands=session.commands, cloud=session.cloud_reply, record=session.recorded,
                         note=session.note_decision)
    finally:
        session.close()


def _announce_research(research, write) -> None:
    reason = research.unavailable_reason()
    name = research.settings.provider
    if reason:
        write(f"Web research: fetch_webpage on; search_web ({name}) OFF - {reason}")
    else:
        source = {"environment": "contact from the environment", "config": "contact from providers.toml"}.get(
            research.settings.contact_source, "no contact needed")
        write(f"Web research: on (read-only; search via {name}, {source}; at most "
              f"{research.settings.max_searches_per_request} searches and "
              f"{research.settings.max_fetches_per_request} page reads per request).")


def _announce_memory(provider: ProviderConfig, persistent: bool, service: MemoryService | None, write) -> None:
    if service is None:
        return
    if not persistent:
        write(f"Memory: your requests are sent to {provider.name}, but saved memories and earlier "
              "conversations are NOT shared with it (set share_with_remote = true under [memory] to allow).")
        return
    reason = service.index_reason()
    semantic = "semantic search ON (local)" if not reason else f"semantic search OFF: {reason}"
    write(f"Memory: on - {semantic}. Type 'memory status' for details.")


def _memory_commands(service: MemoryService, confirm) -> dict[str, Command]:
    def clear_history(_arg: str) -> str:
        count = service.count_turns()
        if count == 0:
            return "Conversation history is already empty."
        if not confirm(f"Delete all {count} saved conversation turns?"):
            return f"Not cleared. Conversation history is unchanged ({count} turns)."
        service.clear_history()
        return f"Conversation history cleared ({count} turns deleted)."

    def restore(arg: str) -> str:
        try:
            service.backup_path(arg)
        except MemoryStoreError as exc:
            return f"Error: {exc}"
        if not confirm(f"Replace current memory with {arg}? A safety copy of the current state is saved first."):
            return "Restore cancelled. Memory is unchanged."
        return service.restore(arg).message

    def list_backups(_arg: str) -> str:
        names = service.list_backups()
        return "\n".join(names) if names else "No backups yet. Type 'memory backup' to create one."

    return {
        "clear history": clear_history,
        "memory status": lambda _arg: service.status(),
        "memory backup": lambda _arg: service.create_backup().message,
        "memory backups": list_backups,
        "memory restore": restore,
        "memory reindex": lambda _arg: service.reindex().message,
    }


NOT_MINE = object()  # a route step's answer when the request is not for it: the next step is tried
# The route steps that answer by code alone and never ask a model. The rest may: they take a model slot.
CODE_STEPS = frozenset({"plan_offer", "remember", "about", "calculator", "todos", "notes", "food_choice",
                        "memory_answer"})
INSTANT_MISSED = "That couldn't be done straight away, so nothing was changed. Please send it again."
# Each top-level route step of the registry (capabilities.TOP_LEVEL_ROUTES) and the ChatSession method that runs it.
_ROUTE_METHODS = {
    "plan_offer": "_route_plan_offer", "remember": "_route_remember", "about": "_route_about",
    "calculator": "_route_calculator", "todos": "_route_todos", "notes": "_route_notes",
    "food_choice": "_route_food_choice", "verify": "_route_verify",
    "research_task": "_route_research_task", "research": "_route_research", "planner": "_route_planner",
    "memory_answer": "_route_memory_answer", "chat": "_route_chat", "agent": "_route_agent",
}


@cache
def _gateway_matchers() -> tuple[tuple[Callable, bool], ...]:
    """The registry's local-only matcher functions, each once, in the registry's order, with whether it also needs
    the to-do store (parse_todo_request)."""
    seen, out = set(), []
    for cap in gateway_matchers():
        if cap.gateway_matcher not in seen:
            seen.add(cap.gateway_matcher)
            out.append((resolve(cap.gateway_matcher), "todos" in cap.gateway_args))
    return tuple(out)


def _save_exchange(service, session_id, request, answer, secrets, write) -> None:
    """Keep only the user's words and the final answer: no tool output or debug text."""
    if service is None:
        return
    if looks_like_secret(request) or looks_like_secret(answer) or redact(answer, secrets) != answer:
        write("note> This exchange was not saved to history because it looked like it contained a credential.")
        return
    try:
        service.add_exchange(session_id, request, answer)
    except (MemoryStoreError, sqlite3.Error) as exc:
        write(f"warning> Could not save conversation history: {type(exc).__name__}.")
