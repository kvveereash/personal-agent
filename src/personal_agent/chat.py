"""Interactive chat loop and the checks that run before any model request."""

from __future__ import annotations

import re
import sqlite3
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from personal_agent.about import Status, about_kind, about_reply
from personal_agent.config import WORKSPACE_DIR, ConfigError, MemorySettings, ProviderConfig, Settings, get_api_key
from personal_agent.doctor import ollama_models
from personal_agent.llm import ProviderUnavailable, connection_kwargs
from personal_agent.memory import BackupStore, MemoryContext, MemoryStoreError, fit_context, looks_like_secret
from personal_agent.memory_answers import answer_from_memory
from personal_agent.memory_service import MemoryService
from personal_agent.notes import NoteStore
from personal_agent.research import ResearchSession, finalize_answer, is_research_request
from personal_agent.routing import CHAT_MAX_CONTEXT_CHARS, CHAT_MAX_TURNS, is_chat_request
from personal_agent.semantic import SemanticUnavailable
from personal_agent.todos import TodoStore

HELP = """Type a question or a request and press Enter.
Examples:  add "buy milk" to my to-dos   |   show my to-dos   |   complete #1
           delete #1 (asks you first)    |   save a note called ideas: ...   |   read note ideas
           remember that I prefer tea    |   what do you remember about me?  |   forget memory #2
Commands:  help                  show this message
           memory status         where memory is stored and whether semantic search is on
           memory backup         save a copy of memory_backup.db in workspace/backups
           memory backups        list saved copies
           memory restore NAME   restore a saved copy (asks you first; forgotten facts stay forgotten)
           memory reindex        rebuild the semantic index from the backup
           clear history         delete saved conversation history (asks you first)
           exit                  quit (also: quit, Ctrl+C)"""

CONFIRM_WORDS = {"y", "yes"}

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


def describe_error(exc: BaseException, provider: ProviderConfig, secrets: Iterable[str | None] = ()) -> str:
    """A short, secret-free explanation of a failed request."""
    names, texts = set(), []
    cur: BaseException | None = exc
    while cur is not None:
        names.add(type(cur).__name__)
        texts.append(str(cur).lower())
        cur = cur.__cause__ or cur.__context__

    if "EmptyResponse" in names:
        message = "The model returned an empty answer. Try rephrasing, or check reasoning_effort in config/providers.toml."
    elif "RateLimitError" in names:
        message = f"{provider.name}: rate limit or free quota reached. Not retrying; wait and try again."
    elif names & {"APITimeoutError", "Timeout", "TimeoutError"} or any("timed out" in t for t in texts):
        message = f"{provider.name}: no answer within {provider.timeout_s:.0f}s (timeout_s in config/providers.toml)."
    elif "AuthenticationError" in names:
        message = f"{provider.name}: the API key was rejected. Check {provider.api_key_env} in .env."
    elif names & {"APIConnectionError", "ConnectError", "ConnectionError"}:
        hint = " Is Ollama running? Start it with: ollama serve" if provider.is_local else ""
        message = f"{provider.name}: could not reach the model.{hint}"
    elif isinstance(exc, (ProviderUnavailable, ConfigError)):
        message = str(exc)
    else:
        message = f"{type(exc).__name__}: {exc}"
    message = redact(message, secrets)
    return message if len(message) <= MAX_ERROR_CHARS else message[: MAX_ERROR_CHARS - 3] + "..."


def chat_loop(
    ask: Callable[[str], str],
    provider: ProviderConfig,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
    secrets: Iterable[str | None] = (),
    commands: Mapping[str, Command] | None = None,
) -> int:
    secrets = list(secrets)
    commands = commands or {}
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
        write(reply(request, ask, provider, secrets, commands,
                    before_model=lambda: write("agent> (thinking...)")).line())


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
) -> Reply:
    """One request: help, a command handled by code, the length limit, or the agent. Never raises
    for a failed request: a failed request must not end the session (CLI) or the page (web UI)."""
    command = " ".join(request.lower().split())
    if command == "help":
        return Reply("help", HELP)
    handler = _match_command(command, request, commands or {})
    if handler is not None:  # handled by code, never sent to the model
        return Reply("command", handler())
    if len(request) > MAX_REQUEST_CHARS:
        return Reply("error", f"Request is too long ({len(request)} characters, limit {MAX_REQUEST_CHARS}).")
    before_model()
    try:
        return Reply("answer", ask(request))
    except KeyboardInterrupt:
        return Reply("error", "Cancelled.")
    except Exception as exc:
        return Reply("error", describe_error(exc, provider, secrets))


def _match_command(command: str, request: str, commands: Mapping[str, Command]):
    for name in sorted(commands, key=len, reverse=True):  # longest name wins
        if command == name or command.startswith(name + " "):
            argument = " ".join(request.split())[len(name):].strip()
            return lambda: commands[name](argument)
    return None


def make_confirm(read: Callable[[str], str], write: Callable[[str], None]) -> Callable[[str], bool]:
    """Ask the human, not the model. Anything but 'y'/'yes' (or no answer) means no."""

    def confirm(question: str) -> bool:
        try:
            answer = read(f"confirm> {question} Type 'yes' to confirm: ")
        except (EOFError, KeyboardInterrupt):
            write("")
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
    ):
        problem = preflight(provider)
        if problem:
            raise ChatUnavailable(problem)

        if assistant_factory is None:
            from personal_agent.agent import Assistant as assistant_factory
        from personal_agent.tools import build_tools

        self.provider = provider
        self.write = write
        todos = TodoStore(workspace / "todos.db")
        notes = NoteStore(workspace / "notes")
        self.mem = settings.memory
        # Saved facts and earlier sessions go to the model only if it runs locally,
        # or the user explicitly turned on sharing with remote models.
        self.persistent = provider.is_local or self.mem.share_with_remote
        self.service = build_memory_service(settings, workspace, write, index_factory)
        self.session_id = uuid.uuid4().hex
        _announce_memory(provider, self.persistent, self.service, write)

        self.research = None
        if settings.web.enabled:
            self.research = (research_factory or ResearchSession)(settings.web)
            _announce_research(self.research, write)
        self.active_log = None  # this request's RequestLog: read by the web tools (and shown as progress)
        self.using_model = False  # True only while a model is answering (shown as progress in the web UI)

        shared = self.service if self.persistent else None
        self.assistant = assistant_factory(
            provider,
            tools_factory=lambda request: build_tools(todos, notes, confirm, facts=shared, request=request,
                                                      research=self.research, research_log=self.active_log),
        )
        self.secrets = [get_api_key(p) for p in settings.providers.values()]
        self.commands = _memory_commands(self.service, confirm) if self.service is not None else {}

    def reply(self, request: str, before_model: Callable[[], None] = lambda: None,
              on_text: Callable[[str], None] | None = None) -> Reply:
        """One message. on_text receives the reply so far when the fast chat route streams it."""
        return reply(request, lambda r: self.ask(r, on_text), self.provider, self.secrets, self.commands,
                     before_model)

    def _context(self, request: str, turns: int, max_chars: int) -> MemoryContext:
        """Recent history and related saved facts for the model, as labelled data."""
        context = MemoryContext()
        if self.service is not None:
            try:
                recent = self.service.recent_turns(turns, session_id=None if self.persistent else self.session_id)
                found = self.service.search(request, self.mem.max_facts) if self.persistent else []
                context = fit_context(recent, found, max_chars)
            except (sqlite3.Error, MemoryStoreError) as exc:  # answer without memory rather than fail
                self.write(f"warning> Memory lookup skipped: {type(exc).__name__}.")
        return context

    def ask(self, request: str, on_text: Callable[[str], None] | None = None) -> str:
        service, research, write = self.service, self.research, self.write
        fact = parse_remember_that(request)
        if fact is not None:  # explicit save: handled by code, no model call
            if service is None:
                return "Not saved: memory is unavailable (see the warning when the chat started)."
            answer = service.remember(fact, "general", source="user typed 'remember that'").message
            _save_exchange(service, self.session_id, request, answer, self.secrets, write)
            return answer
        kind = about_kind(request)
        if kind is not None:  # "who are you?" / "what can you do?": a fixed, accurate answer, no model call
            answer = about_reply(kind, self._status())
            _save_exchange(service, self.session_id, request, answer, self.secrets, write)
            return answer
        if research is not None and is_research_request(request):
            with self._model_call():
                return self._research_answer(request)
        if service is not None:  # simple question about saved facts: answered from them, no model call
            try:
                direct = answer_from_memory(request, service)
            except (sqlite3.Error, MemoryStoreError):
                direct = None  # fall through to the agent
            if direct is not None:
                _save_exchange(service, self.session_id, request, direct, self.secrets, write)
                return direct
        chat = getattr(self.assistant, "chat", None)
        if chat is not None and self.provider.is_local and is_chat_request(request):
            with self._model_call():
                return self._chat_answer(request, chat, on_text)
        context = self._context(request, self.mem.history_turns, self.mem.max_context_chars)
        self.active_log = research.new_request(request) if research is not None else None
        if self.active_log is not None and context.memory_context != MemoryContext().memory_context:
            self.active_log.user_texts.append(context.memory_context)  # the user's saved facts, not web text
        try:
            with self._model_call():
                answer = self.assistant.ask(
                    request, recent_conversation=context.recent_conversation, memory_context=context.memory_context
                )
        finally:
            log, self.active_log = self.active_log, None
        if research is not None:
            answer = finalize_answer(answer, log)  # links the tools never returned are marked unverified
        _save_exchange(service, self.session_id, request, answer, self.secrets, write)
        return answer

    @contextmanager
    def _model_call(self):
        self.using_model = True
        try:
            yield
        finally:
            self.using_model = False

    def _status(self) -> Status:
        """What this chat can do right now, for the fixed identity and capability answers."""
        research = self.research
        return Status(
            model=self.provider.model, local=self.provider.is_local, provider_name=self.provider.name,
            memory=self.service is not None, memory_in_chat=self.service is not None and self.persistent,
            keyword_only=self.service is not None and self.service.index_reason() is not None,
            research=research is not None, search_name=research.settings.provider if research else "",
            search_off=research is not None and research.unavailable_reason() is not None,
        )

    def _chat_answer(self, request: str, chat, on_text) -> str:
        """Small talk or a general question on the local model: the compact prompt with no tools,
        a shorter context, and the reply streamed (routing.py decides which requests qualify)."""
        context = self._context(request, CHAT_MAX_TURNS, min(CHAT_MAX_CONTEXT_CHARS, self.mem.max_context_chars))
        answer = chat(request, recent_conversation=context.recent_conversation,
                      memory_context=context.memory_context, on_text=on_text)
        if self.research is not None:  # nothing was retrieved, so any link in the answer is marked unverified
            answer = finalize_answer(answer, self.research.new_request(request))
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _research_answer(self, request: str) -> str:
        """Obvious research request: the 2-tool research agent only. No memory search, no
        conversation history in the prompt, no fallback to the full agent or another provider."""
        from personal_agent.tools import build_research_tools

        log = self.research.new_request(request)
        web = self.research.settings
        # Every result and page stays in the prompt: fewer results, and on a local model (4,096-token
        # context, 120 s per call) fewer page reads. Remote models keep max_fetches_per_request.
        fetches = web.local_research_fetches if self.provider.is_local else None
        tools = build_research_tools(self.research, log, max_fetches=fetches, max_results=web.research_results)
        self.active_log = log
        try:
            answer = self.assistant.research(request, tools)
        finally:
            self.active_log = None
        answer = finalize_answer(answer, log)
        _save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)  # history kept
        return answer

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
                         commands=session.commands)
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
