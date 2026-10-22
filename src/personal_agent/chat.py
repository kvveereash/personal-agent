"""Interactive chat loop and the checks that run before any model request."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from personal_agent.config import WORKSPACE_DIR, ConfigError, ProviderConfig, Settings, get_api_key
from personal_agent.doctor import ollama_models
from personal_agent.llm import ProviderUnavailable, connection_kwargs
from personal_agent.notes import NoteStore
from personal_agent.todos import TodoStore

HELP = """Type a question or a request and press Enter.
Examples:  add "buy milk" to my to-dos   |   show my to-dos   |   complete #1
           delete #1 (asks you first)    |   save a note called ideas: ...   |   read note ideas
Commands:  help   show this message
           exit   quit (also: quit, Ctrl+C)"""

CONFIRM_WORDS = {"y", "yes"}

EXIT_WORDS = {"exit", "quit"}
MAX_REQUEST_CHARS = 4000
MAX_ERROR_CHARS = 300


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
) -> int:
    secrets = list(secrets)
    write(f"Personal agent  |  model: {provider.label()}")
    if not provider.is_local:
        write(f"Note: every request uses {provider.name}'s free quota.")
    write(HELP)
    while True:
        try:
            # PowerShell 5.1 prefixes piped input with a byte-order mark.
            request = read("\nyou> ").replace("﻿", "").strip()
        except (EOFError, KeyboardInterrupt):
            write("\nGoodbye.")
            return 0
        if not request:
            continue
        command = request.lower()
        if command in EXIT_WORDS:
            write("Goodbye.")
            return 0
        if command == "help":
            write(HELP)
            continue
        if len(request) > MAX_REQUEST_CHARS:
            write(f"error> Request is too long ({len(request)} characters, limit {MAX_REQUEST_CHARS}).")
            continue

        write("agent> (thinking...)")
        try:
            answer = ask(request)
        except KeyboardInterrupt:
            write("error> Cancelled.")
            continue
        except Exception as exc:  # one failed request must not end the session
            write(f"error> {describe_error(exc, provider, secrets)}")
            continue
        write(f"agent> {answer}")


def make_confirm(read: Callable[[str], str], write: Callable[[str], None]) -> Callable[[str], bool]:
    """Ask the human, not the model. Anything but 'y'/'yes' (or no answer) means no."""

    def confirm(question: str) -> bool:
        try:
            answer = read(f"confirm> {question} Type 'yes' to confirm: ")
        except (EOFError, KeyboardInterrupt):
            write("")
            return False
        return answer.replace("﻿", "").strip().lower() in CONFIRM_WORDS

    return confirm


def run_chat(
    settings: Settings,
    provider: ProviderConfig,
    read=input,
    write=print,
    assistant_factory=None,
    workspace: Path = WORKSPACE_DIR,
) -> int:
    problem = preflight(provider)
    if problem:
        write(f"Cannot start chat with {provider.name}: {problem}")
        fallback = settings.fallback
        if fallback and not provider.is_local:  # suggest local for remote failures, never the reverse
            write(f"To use the local model instead: python -m personal_agent chat --provider {fallback.name}")
        return 1

    if assistant_factory is None:
        from personal_agent.agent import Assistant as assistant_factory
    from personal_agent.tools import build_tools

    todos = TodoStore(workspace / "todos.db")
    notes = NoteStore(workspace / "notes")
    confirm = make_confirm(read, write)
    assistant = assistant_factory(provider, tools_factory=lambda: build_tools(todos, notes, confirm))
    secrets = [get_api_key(p) for p in settings.providers.values()]
    return chat_loop(assistant.ask, provider, read=read, write=write, secrets=secrets)
