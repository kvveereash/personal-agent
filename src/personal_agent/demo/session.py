"""DemoChatSession: the hosted Personal Agent's session. The private app's ChatSession, on a visitor's own folder,
with the hosted limits applied before every message.

Since Phase H1 it has the local app's capabilities (docs/hosted-parity.md): chat with history, memory (keyword
search: there is no Ollama for embeddings on the host), memory commands, to-dos and notes with every confirmation,
the daily planner, web research with its checks and source cards, research saved to notes or to-dos, and the
fast chat route, all on Groq. What it can reach comes from what it is given: the visitor's folder as its workspace
and the hosted settings (demo/config.py), so its tools act on that folder only. Replies never show the folder's
server path. The limits run in this order, and a refused message reaches no model and costs nothing: input length,
personal data, the session's quota, the app-wide concurrency limit, a signed-in person's usage limits (G3.4,
usage_controls.py: when the app turns them on), the daily budget. Inside, every model call is checked again against
the person's and the shared limits, then the G0.3 per-minute budget, before it is sent.
"""

from __future__ import annotations

from collections.abc import Callable
import re
from pathlib import Path

from personal_agent import bounded_context
from personal_agent.agent import CHAT_SYSTEM_PROMPT
from personal_agent.capabilities import HOSTED, help_body
from personal_agent.chat import ChatSession, Reply
from personal_agent.cloud_gateway import personal_data
from personal_agent.cloud_gateway import BACKUP_OFF_REPLY, OFF_REPLY
from personal_agent.config import CONTACT_ENV
from personal_agent.demo.config import (
    DEMO_BACKUP_MODEL,
    DEMO_MODEL_NAME,
    HOSTED_RESEARCH_MAX_ITER,
    WEB_CONTACT_ENV,
    DemoLimits,
    demo_provider,
    demo_settings,
)
from personal_agent.demo.limits import Concurrency, DailyLedger, LimitUnavailable, SessionQuota
from personal_agent.memory_service import BACKUP_NAME
from personal_agent import usage_controls

STORAGE = "your hosted storage"  # what replies say instead of the server path of the visitor's folder
TOO_LONG = "That message is too long for the demo ({length} characters; the limit is {limit}). Nothing was sent."
PERSONAL = ("Not sent: the message seems to contain {what}. This demo sends messages to Groq in the cloud, so "
            "please leave sensitive personal information out.")
SESSION_USED = ("You have used all {limit} messages for this session. Thanks for trying the demo! Reload the page "
                "later for a new session.")
BUSY = "The demo is busy answering other visitors. Please try again in a moment. Nothing was sent."
BUDGET_USED = "The demo has reached today's message limit. Please try again tomorrow. Nothing was sent."
UNVERIFIED = "The demo's usage limit cannot be checked right now, so it is paused. Nothing was sent."
# Laid out like the private app's help (chat.HELP), so the page shows it the same way.
HOSTED_HELP = ("This is the hosted Personal Agent: {model} in the cloud, with your own to-dos, notes, memories and "
               "chat history for this browser session.\n" + help_body(HOSTED) + "\n"  # the middle: capabilities.py
               "Limits: {messages} messages per session and {chars} characters per message.\n"
               "Data: kept for this browser session only. Download my data and Reset are under Settings and "
               "help.").replace(
    "{model}", DEMO_MODEL_NAME)  # the model's name from demo/config.py; {messages} and {chars} are filled per session
# Added to the help when web search cannot run here, so the examples above never promise a search.
RESEARCH_OFF_HELP = (f"\nResearch: web search is off on this server until its {WEB_CONTACT_ENV} setting is set, so "
                     "research and verify say so instead of searching.")
MODEL_LABEL = f"{DEMO_MODEL_NAME} on Groq"
SEARCH_SETTING = f"this server's {WEB_CONTACT_ENV} setting"
NO_CLOUD_MODE = "Everything here already runs in the cloud on Groq, so there is no separate cloud mode. Nothing was sent."
NO_BACKUP_MODEL = ("There is no backup model to choose on this demo: every answer comes from the model shown under it. "
                   "Nothing was sent.")
# Replies keep their meaning but speak about the hosted app, not the private app's config files and folders.
SEARCH = "keyword search on the hosted app"
NO_REINDEX = "Memory search here is keyword search, so there is no index to rebuild. Your memories are unchanged."
HOSTED_WORDING = (
    (re.compile(r"Saved to the local backup only; semantic search is off \([^)]*\)\."), "Saved in your hosted storage."),
    (re.compile(r"Removed from the local backup; semantic search is off\."), "Removed from your hosted storage."),
    (re.compile(r"Semantic search is off \([^)]*\); nothing to reindex\."), "Memory search here is keyword search."),
    (re.compile(r"Wikipedia search needs your contact details .*?in the User-Agent\."),
     "Web search is off on this server: Wikipedia asks every app for contact details, and this server's "
     f"{WEB_CONTACT_ENV} setting is not set yet."),
    (re.compile(re.escape(OFF_REPLY)), NO_CLOUD_MODE),
    (re.compile(re.escape(BACKUP_OFF_REPLY)), NO_BACKUP_MODEL),
    (re.compile(r'engine = "sqlite" in \[memory\]'), SEARCH),
    (re.compile(r"the local backup"), "your hosted storage"),
    # A model can paraphrase a tool message that named the private app's setting (2026-11-02 staging): the
    # hosted app's own setting is the only one a visitor may be pointed at.
    (re.compile(re.escape(CONTACT_ENV)), WEB_CONTACT_ENV),
)
# The private app's chat rules, word for word, except where it runs (a test checks the two stay in step).
HOSTED_CHAT_PROMPT = CHAT_SYSTEM_PROMPT.replace(
    "a friendly assistant on the user's computer", f"a friendly assistant running in the cloud ({MODEL_LABEL})")


def hosted_words(text: str) -> str:
    """The private app's config hints replaced by what is true on the hosted app (HOSTED_WORDING)."""
    for pattern, hosted in HOSTED_WORDING:
        text = pattern.sub(hosted, text)
    return text


def earlier_chats(turns, limit: int) -> list[list[dict]]:
    """G3.5: a person's saved turns (oldest first) as chats for a new tab's Chats list, one per chat session, the
    newest `limit` of them. Replies are shown in the hosted app's words, as they were when first shown (G3.6 trial:
    the stored text keeps the private app's wording)."""
    chats: dict[str, list[dict]] = {}
    for turn in turns:
        if turn.role == "assistant":
            message = {"role": "assistant", "text": hosted_words(turn.content), "kind": "answer"}
        else:
            message = {"role": turn.role, "text": turn.content}
        chats.setdefault(turn.session_id, []).append(message)
    return [m for m in chats.values() if m][-limit:]


class DemoChatSession(ChatSession):
    def __init__(self, sandbox: Path, confirm: Callable[[str], bool], write: Callable[[str], None],
                 limits: DemoLimits, quota: SessionQuota, ledger: DailyLedger, concurrency: Concurrency,
                 assistant_factory=None, research_factory=None, storage=None, usage=None):
        self.sandbox = Path(sandbox)
        # G3.3: storage (tenant_storage.TenantStorage) puts a signed-in person's data in the shared database; the
        # sandbox folder then holds only the session's content-free logs
        super().__init__(demo_settings(), demo_provider(), confirm, lambda text: write(self._hosted(text)),
                         assistant_factory=assistant_factory, workspace=self.sandbox,
                         research_factory=research_factory, memory=True, storage=storage)
        if self.service is not None:  # no semantic index here, so nothing to reindex; status in hosted words
            self.commands["memory reindex"] = lambda _arg: NO_REINDEX
            self.commands["memory status"] = lambda _arg: self._memory_status()
            if storage is not None:  # the database service keeps the backups: no backup files to make or restore
                from personal_agent.tenant_storage import NO_FILE_BACKUPS
                for name in ("memory backup", "memory backups", "memory restore"):
                    self.commands[name] = lambda _arg: NO_FILE_BACKUPS
        self.limits, self.quota, self.ledger, self.concurrency = limits, quota, ledger, concurrency
        # G3.4: the signed-in person's usage scope (usage_controls.UsageScope), or None (no per-person limits)
        self.usage = usage
        llm = getattr(self.assistant, "llm", None)
        if llm is not None and hasattr(llm, "max_tokens"):
            llm.max_tokens = limits.max_output_tokens  # every agent call on the demo key
            if usage is not None:  # and never above the person's own output limit
                llm.max_tokens = min(llm.max_tokens, usage.policy.user.max_output_tokens)
        # The planner, research run by code, the research fallback and the fast chat route run on Groq here: the
        # visitor's data already lives on the host, so nothing private to this computer goes anywhere new.
        self.remote_routes = True
        self.model_label, self.search_setting = MODEL_LABEL, SEARCH_SETTING  # "who are you?" in visitors' words
        if hasattr(self.assistant, "chat_system_prompt"):
            self.assistant.chat_system_prompt = HOSTED_CHAT_PROMPT
        if hasattr(self.assistant, "research_max_iter"):  # fewer research steps under the shared per-minute limit
            self.assistant.research_max_iter = HOSTED_RESEARCH_MAX_ITER
        self.coverage_notes = True  # one page per research request: answers say what they rest on
        self.research_needs_search = True  # search off: research says so, as the help promises, with no Groq call
        self.hosted = True  # failure messages in a visitor's words: no provider name, no key name, no .env
        # G0.3c: the agent gets the smallest tool set a request can need, never all 14, so a turn can fit the shared
        # per-minute budget (G0.3b admission refused every turn that named no tool group)
        self.minimal_tools = True
        # G0.3d: the agent's history and saved facts are sized to what the turn can afford under the same budget, cut
        # at whole exchanges; stored history is untouched (bounded_context.py)
        self.context_allowance = bounded_context.Allowance(
            history_chars=limits.history_context_chars, facts_chars=limits.facts_context_chars,
            tokens_per_minute=limits.tokens_per_minute, output_tokens=limits.max_output_tokens)

    def reply(self, request: str, before_model: Callable[[], None] = lambda: None,
              on_text: Callable[[str], None] | None = None, cloud: bool = False, backup: bool = False) -> Reply:
        """One visitor message, after the limits. cloud and backup are ignored: everything here runs in the cloud,
        and the hosted app has no backup model to choose ("/backup ..." gets NO_BACKUP_MODEL). Its decision record
        (decisions.py) is opened here, so the help and the refusals below get one too; ChatSession.reply reuses it,
        and it is written after the concurrency slot is released."""
        return self.recorded("chat", lambda: self._hosted_reply(request, before_model, on_text))

    def _hosted_reply(self, request: str, before_model, on_text) -> Reply:
        result = self._limited_reply(request, before_model, on_text)
        return Reply(result.kind, self._hosted(result.text))

    def _limited_reply(self, request: str, before_model, on_text) -> Reply:
        self._route, self._corrections, self._sources, self._context_facts = "code", [], [], []
        text = request or ""
        # Each exit below is told to the record as a code only (never the text, its length or what matched), and
        # stays free: recording takes no quota, ledger or slot.
        if " ".join(text.lower().split()) == "help":  # the hosted help: free, like every refusal below
            self._decide("command", "help")
            return Reply("help", self.help_text())
        if len(text) > self.limits.max_input_chars:
            self._decide("reason", "refused_too_long")
            return Reply("error", TOO_LONG.format(length=len(text), limit=self.limits.max_input_chars))
        found = personal_data(BACKUP_NAME.sub(" ", text))  # a backup's time stamp is not an account number
        if found:
            self._decide("reason", "refused_personal_data")
            return Reply("command", PERSONAL.format(what=" and ".join(found)))
        if self.quota.left <= 0:
            self._decide("reason", "refused_session_quota")
            return Reply("command", SESSION_USED.format(limit=self.quota.limit))
        try:
            acquired = self.concurrency.acquire()
        except LimitUnavailable:  # W8a: the shared slots are in the database; unreadable means refused
            self._decide("reason", "refused_limit_unverified")
            return Reply("error", UNVERIFIED)
        if not acquired:
            self._decide("reason", "refused_busy")
            return Reply("error", BUSY)
        try:
            try:  # G3.4: before the daily budget, so a message these limits refuse costs nothing
                close_usage = usage_controls.enter(self.usage) if self.usage is not None else (lambda: None)
            except usage_controls.UsageRefused as exc:
                self._decide("reason", f"refused_usage_{exc.code}")
                return Reply("error", str(exc))
            try:
                return self._budgeted_reply(request, before_model, on_text)
            finally:
                close_usage()
        finally:
            self.concurrency.release()

    def _budgeted_reply(self, request: str, before_model, on_text) -> Reply:
        """The app's daily message budget, the session's quota, then the answer."""
        try:
            allowed = self.ledger.reserve()
        except LimitUnavailable:
            self._decide("reason", "refused_limit_unverified")
            return Reply("error", UNVERIFIED)
        if not allowed:
            self._decide("reason", "refused_daily_budget")
            return Reply("command", BUDGET_USED)
        if not self.quota.take():
            self._decide("reason", "refused_session_quota")
            return Reply("command", SESSION_USED.format(limit=self.quota.limit))
        return super().reply(request, before_model, on_text)  # one try per call: agent.one_try_per_call

    def _available_models(self) -> tuple[tuple[str, str], ...]:
        """G1c.2: the hosted app runs its own model only. Its budget's backup model is listed so the record shows it
        was never a choice here; there is no local model."""
        return (("hosted", self.provider.model), ("hosted_backup", DEMO_BACKUP_MODEL))

    def help_text(self) -> str:
        """The hosted help with this session's limits, and a note when web search cannot run on this server."""
        template = HOSTED_HELP
        if getattr(self.quota, "limit", 0) is None:  # W8d (D1): no session count; the person's own daily limits
            template = HOSTED_HELP.replace("{messages} messages per session", "your own daily limits (see Usage)")
        text = template.format(messages=self.limits.max_messages_per_session, chars=self.limits.max_input_chars)
        search_off = self.research is None or self.research.unavailable_reason() is not None
        return text + RESEARCH_OFF_HELP if search_off else text

    def _hosted(self, text: str) -> str:
        """The text in the hosted app's words: the visitor folder's server path replaced (a visitor learns nothing
        about the host's file system) and the private app's config hints replaced by what is true here."""
        for path in sorted({str(self.sandbox), str(self.sandbox.resolve()), self.sandbox.as_posix(),
                            self.sandbox.resolve().as_posix()}, key=len, reverse=True):
            text = text.replace(path, STORAGE)
        return hosted_words(text)

    def _memory_status(self) -> str:
        facts = self.service.backup.all_facts()
        active = sum(f.status == "active" for f in facts)
        backups = self.service.list_backups()
        return "\n".join((
            f"Memory:   {active} saved, {len(facts) - active} forgotten, {self.service.count_turns()} history turns, "
            f"in {STORAGE}",
            f"Search:   {SEARCH} (there is no embedding model on the host)",
            f"Backups:  {len(backups)}" + (f" (latest {backups[-1]})" if backups else ""),
            "Kept:     for this browser session; Download my data under Settings and help saves a copy",
        ))
