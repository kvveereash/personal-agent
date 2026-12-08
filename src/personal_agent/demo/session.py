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
from dataclasses import replace
import re
from pathlib import Path

from personal_agent import bounded_context
from personal_agent import chat as chat_engine
from personal_agent.agent import CHAT_SYSTEM_PROMPT
from personal_agent.capabilities import HOSTED, help_body
from personal_agent.chat import ChatSession, Reply
from personal_agent.cloud_gateway import personal_data
from personal_agent.cloud_gateway import BACKUP_OFF_REPLY, OFF_REPLY
from personal_agent.config import CONTACT_ENV, OLLAMA_API_KIND, ProviderConfig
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
GUEST_STORAGE = "your demo account"  # a guest's data is in the demo's own database: no hosting service to speak of
TOO_LONG = "That message is too long for the demo ({length} characters; the limit is {limit}). Nothing was sent."
PERSONAL = ("Not sent: the message seems to contain {what}. This demo sends messages to Groq in the cloud, so "
            "please leave sensitive personal information out.")
SESSION_USED = ("You have used all {limit} messages for this session. Thanks for trying the demo! Reload the page "
                "later for a new session.")
BUSY = "The demo is busy answering other visitors. Please try again in a moment. Nothing was sent."
# The same for a guest, who can still do everything code answers while the model is taken
GUEST_BUSY = ("The demo's model is busy with another visitor right now, so your message wasn't sent to it. Please try "
              "again in a moment: to-do, note and memory requests still work meanwhile. Nothing was changed.")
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
# A guest account of the public demo (no web access): its own help and "what can you do?", naming only what its pages and
# the chat really offer, and one plain sentence for anything that would need the web. Written for the page, which renders
# Markdown. The hosted texts above are the older app's and stay as they were.
GUEST_NO_WEB = ("Web research isn't part of this demo, so nothing was looked up. I can help with your to-dos, notes and "
                "memories, plan your day, work out sums and answer general questions.")
GUEST_IDENTITY = ("I'm Personal Agent, a demo assistant answering with {model}. I keep your to-dos, notes and memories, "
                  "help plan your day and chat. Type `help` for examples.")
GUEST_HELP = """This is a demo of Personal Agent. Your account is temporary and starts with made-up to-dos and notes.

**To-dos** (done at once, and also on the To-dos page)

- add water the plants to my list
- what's on my list?
- mark #2 as done
- delete #3

**Notes and memory**

- make a note that the spare key is under the blue pot
- list my notes
- remember that I like window seats
- what do you remember about me?

**Planning and sums**

- plan my day: write the report for 1 hour, call the bank for 15 minutes
- what is 18% of 240?

**Anything else** is answered by {model}.

Web research is not part of this demo. A message can be {chars} characters at most, a demo has daily limits and is removed after a while, so please don't enter personal information."""
MODEL_LABEL = f"{DEMO_MODEL_NAME} on Groq"
SEARCH_SETTING = f"this server's {WEB_CONTACT_ENV} setting"
NO_CLOUD_MODE = "Everything here already runs in the cloud on Groq, so there is no separate cloud mode. Nothing was sent."
# With a local model (PA_MODEL_PROVIDER = ollama) the words say where messages are really processed.
LOCAL_PERSONAL = ("Not sent: the message seems to contain {what}. This demo keeps messages in its own database, so "
                  "please leave sensitive personal information out.")
LOCAL_NO_CLOUD_MODE = ("Everything here is answered by a model on this demo's own computer, so there is no cloud mode. "
                       "Nothing was sent.")
LOCAL_WHERE = "on this demo's own computer"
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


def guest_words(text: str) -> str:
    """The hosted app's words as a guest of the demo should read them."""
    return text.replace(STORAGE, GUEST_STORAGE)


def earlier_chats(turns, limit: int, guest: bool = False) -> list[list[dict]]:
    """G3.5: a person's saved turns (oldest first) as chats for a new tab's Chats list, one per chat session, the
    newest `limit` of them. Replies are shown in the hosted app's words, as they were when first shown (G3.6 trial:
    the stored text keeps the private app's wording)."""
    chats: dict[str, list[dict]] = {}
    for turn in turns:
        if turn.role == "assistant":
            text = hosted_words(turn.content)
            message = {"role": "assistant", "text": guest_words(text) if guest else text, "kind": "answer"}
        else:
            message = {"role": turn.role, "text": turn.content}
        chats.setdefault(turn.session_id, []).append(message)
    return [m for m in chats.values() if m][-limit:]


class DemoChatSession(ChatSession):
    def __init__(self, sandbox: Path, confirm: Callable[[str], bool], write: Callable[[str], None],
                 limits: DemoLimits, quota: SessionQuota, ledger: DailyLedger, concurrency: Concurrency,
                 assistant_factory=None, research_factory=None, storage=None, usage=None, web: bool = True,
                 provider: ProviderConfig | None = None, everyday: bool = False,
                 refund: Callable[[bool], bool] | None = None):
        self.sandbox = Path(sandbox)
        provider = provider or demo_provider()
        if provider.is_local:  # a "local" provider skips every usage limit (llm.py): never on the hosted app
            raise ValueError("the hosted app's model must be marked remote, so that it is limited")
        self.local_model = provider.kind == OLLAMA_API_KIND
        self.demo_guest = not web
        settings = demo_settings(provider=provider)
        if not web:  # a temporary guest account (api/guests.py): nothing is searched or fetched for it
            settings = replace(settings, web=replace(settings.web, enabled=False))
        # G3.3: storage (tenant_storage.TenantStorage) puts a signed-in person's data in the shared database; the
        # sandbox folder then holds only the session's content-free logs
        super().__init__(settings, provider, confirm, lambda text: write(self._hosted(text)),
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
        label = f"{provider.model} {LOCAL_WHERE}" if self.local_model else MODEL_LABEL
        self.model_label, self.search_setting = label, SEARCH_SETTING  # "who are you?" in visitors' words
        if hasattr(self.assistant, "chat_system_prompt"):
            self.assistant.chat_system_prompt = HOSTED_CHAT_PROMPT if not self.local_model else \
                CHAT_SYSTEM_PROMPT.replace("a friendly assistant on the user's computer", f"a friendly assistant ({label})")
        if hasattr(self.assistant, "research_max_iter"):  # fewer research steps under the shared per-minute limit
            self.assistant.research_max_iter = HOSTED_RESEARCH_MAX_ITER
        self.coverage_notes = True  # one page per research request: answers say what they rest on
        self.research_needs_search = True  # search off: research says so, as the help promises, with no Groq call
        self.hosted = True  # failure messages in a visitor's words: no provider name, no key name, no .env
        self.verify_changes = self.local_model  # a small model: data replies come from what really changed
        self.everyday_commands = everyday  # a guest account: everyday wording is carried out by code
        # a guest account (api/guests.GuestLedger.refund): gives this message back after a temporary refusal
        self._refund = refund
        if everyday and self.local_model and hasattr(self.assistant, "compact_agent"):
            self.assistant.compact_agent = True  # and what code doesn't take reaches the agent in short wording
        # G0.3c: the agent gets the smallest tool set a request can need, never all 14, so a turn can fit the shared
        # per-minute budget (G0.3b admission refused every turn that named no tool group)
        self.minimal_tools = True
        # G0.3d: the agent's history and saved facts are sized to what the turn can afford under the same budget, cut
        # at whole exchanges; stored history is untouched (bounded_context.py)
        per_minute = limits.tokens_per_minute
        if usage is not None and usage.policy.pool is not None and usage.policy.pool.tokens_per_minute:
            per_minute = min(per_minute, usage.policy.pool.tokens_per_minute)  # a guest's share of the window
        self.context_allowance = bounded_context.Allowance(
            history_chars=limits.history_context_chars, facts_chars=limits.facts_context_chars,
            tokens_per_minute=per_minute, output_tokens=limits.max_output_tokens)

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
            personal = LOCAL_PERSONAL if self.local_model else PERSONAL
            return Reply("command", personal.format(what=" and ".join(found)))
        if self.quota.left <= 0:
            self._decide("reason", "refused_session_quota")
            return Reply("command", SESSION_USED.format(limit=self.quota.limit))
        # A guest's message that code answers with no model takes none of the model's slots (the app's, the
        # provider's or the guests'), so it is answered while the model is busy. Everything else is checked and counted
        # for it as for any message, and it still takes the person's own turn (usage_controls.UsageLedger.acquire).
        instant = self.everyday_commands and self._code_answers(text)
        if not instant:
            try:
                acquired = self.concurrency.acquire()
            except LimitUnavailable:  # W8a: the shared slots are in the database; unreadable means refused
                self._decide("reason", "refused_limit_unverified")
                self._give_back()
                return Reply("error", UNVERIFIED)
            if not acquired:
                self._decide("reason", "refused_busy")
                self._give_back()
                return Reply("error", GUEST_BUSY if self.everyday_commands else BUSY)
        try:
            try:  # G3.4: before the daily budget, so a message these limits refuse costs nothing
                close_usage = usage_controls.enter(self.usage, model=not instant) if self.usage is not None \
                    else (lambda: None)
            except usage_controls.UsageRefused as exc:
                self._decide("reason", f"refused_usage_{exc.code}")
                if exc.code in usage_controls.TEMPORARY:
                    self._give_back()
                busy = self.everyday_commands and exc.code == usage_controls.PROVIDER_BUSY
                return Reply("error", GUEST_BUSY if busy else str(exc))
            try:
                self.code_only = instant
                return self._budgeted_reply(request, before_model, on_text)
            finally:
                self.code_only = False
                close_usage()
        finally:
            if not instant:
                self.concurrency.release()

    def _code_answers(self, text: str) -> bool:
        """Whether code will answer this message with no model call (ChatSession.instant_step). Anything uncertain, an
        unreadable store included, waits its turn as a model message does."""
        try:
            return self.instant_step(text) is not None
        except Exception:
            return False

    def _budgeted_reply(self, request: str, before_model, on_text) -> Reply:
        """The app's daily message budget, the session's quota, then the answer."""
        try:
            allowed = self.ledger.reserve()
        except LimitUnavailable:
            self._decide("reason", "refused_limit_unverified")
            self._give_back()
            return Reply("error", UNVERIFIED)
        if not allowed:
            self._decide("reason", "refused_daily_budget")
            return Reply("command", BUDGET_USED)
        if not self.quota.take():
            self._decide("reason", "refused_session_quota")
            return Reply("command", SESSION_USED.format(limit=self.quota.limit))
        self.nothing_done = False
        result = super().reply(request, before_model, on_text)  # one try per call: agent.one_try_per_call
        # the model call was refused for a reason that passes (the minute's budget is full), none was sent and nothing
        # changed: the message is given back, with the day's totals reserve() counted above
        if result.kind == "error" and self.nothing_done and usage_controls.held_back():
            self._give_back(totals=True)
        return result

    def _give_back(self, totals: bool = False) -> None:
        if self._refund is not None:
            self._refund(totals)

    def _available_models(self) -> tuple[tuple[str, str], ...]:
        """G1c.2: the hosted app runs its own model only. Its budget's backup model is listed so the record shows it
        was never a choice here; there is no local model."""
        if self.local_model:  # one model, on the demo's own machine: nothing else to choose
            return (("hosted", self.provider.model),)
        return (("hosted", self.provider.model), ("hosted_backup", DEMO_BACKUP_MODEL))

    def help_text(self) -> str:
        """The hosted help with this session's limits, and a note when web search cannot run on this server. A guest of
        the public demo gets the demo's own help."""
        if self.demo_guest:
            return GUEST_HELP.format(model=self.model_label, chars=self.limits.max_input_chars)
        template = HOSTED_HELP
        if self.local_model:
            template = HOSTED_HELP.replace(f"{DEMO_MODEL_NAME} in the cloud", f"{self.provider.model} {LOCAL_WHERE}")
        if getattr(self.quota, "limit", 0) is None:  # W8d (D1): no session count; the person's own daily limits
            template = template.replace("{messages} messages per session", "your own daily limits (see Usage)")
        text = template.format(messages=self.limits.max_messages_per_session, chars=self.limits.max_input_chars)
        search_off = self.research is None or self.research.unavailable_reason() is not None
        return text + RESEARCH_OFF_HELP if search_off else text

    # --- a guest of the public demo: no web, and no wording about settings ---

    def _guest_answer(self, request: str, answer: str) -> str:
        chat_engine._save_exchange(self.service, self.session_id, request, answer, self.secrets, self.write)
        return answer

    def _route_about(self, request, on_text, offer):
        kind = chat_engine.about_kind(request)
        if not self.demo_guest or kind is None:
            return super()._route_about(request, on_text, offer)
        self._decide("capability", f"about.{kind}")
        return self._guest_answer(request, GUEST_IDENTITY.format(model=self.model_label) if kind == "identity"
                                  else self.help_text())

    def _route_verify(self, request, on_text, offer):
        if self.demo_guest and chat_engine.verification_request(request) is not None:
            return self._guest_answer(request, GUEST_NO_WEB)
        return super()._route_verify(request, on_text, offer)

    def _route_research_task(self, request, on_text, offer):
        if self.demo_guest and chat_engine.parse_research_task(request) is not None:
            return self._guest_answer(request, GUEST_NO_WEB)
        return super()._route_research_task(request, on_text, offer)

    def _route_research(self, request, on_text, offer):
        if self.demo_guest and chat_engine.is_research_request(request):
            return self._guest_answer(request, GUEST_NO_WEB)
        return super()._route_research(request, on_text, offer)

    def _hosted(self, text: str) -> str:
        """The text in the hosted app's words: the visitor folder's server path replaced (a visitor learns nothing
        about the host's file system) and the private app's config hints replaced by what is true here."""
        for path in sorted({str(self.sandbox), str(self.sandbox.resolve()), self.sandbox.as_posix(),
                            self.sandbox.resolve().as_posix()}, key=len, reverse=True):
            text = text.replace(path, STORAGE)
        text = hosted_words(text)
        if self.demo_guest:
            text = guest_words(text)
        return text.replace(NO_CLOUD_MODE, LOCAL_NO_CLOUD_MODE) if self.local_model else text

    def _memory_status(self) -> str:
        facts = self.service.backup.all_facts()
        active = sum(f.status == "active" for f in facts)
        backups = self.service.list_backups()
        return "\n".join((
            f"Memory:   {active} saved, {len(facts) - active} forgotten, {self.service.count_turns()} history turns, "
            f"in {STORAGE}",
            f"Search:   {SEARCH} (there is no embedding model on the host)",
            f"Backups:  {len(backups)}" + (f" (latest {backups[-1]})" if backups else ""),
            "Kept:     with this temporary demo account, until the demo is removed" if self.demo_guest else
            "Kept:     for this browser session; Download my data under Settings and help saves a copy",
        ))
