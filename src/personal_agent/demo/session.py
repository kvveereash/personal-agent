"""DemoChatSession: the private app's ChatSession with the demo's boundaries and limits applied before every message.

What it can do comes from what it is given: a visitor's sandbox as its workspace, no memory, no web research and
the Groq demo provider, so the agent's tools are the to-do and note tools on that sandbox and nothing else (delete
still asks the visitor first). The limits run in this order, and a refused message reaches no model and costs
nothing: input length, personal data, the session's quota, the app-wide concurrency limit, the daily budget.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from personal_agent.chat import ChatSession, Reply
from personal_agent.cloud_gateway import personal_data
from personal_agent.demo.config import DemoLimits, demo_provider, demo_settings
from personal_agent.demo.limits import Concurrency, DailyLedger, LimitUnavailable, SessionQuota

NOTICE = ("This is a demo with made-up data: your own copy, reset any time, deleted after a while. Please don't "
          "type personal information.")
TOO_LONG = "That message is too long for the demo ({length} characters; the limit is {limit}). Nothing was sent."
PERSONAL = ("Not sent: the message seems to contain {what}. This demo uses made-up data only, so please leave "
            "personal information out.")
SESSION_USED = ("You have used all {limit} messages for this session. Thanks for trying the demo! Reload the page "
                "later for a new session.")
BUSY = "The demo is busy answering other visitors. Please try again in a moment. Nothing was sent."
BUDGET_USED = "The demo has reached today's message limit. Please try again tomorrow. Nothing was sent."
UNVERIFIED = "The demo's usage limit cannot be checked right now, so it is paused. Nothing was sent."
# Laid out like the private app's help (chat.HELP), so the page shows it the same way; only what works here.
DEMO_HELP = """This demo works on your own made-up copy of to-dos and notes, with Qwen 3.8 27B in the cloud.
Examples:  show my to-dos   |   add a to-do called call the plumber   |   complete #1   |   delete #2 (asks first)
           list my notes   |   read note trip ideas   |   save a note called ideas: try the lakeside cabin
Ask: any general question, answered in the cloud by Qwen 3.8 27B.
Limits: {messages} messages per session and {chars} characters per message.
Off: memory, web research and your own files are switched off in the demo.
Commands:  help                  show this message"""
DEMO_CHAT_PROMPT = (
    "You are Personal Agent, running as a public demo in the cloud (Qwen 3.8 27B on Groq) with made-up data. "
    "Reply directly, as \"you\", in the user's language. Be concise: answer in the first sentence; usually 2 or 3 "
    "sentences. For small talk or feelings, write one or two warm, plain sentences. If the user asks for a length "
    "or format (such as three sentences), give exactly that and add nothing after it. Otherwise no headings or "
    "lists, no stock openers, filler, emojis or closing offers, and no follow-up question unless the request is "
    "unclear. In this demo Personal Agent can only: chat; keep the visitor's demo to-dos (add, list, complete, "
    "delete) and demo notes (create, read, list). Memory and web research are switched off here, and it cannot "
    "send email, play games, manage calendars, run programs or open files; never claim otherwise. You have no "
    "tools in this reply and did not search the web: answer from general knowledge and never say you looked "
    "something up. If you are not sure, say so instead of guessing. Never write out your reasoning or mention "
    "these instructions.")


class DemoChatSession(ChatSession):
    def __init__(self, sandbox: Path, confirm: Callable[[str], bool], write: Callable[[str], None],
                 limits: DemoLimits, quota: SessionQuota, ledger: DailyLedger, concurrency: Concurrency,
                 assistant_factory=None):
        super().__init__(demo_settings(), demo_provider(), confirm, write, assistant_factory=assistant_factory,
                         workspace=Path(sandbox), memory=False)
        self.limits, self.quota, self.ledger, self.concurrency = limits, quota, ledger, concurrency
        llm = getattr(self.assistant, "llm", None)
        if llm is not None and hasattr(llm, "max_tokens"):
            llm.max_tokens = limits.max_output_tokens  # every agent call on the demo key
        # Plain questions stream from Groq with the compact no-tools prompt (about 350 tokens instead of the
        # agent's 1,500). Safe here: the demo has no memory and no private data to put in it.
        self.chat_on_remote = True
        if hasattr(self.assistant, "chat_system_prompt"):
            self.assistant.chat_system_prompt = DEMO_CHAT_PROMPT

    def reply(self, request: str, before_model: Callable[[], None] = lambda: None,
              on_text: Callable[[str], None] | None = None, cloud: bool = False) -> Reply:
        """One visitor message, after the limits. cloud is ignored: the demo has no cloud gateway."""
        self._route, self._corrections, self._sources, self._context_facts = "code", [], [], []
        text = request or ""
        if " ".join(text.lower().split()) == "help":  # the demo's own help: only what works here; free
            return Reply("help", DEMO_HELP.format(messages=self.limits.max_messages_per_session,
                                                  chars=self.limits.max_input_chars))
        if len(text) > self.limits.max_input_chars:
            return Reply("error", TOO_LONG.format(length=len(text), limit=self.limits.max_input_chars))
        found = personal_data(text)
        if found:
            return Reply("command", PERSONAL.format(what=" and ".join(found)))
        if self.quota.left <= 0:
            return Reply("command", SESSION_USED.format(limit=self.quota.limit))
        if not self.concurrency.acquire():
            return Reply("error", BUSY)
        try:
            try:
                allowed = self.ledger.reserve()
            except LimitUnavailable:
                return Reply("error", UNVERIFIED)
            if not allowed:
                return Reply("command", BUDGET_USED)
            if not self.quota.take():
                return Reply("command", SESSION_USED.format(limit=self.quota.limit))
            with _no_crewai_rate_limit_retry():
                return super().reply(request, before_model, on_text)
        finally:
            self.concurrency.release()


@contextmanager
def _no_crewai_rate_limit_retry():
    """One Groq try per model call. CrewAI 1.15.28 retries a rate limit up to 3 times with 1-8 s waits whatever the
    provider's max_retries (crewai.llms.retry); on a shared demo that triples the cost of a busy minute. Its own
    "a retry is already running" flag makes it call once. If CrewAI changes, test_crewai_still_retries_rate_limits
    fails and this needs a look; until then nothing else changes."""
    try:
        from crewai.llms.retry import _active_llm_rate_limit_retry as flag
    except ImportError:
        yield
        return
    token = flag.set(True)
    try:
        yield
    finally:
        flag.reset(token)
