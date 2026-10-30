"""The public demo's page (Phase 2.3). Run through demo/streamlit_app.py, never through `personal_agent ui`.

It draws the same page as the private app (ui/page.py) with the demo's profile: Qwen 3.8 27B in the cloud, a
demo-mode notice, cards and help for what works here, and "Reset demo data". It reads one secret,
GROQ_DEMO_API_KEY (Streamlit Community Cloud secrets, or the environment), and never loads .env, settings,
memory or the private workspace. Each browser session gets its own sandbox (sandbox.py) and its own worker; the
daily ledger and the concurrency limit are shared by every session of this server process. If the configuration
is incomplete or unsafe, the page says so and stops: nothing is answered.
"""

from __future__ import annotations

import logging
import os

import streamlit as st

from personal_agent.demo.config import DEMO_KEY_ENV, DemoConfigError, demo_provider, load_limits
from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
from personal_agent.demo.sandbox import demo_root, new_sandbox, remove_sandbox, sweep
from personal_agent.demo.session import DemoChatSession
from personal_agent.ui import page
from personal_agent.ui import worker as backend

MODEL_NAME = "Qwen 3.8 27B"
SECRET_NAMES = (DEMO_KEY_ENV, "PA_DEMO_ROOT", "PA_DEMO_MAX_MESSAGES_PER_SESSION", "PA_DEMO_MAX_INPUT_CHARS",
                "PA_DEMO_MAX_OUTPUT_TOKENS", "PA_DEMO_DAILY_BUDGET", "PA_DEMO_MAX_CONCURRENT", "PA_DEMO_SANDBOX_TTL_S")
NOTICE = ("Demo mode: made-up data. Your own copy of sample to-dos and notes, deleted after a while; reset it any "
          "time under Settings and help. Please don't type personal information.")


def _secret(name: str) -> str | None:
    """A root-level Streamlit secret, or None when there is no secrets file (local runs use the environment)."""
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets.toml at all
        return None
    return str(value) if value else None


@st.cache_resource
def _shared(root: str, budget: int, concurrent: int):
    """One ledger and one concurrency limit for every session of this server process."""
    return DailyLedger(os.path.join(root, "usage.json"), budget), Concurrency(concurrent)


class DemoProfile(page.Profile):
    page_title = "Personal Agent demo"
    cards = (
        ("todo", ":material/checklist:", "Add a to-do", "Added to your demo copy of the list",
         "Add a to-do called "),
        ("list", ":material/fact_check:", "See your to-dos", "Sample tasks to complete or delete",
         "Show my to-dos"),
        ("note", ":material/edit_note:", "Save a note", "A note in your demo copy", "Save a note called ideas: "),
        ("ask", ":material/cloud:", "Ask a question", f"Answered by {MODEL_NAME} in the cloud", "Explain "),
    )
    shortcuts = (("nav_help", ":material/help:", "Help", "help"),)
    notice = NOTICE
    stop_help = ("This is a hosted demo: just close the tab when you're done. Your demo copy of the to-dos and "
                 "notes is deleted after a while.")
    starting_text = "Starting the demo: preparing your copy of the sample to-dos and notes..."
    activity_caption = f"Answered by {MODEL_NAME} on Groq; each model call has a 30 s limit."
    new_chat_help = "Start a fresh chat; your demo to-dos and notes stay"
    route_labels = {"chat": "Cloud model"}
    cloud = None  # no Local/Cloud switch: everything here runs in the cloud

    def setup(self, state) -> None:
        for name in SECRET_NAMES:
            value = _secret(name)
            if value and not os.environ.get(name):
                os.environ[name] = value  # this server process's environment only; never shown on the page
        logging.disable(logging.ERROR)  # CrewAI logs raw tracebacks; the page shows short messages instead
        try:
            self.limits = load_limits()
            self.root = demo_root()
        except DemoConfigError as exc:
            st.error(f"The demo is not configured safely, so it is stopped: {exc}")
            st.stop()
        if not os.environ.get(DEMO_KEY_ENV):
            st.error(f"The demo is not configured: the {DEMO_KEY_ENV} secret is missing, so it is stopped.")
            st.stop()
        self.ledger, self.concurrency = _shared(str(self.root), self.limits.daily_budget, self.limits.max_concurrent)
        self.quota = state.setdefault("quota", SessionQuota(self.limits.max_messages_per_session))
        if "sandbox" not in state:
            sweep(self.root, self.limits.sandbox_ttl_s)
            state.sandbox = new_sandbox(self.root)

    def start_worker(self, state) -> backend.ChatWorker:
        sandbox, limits, quota, ledger, concurrency = (state.sandbox, self.limits, self.quota, self.ledger,
                                                       self.concurrency)  # the worker thread cannot read state
        return backend.ChatWorker(lambda confirm, write: DemoChatSession(sandbox, confirm, write, limits, quota,
                                                                         ledger, concurrency))

    @property
    def provider(self):
        return demo_provider()

    def health(self, state) -> backend.Health:
        remaining = self.ledger.remaining()
        if remaining is None:
            return backend.Health(False, ("The demo's usage limit cannot be checked, so it is paused.",), ())
        warnings = ("The demo has reached today's message limit. Please try again tomorrow.",) if remaining <= 0 else ()
        return backend.Health(True, (), warnings)

    def ready_label(self) -> str:
        return "Cloud model ready"

    def badge(self, ready: bool) -> tuple[str, str, str]:
        if ready:
            return f"{MODEL_NAME} \u00b7 Cloud", ":material/check_circle:", "green"
        return "Demo paused: see the sidebar", ":material/error:", "red"

    def welcome_text(self) -> str:
        return (f"Running on {MODEL_NAME} in the cloud, with made-up to-dos and notes. Ask anything, pick a start "
                "below, or type **help**.")

    def composer_caption(self) -> str:
        return (f"Personal Agent can make mistakes, so check important facts. Model: {MODEL_NAME} (cloud). "
                f"{self.quota.left} of {self.quota.limit} demo messages left.")

    def settings_panel(self, state, worker: backend.ChatWorker, idle: bool) -> None:
        st.caption(f"Model: {MODEL_NAME} on Groq (cloud). Demo mode: made-up data only.")
        st.caption(f"Messages left this session: {self.quota.left} of {self.quota.limit}.")
        st.button("Reset demo data", key="demo_reset", icon=":material/restart_alt:", disabled=not idle,
                  on_click=self.reset, args=(state,),
                  help="A fresh copy of the sample to-dos and notes, and a fresh chat list. Your message count stays.")
        st.caption("Memory, web research and your own files are switched off in the demo.")

    def reset(self, state) -> None:
        """A fresh copy of the sample data and an empty chat list; the session's message count is kept."""
        state.worker.stop()
        remove_sandbox(state.sandbox, self.root)
        state.sandbox = new_sandbox(self.root)
        state.worker = self.start_worker(state)
        state.messages = []
        state.chats = {1: state.messages}
        state.chat_id = 1


page.render(DemoProfile())
