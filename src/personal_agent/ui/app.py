"""Personal Agent web UI. Streamlit runs this file; start it with `python -m personal_agent ui`.

The page only submits requests to a ChatWorker and shows what comes back. Every request
goes through ChatSession.reply, the code the CLI uses: routing, memory, web research with
its citation and quotation checks, confirmations, and secret-free error messages.

What the page looks like lives in page.py, shared with the public demo; this file is the private app's profile:
it runs on this computer only, loads .env and config/providers.toml, works on workspace/, and shows the local
model's health, the memory shortcuts and the Local/Cloud switch.
"""

import logging
import time

import streamlit as st
from dotenv import load_dotenv

from personal_agent.config import PROJECT_ROOT, ConfigError, load_settings
from personal_agent.ui import page
from personal_agent.ui import worker as backend
from personal_agent.ui.launch import HOST

LOCAL_ADDRESSES = {"127.0.0.1", "localhost", "::1"}
HEALTH_MAX_AGE_S = 60
STOP_HELP = ("The UI runs on this computer only. To stop it, press Ctrl+C in the terminal where you "
             "started `python -m personal_agent ui`.")


class PrivateProfile(page.Profile):
    # Welcome cards: (key, icon, label, what it does, the start of a request they put in the message box).
    # Each one is something the agent really does; the person finishes the sentence and sends it.
    cards = (
        ("todo", ":material/checklist:", "Add a to-do", "Kept in your list on this laptop", "Add to my to-dos: "),
        ("research", ":material/travel_explore:", "Research a topic", "Read-only search, with its sources checked",
         "research "),
        ("note", ":material/edit_note:", "Save a note", "A Markdown note in your workspace",
         "Save a note called ideas: "),
        ("remember", ":material/bookmark_heart:", "Remember something", "A fact it can recall in later chats",
         "Remember that "),
    )
    # Sidebar shortcuts: (key, icon, label, request). All are handled by code, with no model call; the memory
    # ones are shown only when this chat has its memory commands.
    shortcuts = (
        ("nav_help", ":material/help:", "Help", "help"),
        ("nav_status", ":material/database:", "Memory status", "memory status"),
        ("nav_backups", ":material/inventory_2:", "Memory backups", "memory backups"),
    )
    stop_help = STOP_HELP
    starting_text = "Starting the chat: checking Ollama and opening memory..."
    activity_caption = "A local research request can take a few minutes; each model call has a 120 s limit."
    new_chat_help = "Start a fresh chat in this tab; saved memories, notes and to-dos stay"

    def guard(self) -> None:
        # Started some other way than `python -m personal_agent ui`, Streamlit would listen on every network.
        if st.get_option("server.address") not in LOCAL_ADDRESSES:
            st.error(f"Personal Agent's UI only runs on this computer ({HOST}). "
                     "Start it with: python -m personal_agent ui")
            st.stop()

    def setup(self, state) -> None:
        if "settings" not in state:
            load_dotenv(PROJECT_ROOT / ".env")
            logging.disable(logging.ERROR)  # CrewAI logs raw tracebacks; the page shows short messages instead
            try:
                state.settings = load_settings()
            except ConfigError as exc:
                st.error(f"Config error: {exc}")
                st.stop()
        self.settings = state.settings
        self.cloud = self.settings.cloud
        # The backup for one chosen message, only with backup_mode "manual" (G0.4b); otherwise no Backup choice.
        self.backup = self.settings.backup if self.settings.backup_mode == "manual" else None

    def start_worker(self, state) -> backend.ChatWorker:
        return backend.start_worker(self.settings)

    @property
    def provider(self):
        return self.settings.active

    @property
    def where(self) -> str:
        return "on this computer" if self.provider.is_local else "hosted"

    def health(self, state) -> backend.Health:
        """The doctor checks, at most once a minute (or when "Check again" is clicked)."""
        if "health" not in state or time.monotonic() - state.health_at > HEALTH_MAX_AGE_S:
            state.health = backend.check_health(self.settings)
            state.health_at = time.monotonic()
        return state.health

    def ready_label(self) -> str:
        return "Local model ready"

    def badge(self, ready: bool) -> tuple[str, str, str]:
        if ready:
            return f"{self.provider.model} \u00b7 {self.where}", ":material/check_circle:", "green"
        return "Setup needed: see the sidebar", ":material/error:", "red"

    def welcome_text(self) -> str:
        return (f"{self.provider.model} {self.where}: your to-dos, notes and memories stay on this laptop. Pick a "
                "start or type **help**.")

    def composer_caption(self) -> str:
        return (f"Personal Agent can make mistakes, so check important facts. Model: {self.provider.model} "
                f"({self.where}).")

    def settings_panel(self, state, worker: backend.ChatWorker, idle: bool) -> None:
        st.caption(f"Model: {self.provider.label()}")
        st.button("Check again", key="health_refresh", icon=":material/refresh:",
                  on_click=lambda: state.pop("health", None))  # the doctor checks run again on this redraw
        for note in worker.startup_notes:
            st.caption(note)
        st.caption(STOP_HELP)


page.render(PrivateProfile())
