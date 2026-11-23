"""The public demo's page (Phase 2.3). Run through demo/streamlit_app.py, never through `personal_agent ui`.

It draws the same page as the private app (ui/page.py) with the hosted profile: Qwen 3.8 27B in the cloud, the
same cards and shortcuts, a notice saying what is sent to Groq and the research sites, "Download my data" and
"Reset demo data". It reads its secrets (GROQ_DEMO_API_KEY, PA_DEMO_WEB_CONTACT and the PA_DEMO_* limits) from
Streamlit Community Cloud secrets or the environment, and never loads .env, settings, the owner's memory or the
private workspace. Each browser session gets its own sandbox (sandbox.py) and its own worker; the
daily ledger and the concurrency limit are shared by every session of this server process. If the configuration
is incomplete or unsafe, the page says so and stops: nothing is answered.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import streamlit as st

from personal_agent import diagnostics
from personal_agent.auth import AuthError, load_auth_settings
from personal_agent.budget import TokenBudget
from personal_agent.budget import enable as enable_token_budget
from personal_agent.demo.config import (DATABASE_PATH_ENV, DATABASE_URL_ENV, STORAGE_ENV, load_storage,
                                        USAGE_SECRET_NAMES, default_shared_state, load_shared_state, load_usage,
                                        BACKUP_MODE_ENV, DEMO_KEY_ENV, DEMO_MODEL_NAME, WEB_CONTACT_ENV, DemoConfigError,
                                        demo_provider, load_backup_mode, load_limits)
from personal_agent.demo.export import FILE_NAME, export_tenant, export_zip
from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
from personal_agent.demo.sandbox import demo_root, new_sandbox, remove_sandbox, sweep
from personal_agent.demo.session import DemoChatSession, earlier_chats
from personal_agent.pg_pool import SETTING_NAMES as POOL_SETTING_NAMES
from personal_agent.tenant_storage import storage_for
from personal_agent.tenancy import LocalStore
from personal_agent.ui import auth_gate, page
from personal_agent.ui import worker as backend

MODEL_NAME = DEMO_MODEL_NAME
SECRET_NAMES = (DEMO_KEY_ENV, WEB_CONTACT_ENV, "PA_DEMO_ROOT", "PA_DEMO_MAX_MESSAGES_PER_SESSION", "PA_DEMO_MAX_INPUT_CHARS",
                "PA_DEMO_MAX_OUTPUT_TOKENS", "PA_DEMO_DAILY_BUDGET", "PA_DEMO_MAX_CONCURRENT", "PA_DEMO_SANDBOX_TTL_S",
                "PA_DEMO_TOKENS_PER_MINUTE", BACKUP_MODE_ENV,
                # G3.1: sign-in (off unless PA_AUTH_MODE = "oidc"); the [auth] section itself stays in st.secrets
                "PA_AUTH_MODE", "PA_AUTH_ISSUERS", "PA_AUTH_MAX_SESSION_HOURS", "PA_AUTH_REQUIRE_VERIFIED_EMAIL",
                # G3.3: where signed-in people's data lives (folders unless PA_STORAGE = "database")
                STORAGE_ENV, DATABASE_URL_ENV, DATABASE_PATH_ENV,
                # W8a: where the shared limits live ("local" unless set), and how many processes the host runs
                "PA_SHARED_STATE", "WEB_CONCURRENCY",
                # G3.4: per-person usage and cost limits (off unless PA_USAGE_CONTROLS = "on")
                *USAGE_SECRET_NAMES,
                # the PostgreSQL connection pool (pg_pool.py): PA_DB_POOL and PA_DB_POOL_*
                *POOL_SETTING_NAMES)
# Short on purpose: what leaves the browser and the one warning. Where data is kept is under Settings and help.
# G3.5: what the Memory view says about the cloud (the hosted app answers everything on Groq)
MEMORY_CLOUD_NOTE = (f"Only you can see these. Every answer here comes from {DEMO_MODEL_NAME} on Groq in the "
                     "cloud: when a message needs your saved facts, the matching ones are sent to Groq with it, "
                     "and nowhere else.")
EARLIER_EXCHANGES = 100  # G3.5: the saved exchanges a new tab lists as earlier chats
EARLIER_CHATS_MAX = 10
NOTICE = ("Hosted demo: your messages and the data they need are sent to Groq; research also reads Wikipedia. "
          "Please don't type sensitive personal information.")


def _secret(name: str) -> str | None:
    """A root-level Streamlit secret, or None when there is no secrets file (local runs use the environment)."""
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets.toml at all
        return None
    return str(value) if value else None


_DATABASES: dict[str, object] = {}  # one db.Database per database, per process (it holds no data)


def _database(key: str):
    """The shared database (key: its URL or SQLite path) as a db.Database, for the usage ledger and W8's limits."""
    from personal_agent import db

    if key not in _DATABASES:
        _DATABASES[key] = (db.Database.postgres(key) if key.startswith(("postgresql://", "postgres://"))
                           else db.Database.sqlite(Path(key)))
    return _DATABASES[key]


@st.cache_resource
def _shared(root: str, budget: int, concurrent: int, database_key: str | None = None):
    """One ledger and one concurrency limit for every session of this server process; W8a: with database_key, in
    the shared database, for every process, host and app on it."""
    if database_key is not None:
        from personal_agent.shared_state import SharedConcurrency, SharedDailyLedger

        return SharedDailyLedger(_database(database_key), budget), SharedConcurrency(_database(database_key),
                                                                                     concurrent)
    return DailyLedger(os.path.join(root, "usage.json"), budget), Concurrency(concurrent)


def _token_budget(root: str, tokens_per_minute: int, database_key: str | None = None) -> TokenBudget:
    """The per-minute token budget shared by every session and process of this server (budget.py), or W8a: by every
    process, host and app on the shared database. Its state is the file (or the database row), so it is turned on
    afresh on every run rather than cached: a cached object would outlive a code update that reloads budget.py
    (demo/streamlit_app.py drops stale modules) and leave the new module's budget off."""
    if database_key is not None:
        from personal_agent.shared_state import DbTokenBudget

        return enable_token_budget(DbTokenBudget(_database(database_key), tokens_per_minute,
                                                 primary_model=demo_provider().litellm_model, admission=True))
    return enable_token_budget(TokenBudget(Path(root) / "tokens.json", tokens_per_minute,
                                           primary_model=demo_provider().litellm_model, admission=True))


def _open_tenant_store(storage, tenant):
    """The signed-in person's store in the shared database. Fails closed with a message that names no secret."""
    from personal_agent.sql_store import SqlStore, postgres_connector, sqlite_connector

    try:
        connector = postgres_connector(storage.url) if storage.url else sqlite_connector(storage.path)
        return SqlStore(connector, tenant)
    except Exception as exc:  # unreachable, misconfigured or no driver: stop, never fall back to another store
        st.error(f"Your data can't be opened right now ({type(exc).__name__}), so the app is stopped. "
                 "Nothing was changed.")
        st.stop()


_LEDGERS: dict[str, object] = {}  # one usage ledger per database, per process (it only remembers its schema)


def _usage_ledger(storage):
    """G3.4: the shared usage ledger, in the same database as the people's data."""
    from personal_agent.usage_controls import UsageLedger

    key = storage.url or str(storage.path)
    if key not in _LEDGERS:
        _LEDGERS[key] = UsageLedger(_database(key))
    return _LEDGERS[key]


def _usage_scope(policy, storage, user, tenant_store):
    """The signed-in person's usage scope: their tenant id, the shared ledger and policy, and their own usage
    records (numbers only) in their tenant store."""
    from personal_agent.usage_controls import UsageScope, provider_of

    return UsageScope(user_id=user.tenant.id, provider=provider_of(demo_provider().litellm_model)[0],
                      ledger=_usage_ledger(storage), policy=policy,
                      record=tenant_store.record_usage)


def _tenant_log_folder(root: Path, tenant) -> Path:
    """Database storage: a folder per person for the session's content-free logs (timings, decision records)."""
    folder = (Path(root) / "tenant-logs" / tenant.id).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class DemoProfile(page.Profile):
    page_title = "Personal Agent demo"
    # The private app's cards and shortcuts, saying where things are kept here.
    cards = (
        ("todo", ":material/checklist:", "Add a to-do", "Kept in your own list for this session",
         "Add to my to-dos: "),
        ("research", ":material/travel_explore:", "Research a topic", "Read-only search, with its sources checked",
         "research "),
        ("note", ":material/edit_note:", "Save a note", "A note in your own storage", "Save a note called ideas: "),
        ("remember", ":material/bookmark_heart:", "Remember something", "A fact it can recall later this session",
         "Remember that "),
    )
    shortcuts = (
        ("nav_help", ":material/help:", "Help", "help"),
        ("nav_status", ":material/database:", "Memory status", "memory status"),
        ("nav_backups", ":material/inventory_2:", "Memory backups", "memory backups"),
    )
    notice = NOTICE
    stop_help = ("This is a hosted demo: just close the tab when you're done. Your to-dos, notes, memories and "
                 "history are deleted after a while; download them first under Settings and help.")
    starting_text = "Starting the demo: preparing your own storage with sample to-dos and notes..."
    activity_caption = f"Answered by {MODEL_NAME} on Groq; each model call has a 30 s limit."
    new_chat_help = "Start a fresh chat; your to-dos, notes and memories stay"
    route_labels = {"chat": "Cloud model"}
    cloud = None  # no Local/Cloud switch: everything here runs in the cloud

    task_app = "hosted"
    user = None  # G3.1: the signed-in person (auth.AuthUser) when sign-in is on; None for anonymous visitors

    def task_owner(self, state) -> str:
        if self.user is not None:  # signed in: the tenant id from the verified identity, never the folder name
            return self.user.tenant.id
        return Path(state.sandbox).name  # each visitor's own sandbox, and their own tasks.db inside it

    def setup(self, state) -> None:
        for name in SECRET_NAMES:
            value = _secret(name)
            if value and not os.environ.get(name):
                os.environ[name] = value  # this server process's environment only; never shown on the page
        logging.disable(logging.ERROR)  # CrewAI logs raw tracebacks; the page shows short messages instead
        diagnostics.enable()  # one line per Groq call in the server log: status, tokens, limits; never any text
        try:
            self.limits = load_limits()
            load_backup_mode()  # only "off" exists: any other value stops the demo here, with a message
            self.root = demo_root()
        except DemoConfigError as exc:
            st.error(f"The demo is not configured safely, so it is stopped: {exc}")
            st.stop()
        if not os.environ.get(DEMO_KEY_ENV):
            st.error(f"The demo is not configured: the {DEMO_KEY_ENV} secret is missing, so it is stopped.")
            st.stop()
        # G3.1: after the app's own configuration checks, before anything per-person: with sign-in on, nothing below
        # runs until the person is verified; off (the default), nothing changes
        try:
            auth_settings = load_auth_settings()
        except AuthError as exc:
            st.error(f"Sign-in is not configured safely, so the demo is stopped: {exc}")
            st.stop()
        self.auth_settings = auth_settings
        self.user = auth_gate.require_user(auth_settings, self.page_title)
        try:
            self.storage = load_storage(self.root)
        except DemoConfigError as exc:
            st.error(f"Storage is not configured safely, so the demo is stopped: {exc}")
            st.stop()
        if self.storage.database and self.user is None:
            st.error("Database storage keeps each person's data under their account, so it needs sign-in "
                     "(PA_AUTH_MODE = \"oidc\"). The demo is stopped.")
            st.stop()
        try:
            self.usage_policy = load_usage(max_concurrent=self.limits.max_concurrent)
        except DemoConfigError as exc:
            st.error(f"Usage limits are not configured safely, so the demo is stopped: {exc}")
            st.stop()
        if self.usage_policy is not None and not self.storage.database:
            st.error("Per-person usage limits are kept in the shared database, so they need database storage "
                     "(PA_STORAGE = \"database\") and sign-in. The demo is stopped.")
            st.stop()
        if self.storage.database:  # W8f: a session ended by an account deletion (here or in the API) stops here
            auth_gate.refuse_if_ended(self.user, self._session_ended, self.page_title)
        if self.storage.database and "tenant_store" not in state:
            state.tenant_store = _open_tenant_store(self.storage, self.user.tenant)
        if self.usage_policy is not None and "usage" not in state:  # dropped with the person (USER_STATE_KEYS)
            state.usage = _usage_scope(self.usage_policy, self.storage, self.user, state.tenant_store)
        try:  # W8a/W8f: "database" (shared with every server and app on the database) by default on PostgreSQL with
            # usage limits on, as the API; otherwise "local" (files and memory, as before W8)
            shared = load_shared_state(self.storage, self.usage_policy is not None,
                                       default_shared_state(self.storage, self.usage_policy is not None))
        except DemoConfigError as exc:
            st.error(f"Shared limits are not configured safely, so the demo is stopped: {exc}")
            st.stop()
        database_key = (self.storage.url or str(self.storage.path)) if shared == "database" else None
        self.ledger, self.concurrency = _shared(str(self.root), self.limits.daily_budget, self.limits.max_concurrent,
                                                database_key)
        _token_budget(str(self.root), self.limits.tokens_per_minute, database_key)  # every Groq call must fit it
        self.quota = state.setdefault("quota", SessionQuota(self.limits.max_messages_per_session))
        if "sandbox" not in state:
            sweep(self.root, self.limits.sandbox_ttl_s)  # anonymous visitor folders only, never a tenant's
            if self.user is not None and self.storage.database:  # data in the database; this folder: logs only
                state.sandbox = _tenant_log_folder(self.root, self.user.tenant)
            elif self.user is not None:  # the signed-in person's own space, by tenant id (tenancy.LocalStore layout)
                state.sandbox = LocalStore(self.root, self.user.tenant).workspace
            else:
                state.sandbox = new_sandbox(self.root)

    def _session_floor(self):
        from personal_agent.shared_state import SessionFloor

        return SessionFloor(_database(self.storage.url or str(self.storage.path)))

    def _session_ended(self, user) -> bool:
        """W8f: whether an account deletion (in this app or the API) ended this sign-in: Google's issue time is
        before the deletion's cut-off. Raises when the database can't be read (the gate then stops the page)."""
        return self._session_floor().ended(user.tenant.id, user.signed_in_at.timestamp())

    def tenant_tasks(self, state):
        """Database storage: the signed-in person's tasks, from their own tenant store (owner = tenant id)."""
        tenant_store = state.get("tenant_store")
        return tenant_store.tasks() if tenant_store is not None else None

    def start_worker(self, state) -> backend.ChatWorker:
        sandbox, limits, quota, ledger, concurrency = (state.sandbox, self.limits, self.quota, self.ledger,
                                                       self.concurrency)  # the worker thread cannot read state
        tenant_store = state.get("tenant_store")
        storage = storage_for(tenant_store) if tenant_store is not None else None
        usage = state.get("usage")  # G3.4: None unless usage limits are on
        return backend.ChatWorker(lambda confirm, write: DemoChatSession(sandbox, confirm, write, limits, quota,
                                                                         ledger, concurrency, storage=storage,
                                                                         usage=usage))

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
        return f"{MODEL_NAME} in the cloud, with your own to-dos, notes and memories. Pick a start or type **help**."

    def composer_caption(self) -> str:
        return f"Can make mistakes, so check important facts \u00b7 {self.quota.left} of {self.quota.limit} messages left"

    def settings_panel(self, state, worker: backend.ChatWorker, idle: bool) -> None:
        st.caption(f"Model: {MODEL_NAME} on Groq (cloud). Research: Wikipedia and the pages it links to.")
        st.caption(f"Messages left this session: {self.quota.left} of {self.quota.limit}.")
        if self.user is not None:
            auth_gate.account_panel(self.user)
            st.caption("Your to-dos, notes, memories and history are yours alone, kept under your account.")
        else:
            st.caption("Your to-dos, notes, memories and history are yours alone and are deleted after a while.")
        sandbox = state.sandbox  # built on click, on another thread, which cannot read state
        if self.storage.database:  # G3.5: the export is under Account
            st.caption("Your data is kept in the app's database under your account. Download it under Account.")
        else:
            st.download_button("Download my data", data=lambda: export_zip(sandbox), file_name=FILE_NAME,
                               mime="application/zip", key="demo_export", icon=":material/download:",
                               disabled=not idle,
                               help="Your to-dos, notes, saved memories and chat history as a zip file.")
        if self.user is None:  # a signed-in account isn't a disposable demo copy (deleting an account: G3.5)
            st.button("Reset demo data", key="demo_reset", icon=":material/restart_alt:", disabled=not idle,
                      on_click=self.reset, args=(state,),
                      help="Deletes your to-dos, notes, memories and history and starts again from the samples. "
                           "Your message count stays.")
        if not os.environ.get(WEB_CONTACT_ENV):
            st.caption(f"Web search is off on this server until its {WEB_CONTACT_ENV} setting is set, so research "
                       "says so.")

    # --- G3.5: the person's own views (ui/account.py) ---

    def views(self, state) -> tuple:
        views = [("memory", ":material/bookmark_heart:", "Memory", "Your saved facts: search and delete them"),
                 ("usage", ":material/data_usage:", "Usage", "Your requests, tokens and limits")]
        if self.user is not None:
            views.append(("account", ":material/manage_accounts:", "Account",
                          "Your account, privacy, data and sign-out"))
        return tuple(views)

    def identity(self, state) -> str | None:
        return self.user.display_name if self.user is not None else None

    def earlier_chats(self, state) -> list[list[dict]]:
        """Database storage: the person's saved conversations (by chat session), oldest first, read from their own
        tenant store only."""
        store = state.get("tenant_store")
        if store is None:
            return []
        try:
            turns = store.recent_turns(EARLIER_EXCHANGES)
        except Exception:  # an unreadable history must not stop the page: the new chat still works
            return []
        return earlier_chats(turns, EARLIER_CHATS_MAX)

    @staticmethod
    def _session(state):
        worker = state.get("worker")
        return getattr(worker, "session", None) if worker is not None else None

    def render_view(self, name: str, state, idle: bool, on_back) -> None:
        from personal_agent.ui import account

        session = self._session(state)
        if name == "memory":
            account.render_memory(getattr(session, "service", None), state, idle, on_back, MEMORY_CLOUD_NOTE)
        elif name == "usage":
            account.render_usage(self.usage_summary(state), on_back)
        elif name == "account" and self.user is not None:
            service = getattr(session, "service", None)
            store, sandbox = state.get("tenant_store"), state.sandbox  # read here: the download runs on another thread
            export = (lambda: export_tenant(store)) if store is not None else (lambda: export_zip(sandbox))
            account.render_account(self.account_info(state, service), state, idle, on_back,
                                   sign_out=auth_gate.sign_out, export=export,
                                   clear_history=service.clear_history if service is not None else None,
                                   delete_account=lambda: self.delete_account(state))

    def usage_summary(self, state):
        """The signed-in person's own usage (or, anonymous, this session's message limit). Never the shared totals."""
        import datetime

        from personal_agent.ui.account import UsageSummary
        from personal_agent.usage_controls import UsageRefused

        scope, store = state.get("usage"), state.get("tenant_store")
        today, unavailable, calls, blocked = None, False, 0, 0
        if scope is not None:
            try:
                today = scope.today()
            except UsageRefused:
                unavailable = True
        if store is not None:
            try:
                records = store.usage(datetime.datetime.now(datetime.timezone.utc).date())
                calls, blocked = len(records), sum(r.outcome in ("budget", "refused") for r in records)
            except Exception:
                unavailable = scope is not None
        return UsageSummary(MODEL_NAME, "Groq (cloud)", self.quota.left, self.quota.limit,
                            scope.policy.user if scope is not None else None, today, calls, blocked, unavailable)

    def account_info(self, state, service):
        from personal_agent.ui.account import AccountInfo

        user = self.user
        stamp = "%Y-%m-%d %H:%M UTC"
        facts = turns = None
        if service is not None:
            try:
                facts, turns = service.backup.count_facts(), service.count_turns()
            except Exception:
                pass
        where = ("Your chats, saved facts, notes, to-dos, tasks and settings are kept in the app's database under "
                 "your account, separate from everyone else's." if self.storage.database else
                 "Your chats, saved facts, notes, to-dos and tasks are kept in your own folder on the app's server.")
        summary = self.usage_summary(state)
        usage = (f"Today: {summary.today.requests} of {summary.limits.daily_requests} model requests used."
                 if summary.today is not None else f"Messages left this session: {self.quota.left} of "
                                                   f"{self.quota.limit}.")
        return AccountInfo(user.display_name, user.email, user.signed_in_at.strftime(stamp),
                           user.expires_at.strftime(stamp), MODEL_NAME, "Groq",
                           "Runs in the cloud: the hosted app has no local model", where, facts, turns, usage)

    def delete_account(self, state) -> None:
        """Everything under the signed-in person's account, then sign-out. The chat stops first, so nothing writes
        while their data goes."""
        worker = state.get("worker")
        if worker is not None:
            worker.stop()
            thread = getattr(worker, "_thread", None)
            if thread is not None:
                thread.join(10)
        store = state.get("tenant_store") or LocalStore(self.root, self.user.tenant)
        store.delete_account()
        scope = state.get("usage")
        if scope is not None:
            try:
                scope.ledger.forget_user(scope.user_id)
            except Exception:
                pass  # usage totals are numbers by a hashed id; they also age out (UsageLedger.prune)
        if self.storage.database:  # the person's content-free logs
            import shutil
            shutil.rmtree(_tenant_log_folder(self.root, self.user.tenant), ignore_errors=True)
            try:  # W8f: every session of this person, in this app and the API, issued before now ends
                self._session_floor().end_all(self.user.tenant.id, self.auth_settings.max_session_s)
            except Exception:
                logging.getLogger("personal_agent.demo").warning("ending the deleted account's sessions failed")
            try:  # W8e/W8f: the deleted tasks' leases (task ids and times under the person's id), as in the API
                from personal_agent.shared_state import transaction

                with transaction(_database(self.storage.url or str(self.storage.path))) as conn:
                    conn.execute("DELETE FROM pa_task_leases WHERE owner = ?", (self.user.tenant.id,))
            except Exception:
                logging.getLogger("personal_agent.demo").warning("deleting the task leases failed")
        auth_gate.sign_out()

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
