"""G3.2a: tenant identity and tenant-scoped storage (docs/g3-architecture.md §4–§5).

A **tenant** is one user's private space. Its id is derived on the server only:
- `Tenant.local()`: the private local app's single user ("local"), whose data is today's `workspace/`, unchanged;
- `Tenant.from_claims(issuer, subject)`: a signed-in user, from the *verified* OIDC claims (G3.1 will call it with
  `st.user`'s `iss` and `sub`). The id is a SHA-256 of both, so it is stable, fixed-length and safe as a key or a path.

There is deliberately no way to make a tenant from a browser-supplied string other than validating one that already
has the exact format; nothing in the app may take a tenant id from a query string, a form or st.session_state.

`TenantStore` is the interface every storage operation goes through, always for one tenant. `LocalStore` implements
it over today's stores (BackupStore, TodoStore, NoteStore, TaskStore) in one directory per tenant: the local tenant
keeps exactly today's workspace layout; any other tenant gets `<root>/tenants/<id>/`, marked with its id and checked
on every open, so a directory mix-up can never hand one tenant another's data. G3.2b adds a PostgreSQL implementation
of the same interface (tenant_id on every row). Nothing here is wired into the running apps yet: the private app and
the hosted demo behave exactly as before.
"""

from __future__ import annotations

import abc
import datetime
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from personal_agent.memory import BackupStore, Fact, Turn
from personal_agent.notes import NoteStore
from personal_agent.task_store import TaskStore
from personal_agent.todos import Todo, TodoStore

LOCAL_ID = "local"
_TENANT_ID = re.compile(r"[0-9a-f]{64}")
_CLAIM = re.compile(r"[^\x00-\x1f\x7f]{1,512}")
MARKER = ".tenant"
TENANTS_DIR = "tenants"
SETTINGS_FILE = "settings.json"
USAGE_FILE = "usage.db"
# Per-user settings: name -> (type, max length). Anything else is refused. Which models a user may prefer is decided
# by the capability rules (G2.15), not here: a stored preference is only a preference.
SETTINGS_SCHEMA = {"display_name": (str, 80), "model_preference": (str, 100)}
USAGE_OUTCOMES = {"ok", "refused", "failed", "timeout", "budget"}


class TenantError(ValueError):
    """A tenant id, store or setting that is not valid, or an operation not allowed for this tenant."""


def validate_settings(changes: dict) -> dict:
    """The same rules for every TenantStore: known names only, short text, no control characters. None removes."""
    for key, value in changes.items():
        if key not in SETTINGS_SCHEMA:
            raise TenantError(f"unknown setting {key!r}")
        kind, limit = SETTINGS_SCHEMA[key]
        if value is not None and (not isinstance(value, kind) or len(value) > limit or
                                  any(ord(c) < 32 for c in value)):
            raise TenantError(f"setting {key!r} must be text of at most {limit} characters")
    return changes


def validate_usage(provider: object, model: object, input_tokens: object, output_tokens: object, cost_usd: object,
                   outcome: object) -> None:
    """The same rules for every TenantStore: numbers only, never a prompt or an answer."""
    if outcome not in USAGE_OUTCOMES:
        raise TenantError(f"usage outcome must be one of {sorted(USAGE_OUTCOMES)}")
    for name, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TenantError(f"{name} must be a whole number of at least 0")
    if isinstance(cost_usd, bool) or not isinstance(cost_usd, (int, float)) or cost_usd < 0:
        raise TenantError("cost_usd must be a number of at least 0")
    for name, value in (("provider", provider), ("model", model)):
        if not isinstance(value, str) or not 0 < len(value) <= 100:
            raise TenantError(f"{name} must be short text")


@dataclass(frozen=True)
class Tenant:
    id: str

    def __post_init__(self):
        if not isinstance(self.id, str) or not (self.id == LOCAL_ID or _TENANT_ID.fullmatch(self.id)):
            raise TenantError("a tenant id is 'local' or 64 lower-case hex characters, derived on the server")

    @property
    def is_local(self) -> bool:
        return self.id == LOCAL_ID

    @classmethod
    def local(cls) -> "Tenant":
        return cls(LOCAL_ID)

    @classmethod
    def from_claims(cls, issuer: object, subject: object) -> "Tenant":
        """The tenant of a signed-in user, from the identity provider's VERIFIED issuer and subject claims."""
        parts = []
        for name, value in (("issuer", issuer), ("subject", subject)):
            if not isinstance(value, str) or not _CLAIM.fullmatch(value.strip()):
                raise TenantError(f"the identity's {name} claim is missing or not valid")
            parts.append(value.strip())
        return cls(hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest())


@dataclass(frozen=True)
class UsageRecord:
    ts: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    outcome: str


class TenantStore(abc.ABC):
    """Every storage operation, for exactly one tenant. Implementations must make another tenant's data unreachable:
    a resource id from another tenant behaves exactly like one that doesn't exist."""

    tenant: Tenant

    # chat history
    @abc.abstractmethod
    def add_exchange(self, session_id: str, user: str, assistant: str) -> None: ...
    @abc.abstractmethod
    def recent_turns(self, exchanges: int, session_id: str | None = None) -> list[Turn]: ...
    @abc.abstractmethod
    def clear_history(self) -> int: ...

    # long-term memory
    @abc.abstractmethod
    def add_fact(self, content: str, category: str = "general", source: str = "user request") -> tuple[Fact, bool]: ...
    @abc.abstractmethod
    def get_fact(self, fact_id: int) -> Fact: ...
    @abc.abstractmethod
    def list_facts(self) -> list[Fact]: ...
    @abc.abstractmethod
    def search_facts(self, query: str, limit: int = 5) -> list[Fact]: ...
    @abc.abstractmethod
    def forget_fact(self, fact_id: int) -> Fact: ...

    # to-dos
    @abc.abstractmethod
    def add_todo(self, title: str) -> Todo: ...
    @abc.abstractmethod
    def get_todo(self, todo_id: int) -> Todo: ...
    @abc.abstractmethod
    def list_todos(self, include_done: bool = False) -> list[Todo]: ...
    @abc.abstractmethod
    def complete_todo(self, todo_id: int) -> Todo: ...
    @abc.abstractmethod
    def delete_todo(self, todo_id: int) -> Todo: ...

    # notes
    @abc.abstractmethod
    def create_note(self, name: str, content: str) -> str: ...
    @abc.abstractmethod
    def read_note(self, name: str) -> str: ...
    @abc.abstractmethod
    def list_notes(self) -> list[str]: ...

    # tasks (the G2 engine's own store, owned by this tenant)
    @abc.abstractmethod
    def tasks(self) -> TaskStore: ...

    # settings
    @abc.abstractmethod
    def get_settings(self) -> dict: ...
    @abc.abstractmethod
    def update_settings(self, **changes) -> dict: ...

    # usage (numbers only: never a prompt or an answer)
    @abc.abstractmethod
    def record_usage(self, provider: str, model: str, input_tokens: int, output_tokens: int, cost_usd: float,
                     outcome: str) -> UsageRecord: ...
    @abc.abstractmethod
    def usage(self, day: datetime.date) -> list[UsageRecord]: ...

    # account
    @abc.abstractmethod
    def delete_account(self) -> None: ...


class LocalStore(TenantStore):
    """TenantStore over today's per-workspace stores. The local tenant's workspace is `root` itself (today's layout,
    e.g. workspace/); any other tenant's is `root/tenants/<id>/`, created with a marker holding its id."""

    def __init__(self, root: Path, tenant: Tenant, history_retention: int = 200,
                 clock: Callable[[], datetime.datetime] | None = None):
        if not isinstance(tenant, Tenant):
            raise TenantError("a LocalStore needs a Tenant, never a raw id")
        self.tenant = tenant
        self.clock = clock or (lambda: datetime.datetime.now(datetime.timezone.utc))
        # Create, then resolve: on Windows resolve() expands short (8.3) names only for paths that exist, so comparing
        # a path resolved before another thread created it with one resolved after would wrongly differ.
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
        if tenant.is_local:
            workspace = root
        else:
            tenants = root / TENANTS_DIR
            tenants.mkdir(exist_ok=True)
            tenants = tenants.resolve()
            workspace = tenants / tenant.id  # 64 hex characters: no separator, no ".." is possible
            workspace.mkdir(exist_ok=True)
            workspace = workspace.resolve()
            if workspace.parent != tenants:
                raise TenantError("a tenant's directory must be inside the store's root")
        self.workspace = workspace
        self._check_marker()
        self._memory = BackupStore(workspace / "memory_backup.db", history_retention=history_retention)
        self._todos = TodoStore(workspace / "todos.db")
        self._notes = NoteStore(workspace / "notes")
        self._tasks = TaskStore(workspace / "tasks.db", owner=tenant.id)
        self._lock = threading.Lock()

    def _check_marker(self) -> None:
        """A tenant directory records its id when created and is refused if it ever holds another. The local
        workspace has no marker (it is today's folder, unchanged)."""
        if self.tenant.is_local:
            return
        self.workspace.mkdir(parents=True, exist_ok=True)
        marker = self.workspace / MARKER
        if marker.exists():
            if marker.read_text(encoding="utf-8").strip() != self.tenant.id:
                raise TenantError("this directory belongs to another tenant")
        else:
            marker.write_text(self.tenant.id + "\n", encoding="utf-8")

    # chat history
    def add_exchange(self, session_id: str, user: str, assistant: str) -> None:
        self._memory.add_exchange(session_id, user, assistant)

    def recent_turns(self, exchanges: int, session_id: str | None = None) -> list[Turn]:
        return self._memory.recent_turns(exchanges, session_id=session_id)

    def clear_history(self) -> int:
        return self._memory.clear_history()

    # long-term memory
    def add_fact(self, content: str, category: str = "general", source: str = "user request") -> tuple[Fact, bool]:
        return self._memory.add_fact(content, category, source)

    def get_fact(self, fact_id: int) -> Fact:
        return self._memory.get_fact(fact_id)

    def list_facts(self) -> list[Fact]:
        return [f for f in self._memory.all_facts() if f.status == "active"]

    def search_facts(self, query: str, limit: int = 5) -> list[Fact]:
        return self._memory.keyword_search(query, limit)

    def forget_fact(self, fact_id: int) -> Fact:
        return self._memory.forget_fact(fact_id)

    # to-dos
    def add_todo(self, title: str) -> Todo:
        return self._todos.add(title)

    def get_todo(self, todo_id: int) -> Todo:
        return self._todos.get(todo_id)

    def list_todos(self, include_done: bool = False) -> list[Todo]:
        return self._todos.list(include_done=include_done)

    def complete_todo(self, todo_id: int) -> Todo:
        return self._todos.complete(todo_id)

    def delete_todo(self, todo_id: int) -> Todo:
        return self._todos.delete(todo_id)

    # notes
    def create_note(self, name: str, content: str) -> str:
        return self._notes.create(name, content)

    def read_note(self, name: str) -> str:
        return self._notes.read(name)

    def list_notes(self) -> list[str]:
        return self._notes.list()

    # tasks
    def tasks(self) -> TaskStore:
        return self._tasks

    # settings
    def get_settings(self) -> dict:
        path = self.workspace / SETTINGS_FILE
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise TenantError(f"the settings can't be read ({type(exc).__name__})") from None
        return {k: v for k, v in data.items() if k in SETTINGS_SCHEMA} if isinstance(data, dict) else {}

    def update_settings(self, **changes) -> dict:
        validate_settings(changes)
        with self._lock:
            settings = {**self.get_settings(), **changes}
            settings = {k: v for k, v in settings.items() if v is not None}
            fd, tmp = tempfile.mkstemp(dir=self.workspace, prefix=".settings-", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(settings, f, sort_keys=True)
            os.replace(tmp, self.workspace / SETTINGS_FILE)  # atomic: never half-written
        return settings

    # usage
    def _usage_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.workspace / USAGE_FILE, timeout=30)
        conn.execute("CREATE TABLE IF NOT EXISTS usage (ts TEXT NOT NULL, day TEXT NOT NULL, provider TEXT NOT NULL, "
                     "model TEXT NOT NULL, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, "
                     "cost_usd REAL NOT NULL, outcome TEXT NOT NULL)")
        conn.execute("CREATE INDEX IF NOT EXISTS usage_day ON usage(day)")
        return conn

    def record_usage(self, provider: str, model: str, input_tokens: int, output_tokens: int, cost_usd: float,
                     outcome: str) -> UsageRecord:
        validate_usage(provider, model, input_tokens, output_tokens, cost_usd, outcome)
        now = self.clock().astimezone(datetime.timezone.utc)
        record = UsageRecord(now.isoformat(timespec="seconds"), provider, model, input_tokens, output_tokens,
                             float(cost_usd), outcome)
        with self._lock, closing(self._usage_db()) as conn, conn:  # committed, then closed
            conn.execute("INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         (record.ts, str(now.date()), provider, model, input_tokens, output_tokens, record.cost_usd,
                          outcome))
        return record

    def usage(self, day: datetime.date) -> list[UsageRecord]:
        if not (self.workspace / USAGE_FILE).exists():
            return []
        with closing(self._usage_db()) as conn:
            rows = conn.execute("SELECT ts, provider, model, input_tokens, output_tokens, cost_usd, outcome FROM usage "
                                "WHERE day = ? ORDER BY ts", (str(day),)).fetchall()
        return [UsageRecord(*row) for row in rows]

    # account
    def delete_account(self) -> None:
        """Remove every file of this tenant. Never the local workspace: the private app's data is never deleted
        through this interface."""
        if self.tenant.is_local:
            raise TenantError("the local workspace is never deleted through the tenant store")
        self._check_marker()  # still this tenant's directory
        shutil.rmtree(self.workspace)
