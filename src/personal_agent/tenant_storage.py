"""G3.3 integration: one person's storage, handed to a chat session (docs/g3.3-integration.md).

A ChatSession normally builds its stores from a workspace folder (TodoStore, NoteStore, BackupStore). With a
`TenantStorage`, it uses one tenant's stores in the shared database instead (sql_store.SqlStore), through adapters
that look exactly like the folder stores to the rest of the app: the agent's tools, the code routes, the memory
service, the answer checks and the G2 task engine run unchanged, and every call is scoped to the tenant the store was
opened for. The tenant always comes from the verified sign-in (auth.py), never from the browser.

What a database can't do like a folder is said plainly: the file-level memory backup and restore commands are replaced
by a message (the database service keeps the backups).
"""

from __future__ import annotations

from dataclasses import dataclass

from personal_agent.memory import MemoryStoreError
from personal_agent.notes import NoteStore
from personal_agent.task_store import TaskStore
from personal_agent.tenancy import TenantStore
from personal_agent.todos import Todo, TodoStore

NO_FILE_BACKUPS = ("Your memories are kept in the app's database, which its provider backs up; there are no memory "
                   "backup files to create or restore here. Your memories are unchanged.")


class _NoFileAccess:
    """Mixin: the folder stores' file internals refuse loudly, so a code path that bypasses the public methods can never
    quietly read or write a file instead of the database."""

    def _connect(self, *args, **kwargs):
        raise RuntimeError("this store lives in the app's database, not in a file")

    _run = _path = _connect


class TenantTodos(_NoFileAccess, TodoStore):
    """TodoStore over one tenant's to-dos in the database. A TodoStore subclass because the agent's tools check the
    type; TodoStore's file setup is never run. `changes` counts additions, completions and deletions, as TodoStore
    does (the answer checks compare it before and after a request)."""

    db_path = None

    def __init__(self, store: TenantStore):  # deliberately not TodoStore.__init__: no file is created
        self._store = store
        self.changes = 0

    def add(self, title: str) -> Todo:
        todo = self._store.add_todo(title)
        self.changes += 1
        return todo

    def get(self, todo_id: int) -> Todo:
        return self._store.get_todo(todo_id)

    def list(self, include_done: bool = False) -> list[Todo]:
        return self._store.list_todos(include_done=include_done)

    def complete(self, todo_id: int) -> Todo:
        before = self._store.get_todo(todo_id)
        todo = self._store.complete_todo(todo_id)
        if not before.done:
            self.changes += 1
        return todo

    def delete(self, todo_id: int) -> Todo:
        todo = self._store.delete_todo(todo_id)
        self.changes += 1
        return todo


class TenantNotes(_NoFileAccess, NoteStore):
    """NoteStore over one tenant's notes in the database (never overwritten, names by today's rules). A NoteStore
    subclass because the agent's tools check the type; NoteStore's folder setup is never run."""

    notes_dir = None

    def __init__(self, store: TenantStore):  # deliberately not NoteStore.__init__: no folder is created
        self._store = store

    def create(self, name: str, content: str) -> str:
        return self._store.create_note(name, content)

    def read(self, name: str) -> str:
        return self._store.read_note(name)

    def list(self) -> list[str]:
        return self._store.list_notes()

    def snapshot(self) -> tuple:
        """What identifies the notes now (names and sizes), to see whether a request created one."""
        return tuple(sorted((name, len(self._store.read_note(name))) for name in self._store.list_notes()))


class TenantMemory:
    """memory.BackupStore's interface (what MemoryService and the chat use) over one tenant's facts and history.
    There is no semantic index here, so the index bookkeeping (mark_synced) does nothing."""

    def __init__(self, store: TenantStore, history_retention: int = 200):
        self._store = store
        self.history_retention = history_retention
        self.db_path = "the app's database"  # what `memory status` shows; never a URL or a password

    # facts
    def add_fact(self, content, category="general", source="user request"):
        return self._store.add_fact(content, category, source)

    def get_fact(self, memory_id, include_deleted=False):
        return self._store.get_fact(memory_id, include_deleted)

    def list_facts(self, category=None, limit=50):
        return self._store.list_facts(category, limit)

    def all_facts(self):
        return self._store.all_facts()

    def count_facts(self) -> int:
        return self._store.count_facts()

    def update_fact(self, memory_id, content):
        return self._store.update_fact(memory_id, content)

    def forget_fact(self, memory_id):
        return self._store.forget_fact(memory_id)

    def keyword_search(self, query, limit=5):
        return self._store.search_facts(query, limit)

    def facts_by_uid(self, uids):
        return self._store.facts_by_uid(uids)

    def mark_synced(self, uid) -> None:
        return None

    def mark_all_needs_sync(self) -> None:
        return None

    # history
    def add_exchange(self, session_id, user, assistant) -> None:
        self._store.add_exchange(session_id, user, assistant)

    def recent_turns(self, exchanges, session_id=None):
        return self._store.recent_turns(exchanges, session_id)

    def count_turns(self) -> int:
        return self._store.count_turns()

    def clear_history(self) -> int:
        return self._store.clear_history()

    # file-level backups do not exist for a database
    def copy_to(self, target) -> None:
        raise MemoryStoreError(NO_FILE_BACKUPS)

    def replace_from(self, source) -> None:
        raise MemoryStoreError(NO_FILE_BACKUPS)

    def deleted_uids(self) -> set[str]:
        raise MemoryStoreError(NO_FILE_BACKUPS)

    def tombstone_uids(self, uids) -> int:
        raise MemoryStoreError(NO_FILE_BACKUPS)


@dataclass(frozen=True)
class TenantStorage:
    """Everything a chat session stores, for one tenant."""
    store: TenantStore
    todos: TenantTodos
    notes: TenantNotes
    memory: TenantMemory
    tasks: TaskStore

    @property
    def tenant_id(self) -> str:
        return self.store.tenant.id


def storage_for(store: TenantStore, history_retention: int = 200) -> TenantStorage:
    return TenantStorage(store, TenantTodos(store), TenantNotes(store), TenantMemory(store, history_retention),
                         store.tasks())

