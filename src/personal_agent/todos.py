"""To-do items stored in SQLite.

Every query uses `?` placeholders, so user text is always data and never SQL.
Inputs are validated here as well as in the tool schemas, so the store stays
safe when used without the agent.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

MAX_TITLE_CHARS = 200

SCHEMA = """
CREATE TABLE IF NOT EXISTS todos (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    title        TEXT    NOT NULL CHECK (length(title) BETWEEN 1 AND 200),
    done         INTEGER NOT NULL DEFAULT 0 CHECK (done IN (0, 1)),
    created_at   TEXT    NOT NULL,
    completed_at TEXT
)
"""


class TodoError(ValueError):
    """Invalid input or a missing item; the message is safe to show the user."""


@dataclass(frozen=True)
class Todo:
    id: int
    title: str
    done: bool
    created_at: str
    completed_at: str | None

    def line(self) -> str:
        return f"#{self.id} [{'x' if self.done else ' '}] {self.title}"


def validate_title(title: object) -> str:
    if not isinstance(title, str):
        raise TodoError("The to-do title must be text.")
    title = " ".join(title.split())  # collapse newlines/tabs/runs of spaces
    if not title:
        raise TodoError("The to-do title is empty.")
    if len(title) > MAX_TITLE_CHARS:
        raise TodoError(f"The to-do title is too long ({len(title)} characters, limit {MAX_TITLE_CHARS}).")
    return title


def validate_id(todo_id: object) -> int:
    # bool is a subclass of int; reject it so True never means item #1.
    if isinstance(todo_id, bool) or not isinstance(todo_id, int) or todo_id < 1:
        raise TodoError("The to-do id must be a positive whole number.")
    return todo_id


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TodoStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.changes = 0  # items added, completed or deleted through this store (see todo_commands.py)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:  # `with conn` alone commits but leaves the file open
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn

    def _run(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        # `with conn` commits on success and rolls back on error; closing() then releases the file.
        with closing(self._connect()) as conn, conn:
            return conn.execute(sql, params).fetchall()

    @staticmethod
    def _to_todo(row: sqlite3.Row) -> Todo:
        return Todo(row["id"], row["title"], bool(row["done"]), row["created_at"], row["completed_at"])

    def add(self, title: str) -> Todo:
        title = validate_title(title)
        rows = self._run(
            "INSERT INTO todos (title, created_at) VALUES (?, ?) RETURNING *",
            (title, _now()),
        )
        self.changes += 1
        return self._to_todo(rows[0])

    def get(self, todo_id: int) -> Todo:
        todo_id = validate_id(todo_id)
        rows = self._run("SELECT * FROM todos WHERE id = ?", (todo_id,))
        if not rows:
            raise TodoError(f"No to-do with id {todo_id}.")
        return self._to_todo(rows[0])

    def list(self, include_done: bool = False) -> list[Todo]:
        if include_done:
            rows = self._run("SELECT * FROM todos ORDER BY id")
        else:
            rows = self._run("SELECT * FROM todos WHERE done = 0 ORDER BY id")
        return [self._to_todo(r) for r in rows]

    def complete(self, todo_id: int) -> Todo:
        todo = self.get(todo_id)
        if todo.done:
            return todo
        rows = self._run(
            "UPDATE todos SET done = 1, completed_at = ? WHERE id = ? RETURNING *",
            (_now(), todo.id),
        )
        self.changes += 1
        return self._to_todo(rows[0])

    def delete(self, todo_id: int) -> Todo:
        """Delete without asking. Callers that act for a user must confirm first (see tools.py)."""
        todo = self.get(todo_id)
        self._run("DELETE FROM todos WHERE id = ?", (todo.id,))
        self.changes += 1
        return todo
