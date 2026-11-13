"""Download my data: a visitor's own to-dos, notes, saved memories and chat history as one zip file.

The hosted app's version of the private app's file backups (docs/hosted-parity.md): a visitor cannot open the
host's folders, so the page hands them a copy instead. It is built from the visitor's folder only, through the same
stores the chat uses, as readable files (JSON and Markdown), never the raw database files, and holds no server path.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

from personal_agent.memory import BackupStore
from personal_agent.notes import NoteError, NoteStore
from personal_agent.todos import TodoStore

FILE_NAME = "personal-agent-my-data.zip"
README = """Personal Agent (hosted): your data from this browser session.

todos.json    your to-dos, done and not done
notes/        your notes, one Markdown file each
memory.json   the facts you asked it to remember (forgotten ones are not included)
history.json  your saved conversation, oldest first

Nothing from any other visitor is in this file.
"""


def export_zip(sandbox: Path) -> bytes:
    """The visitor's data from their own folder, zipped in memory."""
    sandbox = Path(sandbox)
    todos = [asdict(t) for t in TodoStore(sandbox / "todos.db").list(include_done=True)]
    notes = NoteStore(sandbox / "notes")
    facts, turns = [], []
    if (sandbox / "memory_backup.db").exists():  # never create a memory file just to export it
        backup = BackupStore(sandbox / "memory_backup.db")
        facts = [{"id": f.id, "category": f.category, "content": f.content, "created_at": f.created_at,
                  "updated_at": f.updated_at} for f in backup.all_facts() if f.status == "active"]
        turns = [{"role": t.role, "content": t.content, "created_at": t.created_at}
                 for t in backup.recent_turns(backup.count_turns() // 2 + 1)]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.txt", README)
        archive.writestr("todos.json", json.dumps(todos, indent=2, ensure_ascii=False))
        for name in notes.list():
            try:
                archive.writestr(f"notes/{name}.md", notes.read(name))
            except NoteError:
                continue  # unreadable or too large: left out rather than half-exported
        archive.writestr("memory.json", json.dumps(facts, indent=2, ensure_ascii=False))
        archive.writestr("history.json", json.dumps(turns, indent=2, ensure_ascii=False))
    return buffer.getvalue()


TENANT_README = """Personal Agent: your data, kept under your account.

todos.json     your to-dos, done and not done
notes/         your notes, one Markdown file each
memory.json    the facts you asked it to remember (forgotten ones are not included)
history.json   your saved conversation, oldest first
settings.json  your settings
usage.json     today's model calls: time, model, tokens, estimated cost and outcome (numbers only)

Nothing from any other person is in this file.
"""
HISTORY_EXPORT_MAX = 10_000  # exchanges; far more than a person's stored history


def export_tenant(store) -> bytes:
    """G3.5: a signed-in person's data from their own TenantStore (database storage), zipped in memory. Every read
    goes through the store, which is scoped to that person: nothing else can be in it."""
    import datetime

    todos = [asdict(t) for t in store.list_todos(include_done=True)]
    facts = [{"id": f.id, "category": f.category, "content": f.content, "created_at": f.created_at,
              "updated_at": f.updated_at} for f in store.list_facts()]
    turns = [{"role": t.role, "content": t.content, "created_at": t.created_at}
             for t in store.recent_turns(HISTORY_EXPORT_MAX)]
    usage = [asdict(r) for r in store.usage(datetime.datetime.now(datetime.timezone.utc).date())]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.txt", TENANT_README)
        archive.writestr("todos.json", json.dumps(todos, indent=2, ensure_ascii=False))
        for name in store.list_notes():
            try:
                archive.writestr(f"notes/{name}.md", store.read_note(name))
            except Exception:
                continue  # unreadable: left out rather than half-exported
        archive.writestr("memory.json", json.dumps(facts, indent=2, ensure_ascii=False))
        archive.writestr("history.json", json.dumps(turns, indent=2, ensure_ascii=False))
        archive.writestr("settings.json", json.dumps(store.get_settings(), indent=2, ensure_ascii=False))
        archive.writestr("usage.json", json.dumps(usage, indent=2, ensure_ascii=False))
    return buffer.getvalue()
