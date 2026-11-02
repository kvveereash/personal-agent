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
