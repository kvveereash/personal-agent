"""Markdown notes kept in one workspace folder, and nowhere else.

Two layers stop path traversal:
1. Note names may only contain letters, digits, spaces, '-' and '_', so
   '..', '/', '\\', ':' and drive letters cannot be expressed at all.
2. The final path is resolved and must sit directly inside the notes folder,
   which also defeats symlinks.
"""

from __future__ import annotations

import re
from pathlib import Path

MAX_NAME_CHARS = 64
MAX_NOTE_CHARS = 20_000
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]*")
# Windows refuses these as file names in any folder, with or without an extension.
WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


class NoteError(ValueError):
    """Invalid input or a missing note; the message is safe to show the user."""


def note_filename(name: object) -> str:
    """Turn a note name such as 'Shopping list' into 'shopping-list.md', or refuse it."""
    if not isinstance(name, str):
        raise NoteError("The note name must be text.")
    name = name.strip()
    if name.lower().endswith(".md"):
        name = name[:-3].rstrip()
    if not name:
        raise NoteError("The note name is empty.")
    if len(name) > MAX_NAME_CHARS:
        raise NoteError(f"The note name is too long (limit {MAX_NAME_CHARS} characters).")
    if not NAME_PATTERN.fullmatch(name):
        raise NoteError("Note names may only use letters, numbers, spaces, '-' and '_' (no folders or paths).")
    stem = re.sub(r"[ _]+", "-", name.lower()).strip("-")
    if stem in WINDOWS_RESERVED:
        raise NoteError(f"'{name}' is a reserved name on Windows; choose another.")
    return f"{stem}.md"


class NoteStore:
    def __init__(self, notes_dir: Path):
        notes_dir = Path(notes_dir)
        notes_dir.mkdir(parents=True, exist_ok=True)
        self.notes_dir = notes_dir.resolve()

    def _path(self, name: object) -> Path:
        path = (self.notes_dir / note_filename(name)).resolve()
        if path.parent != self.notes_dir:
            raise NoteError("That note would be outside the notes folder.")
        return path

    def create(self, name: str, content: str) -> str:
        if not isinstance(content, str):
            raise NoteError("The note content must be text.")
        if not content.strip():
            raise NoteError("The note content is empty.")
        if len(content) > MAX_NOTE_CHARS:
            raise NoteError(f"The note is too long ({len(content)} characters, limit {MAX_NOTE_CHARS}).")
        path = self._path(name)
        try:
            # 'x' creates the file and fails if it already exists: notes are never overwritten.
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(content)
        except FileExistsError:
            raise NoteError(f"A note named '{path.stem}' already exists. Choose another name.") from None
        return path.stem

    def read(self, name: str) -> str:
        path = self._path(name)
        if path.is_symlink() or not path.is_file():
            raise NoteError(f"No note named '{path.stem}'.")
        if path.stat().st_size > MAX_NOTE_CHARS * 4:  # utf-8 uses at most 4 bytes per character
            raise NoteError(f"The note '{path.stem}' is too large to read.")
        return path.read_text(encoding="utf-8", errors="replace")

    def list(self) -> list[str]:
        return sorted(p.stem for p in self.notes_dir.glob("*.md") if p.is_file() and not p.is_symlink())

    def snapshot(self) -> tuple:
        """What identifies the notes now (name, size, change time), to see whether a request changed one."""
        return tuple(sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns)
                            for p in self.notes_dir.glob("*.md") if p.is_file()))
