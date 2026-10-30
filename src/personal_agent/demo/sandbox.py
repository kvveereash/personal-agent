"""One temporary workspace per visitor, seeded with made-up data, under one demo root.

The root comes from PA_DEMO_ROOT or the system temporary folder. It may not be, contain or sit inside the project
folder, so a visitor's copy can never be the real workspace/ or anything next to it. Removal and sweeping only
touch "visitor-*" folders directly inside the root.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

from personal_agent.config import PROJECT_ROOT, WORKSPACE_DIR
from personal_agent.demo.config import DemoConfigError
from personal_agent.notes import NoteStore
from personal_agent.todos import TodoStore

SEED_FILE = Path(__file__).with_name("seed.json")
ROOT_NAME = "personal-agent-demo"
PREFIX = "visitor-"


def _within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def demo_root(env: Mapping[str, str] | None = None) -> Path:
    """The folder that holds every visitor's copy, checked: never the project, its workspace, or inside them."""
    env = os.environ if env is None else env
    base = Path(env.get("PA_DEMO_ROOT") or tempfile.gettempdir())
    root = (base / ROOT_NAME).resolve()
    for forbidden in (PROJECT_ROOT.resolve(), WORKSPACE_DIR.resolve()):
        if root == forbidden or _within(root, forbidden) or _within(forbidden, root):
            raise DemoConfigError("The demo folder may not be the project, its workspace, or inside or around them.")
    root.mkdir(parents=True, exist_ok=True)
    return root


def new_sandbox(root: Path) -> Path:
    """A fresh visitor folder inside root, seeded from seed.json."""
    path = Path(tempfile.mkdtemp(prefix=PREFIX, dir=root)).resolve()
    if path.parent != root.resolve():
        raise DemoConfigError("A visitor folder was not created inside the demo folder.")
    seed(path)
    return path


def seed(path: Path) -> None:
    data = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    todos = TodoStore(path / "todos.db")
    for item in data["todos"]:
        todo = todos.add(item["title"])
        if item.get("done"):
            todos.complete(todo.id)
    notes = NoteStore(path / "notes")
    for note in data["notes"]:
        notes.create(note["name"], note["content"])


def remove_sandbox(path: Path, root: Path) -> None:
    """Delete one visitor folder, and only a visitor folder directly inside root."""
    path, root = Path(path).resolve(), Path(root).resolve()
    if path.parent != root or not path.name.startswith(PREFIX):
        raise DemoConfigError("Refusing to delete a folder that is not a visitor folder of the demo.")
    shutil.rmtree(path, ignore_errors=True)


def sweep(root: Path, ttl_s: int, now: float | None = None) -> int:
    """Delete visitor folders older than ttl_s (Streamlit tells the app nothing when a visitor leaves)."""
    now = time.time() if now is None else now
    removed = 0
    for path in Path(root).glob(PREFIX + "*"):
        try:
            if path.is_dir() and now - path.stat().st_mtime > ttl_s:
                remove_sandbox(path, root)
                removed += 1
        except OSError:
            continue  # in use or already gone: the next sweep tries again
    return removed
