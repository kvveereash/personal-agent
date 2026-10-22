"""Notes stay inside the notes folder: names, traversal, overwrite, size limits. Offline."""

import os

import pytest

from personal_agent.notes import MAX_NAME_CHARS, MAX_NOTE_CHARS, NoteError, NoteStore, note_filename


@pytest.fixture
def store(tmp_path):
    return NoteStore(tmp_path / "workspace" / "notes")


def test_create_read_list(store):
    assert store.create("Trip Ideas", "Visit Ooty\nTry filter coffee") == "trip-ideas"
    assert store.read("trip ideas") == "Visit Ooty\nTry filter coffee"
    assert store.read("Trip Ideas.md") == "Visit Ooty\nTry filter coffee"
    assert store.list() == ["trip-ideas"]


def test_note_file_is_inside_notes_folder(store):
    store.create("plan", "x")
    assert (store.notes_dir / "plan.md").is_file()


def test_existing_note_is_never_overwritten(store):
    store.create("plan", "original")
    with pytest.raises(NoteError, match="already exists"):
        store.create("Plan", "replacement")
    assert store.read("plan") == "original"


@pytest.mark.parametrize("name", [
    "../secret", "..\\secret", "..", ".", "./x", "a/b", "a\\b",
    "/etc/passwd", "C:\\Windows\\win.ini", "C:secret", "notes/../../x",
    ".env", "~", "%APPDATA%", "name:stream", "x.txt", "", "   ",
    "x" * (MAX_NAME_CHARS + 1), "CON", "nul", "com1", "LPT9", None, 5,
])
def test_unsafe_or_invalid_names_are_rejected(store, tmp_path, name):
    with pytest.raises(NoteError):
        store.create(name, "data")
    with pytest.raises(NoteError):
        store.read(name)
    # Nothing was written anywhere in the temp area except the empty notes folder.
    written = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert written == []


def test_traversal_cannot_read_a_real_file_outside(store, tmp_path):
    secret = tmp_path / "workspace" / "secret.md"
    secret.write_text("TOP SECRET", encoding="utf-8")
    for name in ("../secret", "..\\secret", str(secret)):
        with pytest.raises(NoteError):
            store.read(name)


def test_non_markdown_files_are_invisible(store):
    (store.notes_dir / "keys.txt").write_text("secret", encoding="utf-8")
    assert store.list() == []
    with pytest.raises(NoteError):
        store.read("keys.txt")


def test_symlink_leaving_the_folder_is_refused(store, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("outside", encoding="utf-8")
    link = store.notes_dir / "link.md"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("creating symlinks needs Developer Mode or admin rights on Windows")
    with pytest.raises(NoteError):
        store.read("link")
    assert "link" not in store.list()


def test_missing_note(store):
    with pytest.raises(NoteError, match="No note named 'nope'"):
        store.read("nope")


@pytest.mark.parametrize("content", ["", "   \n", "x" * (MAX_NOTE_CHARS + 1), None, 123])
def test_invalid_content_is_rejected(store, content):
    with pytest.raises(NoteError):
        store.create("plan", content)
    assert store.list() == []


def test_name_normalisation():
    assert note_filename("My  Plan_v2") == "my-plan-v2.md"
    assert note_filename("  ideas.md ") == "ideas.md"
