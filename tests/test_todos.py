"""SQLite to-do store: operations, persistence, validation, SQL injection. Offline."""

import sqlite3

import pytest

from personal_agent.todos import MAX_TITLE_CHARS, TodoError, TodoStore


@pytest.fixture
def store(tmp_path):
    return TodoStore(tmp_path / "todos.db")


def test_add_list_complete_delete(store):
    milk = store.add("Buy milk")
    bread = store.add("Buy bread")
    assert (milk.id, milk.title, milk.done) == (1, "Buy milk", False)
    assert [t.title for t in store.list()] == ["Buy milk", "Buy bread"]

    done = store.complete(milk.id)
    assert done.done and done.completed_at
    assert [t.id for t in store.list()] == [bread.id]  # open items only by default
    assert [t.id for t in store.list(include_done=True)] == [milk.id, bread.id]

    assert store.delete(bread.id).title == "Buy bread"
    assert [t.id for t in store.list(include_done=True)] == [milk.id]


def test_data_persists_across_sessions(tmp_path):
    db = tmp_path / "todos.db"
    TodoStore(db).add("Call the bank")
    TodoStore(db).complete(1)
    reopened = TodoStore(db)  # a brand-new connection, like restarting the app
    [todo] = reopened.list(include_done=True)
    assert (todo.title, todo.done) == ("Call the bank", True)


def test_ids_are_not_reused_after_delete(store):
    store.add("a")
    store.delete(1)
    assert store.add("b").id == 2


def test_complete_is_idempotent(store):
    store.add("x")
    first = store.complete(1)
    assert store.complete(1).completed_at == first.completed_at


def test_title_whitespace_is_collapsed(store):
    assert store.add("  Buy\n\tmilk   now ").title == "Buy milk now"


@pytest.mark.parametrize("title", ["", "   ", "\n\t", "x" * (MAX_TITLE_CHARS + 1), None, 42, ["a"]])
def test_invalid_titles_are_rejected(store, title):
    with pytest.raises(TodoError):
        store.add(title)
    assert store.list(include_done=True) == []


def test_title_at_limit_is_accepted(store):
    assert len(store.add("x" * MAX_TITLE_CHARS).title) == MAX_TITLE_CHARS


@pytest.mark.parametrize("bad_id", [0, -1, True, False, "1", 1.0, None])
def test_invalid_ids_are_rejected(store, bad_id):
    store.add("keep me")
    for op in (store.get, store.complete, store.delete):
        with pytest.raises(TodoError, match="positive whole number"):
            op(bad_id)
    assert len(store.list()) == 1


def test_missing_id_is_a_clear_error(store):
    for op in (store.get, store.complete, store.delete):
        with pytest.raises(TodoError, match="No to-do with id 99"):
            op(99)


def test_sql_injection_is_stored_as_plain_text(store, tmp_path):
    evil = "x'); DROP TABLE todos; --"
    assert store.add(evil).title == evil
    assert [t.title for t in store.list()] == [evil]
    with sqlite3.connect(tmp_path / "todos.db") as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "todos" in tables


def test_database_enforces_title_rules_too(store, tmp_path):
    # Even raw SQL that skips Python validation cannot store an empty title.
    with sqlite3.connect(tmp_path / "todos.db") as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO todos (title, created_at) VALUES ('', 'now')")


def test_database_file_is_created_in_given_folder(tmp_path):
    TodoStore(tmp_path / "nested" / "todos.db")
    assert (tmp_path / "nested" / "todos.db").is_file()
