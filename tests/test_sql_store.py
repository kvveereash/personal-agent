"""G3.2b: the shared-database TenantStore (personal_agent/sql_store.py), offline on SQLite. The isolation tests that
both backends must pass are in test_tenancy.py; these cover what is specific to ONE database shared by every user:
rows really are side by side, separated only by tenant_id; per-tenant numbering; per-tenant retention; user text never
becomes SQL; every statement filters on tenant_id; transactions are all-or-nothing; the PostgreSQL dialect."""
import ast
import sqlite3

import pytest

from personal_agent import sql_store
from personal_agent.config import PROJECT_ROOT
from personal_agent.memory import MemoryStoreError
from personal_agent.notes import NoteError
from personal_agent.sql_store import SqlStore, sqlite_connector
from personal_agent.tenancy import Tenant, TenantError
from personal_agent.todos import TodoError

ISS = "https://accounts.example.test"
ALICE, BOB = Tenant.from_claims(ISS, "alice-0001"), Tenant.from_claims(ISS, "bob-0002")


@pytest.fixture
def db(tmp_path):
    return tmp_path / "shared.db"


@pytest.fixture
def make(db, tmp_path):
    connect = sqlite_connector(db)
    return lambda tenant, **kw: SqlStore(connect, tenant, **kw)  # G3.3: tasks in the same shared database


def raw(db, sql, params=()):
    with sqlite3.connect(db) as conn:
        return conn.execute(sql, params).fetchall()


def test_both_tenants_really_share_one_database(make, db):
    make(ALICE).add_todo("alice's item")
    make(BOB).add_todo("bob's item")
    assert sorted(t for (t,) in raw(db, "SELECT tenant_id FROM pa_todos")) == sorted([ALICE.id, BOB.id])
    assert [t.title for t in make(BOB).list_todos()] == ["bob's item"]  # separated only by tenant_id


def test_numbers_count_per_tenant(make):
    alice, bob = make(ALICE), make(BOB)
    for n in range(3):
        bob.add_todo(f"bob {n}")
    assert alice.add_todo("first").id == 1 and bob.add_todo("fourth").id == 4
    assert alice.add_fact("Alice likes tea")[0].id == 1


def test_history_retention_trims_only_that_tenant(make):
    alice, bob = make(ALICE, history_retention=4), make(BOB, history_retention=4)
    bob.add_exchange("s", "bob says hello", "hi")
    for n in range(5):
        alice.add_exchange("s", f"alice {n}", "ok")
    assert [t.content for t in bob.recent_turns(10)] == ["bob says hello", "hi"]  # never trimmed by Alice's writes
    assert [t.content for t in alice.recent_turns(10)] == ["alice 3", "ok", "alice 4", "ok"]


@pytest.mark.parametrize("payload", ["x'); DROP TABLE pa_todos; --", "' OR '1'='1", "Robert'); DELETE FROM pa_facts;--",
                                     "%", "_", "\\"])
def test_user_text_is_always_data_never_sql(make, db, payload):
    alice, bob = make(ALICE), make(BOB)
    bob.add_todo("bob keeps this")
    todo = alice.add_todo(payload)
    assert alice.get_todo(todo.id).title == " ".join(payload.split())
    assert alice.search_facts(payload) == []
    assert [t.title for t in bob.list_todos()] == ["bob keeps this"]  # nothing dropped, nothing leaked
    assert raw(db, "SELECT count(*) FROM pa_todos")[0][0] == 2


def test_notes_are_never_overwritten_and_names_follow_todays_rules(make):
    alice = make(ALICE)
    assert alice.create_note("Shopping list", "eggs") == "shopping-list"
    with pytest.raises(NoteError, match="already exists"):
        alice.create_note("shopping list", "replaced?")
    assert alice.read_note("Shopping list") == "eggs"
    for bad in ("../etc/passwd", "a/b", "", "con"):
        with pytest.raises(NoteError):
            alice.create_note(bad, "x")
    assert make(BOB).list_notes() == []


def test_memory_follows_todays_rules(make):
    alice = make(ALICE)
    fact, created = alice.add_fact("Alice's dentist is Dr Kahale")
    again, created_again = alice.add_fact("alice's dentist is dr kahale")
    assert created and not created_again and again.id == fact.id  # duplicates are not added
    with pytest.raises(MemoryStoreError, match="credential"):
        alice.add_fact("my password is hunter2-Secret-99!")
    alice.forget_fact(fact.id)
    with pytest.raises(MemoryStoreError):
        alice.get_fact(fact.id)
    assert alice.search_facts("dentist") == []


def test_a_failed_transaction_leaves_nothing_half_written(make, db, monkeypatch):
    alice = make(ALICE)
    calls = []

    def flaky(self, cur, name):
        calls.append(name)
        if len(calls) == 2:  # the assistant turn of the pair
            raise RuntimeError("connection lost")
        return original(self, cur, name)

    original = SqlStore._next_id
    monkeypatch.setattr(SqlStore, "_next_id", flaky)
    with pytest.raises(RuntimeError):
        alice.add_exchange("s", "hello", "hi")
    assert raw(db, "SELECT count(*) FROM pa_turns")[0][0] == 0  # both turns or neither


def test_every_statement_filters_on_tenant_id():
    """A static guard: every SQL statement in sql_store.py that reads or changes a tenant table names tenant_id.
    A new query without it fails here before it can leak anything."""
    tree = ast.parse((PROJECT_ROOT / "src" / "personal_agent" / "sql_store.py").read_text(encoding="utf-8"))
    statements = []
    # the literal pieces of an f-string are judged as part of the whole string, never alone
    inside_fstrings = {id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for v in n.values}
    for node in ast.walk(tree):
        if id(node) in inside_fstrings:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            statements.append(node.value)
        elif isinstance(node, ast.JoinedStr):
            statements.append("".join(v.value for v in node.values if isinstance(v, ast.Constant)))
    checked = 0
    for text in statements:
        sql = " ".join(text.split())
        verb = sql.split(" ", 1)[0].upper() if sql else ""
        if verb in {"SELECT", "UPDATE", "DELETE", "INSERT"} and ("pa_" in sql or "{table}" in text or "FROM" in sql):
            if "pa_meta" in sql:
                continue
            assert "tenant_id" in sql or "owner = ?" in sql, sql  # G3.3: the G2 tasks table's owner column
            checked += 1
    assert checked >= 25


def test_the_postgres_dialect_uses_its_own_placeholders(tmp_path):
    store = SqlStore.__new__(SqlStore)
    store.dialect = "postgres"
    assert store._sql("SELECT * FROM pa_todos WHERE tenant_id = ? AND id = ?") == \
        "SELECT * FROM pa_todos WHERE tenant_id = %s AND id = %s"
    with pytest.raises(TenantError, match="dialect"):
        SqlStore(sqlite_connector(tmp_path / "x.db"), ALICE, tasks_path=tmp_path / "t.db", dialect="mysql")


def test_the_local_tenant_and_raw_ids_are_refused(tmp_path):
    connect = sqlite_connector(tmp_path / "x.db")
    with pytest.raises(TenantError, match="LocalStore"):
        SqlStore(connect, Tenant.local(), tasks_path=tmp_path / "t.db")
    with pytest.raises(TenantError, match="never a raw id"):
        SqlStore(connect, ALICE.id, tasks_path=tmp_path / "t.db")


def test_the_schema_is_versioned_and_safe_to_create_twice(make, db):
    make(ALICE)
    make(BOB)  # creating it again changes nothing
    assert raw(db, "SELECT value FROM pa_meta WHERE key = 'schema_version'") == [(str(sql_store.SCHEMA_VERSION),)]
    columns = {table: [c[1] for c in raw(db, f"PRAGMA table_info({table})")] for table in sql_store.TENANT_TABLES}
    assert all(cols[0] == "tenant_id" for cols in columns.values())  # every tenant table starts with its owner


def test_a_guessed_id_from_another_tenant_is_just_not_found(make):
    alice, bob = make(ALICE), make(BOB)
    todo = alice.add_todo("alice only")
    bob.add_todo("bob's own #1")  # Bob's #1 is Bob's: the same number, a different row
    assert bob.get_todo(todo.id).title == "bob's own #1"
    with pytest.raises(TodoError):
        bob.get_todo(todo.id + 1)
    bob.delete_todo(todo.id)  # deletes Bob's own #1, never Alice's
    assert alice.get_todo(todo.id).title == "alice only"
