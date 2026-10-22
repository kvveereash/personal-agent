"""SQLite backup store (REAL SQLite files in a temp folder): facts, tombstones,
history, retention, credentials, damaged files, snapshots. No model, no network."""

import sqlite3

import pytest

from personal_agent import memory as m
from personal_agent.memory import (
    FORGOTTEN,
    MAX_FACT_CHARS,
    BackupStore,
    MemoryStoreError,
    fit_context,
    format_facts,
    looks_like_secret,
    search_tokens,
)


@pytest.fixture(params=[True, False], ids=["fts5", "like-fallback"])
def store(request, tmp_path):
    """Fact tests run twice: with SQLite full-text search and with the plain fallback."""
    return BackupStore(tmp_path / "memory_backup.db", use_fts=request.param)


# --- facts ---

def test_add_get_list(store):
    fact, created = store.add_fact("I prefer green tea over coffee", "preference")
    assert created and fact.id == 1 and len(fact.uid) == 32
    assert (fact.status, fact.index_state, fact.deleted_at) == ("active", "needs_sync", None)
    assert store.list_facts() == [fact]
    assert store.get_fact(1) == fact


def test_facts_persist_after_restart(tmp_path):
    db = tmp_path / "memory_backup.db"
    fact, _ = BackupStore(db).add_fact("My sister's name is Priya", "personal")
    reopened = BackupStore(db)
    assert reopened.get_fact(1).uid == fact.uid  # the stable id survives
    assert [f.content for f in reopened.keyword_search("sister")] == ["My sister's name is Priya"]


def test_duplicates_are_not_added(store):
    first, c1 = store.add_fact("I live in Chennai")
    again, c2 = store.add_fact("  i LIVE in   chennai ")
    assert c1 and not c2 and again.uid == first.uid
    assert store.count_facts() == 1


def test_update_keeps_uid_and_marks_needs_sync(store, monkeypatch):
    fact, _ = store.add_fact("I work at Acme", "work")
    store.mark_synced(fact.uid)
    monkeypatch.setattr(m, "_now", lambda: "2099-01-01T00:00:00+00:00")
    updated = store.update_fact(1, "I work at Globex")
    assert (updated.uid, updated.content, updated.index_state) == (fact.uid, "I work at Globex", "needs_sync")
    assert updated.updated_at == "2099-01-01T00:00:00+00:00"
    assert store.keyword_search("Acme") == [] and store.keyword_search("Globex") == [updated]


def test_update_cannot_duplicate(store):
    store.add_fact("Fact one")
    store.add_fact("Fact two")
    with pytest.raises(MemoryStoreError, match="already saved as memory #1"):
        store.update_fact(2, "FACT one")


def test_forget_leaves_a_scrubbed_tombstone(store):
    fact, _ = store.add_fact("Temporary lunch plan", "personal")
    old = store.forget_fact(1)
    assert old.content == "Temporary lunch plan"
    [row] = store.all_facts()
    assert (row.uid, row.status, row.content, row.index_state) == (fact.uid, "deleted", FORGOTTEN, "needs_sync")
    assert row.deleted_at is not None
    assert store.list_facts() == [] and store.keyword_search("lunch") == []
    with pytest.raises(MemoryStoreError, match="No memory with id 1"):
        store.get_fact(1)
    assert store.facts_by_uid([fact.uid]) == {}  # a forgotten uid never maps back to a fact


def test_forgotten_text_can_be_remembered_again_with_a_new_uid(store):
    first, _ = store.add_fact("I like jazz")
    store.forget_fact(first.id)
    again, created = store.add_fact("I like jazz")
    assert created and again.uid != first.uid and again.id != first.id


def test_facts_by_uid_only_returns_active(store):
    a, _ = store.add_fact("alpha fact")
    b, _ = store.add_fact("beta fact")
    store.forget_fact(b.id)
    assert set(store.facts_by_uid([a.uid, b.uid, "f" * 32])) == {a.uid}


def test_keyword_search_is_bounded_and_safe(store):
    for i in range(20):
        store.add_fact(f"python fact number {i}")
    assert len(store.keyword_search("python", 5)) == 5
    for odd in ["", "AND OR", '"', "tea*", "NEAR(a b)", "'; DROP TABLE facts; --", None, 42]:
        assert isinstance(store.keyword_search(odd), list)
    assert store.count_facts() == 20


@pytest.mark.parametrize("content", ["", "   ", "x" * (MAX_FACT_CHARS + 1), None, 7])
def test_invalid_content(store, content):
    with pytest.raises(MemoryStoreError):
        store.add_fact(content)
    assert store.count_facts() == 0


@pytest.mark.parametrize("bad_id", [0, -1, True, "1", 1.5, None])
def test_invalid_ids(store, bad_id):
    for op in (store.get_fact, store.forget_fact):
        with pytest.raises(MemoryStoreError, match="positive whole number"):
            op(bad_id)


SECRETS = [
    "My password is hunter2", "wifi passcode: 1234", "my api key is abc", "Bank PIN is 4321",
    "the OTP was 552211", "gsk_AbCdEfGhIjKlMnOpQrSt", "sk-proj-ABCDEFGHIJKLMNOPQRSTUV",
    "ghp_0123456789abcdefghijABCDEFGHIJ", "AKIAABCDEFGHIJKLMNOP", "card 4111 1111 1111 1111",
    "-----BEGIN RSA PRIVATE KEY-----", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sig",
    "d41d8cd98f00b204e9800998ecf8427e",
]


@pytest.mark.parametrize("secret", SECRETS)
def test_credentials_are_never_stored(store, secret):
    assert looks_like_secret(secret)
    with pytest.raises(MemoryStoreError, match="credential"):
        store.add_fact(secret)
    store.add_fact("harmless fact")
    with pytest.raises(MemoryStoreError, match="credential"):
        store.update_fact(1, secret)
    assert [f.content for f in store.list_facts()] == ["harmless fact"]


@pytest.mark.parametrize("fine", ["I prefer tea", "My phone is +91 98765 43210", "Passing the exam matters",
                                  "My birthday is 12 March", "I spin at the gym on Tuesdays"])
def test_ordinary_facts_pass(fine):
    assert not looks_like_secret(fine)


def test_schema_rejects_bad_rows_via_raw_sql(tmp_path):
    BackupStore(tmp_path / "b.db")
    cols = "(uid, content, content_key, category, source, created_at, updated_at, status, deleted_at)"
    bad_rows = [
        ("x" * 32, "", "k", "general", "s", "n", "n", "active", None),            # empty content
        ("y" * 32, "x", "k2", "nope", "s", "n", "n", "active", None),             # bad category
        ("short", "x", "k3", "general", "s", "n", "n", "active", None),           # uid not 32 chars
        ("z" * 32, "x", "k4", "general", "s", "n", "n", "deleted", None),         # deleted without deleted_at
        ("w" * 32, "real text", "k5", "general", "s", "n", "n", "deleted", "n"),  # tombstone keeping its text
    ]
    with sqlite3.connect(tmp_path / "b.db") as conn:
        for row in bad_rows:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(f"INSERT INTO facts {cols} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", row)


def test_damaged_file_gives_a_clear_error_and_is_left_alone(tmp_path):
    bad = tmp_path / "memory_backup.db"
    bad.write_bytes(b"not a database" * 100)
    with pytest.raises(MemoryStoreError, match="could not be opened"):
        BackupStore(bad)
    assert bad.read_bytes().startswith(b"not a database")


# --- history ---

def test_history_order_restart_and_session_filter(tmp_path):
    db = tmp_path / "memory_backup.db"
    BackupStore(db).add_exchange("old", "Ooty or Munnar?", "Both are lovely.")
    store = BackupStore(db)  # restart
    store.add_exchange("new", "q2", "a2")
    assert [t.content for t in store.recent_turns(5)] == ["Ooty or Munnar?", "Both are lovely.", "q2", "a2"]
    assert [t.content for t in store.recent_turns(5, session_id="new")] == ["q2", "a2"]


def test_history_retention_is_configurable(tmp_path):
    store = BackupStore(tmp_path / "b.db", history_retention=6)
    for i in range(10):
        store.add_exchange("s", f"q{i}", f"a{i}")
    assert store.count_turns() == 6
    assert [t.content for t in store.recent_turns(10)] == ["q7", "a7", "q8", "a8", "q9", "a9"]


def test_recent_turns_bounded_and_clear(tmp_path):
    store = BackupStore(tmp_path / "b.db")
    for i in range(5):
        store.add_exchange("s", f"q{i}", f"a{i}")
    assert len(store.recent_turns(2)) == 4 and store.recent_turns(0) == []
    assert store.clear_history() == 10 and store.count_turns() == 0


def test_long_turns_are_clipped(tmp_path):
    store = BackupStore(tmp_path / "b.db")
    store.add_exchange("s", "q", "x" * 10_000)
    assert len(store.recent_turns(1)[1].content) == m.MAX_TURN_CHARS


# --- snapshots ---

def test_copy_and_replace_round_trip(tmp_path):
    store = BackupStore(tmp_path / "live.db")
    store.add_fact("kept fact")
    store.copy_to(tmp_path / "snap.db")
    store.add_fact("added after snapshot")
    store.replace_from(tmp_path / "snap.db")
    assert [f.content for f in store.list_facts()] == ["kept fact"]
    assert store.keyword_search("kept")  # search index rebuilt after replace


def test_replace_refuses_non_backup_files(tmp_path):
    store = BackupStore(tmp_path / "live.db")
    store.add_fact("precious")
    (tmp_path / "junk.db").write_bytes(b"junk" * 50)
    with sqlite3.connect(tmp_path / "other.db") as conn:
        conn.execute("CREATE TABLE unrelated (x)")
    for bad in ("junk.db", "other.db"):
        with pytest.raises(MemoryStoreError):
            store.replace_from(tmp_path / bad)
    assert [f.content for f in store.list_facts()] == ["precious"]


def test_tombstone_uids_reforgets(store):
    fact, _ = store.add_fact("comes back from an old backup")
    assert store.tombstone_uids({fact.uid}) == 1
    assert store.list_facts() == [] and fact.uid in store.deleted_uids()


# --- context assembly ---

def turns_for(store, n):
    for i in range(n):
        store.add_exchange("s", f"question {i}", f"answer {i}")
    return store.recent_turns(n)


def test_fit_context_keeps_newest_turns_and_best_facts_within_budget(tmp_path):
    store = BackupStore(tmp_path / "b.db")
    turns = turns_for(store, 10)
    facts = [store.add_fact(f"tea fact {i}")[0] for i in range(10)]
    ctx = fit_context(turns, facts, max_chars=200)
    assert len(ctx.recent_conversation) + len(ctx.memory_context) <= 200
    assert ctx.memory_context.startswith("- #1 ")  # most relevant first
    assert ctx.recent_conversation.endswith("Assistant: answer 9")  # newest kept


def test_fit_context_zero_budget_and_empty(tmp_path):
    store = BackupStore(tmp_path / "b.db")
    ctx = fit_context(turns_for(store, 2), [store.add_fact("x fact")[0]], max_chars=0)
    assert (ctx.recent_conversation, ctx.memory_context) == ("(none)", "(none)")
    assert format_facts([]) == "(none)"


def test_search_tokens():
    assert search_tokens("What do you remember about my TEA and tea habits?") == ["tea", "habits"]
