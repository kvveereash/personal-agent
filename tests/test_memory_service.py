"""MemoryService: coordinated writes, honest partial-failure reporting, reindex,
forgetting without resurrection, backup/restore. REAL SQLite; the semantic index
is the in-memory FakeIndex (MOCKED) except in the last test, which uses the REAL
CrewAI Memory + LanceDB with a fake embedder. No model, no network."""

import pytest
from memfakes import ExplodingLLM, FakeIndex, hash_embedder

from personal_agent.memory import BackupStore, MemoryStoreError
from personal_agent.memory_service import MemoryService
from personal_agent.semantic import SemanticIndex


def make(tmp_path, index=None, **kw):
    index = index if index is not None else FakeIndex(**kw)
    backup = BackupStore(tmp_path / "memory_backup.db")
    return MemoryService(backup, index, tmp_path / "backups"), backup, index


def states(backup):
    return {f.id: (f.status, f.index_state) for f in backup.all_facts()}


# --- coordinated writes ---

def test_remember_writes_both_and_says_so(tmp_path):
    svc, backup, index = make(tmp_path)
    out = svc.remember("I prefer green tea", "preference")
    assert out.message == "Remembered #1 [preference] I prefer green tea. Saved to the local backup and the semantic index."
    assert (out.backup_ok, out.index_ok) == (True, True)
    assert index.records == {out.fact.uid: ("I prefer green tea", "preference")}
    assert states(backup) == {1: ("active", "synced")}


def test_index_failure_keeps_backup_and_never_claims_both(tmp_path):
    svc, backup, index = make(tmp_path, fail={"upsert"})
    out = svc.remember("I prefer green tea", "preference")
    assert (out.backup_ok, out.index_ok) == (True, False)
    assert "Saved to the local backup, but the semantic index was NOT updated" in out.message
    assert "memory reindex" in out.message
    assert "semantic index." not in out.message.split("NOT")[0]  # no claim of success before the failure note
    assert states(backup) == {1: ("active", "needs_sync")}
    assert index.records == {}


def test_index_unavailable_says_backup_only(tmp_path):
    svc, backup, _ = make(tmp_path, reason="Embedding model 'mxbai-embed-large' is not installed. "
                                          "Install it with: ollama pull mxbai-embed-large")
    out = svc.remember("I prefer tea")
    assert out.index_ok is None
    assert "local backup only; semantic search is off" in out.message
    assert "ollama pull mxbai-embed-large" in out.message
    assert states(backup) == {1: ("active", "needs_sync")}


def test_backup_errors_stop_before_the_index(tmp_path):
    svc, backup, index = make(tmp_path)
    for bad in ("", "my password is hunter2", "x" * 600):
        out = svc.remember(bad)
        assert out.message.startswith("Error:") and not out.backup_ok
    assert index.calls == [] and backup.count_facts() == 0


def test_duplicate_is_not_indexed_twice(tmp_path):
    svc, _, index = make(tmp_path)
    svc.remember("I like jazz")
    out = svc.remember("i like JAZZ!")
    assert out.message == "Already remembered as #1 [general] I like jazz"
    assert [c for c in index.calls if c[0] == "upsert"] == [("upsert", out.fact.uid)]


def test_duplicate_of_an_unsynced_fact_retries_indexing(tmp_path):
    svc, backup, index = make(tmp_path, fail={"upsert"})
    svc.remember("I like jazz")
    index.fail.clear()
    out = svc.remember("I like jazz")
    assert out.index_ok is True and states(backup) == {1: ("active", "synced")}


def test_update_writes_both(tmp_path):
    svc, backup, index = make(tmp_path)
    fact = svc.remember("I work at Acme", "work").fact
    out = svc.update(1, "I work at Globex")
    assert out.message.startswith("Updated memory #1 [work] I work at Globex. Saved to the local backup and")
    assert index.records[fact.uid] == ("I work at Globex", "work")
    assert states(backup) == {1: ("active", "synced")}


def test_update_index_failure_reported(tmp_path):
    svc, backup, index = make(tmp_path)
    svc.remember("I work at Acme", "work")
    index.fail.add("upsert")
    out = svc.update(1, "I work at Globex")
    assert out.index_ok is False and "NOT updated" in out.message
    assert backup.get_fact(1).content == "I work at Globex" and states(backup) == {1: ("active", "needs_sync")}


# --- forgetting never resurrects ---

def test_forget_removes_from_both(tmp_path):
    svc, backup, index = make(tmp_path)
    fact = svc.remember("Temporary plan").fact
    out = svc.forget(1)
    assert out.message == "Forgot memory #1. Removed from the local backup and the semantic index."
    assert index.records == {} and states(backup) == {1: ("deleted", "synced")}


def test_stale_index_copy_is_never_shown_after_forget(tmp_path):
    svc, backup, index = make(tmp_path)
    fact = svc.remember("My old address is 12 Lake Road").fact
    index.fail.add("remove")
    out = svc.forget(1)
    assert out.index_ok is False and "will never be shown again" in out.message
    assert fact.uid in index.records  # the stale copy is still in the index...
    assert svc.search("old address Lake Road") == []  # ...but search filters it out
    index.fail.clear()
    assert svc.reindex().index_ok is True
    assert index.records == {} and states(backup) == {1: ("deleted", "synced")}


def test_reindex_never_restores_forgotten_facts(tmp_path):
    svc, _, index = make(tmp_path)
    svc.remember("keep me")
    svc.remember("forget me")
    svc.forget(2)
    index.records["stale"] = ("forget me", "general")  # pretend an old copy lingers
    svc.reindex()
    assert sorted(c for c, _ in index.records.values()) == ["keep me"]


# --- recovery after partial failure ---

def test_reindex_recovers_and_is_idempotent(tmp_path):
    svc, backup, index = make(tmp_path, fail={"upsert"})
    for text in ("fact one", "fact two", "fact three"):
        svc.remember(text)
    assert all(s == ("active", "needs_sync") for s in states(backup).values())
    index.fail.clear()
    for _ in range(3):  # running it again changes nothing
        out = svc.reindex()
        assert out.message == "Reindexed 3 memories from the local backup. Forgotten memories were not restored."
        assert len(index.records) == 3
    assert all(s == ("active", "synced") for s in states(backup).values())


def test_reindex_partial_failure_keeps_failed_ones_pending(tmp_path):
    svc, backup, index = make(tmp_path)
    a = svc.remember("fact a").fact
    b = svc.remember("fact b").fact
    backup.mark_all_needs_sync()
    index.fail_uids.add(b.uid)
    out = svc.reindex()
    assert "Reindexed 1 of 2" in out.message and out.index_ok is False
    assert backup.get_fact(a.id).index_state == "synced" and backup.get_fact(b.id).index_state == "needs_sync"


def test_reindex_reports_unavailable_model(tmp_path):
    svc, _, index = make(tmp_path, reason="Embedding model 'mxbai-embed-large' is not installed. "
                                          "Install it with: ollama pull mxbai-embed-large")
    assert svc.reindex().message.startswith("Cannot reindex: Embedding model")
    assert index.calls == []


# --- search ---

def test_search_prefers_semantic_and_fills_with_keywords(tmp_path):
    svc, backup, index = make(tmp_path)
    svc.remember("I prefer green tea over coffee", "preference")
    index.fail.add("upsert")
    svc.remember("Tea time is at 4pm")  # backup only (not indexed)
    found = svc.search("tea")
    assert [f.content for f in found] == ["I prefer green tea over coffee", "Tea time is at 4pm"]


def test_search_falls_back_to_keywords_when_index_breaks(tmp_path):
    svc, _, index = make(tmp_path)
    svc.remember("I prefer green tea")
    index.fail.add("search")
    assert [f.content for f in svc.search("green tea")] == ["I prefer green tea"]
    assert "simulated search failure" in svc.index_reason()


def test_search_is_bounded(tmp_path):
    svc, _, _ = make(tmp_path)
    for i in range(12):
        svc.remember(f"tea fact {i}")
    assert len(svc.search("tea fact", 5)) == 5 and svc.search("tea", 0) == []


# --- backup and restore ---

def test_backup_and_restore_round_trip(tmp_path):
    svc, backup, index = make(tmp_path)
    svc.remember("fact before backup")
    name = svc.create_backup().message.removeprefix("Backup saved: ")
    svc.remember("fact after backup")
    out = svc.restore(name)
    assert out.message.startswith(f"Restored {name} (previous state saved as memory_backup-")
    assert [f.content for f in backup.list_facts()] == ["fact before backup"]
    assert sorted(c for c, _ in index.records.values()) == ["fact before backup"]  # index rebuilt
    assert len(svc.list_backups()) == 2  # the chosen one + the automatic safety copy


def test_restore_keeps_facts_forgotten_since_the_backup(tmp_path):
    svc, backup, index = make(tmp_path)
    svc.remember("I live in Chennai")
    svc.remember("I like jazz")
    name = svc.create_backup().message.removeprefix("Backup saved: ")
    svc.forget(1)  # forgotten AFTER the backup was taken
    out = svc.restore(name)
    assert "1 memories forgotten since that backup stay forgotten" in out.message
    assert [f.content for f in backup.list_facts()] == ["I like jazz"]
    assert svc.search("Chennai") == []
    assert [c for c, _ in index.records.values()] == ["I like jazz"]


@pytest.mark.parametrize("name", ["../memory_backup.db", "..\\x.db", "C:\\Windows\\win.ini",
                                  "memory_backup.db", "memory_backup-2026.db", "notes.md", ""])
def test_restore_only_accepts_backup_names_from_the_folder(tmp_path, name):
    svc, backup, _ = make(tmp_path)
    svc.remember("precious")
    out = svc.restore(name)
    assert out.message.startswith("Error:") and [f.content for f in backup.list_facts()] == ["precious"]


def test_restore_of_missing_or_corrupt_backup_changes_nothing(tmp_path):
    svc, backup, _ = make(tmp_path)
    svc.remember("precious")
    assert svc.restore("memory_backup-20990101-000000.db").message == "Error: No backup named memory_backup-20990101-000000.db."
    (tmp_path / "backups").mkdir(exist_ok=True)
    (tmp_path / "backups" / "memory_backup-20990101-000001.db").write_bytes(b"junk" * 40)
    out = svc.restore("memory_backup-20990101-000001.db")
    assert "Nothing was changed" in out.message
    assert [f.content for f in backup.list_facts()] == ["precious"]


def test_backups_live_in_the_workspace_backups_folder(tmp_path):
    svc, _, _ = make(tmp_path)
    name = svc.create_backup().message.removeprefix("Backup saved: ")
    assert (tmp_path / "backups" / name).is_file()
    assert svc.backup_path(name).parent == (tmp_path / "backups").resolve()


# --- status, history, close ---

def test_status_reports_both_stores(tmp_path):
    svc, _, index = make(tmp_path)
    svc.remember("a fact")
    index.fail.add("upsert")
    svc.remember("another fact")
    text = svc.status()
    assert "2 active memories" in text and "1 change(s) not yet in the semantic index" in text
    assert "Semantic: ON" in text and "1 indexed" in text


def test_status_when_disabled(tmp_path):
    svc = MemoryService(BackupStore(tmp_path / "b.db"), None, tmp_path / "backups", disabled_reason='engine = "sqlite"')
    assert 'Semantic: OFF - engine = "sqlite"' in svc.status()
    assert svc.remember("x fact").index_ok is None


def test_close_closes_the_index(tmp_path):
    svc, _, index = make(tmp_path)
    svc.close()
    assert index.closed


def test_store_errors_surface_cleanly(tmp_path):
    svc, _, _ = make(tmp_path)
    assert svc.update(9, "x").message == "Error: No memory with id 9."
    assert svc.forget(9).message == "Error: No memory with id 9."
    with pytest.raises(MemoryStoreError):
        svc.get(9)


# --- end to end with the REAL CrewAI index (fake embedder, no LLM) ---

def test_real_index_survives_restart_through_the_service(tmp_path):
    def service():
        index = SemanticIndex(tmp_path, base_url="http://localhost:11434", embedding_model="fake",
                              llm_factory=ExplodingLLM, embedder=hash_embedder, check_model=False)
        return MemoryService(BackupStore(tmp_path / "memory_backup.db"), index, tmp_path / "backups")

    ExplodingLLM.calls.clear()
    first = service()
    assert first.remember("My dentist appointment is on Monday", "personal").index_ok is True
    first.remember("I prefer green tea over coffee", "preference")
    first.close()

    second = service()  # application restart: same files, new objects
    try:
        assert [f.content for f in second.search("when is my dentist appointment", 1)] == [
            "My dentist appointment is on Monday"]
        assert second.index.count() == 2
        second.forget(1)
        assert second.index.count() == 1 and second.search("dentist") == []
    finally:
        second.close()
    assert ExplodingLLM.calls == []
