"""One place that writes user-approved facts to both copies, and says honestly what happened.

Order of every write: SQLite backup first (the recovery source), then the CrewAI
semantic index. If the index step fails, the backup is kept, the fact is marked
needs_sync, and the message says the index was NOT updated. `reindex()` rebuilds
the index from the backup's active facts only, so forgotten facts never return.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from personal_agent.memory import BackupStore, Fact, MemoryStoreError, Turn, search_tokens
from personal_agent.semantic import SemanticIndex, SemanticUnavailable

BACKUP_NAME = re.compile(r"memory_backup-\d{8}-\d{6}(?:-\d{1,3})?\.db")
MAX_REASON_CHARS = 200


def _reason(exc: BaseException) -> str:
    text = str(exc) if isinstance(exc, (SemanticUnavailable, MemoryStoreError)) else f"{type(exc).__name__}: {exc}"
    return text[:MAX_REASON_CHARS]


@dataclass(frozen=True)
class Outcome:
    message: str
    fact: Fact | None = None
    backup_ok: bool = False
    index_ok: bool | None = None  # None: the semantic index is switched off or was not attempted


class MemoryService:
    def __init__(self, backup: BackupStore, index: SemanticIndex | None, backups_dir: Path, disabled_reason: str | None = None):
        self.backup = backup
        self.index = index
        self.backups_dir = Path(backups_dir)
        # Why semantic search is off (config, missing model, ...). Checked once per session.
        self._index_reason: str | None = (disabled_reason or "semantic memory is disabled") if index is None else None
        self._checked = index is None

    # --- semantic availability ---

    def index_reason(self) -> str | None:
        if not self._checked:
            self._checked = True
            self._index_reason = self.index.unavailable_reason()
        return self._index_reason

    def _index_call(self, fn, *args):
        """Run an index operation. Returns (ok, reason). ok is None when the index is unavailable."""
        reason = self.index_reason()
        if reason:
            return None, reason
        try:
            fn(*args)
            return True, None
        except Exception as exc:  # any CrewAI/LanceDB/embedding failure: keep the backup, report it
            return False, _reason(exc)

    @staticmethod
    def _index_note(ok: bool | None, reason: str | None) -> str:
        if ok:
            return "Saved to the local backup and the semantic index."
        if ok is None:
            return f"Saved to the local backup only; semantic search is off ({reason})."
        return (f"Saved to the local backup, but the semantic index was NOT updated ({reason}). "
                "Run 'memory reindex' to recover.")

    # --- user-approved facts ---

    def remember(self, content: str, category: str = "general", source: str = "user request") -> Outcome:
        try:
            fact, created = self.backup.add_fact(content, category, source)
        except MemoryStoreError as exc:
            return Outcome(f"Error: {exc}")
        if not created and fact.index_state == "synced":
            return Outcome(f"Already remembered as {fact.line()}", fact, backup_ok=True, index_ok=True)
        ok, reason = self._index_call(self.index.upsert if self.index else None, fact.uid, fact.content, fact.category)
        if ok:
            self.backup.mark_synced(fact.uid)
        prefix = f"Remembered {fact.line()}" if created else f"Already remembered as {fact.line()}"
        return Outcome(f"{prefix}. {self._index_note(ok, reason)}", fact, backup_ok=True, index_ok=ok)

    def update(self, memory_id: int, content: str) -> Outcome:
        try:
            fact = self.backup.update_fact(memory_id, content)
        except MemoryStoreError as exc:
            return Outcome(f"Error: {exc}")
        ok, reason = self._index_call(self.index.upsert if self.index else None, fact.uid, fact.content, fact.category)
        if ok:
            self.backup.mark_synced(fact.uid)
        return Outcome(f"Updated memory {fact.line()}. {self._index_note(ok, reason)}", fact, backup_ok=True, index_ok=ok)

    def forget(self, memory_id: int) -> Outcome:
        try:
            fact = self.backup.forget_fact(memory_id)
        except MemoryStoreError as exc:
            return Outcome(f"Error: {exc}")
        ok, reason = self._index_call(self.index.remove if self.index else None, fact.uid)
        if ok:
            self.backup.mark_synced(fact.uid)
            note = "Removed from the local backup and the semantic index."
        elif ok is None:
            note = "Removed from the local backup; semantic search is off."
        else:
            note = (f"Removed from the local backup; the semantic index still needs cleaning ({reason}). "
                    "It will never be shown again, and 'memory reindex' removes it.")
        return Outcome(f"Forgot memory #{fact.id}. {note}", fact, backup_ok=True, index_ok=ok)

    def get(self, memory_id: int) -> Fact:
        return self.backup.get_fact(memory_id)

    def list(self, category: str | None = None, limit: int = 50) -> list[Fact]:
        return self.backup.list_facts(category, limit)

    def _nothing_to_find(self) -> bool:
        """True when the backup holds no active fact. Both searches only ever return active backup facts
        (semantic hits are filtered through facts_by_uid, the keyword search reads the backup), so the
        result could only be empty: skip the embedding call, ~0.1 s warm and 1.37 s when Windows had
        paged the embedding model out (2026-10-28)."""
        return self.backup.count_facts() == 0

    def search(self, query: str, limit: int = 5) -> list[Fact]:
        """Semantic matches first (only facts still active in the backup), then keyword
        matches to fill the remaining slots (covers facts not yet indexed)."""
        limit = max(0, min(int(limit), 50))
        if limit == 0 or not isinstance(query, str) or not query.strip() or self._nothing_to_find():
            return []
        found: list[Fact] = []
        if self.index is not None and not self.index_reason():
            try:
                hits = self.index.search(query, limit * 2)
                active = self.backup.facts_by_uid([h.uid for h in hits])
                found = [active[h.uid] for h in hits if h.uid in active][:limit]  # stale copies dropped here
            except Exception as exc:
                self._index_reason = _reason(exc)  # fall back to keywords for the rest of the session
        for fact in self.backup.keyword_search(query, limit):
            if len(found) >= limit:
                break
            if fact.uid not in {f.uid for f in found}:
                found.append(fact)
        return found

    def grounded_facts(self, query: str, limit: int = 3) -> list[Fact]:
        """Facts strong enough to answer a question from directly (stricter than search()).

        With semantic search on: only active facts the index scored at or above
        min_relevance, never the keyword fill (one shared word like "like" is not
        evidence). With it off: keyword matches sharing at least two meaningful words.
        """
        limit = max(0, min(int(limit), 10))
        if limit == 0 or not isinstance(query, str) or not query.strip() or self._nothing_to_find():
            return []
        if self.index is not None and not self.index_reason():
            try:
                hits = self.index.search(query, limit * 2)
                active = self.backup.facts_by_uid([h.uid for h in hits])
                return [active[h.uid] for h in hits if h.uid in active][:limit]
            except Exception as exc:
                self._index_reason = _reason(exc)
        wanted = set(search_tokens(query))
        return [f for f in self.backup.keyword_search(query, limit)
                if len(wanted & set(search_tokens(f.content))) >= 2][:limit]

    # --- recovery ---

    def reindex(self) -> Outcome:
        """Rebuild the semantic index from the backup's active facts. Idempotent."""
        if self.index is None:
            return Outcome(f"Semantic search is off ({self._index_reason}); nothing to reindex.")
        self._checked = False  # the model may have been installed since the session started
        reason = self.index_reason()
        if reason:
            return Outcome(f"Cannot reindex: {reason}")
        facts = self.backup.all_facts()
        active = [(f.uid, f.content, f.category) for f in facts if f.status == "active"]
        try:
            saved, failed = self.index.rebuild(active, on_saved=self.backup.mark_synced)
        except Exception as exc:
            return Outcome(f"Reindex failed: {_reason(exc)}. The backup is unchanged.")
        for f in facts:  # tombstones are absent from a fresh index
            if f.status == "deleted":
                self.backup.mark_synced(f.uid)
        if failed:
            return Outcome(f"Reindexed {saved} of {len(active)} memories; {len(failed)} failed and stay marked "
                           "for the next 'memory reindex'.", backup_ok=True, index_ok=False)
        return Outcome(f"Reindexed {saved} memories from the local backup. Forgotten memories were not restored.",
                       backup_ok=True, index_ok=True)

    def _snapshot(self) -> str:
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"memory_backup-{stamp}.db"
        n = 1
        while (self.backups_dir / name).exists() and n < 1000:
            name = f"memory_backup-{stamp}-{n}.db"
            n += 1
        self.backup.copy_to(self.backups_dir / name)
        return name

    def create_backup(self) -> Outcome:
        return Outcome(f"Backup saved: {self._snapshot()}", backup_ok=True)

    def list_backups(self) -> list[str]:
        if not self.backups_dir.is_dir():
            return []
        return sorted(p.name for p in self.backups_dir.iterdir() if p.is_file() and BACKUP_NAME.fullmatch(p.name))

    def backup_path(self, name: str) -> Path:
        """Only a bare backup file name inside the backups folder is accepted."""
        name = (name or "").strip()
        if not BACKUP_NAME.fullmatch(name):
            raise MemoryStoreError("Give a backup name from 'memory backups', e.g. memory_backup-20261022-101500.db.")
        path = (self.backups_dir / name).resolve()
        if path.parent != self.backups_dir.resolve() or not path.is_file():
            raise MemoryStoreError(f"No backup named {name}.")
        return path

    def restore(self, name: str) -> Outcome:
        """Replace the live backup with a saved one. Facts forgotten since then stay forgotten,
        a safety backup of the current state is taken first, and the index is rebuilt."""
        try:
            source = self.backup_path(name)
        except MemoryStoreError as exc:
            return Outcome(f"Error: {exc}")
        safety = self._snapshot()
        still_forgotten = self.backup.deleted_uids()
        try:
            self.backup.replace_from(source)
        except MemoryStoreError as exc:
            return Outcome(f"Error: {exc} Nothing was changed.")
        reforgotten = self.backup.tombstone_uids(still_forgotten)
        self.backup.mark_all_needs_sync()
        index = self.reindex()
        note = f" {reforgotten} memories forgotten since that backup stay forgotten." if reforgotten else ""
        return Outcome(f"Restored {name} (previous state saved as {safety}).{note} {index.message}",
                       backup_ok=True, index_ok=index.index_ok)

    def status(self) -> str:
        facts = self.backup.all_facts()
        active = sum(f.status == "active" for f in facts)
        pending = sum(f.index_state == "needs_sync" for f in facts)
        lines = [
            f"Backup:   {self.backup.db_path} ({active} active memories, {len(facts) - active} forgotten, "
            f"{self.backup.count_turns()} history turns)",
            f"Pending:  {pending} change(s) not yet in the semantic index"
            + (" - run 'memory reindex'" if pending else ""),
        ]
        reason = self.index_reason() if self.index is not None else self._index_reason
        if reason:
            lines.append(f"Semantic: OFF - {reason}. Keyword search on the backup is used instead.")
        else:
            try:
                count = self.index.count()
                lines.append(f"Semantic: ON - CrewAI Memory at {self.index.path}, {count} indexed, "
                             f"embeddings: {self.index.embedding_model} (local Ollama)")
            except Exception as exc:
                lines.append(f"Semantic: ERROR - {_reason(exc)}")
        backups = self.list_backups()
        lines.append(f"Backups:  {len(backups)} in {self.backups_dir}" + (f" (latest {backups[-1]})" if backups else ""))
        return "\n".join(lines)

    # --- conversation history (SQLite only) ---

    def add_exchange(self, session_id: str, user: str, assistant: str) -> None:
        self.backup.add_exchange(session_id, user, assistant)

    def recent_turns(self, exchanges: int, session_id: str | None = None) -> list[Turn]:
        return self.backup.recent_turns(exchanges, session_id)

    def count_turns(self) -> int:
        return self.backup.count_turns()

    def clear_history(self) -> int:
        return self.backup.clear_history()

    def close(self) -> None:
        if self.index is not None:
            self.index.close()
