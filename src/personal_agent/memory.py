"""SQLite memory backup: the recovery source for user-approved facts, plus recent history.

One file, workspace/memory_backup.db. CrewAI Memory (semantic.py) is a search
index built from it; this file is what survives and what restores rebuild from.
No AI is involved here, and nothing in this module imports CrewAI.

Facts have a stable `uid` that is also stored in CrewAI's record metadata, a
status ('active' or 'deleted') and an index state ('synced' or 'needs_sync').
Forgetting keeps a tombstone (uid, status, timestamps) but scrubs the text, so
a forgotten fact can never be re-indexed or brought back by a restore.
"""

from __future__ import annotations

import re
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

CATEGORIES = ("general", "preference", "personal", "work", "project")
MAX_FACT_CHARS = 500
MAX_FACTS_STORED = 1000
MAX_TURN_CHARS = 4000  # stored; the prompt uses a shorter excerpt
PROMPT_TURN_CHARS = 600
MAX_QUERY_TOKENS = 12
SQLITE_TIMEOUT_S = 5
FORGOTTEN = "[forgotten]"
NONE = "(none)"

STOPWORDS = frozenset(
    "the and for are but not you your yours with this that what which who whom whose when where why how "
    "about from into onto over under have has had was were will would could should can may might must "
    "does did doing done its it's i'm i've me my mine our ours they them their there here then than "
    "also just very much more most some any all each every one two of to in on at by is be an or as "
    "do so if no yes please tell show give know remember recall again thing things".split()
)

# Words or value shapes that suggest a credential. Permanent memory refuses them.
_SECRET_WORDS = re.compile(
    r"\b(passwords?|passwd|passcodes?|passphrases?|pwd|api[\s_-]?keys?|secrets?|tokens?|otp|"
    r"one[\s-]?time (?:code|password)|pin(?: code| number)?|cvv|cvc|ssn|social security|"
    r"credit card|card number|bank account|routing number|private key|seed phrase|recovery phrase)\b",
    re.IGNORECASE,
)
_SECRET_VALUES = [
    re.compile(p)
    for p in (
        r"\bgsk_[A-Za-z0-9]{10,}",
        r"\bsk-[A-Za-z0-9_-]{16,}",
        r"\bgh[pousr]_[A-Za-z0-9]{20,}",
        r"\bgithub_pat_\w{20,}",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.",
        r"\b(?:\d[ -]?){13,19}\b",  # card-number-like digit runs
        r"\b[A-Fa-f0-9]{32,}\b",
        r"[A-Za-z0-9+/_-]{40,}={0,2}",
    )
]


class MemoryStoreError(ValueError):
    """Invalid input, a missing item, or an unreadable database; safe to show the user."""


def looks_like_secret(text: str) -> bool:
    return bool(_SECRET_WORDS.search(text) or any(p.search(text) for p in _SECRET_VALUES))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalise(text: str) -> str:
    return " ".join(text.split())


def content_key(text: str) -> str:
    """What counts as 'the same fact': case, spacing and punctuation do not matter,
    so "I like tea." and "i like TEA!" are one fact (and never two near-identical
    records that could trigger CrewAI's LLM consolidation)."""
    words = re.findall(r"\w+", text.lower())
    return " ".join(words) if words else normalise(text).lower()


def search_tokens(text: str) -> list[str]:
    """Plain lowercase words worth matching on, without stopwords or duplicates."""
    seen: list[str] = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) >= 3 and word not in STOPWORDS and word not in seen:
            seen.append(word)
    return seen[:MAX_QUERY_TOKENS]


def fts5_available() -> bool:
    try:
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        return True
    except sqlite3.OperationalError:
        return False


@dataclass(frozen=True)
class Fact:
    id: int  # what the user sees: #3
    uid: str  # stable id shared with CrewAI Memory
    content: str
    category: str
    source: str
    status: str  # 'active' or 'deleted'
    index_state: str  # 'synced' or 'needs_sync'
    created_at: str
    updated_at: str
    deleted_at: str | None

    def line(self) -> str:
        return f"#{self.id} [{self.category}] {self.content}"


@dataclass(frozen=True)
class Turn:
    id: int
    session_id: str
    role: str
    content: str
    created_at: str


def validate_fact(content: object) -> str:
    if not isinstance(content, str):
        raise MemoryStoreError("The memory must be text.")
    content = normalise(content)
    if not content:
        raise MemoryStoreError("The memory is empty.")
    if len(content) > MAX_FACT_CHARS:
        raise MemoryStoreError(f"The memory is too long ({len(content)} characters, limit {MAX_FACT_CHARS}).")
    if looks_like_secret(content):
        raise MemoryStoreError(
            "Not saved: this looks like a password, key, card number or other credential. "
            "Credentials are never stored in memory."
        )
    return content


def validate_category(category: object) -> str:
    if category not in CATEGORIES:
        raise MemoryStoreError(f"Category must be one of: {', '.join(CATEGORIES)}.")
    return category


def validate_memory_id(memory_id: object) -> int:
    if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id < 1:
        raise MemoryStoreError("The memory id must be a positive whole number.")
    return memory_id


_CATS = ", ".join(f"'{c}'" for c in CATEGORIES)
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS facts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    uid         TEXT NOT NULL UNIQUE CHECK (length(uid) = 32),
    content     TEXT NOT NULL CHECK (length(content) BETWEEN 1 AND {MAX_FACT_CHARS}),
    content_key TEXT NOT NULL CHECK (length(content_key) BETWEEN 1 AND {MAX_FACT_CHARS}),
    category    TEXT NOT NULL DEFAULT 'general' CHECK (category IN ({_CATS})),
    source      TEXT NOT NULL CHECK (length(source) BETWEEN 1 AND 200),
    status      TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deleted')),
    index_state TEXT NOT NULL DEFAULT 'needs_sync' CHECK (index_state IN ('synced', 'needs_sync')),
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    deleted_at  TEXT,
    CHECK ((status = 'deleted') = (deleted_at IS NOT NULL)),
    CHECK (status = 'active' OR content = '{FORGOTTEN}')
);
-- One active copy of each fact; forgotten tombstones do not block saving it again.
CREATE UNIQUE INDEX IF NOT EXISTS facts_one_active_copy ON facts (content_key) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS turns (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL CHECK (length(session_id) BETWEEN 1 AND 64),
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL CHECK (length(content) BETWEEN 1 AND {MAX_TURN_CHARS}),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_by_session ON turns (session_id, id);
"""

FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    content, category, content='facts', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, content, category) VALUES (new.id, new.content, new.category);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content, category) VALUES ('delete', old.id, old.content, old.category);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content, category) VALUES ('delete', old.id, old.content, old.category);
    INSERT INTO facts_fts(rowid, content, category) VALUES (new.id, new.content, new.category);
END;
"""


class BackupStore:
    """Facts and conversation turns in one SQLite file. A fresh connection per operation."""

    def __init__(self, db_path: Path, history_retention: int = 200, use_fts: bool | None = None):
        self.db_path = Path(db_path)
        self.history_retention = max(2, int(history_retention))
        self.use_fts = fts5_available() if use_fts is None else use_fts
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with closing(self._connect()) as conn, conn:
                conn.executescript(SCHEMA + (FTS_SCHEMA if self.use_fts else ""))
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(
                f"{self.db_path.name} could not be opened ({exc}). If it is damaged, restore a backup "
                "with 'memory restore', or move the file out of the workspace folder to start fresh."
            ) from exc

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=SQLITE_TIMEOUT_S)
        conn.row_factory = sqlite3.Row
        return conn

    def _run(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with closing(self._connect()) as conn, conn:
            return conn.execute(sql, params).fetchall()

    @staticmethod
    def _fact(row: sqlite3.Row) -> Fact:
        return Fact(row["id"], row["uid"], row["content"], row["category"], row["source"], row["status"],
                    row["index_state"], row["created_at"], row["updated_at"], row["deleted_at"])

    # --- facts ---

    def add_fact(self, content: str, category: str = "general", source: str = "user request") -> tuple[Fact, bool]:
        """Save an active fact (index_state needs_sync). Returns (fact, created); duplicates are not added."""
        content, category = validate_fact(content), validate_category(category)
        key = content_key(content)
        existing = self._run("SELECT * FROM facts WHERE content_key = ? AND status = 'active'", (key,))
        if existing:
            return self._fact(existing[0]), False
        if self.count_facts() >= MAX_FACTS_STORED:
            raise MemoryStoreError(f"Memory is full ({MAX_FACTS_STORED} facts). Forget some first.")
        now = _now()
        rows = self._run(
            "INSERT INTO facts (uid, content, content_key, category, source, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING *",
            (uuid.uuid4().hex, content, key, category, (source or "user request")[:200], now, now),
        )
        return self._fact(rows[0]), True

    def get_fact(self, memory_id: int, include_deleted: bool = False) -> Fact:
        memory_id = validate_memory_id(memory_id)
        rows = self._run("SELECT * FROM facts WHERE id = ?", (memory_id,))
        if not rows or (rows[0]["status"] != "active" and not include_deleted):
            raise MemoryStoreError(f"No memory with id {memory_id}.")
        return self._fact(rows[0])

    def facts_by_uid(self, uids: list[str]) -> dict[str, Fact]:
        """Active facts for these uids; forgotten or unknown uids are simply absent."""
        if not uids:
            return {}
        marks = ", ".join("?" for _ in uids)
        rows = self._run(f"SELECT * FROM facts WHERE status = 'active' AND uid IN ({marks})", tuple(uids))
        return {r["uid"]: self._fact(r) for r in rows}

    def list_facts(self, category: str | None = None, limit: int = 50) -> list[Fact]:
        limit = max(1, min(int(limit), MAX_FACTS_STORED))
        if category is None:
            rows = self._run("SELECT * FROM facts WHERE status = 'active' ORDER BY id LIMIT ?", (limit,))
        else:
            rows = self._run("SELECT * FROM facts WHERE status = 'active' AND category = ? ORDER BY id LIMIT ?",
                             (validate_category(category), limit))
        return [self._fact(r) for r in rows]

    def all_facts(self) -> list[Fact]:
        """Every row including tombstones (for reindexing and status)."""
        return [self._fact(r) for r in self._run("SELECT * FROM facts ORDER BY id")]

    def count_facts(self) -> int:
        return self._run("SELECT count(*) AS n FROM facts WHERE status = 'active'")[0]["n"]

    def update_fact(self, memory_id: int, content: str) -> Fact:
        fact = self.get_fact(memory_id)
        content = validate_fact(content)
        key = content_key(content)
        clash = self._run("SELECT id FROM facts WHERE content_key = ? AND status = 'active' AND id != ?", (key, fact.id))
        if clash:
            raise MemoryStoreError(f"That is already saved as memory #{clash[0]['id']}.")
        rows = self._run(
            "UPDATE facts SET content = ?, content_key = ?, updated_at = ?, index_state = 'needs_sync' "
            "WHERE id = ? RETURNING *",
            (content, key, _now(), fact.id),
        )
        return self._fact(rows[0])

    def forget_fact(self, memory_id: int) -> Fact:
        """Tombstone the fact: text scrubbed, status deleted, index needs_sync until removed from CrewAI.
        Callers acting for a user must confirm first (see tools.py). Returns the fact as it was."""
        fact = self.get_fact(memory_id)
        now = _now()
        self._run(
            "UPDATE facts SET status = 'deleted', content = ?, content_key = uid, deleted_at = ?, updated_at = ?, "
            "index_state = 'needs_sync' WHERE id = ?",
            (FORGOTTEN, now, now, fact.id),
        )
        return fact

    def mark_synced(self, uid: str) -> None:
        self._run("UPDATE facts SET index_state = 'synced' WHERE uid = ?", (uid,))

    def mark_all_needs_sync(self) -> None:
        self._run("UPDATE facts SET index_state = 'needs_sync'")

    def keyword_search(self, query: str, limit: int = 5) -> list[Fact]:
        """Deterministic keyword match over active facts (FTS5, or LIKE if FTS5 is missing)."""
        limit = max(0, min(int(limit), 50))
        tokens = search_tokens(query if isinstance(query, str) else "")
        if not tokens or limit == 0:
            return []
        if self.use_fts:
            # Tokens are plain [a-z0-9] words, quoted, so FTS query syntax cannot be injected.
            match = " OR ".join(f'"{t}"' for t in tokens)
            rows = self._run(
                "SELECT facts.* FROM facts_fts JOIN facts ON facts.id = facts_fts.rowid "
                "WHERE facts_fts MATCH ? AND facts.status = 'active' ORDER BY bm25(facts_fts), facts.id LIMIT ?",
                (match, limit),
            )
            return [self._fact(r) for r in rows]
        clause = " OR ".join("content_key LIKE ?" for _ in tokens)
        rows = self._run(f"SELECT * FROM facts WHERE status = 'active' AND ({clause})", tuple(f"%{t}%" for t in tokens))
        facts = [self._fact(r) for r in rows]
        facts.sort(key=lambda f: (-sum(t in f.content.lower() for t in tokens), -f.id))
        return facts[:limit]

    # --- conversation history ---

    def add_exchange(self, session_id: str, user: str, assistant: str) -> None:
        user, assistant = _clip(user, MAX_TURN_CHARS), _clip(assistant, MAX_TURN_CHARS)
        if not session_id or not user or not assistant:
            raise MemoryStoreError("An exchange needs a session, a request and an answer.")
        now = _now()
        with closing(self._connect()) as conn, conn:  # both rows or neither
            conn.executemany(
                "INSERT INTO turns (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                [(session_id, "user", user, now), (session_id, "assistant", assistant, now)],
            )
            conn.execute(
                "DELETE FROM turns WHERE id NOT IN (SELECT id FROM turns ORDER BY id DESC LIMIT ?)",
                (self.history_retention,),
            )

    def recent_turns(self, exchanges: int, session_id: str | None = None) -> list[Turn]:
        """The last `exchanges` user+assistant pairs, oldest first. session_id limits to one chat session."""
        limit = max(0, int(exchanges)) * 2
        if limit == 0:
            return []
        if session_id is None:
            rows = self._run("SELECT * FROM turns ORDER BY id DESC LIMIT ?", (limit,))
        else:
            rows = self._run("SELECT * FROM turns WHERE session_id = ? ORDER BY id DESC LIMIT ?", (session_id, limit))
        turns = [Turn(r["id"], r["session_id"], r["role"], r["content"], r["created_at"]) for r in reversed(rows)]
        if turns and turns[0].role == "assistant":  # never start mid-exchange
            turns = turns[1:]
        return turns

    def count_turns(self) -> int:
        return self._run("SELECT count(*) AS n FROM turns")[0]["n"]

    def clear_history(self) -> int:
        """Delete every stored turn. Callers acting for a user must confirm first (see chat.py)."""
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM turns").rowcount

    # --- file-level backup and restore (paths are chosen by the caller, inside the workspace) ---

    def copy_to(self, target: Path) -> None:
        """A consistent snapshot using SQLite's online backup API."""
        with closing(self._connect()) as src, closing(sqlite3.connect(target)) as dst:
            src.backup(dst)

    def replace_from(self, source: Path) -> None:
        """Overwrite this database with the contents of `source` (validated first)."""
        try:
            with closing(sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)) as src:
                tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
                if not {"facts", "turns"} <= tables:
                    raise MemoryStoreError(f"{source.name} is not a memory backup.")
                with closing(sqlite3.connect(self.db_path)) as dst:
                    src.backup(dst)
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"{source.name} could not be read as a memory backup ({exc}).") from exc
        with closing(self._connect()) as conn, conn:  # re-create triggers/FTS if the snapshot lacked them
            conn.executescript(SCHEMA + (FTS_SCHEMA if self.use_fts else ""))
            if self.use_fts:
                conn.execute("INSERT INTO facts_fts(facts_fts) VALUES ('rebuild')")

    def tombstone_uids(self, uids: set[str]) -> int:
        """Make sure these uids stay forgotten (used after a restore). Returns how many were re-forgotten."""
        if not uids:
            return 0
        marks = ", ".join("?" for _ in uids)
        now = _now()
        with closing(self._connect()) as conn, conn:
            return conn.execute(
                f"UPDATE facts SET status = 'deleted', content = ?, content_key = uid, deleted_at = ?, "
                f"updated_at = ?, index_state = 'needs_sync' WHERE status = 'active' AND uid IN ({marks})",
                (FORGOTTEN, now, now, *uids),
            ).rowcount

    def deleted_uids(self) -> set[str]:
        return {r["uid"] for r in self._run("SELECT uid FROM facts WHERE status = 'deleted'")}


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


# --- prompt context ---------------------------------------------------------------

def format_history(turns: list[Turn]) -> str:
    if not turns:
        return NONE
    names = {"user": "User", "assistant": "Assistant"}
    return "\n".join(f"{names[t.role]}: {_clip(t.content, PROMPT_TURN_CHARS)}" for t in turns)


def format_facts(facts: list[Fact]) -> str:
    return "\n".join(f"- {f.line()}" for f in facts) if facts else NONE


@dataclass(frozen=True)
class MemoryContext:
    recent_conversation: str = NONE
    memory_context: str = NONE
    facts: tuple[Fact, ...] = ()  # the saved facts in memory_context, for the UI's context cards


def fit_context(turns: list[Turn], facts: list[Fact], max_chars: int) -> MemoryContext:
    """Keep the combined context under max_chars: facts first (most relevant first),
    then as many of the newest exchanges as still fit."""
    budget = max(0, int(max_chars))
    kept_facts: list[Fact] = []
    used = 0
    for f in facts:
        cost = len(f.line()) + 3
        if used + cost > budget // 2:  # facts may use at most half the budget
            break
        kept_facts.append(f)
        used += cost
    pairs = [turns[i:i + 2] for i in range(0, len(turns), 2)]
    kept_pairs: list[list[Turn]] = []
    for pair in reversed(pairs):  # newest first
        cost = len(format_history(pair)) + 1
        if used + cost > budget:
            break
        kept_pairs.insert(0, pair)
        used += cost
    kept_turns = [t for pair in kept_pairs for t in pair]
    return MemoryContext(recent_conversation=format_history(kept_turns), memory_context=format_facts(kept_facts),
                         facts=tuple(kept_facts))
