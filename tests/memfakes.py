"""Test doubles for the memory system. Nothing here touches a network or a model."""

import hashlib
import re
from pathlib import Path
from typing import ClassVar

from crewai.llms.base_llm import BaseLLM

from personal_agent.semantic import SemanticHit


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 or w.isdigit()}


def hash_embedder(texts):
    """Stand-in for the Ollama embedding model: bag-of-words hashed into 64 dims.
    Texts sharing words get similar vectors. Deterministic and offline."""
    vectors = []
    for text in texts:
        v = [0.0] * 64
        for w in words(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        vectors.append([x / norm for x in v])
    return vectors


class ExplodingLLM(BaseLLM):
    """Given to CrewAI Memory as its analysis LLM. Every call is recorded in `calls`
    and raises; tests assert `calls` stays empty, because CrewAI catches some LLM
    errors (e.g. during consolidation) and would otherwise hide the call."""

    calls: ClassVar[list] = []

    def __init__(self):
        super().__init__(model="must-never-be-called")

    def call(self, *args, **kwargs):
        ExplodingLLM.calls.append(args)
        raise AssertionError("CrewAI Memory called its LLM")


class FakeIndex:
    """In-memory stand-in for SemanticIndex. `fail` names operations that raise;
    `fail_uids` makes upserts of those uids raise (for partial rebuilds)."""

    def __init__(self, reason=None, fail=(), fail_uids=()):
        self.records = {}  # uid -> (content, category)
        self.reason = reason
        self.fail = set(fail)
        self.fail_uids = set(fail_uids)
        self.calls = []
        self.closed = False
        self.path = Path("fake-index")
        self.embedding_model = "fake-embed"

    def _maybe_fail(self, op, uid=None):
        self.calls.append((op, uid))
        if op in self.fail or (uid is not None and uid in self.fail_uids):
            raise RuntimeError(f"simulated {op} failure")

    def unavailable_reason(self):
        return self.reason

    def upsert(self, uid, content, category):
        self._maybe_fail("upsert", uid)
        self.records[uid] = (content, category)

    def remove(self, uid):
        self._maybe_fail("remove", uid)
        return 1 if self.records.pop(uid, None) else 0

    def search(self, query, limit):
        self._maybe_fail("search")
        q = words(query)
        scored = sorted(((len(q & words(c)), uid) for uid, (c, _) in self.records.items()), reverse=True)
        return [SemanticHit(uid, float(s)) for s, uid in scored if s > 0][:limit]

    def count(self):
        return len(self.records)

    def rebuild(self, facts, on_saved):
        self._maybe_fail("rebuild")
        self.records.clear()
        saved, failed = 0, []
        for uid, content, category in facts:
            try:
                self.upsert(uid, content, category)
            except RuntimeError:
                failed.append(uid)
                continue
            on_saved(uid)
            saved += 1
        return saved, failed

    def close(self):
        self.closed = True
