"""CrewAI Memory as a local semantic index for the user's saved facts.

Everything stays on this machine:
- embeddings come from a local Ollama embedding model over http://localhost,
  through a small stdlib-only callable (no extra package);
- the analysis LLM is the configured local Ollama provider, never CrewAI's
  OpenAI default;
- records live in workspace/crewai_memory (LanceDB).

CrewAI only calls its LLM to fill in missing fields, to "consolidate" a save
with a near-identical record (it may then UPDATE or DELETE existing records),
or for deep recall. We pass every field and recall with depth="shallow", and
the analysis LLM is wrapped in GuardedAnalysisLLM: unless allow_analysis is
true it refuses every call, and CrewAI then falls back to a plain insert. So a
user-approved fact is never merged or deleted by a model.

This index is derived data: memory_backup.db is the source of truth and
`rebuild()` recreates the index from it.
"""

from __future__ import annotations

import json
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from crewai.llms.base_llm import BaseLLM

from personal_agent.memory import content_key

FACT_SCOPE = "/user/facts"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
EMBED_TIMEOUT_S = 30
TAGS_TIMEOUT_S = 3
INDEX_DIRNAME = "crewai_memory"


class SemanticUnavailable(Exception):
    """The semantic index cannot be used right now; the message says why and how to fix it."""


def require_local_url(url: str) -> str:
    host = urlparse(url).hostname or ""
    if host not in LOCAL_HOSTS:
        raise SemanticUnavailable(f"Memory embeddings must use a local Ollama server, not '{host or url}'.")
    return url.rstrip("/")


class OllamaEmbedder:
    """CrewAI embedder callable: list[str] -> list[list[float]], via Ollama's local /api/embed."""

    def __init__(self, base_url: str, model: str, timeout_s: float = EMBED_TIMEOUT_S, keep_alive: str = ""):
        self.base_url = require_local_url(base_url)
        self.model = model
        self.timeout_s = timeout_s
        # Ollama's keep_alive: how long the model stays in RAM after this request ("0" = unload now).
        self.keep_alive = keep_alive

    def __call__(self, texts: list[str]) -> list[list[float]]:
        payload: dict = {"model": self.model, "input": list(texts)}
        if self.keep_alive:
            ka = self.keep_alive
            payload["keep_alive"] = int(ka) if ka.lstrip("-").isdigit() else ka
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}/api/embed", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.load(resp)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise SemanticUnavailable(f"Local embedding request failed ({type(exc).__name__}).") from exc
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise SemanticUnavailable("The embedding model returned an unexpected response.")
        return vectors


def installed_ollama_models(base_url: str, timeout_s: float = TAGS_TIMEOUT_S) -> list[str] | None:
    """Model names pulled on the local Ollama server, or None if it is not reachable."""
    url = require_local_url(base_url)
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout_s) as resp:
            data = json.load(resp)
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    return [m.get("name", "") for m in data.get("models", [])]


def model_is_installed(model: str, installed: Iterable[str]) -> bool:
    wanted = model if ":" in model else f"{model}:latest"
    return any(name in (model, wanted) for name in installed)


class AnalysisRefused(RuntimeError):
    """Raised to CrewAI when memory analysis is not allowed; CrewAI then inserts as-is."""


class GuardedAnalysisLLM(BaseLLM):
    """The analysis LLM handed to CrewAI Memory: the configured LOCAL model, behind a gate.

    With allow_analysis False (the default) every call is refused and reported through
    on_refused, and CrewAI's documented fallback is a plain insert. With it True, calls
    go to the local model. CrewAI copies this object with copy.copy, so the callback
    reference is shared with the copy."""

    inner: Any = None
    allow_analysis: bool = False
    on_refused: Any = None

    def __init__(self, inner: BaseLLM, allow_analysis: bool = False, on_refused: Callable[[], None] | None = None):
        super().__init__(model=str(getattr(inner, "model", "local")), inner=inner,
                         allow_analysis=allow_analysis, on_refused=on_refused)

    def supports_function_calling(self) -> bool:
        return bool(self.allow_analysis and getattr(self.inner, "supports_function_calling", lambda: False)())

    def call(self, *args, **kwargs):
        if not self.allow_analysis:
            if self.on_refused:
                self.on_refused()
            raise AnalysisRefused("memory analysis by an LLM is disabled (allow_analysis = false)")
        return self.inner.call(*args, **kwargs)


@dataclass(frozen=True)
class SemanticHit:
    uid: str
    score: float


def _quiet_crewai_console() -> None:
    """CrewAI prints a panel on every memory save; on a Windows console its emoji can crash the
    event handler. The panels respect the shared formatter's `verbose` flag, so switch it off."""
    try:
        from crewai.events.event_listener import EventListener

        EventListener().formatter.verbose = False
    except Exception:  # cosmetic only; never block memory on it
        pass


class SemanticIndex:
    """One shared CrewAI Memory instance per chat session, opened lazily."""

    def __init__(
        self,
        workspace: Path,
        *,
        base_url: str,
        embedding_model: str,
        llm_factory: Callable[[], object],
        embedder: Callable[[list[str]], list[list[float]]] | None = None,
        check_model: bool = True,
        allow_analysis: bool = False,
        min_score: float = 0.5,
        keep_alive: str = "",
    ):
        self.workspace = Path(workspace).resolve()
        self.path = self.workspace / INDEX_DIRNAME
        self.base_url = require_local_url(base_url)
        self.embedding_model = embedding_model
        self._llm_factory = llm_factory
        self._embedder = embedder or OllamaEmbedder(self.base_url, embedding_model, keep_alive=keep_alive)
        self._check_model = check_model
        self.allow_analysis = allow_analysis
        # Vector search always returns the nearest records, relevant or not. With purely
        # semantic weights CrewAI's score depends on similarity only (unrelated text scores
        # about 0.33, identical text 1.0); hits below min_score are dropped.
        self.min_score = min_score
        self.refused_analysis = 0  # times CrewAI asked for LLM analysis and was refused
        self._memory = None

    def _count_refusal(self) -> None:
        self.refused_analysis += 1

    # --- availability ---

    def unavailable_reason(self) -> str | None:
        """None if usable. Checks the local Ollama server only; never downloads anything."""
        if not self._check_model:
            return None
        installed = installed_ollama_models(self.base_url)
        if installed is None:
            return f"Ollama is not reachable at {self.base_url}. Start it with: ollama serve"
        if not model_is_installed(self.embedding_model, installed):
            return (f"Embedding model '{self.embedding_model}' is not installed. "
                    f"Install it with: ollama pull {self.embedding_model}")
        return None

    def _open(self):
        if self._memory is None:
            reason = self.unavailable_reason()
            if reason:
                raise SemanticUnavailable(reason)
            from crewai import Memory

            _quiet_crewai_console()
            self.path.mkdir(parents=True, exist_ok=True)
            self._memory = Memory(
                storage=str(self.path),
                # Local Ollama model, gated: never CrewAI's OpenAI default, never merges facts.
                llm=GuardedAnalysisLLM(self._llm_factory(), self.allow_analysis, self._count_refusal),
                embedder=self._embedder,  # local Ollama embeddings; never OpenAI
                consolidation_threshold=1.0,  # CrewAI's maximum; identical copies are removed first
                # Rank by meaning only: recency and importance would lift unrelated facts.
                semantic_weight=1.0,
                recency_weight=0.0,
                importance_weight=0.0,
                read_only=False,
            )
        return self._memory

    @property
    def memory(self):
        """The configured crewai.Memory (opens it if needed)."""
        return self._open()

    # --- operations keyed by our stable fact uid ---

    def upsert(self, uid: str, content: str, category: str) -> None:
        """Idempotent: removes any earlier copy of this uid, and any identical text under a
        stale uid, then saves one record. Never triggers CrewAI's LLM consolidation."""
        mem = self._open()
        _quiet_crewai_console()
        key = content_key(content)
        stale = [r.id for r in mem.list_records(scope=FACT_SCOPE, limit=5000)
                 if r.metadata.get("fact_uid") == uid or content_key(r.content) == key]
        if stale:
            mem.forget(scope=FACT_SCOPE, record_ids=stale)
        mem.remember(
            content,
            scope=FACT_SCOPE,
            categories=[category],
            importance=0.8,
            metadata={"fact_uid": uid, "category": category},
            source="personal-agent",
        )

    def remove(self, uid: str) -> int:
        mem = self._open()
        return mem.forget(scope=FACT_SCOPE, metadata_filter={"fact_uid": uid})

    def search(self, query: str, limit: int) -> list[SemanticHit]:
        """Shallow vector search: one embedding call, no LLM. Only hits scoring at least min_score."""
        if limit <= 0 or not query.strip():
            return []
        mem = self._open()
        _quiet_crewai_console()
        matches = mem.recall(query, scope=FACT_SCOPE, limit=limit, depth="shallow")
        hits = []
        for m in matches:
            uid = m.record.metadata.get("fact_uid")
            if uid and m.score >= self.min_score and uid not in {h.uid for h in hits}:
                hits.append(SemanticHit(uid, float(m.score)))
        return hits

    def uids(self) -> set[str]:
        return {r.metadata.get("fact_uid") for r in self._open().list_records(scope=FACT_SCOPE, limit=5000)} - {None}

    def count(self) -> int:
        return len(self._open().list_records(scope=FACT_SCOPE, limit=5000))

    def rebuild(self, facts: Iterable[tuple[str, str, str]], on_saved: Callable[[str], None]) -> tuple[int, list[str]]:
        """Recreate the index from scratch from (uid, content, category) triples.
        Returns (saved count, failed uids). The index folder is derived data, so it is
        deleted and rebuilt; nothing outside workspace/crewai_memory is touched."""
        reason = self.unavailable_reason()
        if reason:
            raise SemanticUnavailable(reason)
        self.close()
        if self.path.exists():
            if self.path.parent != self.workspace or self.path.name != INDEX_DIRNAME:
                raise SemanticUnavailable("Refusing to delete a folder outside the workspace.")
            shutil.rmtree(self.path)
        saved, failed = 0, []
        for uid, content, category in facts:
            try:
                self.upsert(uid, content, category)
            except Exception:
                failed.append(uid)
                continue
            on_saved(uid)
            saved += 1
        return saved, failed

    def close(self) -> None:
        if self._memory is not None:
            try:
                self._memory.close()
            finally:
                self._memory = None
