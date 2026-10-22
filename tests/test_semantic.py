"""SemanticIndex: REAL CrewAI Memory + REAL LanceDB files in a temp folder, with a
fake embedder and an LLM that fails the test if called. Ollama HTTP is faked.
No model and no network is used."""

import io
import json
import urllib.request

import pytest
from memfakes import ExplodingLLM, hash_embedder

from personal_agent.semantic import (
    FACT_SCOPE,
    GuardedAnalysisLLM,
    OllamaEmbedder,
    SemanticIndex,
    SemanticUnavailable,
    model_is_installed,
)

UIDS = {name: name * 32 for name in "abcdef"}


@pytest.fixture(autouse=True)
def no_llm_calls():
    ExplodingLLM.calls.clear()
    yield
    assert ExplodingLLM.calls == [], "CrewAI Memory called its analysis LLM"


@pytest.fixture
def index(tmp_path):
    idx = SemanticIndex(tmp_path, base_url="http://localhost:11434", embedding_model="fake-embed",
                        llm_factory=ExplodingLLM, embedder=hash_embedder, check_model=False)
    yield idx
    idx.close()


def test_the_llm_call_detector_works(tmp_path):
    """Proves the no-LLM check would notice: saving identical text WITHOUT our stale-copy
    guard makes CrewAI consolidate, which calls the LLM (and CrewAI hides the error)."""
    from crewai import Memory

    mem = Memory(storage=str(tmp_path / "raw"), llm=ExplodingLLM(), embedder=hash_embedder, consolidation_threshold=1.0)
    kw = dict(scope=FACT_SCOPE, categories=["general"], importance=0.8)
    mem.remember("I prefer tea", **kw)
    mem.remember("I prefer tea", **kw)  # no exception reaches us...
    mem.close()
    assert len(ExplodingLLM.calls) == 1  # ...but the call was recorded
    ExplodingLLM.calls.clear()


def uids_of(hits):
    return [h.uid for h in hits]


# --- real CrewAI Memory, persistent and LLM-free ---

def test_memory_is_configured_locally(index, tmp_path):
    mem = index.memory
    assert type(mem).__name__ == "Memory"
    assert isinstance(mem.llm, GuardedAnalysisLLM)  # never CrewAI's default OpenAI model string
    assert isinstance(mem.llm.inner, ExplodingLLM) and mem.llm.allow_analysis is False
    assert mem.embedder is hash_embedder  # never the default OpenAI embedder
    assert mem.consolidation_threshold == 1.0
    assert index.path == tmp_path.resolve() / "crewai_memory"


def constant_embedder(texts):
    """Every text gets the same vector, so CrewAI sees every save as a near-duplicate."""
    return [[1.0] + [0.0] * 7 for _ in texts]


def test_guard_refuses_consolidation_and_crewai_inserts(tmp_path):
    idx = SemanticIndex(tmp_path, base_url="http://localhost:11434", embedding_model="fake",
                        llm_factory=ExplodingLLM, embedder=constant_embedder, check_model=False)
    try:
        idx.upsert(UIDS["a"], "I work at Acme", "work")
        idx.upsert(UIDS["b"], "My sister is Priya", "personal")  # 'identical' vector -> consolidation
        assert idx.refused_analysis >= 1  # CrewAI asked for an LLM merge and was refused
        assert idx.uids() == {UIDS["a"], UIDS["b"]}  # nothing merged, updated or deleted
    finally:
        idx.close()


class RecordingLLM(ExplodingLLM):
    def call(self, *args, **kwargs):
        RecordingLLM.seen.append(args)
        return '{"actions": [], "insert_new": true, "insert_content": null, "reasoning": "keep both"}'


RecordingLLM.seen = []


def test_allow_analysis_sends_it_to_the_local_model(tmp_path):
    RecordingLLM.seen.clear()
    idx = SemanticIndex(tmp_path, base_url="http://localhost:11434", embedding_model="fake",
                        llm_factory=RecordingLLM, embedder=constant_embedder, check_model=False, allow_analysis=True)
    try:
        idx.upsert(UIDS["a"], "I work at Acme", "work")
        idx.upsert(UIDS["b"], "My sister is Priya", "personal")
        assert len(RecordingLLM.seen) == 1 and idx.refused_analysis == 0
    finally:
        idx.close()


def test_save_search_and_no_llm_calls(index):
    index.upsert(UIDS["a"], "I prefer green tea over coffee", "preference")
    index.upsert(UIDS["b"], "My dentist appointment is on Monday", "personal")
    assert uids_of(index.search("dentist appointment", 1)) == [UIDS["b"]]
    assert index.count() == 2  # ExplodingLLM was never called, or the saves would have failed


def test_same_store_is_reused_after_restart(tmp_path):
    kwargs = dict(base_url="http://localhost:11434", embedding_model="fake-embed",
                  llm_factory=ExplodingLLM, embedder=hash_embedder, check_model=False)
    first = SemanticIndex(tmp_path, **kwargs)
    first.upsert(UIDS["a"], "My sister's name is Priya", "personal")
    first.close()
    second = SemanticIndex(tmp_path, **kwargs)  # a new process would do exactly this
    try:
        assert second.uids() == {UIDS["a"]}
        assert uids_of(second.search("sister", 3)) == [UIDS["a"]]
    finally:
        second.close()
    assert [p.name for p in (tmp_path / "crewai_memory").iterdir()] == ["memories.lance"]


def test_unrelated_facts_are_not_returned(index):
    # Regression: vector search returns the nearest records even when none is relevant.
    index.upsert(UIDS["a"], "I prefer green tea over coffee", "preference")
    index.upsert(UIDS["b"], "My dentist appointment is on Monday", "personal")
    assert index.search("quantum physics lecture", 5) == []
    assert uids_of(index.search("green tea", 5)) == [UIDS["a"]]
    assert index.memory.semantic_weight == 1.0 and index.memory.recency_weight == 0.0


def test_upsert_is_idempotent(index):
    for _ in range(3):
        index.upsert(UIDS["a"], "I like jazz", "preference")
    assert index.count() == 1


def test_upsert_replaces_text_for_the_same_uid(index):
    index.upsert(UIDS["a"], "I work at Acme", "work")
    index.upsert(UIDS["a"], "I work at Globex", "work")
    records = index.memory.list_records(scope=FACT_SCOPE)
    assert [r.content for r in records] == ["I work at Globex"]


def test_identical_text_under_a_stale_uid_is_replaced_without_llm(index):
    # Regression: identical text made CrewAI ask its LLM to "consolidate" (it may update or
    # delete records). The stale copy is removed first, so the LLM is never reached.
    index.upsert(UIDS["a"], "I prefer tea", "preference")
    index.upsert(UIDS["b"], "I prefer tea", "preference")
    assert index.uids() == {UIDS["b"]}


def test_remove_and_bounded_search(index):
    for i, key in enumerate("abcde"):
        index.upsert(UIDS[key], f"tea fact number {i}", "general")
    assert index.remove(UIDS["c"]) == 1
    assert index.remove(UIDS["c"]) == 0  # removing again is harmless
    assert UIDS["c"] not in index.uids()
    assert len(index.search("tea fact", 2)) == 2
    assert index.search("tea", 0) == [] and index.search("   ", 5) == []


def test_rebuild_from_scratch(index):
    index.upsert(UIDS["a"], "stale entry that the backup no longer has", "general")
    saved = []
    count, failed = index.rebuild([(UIDS["b"], "fresh fact one", "general"), (UIDS["c"], "fresh fact two", "work")],
                                  on_saved=saved.append)
    assert (count, failed) == (2, [])
    assert saved == [UIDS["b"], UIDS["c"]]
    assert index.uids() == {UIDS["b"], UIDS["c"]}


def test_rebuild_only_deletes_its_own_folder(tmp_path, index):
    (tmp_path / "keep.txt").write_text("other workspace data", encoding="utf-8")
    index.upsert(UIDS["a"], "x fact", "general")
    index.rebuild([], on_saved=lambda uid: None)
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "other workspace data"


# --- availability and local-only configuration (Ollama HTTP faked) ---

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_ollama(monkeypatch, models=(), embeddings=None, seen=None):
    def urlopen(req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        if seen is not None:
            seen.append((url, None if isinstance(req, str) else json.loads(req.data)))
        if url.endswith("/api/tags"):
            return FakeResponse(json.dumps({"models": [{"name": n} for n in models]}).encode())
        return FakeResponse(json.dumps({"embeddings": embeddings or []}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


def make_index(tmp_path, url="http://localhost:11434"):
    return SemanticIndex(tmp_path, base_url=url, embedding_model="mxbai-embed-large", llm_factory=ExplodingLLM)


def test_missing_embedding_model_is_reported_with_install_command(tmp_path, monkeypatch):
    fake_ollama(monkeypatch, models=["qwen3.5:2b", "llama3.2:latest"])
    idx = make_index(tmp_path)
    assert idx.unavailable_reason() == ("Embedding model 'mxbai-embed-large' is not installed. "
                                        "Install it with: ollama pull mxbai-embed-large")
    with pytest.raises(SemanticUnavailable, match="ollama pull mxbai-embed-large"):
        idx.upsert(UIDS["a"], "x", "general")
    assert not (tmp_path / "crewai_memory").exists()  # nothing created, nothing downloaded


def test_ollama_not_running(tmp_path):
    # The offline guard makes every connection fail, exactly like a stopped Ollama.
    assert "ollama serve" in make_index(tmp_path).unavailable_reason()


def test_installed_model_is_detected(tmp_path, monkeypatch):
    fake_ollama(monkeypatch, models=["mxbai-embed-large:latest"])
    assert make_index(tmp_path).unavailable_reason() is None
    assert model_is_installed("mxbai-embed-large", ["mxbai-embed-large:latest"])
    assert not model_is_installed("mxbai-embed-large", ["mxbai-embed-large-v2:latest"])


@pytest.mark.parametrize("url", ["https://api.groq.com", "http://example.com:11434", "http://10.0.0.5:11434"])
def test_remote_embedding_urls_are_refused(tmp_path, url):
    with pytest.raises(SemanticUnavailable, match="local Ollama"):
        make_index(tmp_path, url)
    with pytest.raises(SemanticUnavailable):
        OllamaEmbedder(url, "mxbai-embed-large")


def test_embedder_calls_only_local_ollama(monkeypatch):
    seen = []
    fake_ollama(monkeypatch, embeddings=[[0.1, 0.2], [0.3, 0.4]], seen=seen)
    out = OllamaEmbedder("http://localhost:11434", "mxbai-embed-large")(["a", "b"])
    assert out == [[0.1, 0.2], [0.3, 0.4]]
    assert seen == [("http://localhost:11434/api/embed", {"model": "mxbai-embed-large", "input": ["a", "b"]})]


def test_embedder_rejects_bad_responses(monkeypatch):
    fake_ollama(monkeypatch, embeddings=[[0.1]])  # one vector for two texts
    with pytest.raises(SemanticUnavailable, match="unexpected"):
        OllamaEmbedder("http://localhost:11434", "m")(["a", "b"])


def test_default_index_uses_local_provider_and_embedder(tmp_path):
    from personal_agent.chat import default_index_factory
    from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings

    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    local = settings.providers[settings.memory.local_provider]
    idx = default_index_factory(tmp_path, local, settings.memory)
    assert idx.allow_analysis is False
    assert isinstance(idx._embedder, OllamaEmbedder)
    assert (idx._embedder.base_url, idx._embedder.model) == ("http://localhost:11434", "mxbai-embed-large")
    llm = idx._llm_factory()
    assert type(llm).__name__ == "OpenAICompatibleCompletion"  # CrewAI's local Ollama client
    assert llm.model == local.model and llm.base_url.startswith("http://localhost:11434")
    assert idx._memory is None  # nothing opened until first use
