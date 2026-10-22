"""LIVE memory tests: REAL local Ollama embeddings (mxbai-embed-large), REAL CrewAI
Memory and LanceDB, REAL SQLite, in temp workspaces. The last test also uses the
REAL local chat model. Skipped unless RUN_LIVE=1. Only loopback connections are
allowed while they run; any remote connection raises.

    $env:RUN_LIVE="1"; .\\.venv\\Scripts\\python.exe -m pytest tests/test_memory_live.py -v
"""

import os
import socket

import pytest

from personal_agent.chat import build_memory_service, default_index_factory, run_chat
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.semantic import OllamaEmbedder

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="set RUN_LIVE=1 to use local Ollama"),
]

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers[SETTINGS.memory.local_provider]
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    real_connect = socket.socket.connect

    def connect(self, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in LOOPBACK:
            raise RuntimeError(f"remote connection blocked in live memory tests: {address!r}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)


def service(workspace):
    svc = build_memory_service(SETTINGS, workspace, print)
    assert svc.index_reason() is None, svc.index_reason()
    return svc


FACTS = [
    ("I prefer green tea over coffee", "preference"),
    ("My dentist appointment is on Monday at 10am", "personal"),
    ("My sister's name is Priya and she lives in Pune", "personal"),
]


def test_ollama_generates_embeddings_locally():
    vectors = OllamaEmbedder(LOCAL.base_url, SETTINGS.memory.embedding_model)(["green tea", "hot drink"])
    assert len(vectors) == 2 and len(vectors[0]) == 1024


def test_save_restart_and_recall_by_meaning(tmp_path):
    first = service(tmp_path)
    for text, cat in FACTS:
        out = first.remember(text, cat, source="live test")
        assert (out.backup_ok, out.index_ok) == (True, True), out.message
    first.close()

    second = service(tmp_path)  # restart: new objects, same files
    try:
        assert second.index.count() == 3
        for question, expected in [
            ("What hot drink do I like?", "green tea"),  # no shared keywords
            ("When is my teeth check-up?", "dentist"),
            ("Where does my sibling live?", "Priya"),
        ]:
            found = second.search(question, 3)
            assert found and expected in found[0].content, (question, [f.content for f in found])
        assert second.index.refused_analysis == 0  # CrewAI never even asked for LLM analysis
    finally:
        second.close()


@pytest.mark.parametrize("question", [
    "Explain how a rocket engine works", "What is the capital of France?",
    "Write a haiku about the ocean", "How do I reverse a list in Python?",
])
def test_unrelated_questions_return_no_memories(tmp_path, question):
    svc = service(tmp_path)
    try:
        for text, cat in FACTS:
            svc.remember(text, cat)
        assert svc.search(question, 5) == []
    finally:
        svc.close()


def test_forgotten_fact_never_returns_even_if_index_removal_failed(tmp_path, monkeypatch):
    svc = service(tmp_path)
    try:
        svc.remember("My dentist appointment is on Monday at 10am", "personal")
        fact = svc.get(1)

        def broken_remove(uid):
            raise RuntimeError("simulated index failure")

        monkeypatch.setattr(svc.index, "remove", broken_remove)
        out = svc.forget(1)
        assert out.index_ok is False
        assert fact.uid in svc.index.uids()  # the stale copy really is still in LanceDB
        assert svc.search("When is my teeth check-up?", 5) == []  # but it is never returned
        monkeypatch.undo()
        assert svc.reindex().index_ok is True
        assert fact.uid not in svc.index.uids() and svc.index.count() == 0
    finally:
        svc.close()


CALIBRATION_FACTS = {
    "tea": "I prefer green tea over coffee", "dentist": "My dentist appointment is on Monday at 10am",
    "sister": "My sister's name is Priya and she lives in Pune", "veg": "I am vegetarian and do not eat eggs",
    "job": "I work as a backend engineer at a fintech startup", "car": "My car is a blue Honda City",
    "allergy": "I am allergic to peanuts", "gym": "I go to the gym on Tuesday and Thursday evenings",
}
RELATED = [("What hot drink do I like?", "tea"), ("When is my teeth check-up?", "dentist"),
           ("Where does my sibling live?", "sister"), ("Can I order chicken for dinner?", "veg"),
           ("What do I do for a living?", "job"), ("What vehicle do I drive?", "car"),
           ("Is this satay sauce safe for me?", "allergy"), ("When do I exercise?", "gym")]
UNRELATED = ["Explain how a rocket engine works", "What is the capital of France?",
             "Write a haiku about the ocean", "How do I reverse a list in Python?"]


def test_min_relevance_separates_related_from_unrelated(tmp_path):
    idx = default_index_factory(tmp_path, LOCAL, SETTINGS.memory)
    idx.min_score = 0.0  # look at raw scores
    try:
        for key, text in CALIBRATION_FACTS.items():
            idx.upsert(key * 4, text, "general")
        relevant, irrelevant = [], []
        for question, want in RELATED:
            scores = {h.uid: h.score for h in idx.search(question, 8)}
            relevant.append(scores[want * 4])
            irrelevant += [s for uid, s in scores.items() if uid != want * 4]
        for question in UNRELATED:
            irrelevant += [h.score for h in idx.search(question, 8)]
        threshold = SETTINGS.memory.min_relevance
        print(f"\nrelated {min(relevant):.3f}-{max(relevant):.3f}, unrelated {min(irrelevant):.3f}-{max(irrelevant):.3f}")
        assert max(irrelevant) < threshold, "an unrelated memory would be returned"
        assert sum(s >= threshold for s in relevant) >= 6, "too many related memories would be missed"
    finally:
        idx.close()


def test_end_to_end_chat_with_the_local_model(tmp_path):
    """One real conversation per session on qwen3.5:2b (local), across a restart."""
    def chat(lines):
        inputs, out = iter(lines), []

        def read(prompt):
            line = next(inputs)
            out.append(f"{prompt.strip()} {line}")
            return line

        run_chat(SETTINGS, LOCAL, read=read, write=out.append, workspace=tmp_path)
        print("\n".join(out))
        return "\n".join(out)

    chat(["Remember that I prefer green tea over coffee.", "exit"])
    check = service(tmp_path)
    saved = [f.content for f in check.list()]
    check.close()
    second = chat(["What hot drink do I like? Answer in one short sentence.", "exit"])
    answer = next(line for line in second.splitlines() if line.startswith("agent> ") and "thinking" not in line)
    assert saved, "the model did not call remember_fact"
    assert "tea" in answer.lower(), answer
