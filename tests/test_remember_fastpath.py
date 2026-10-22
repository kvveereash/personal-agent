"""'Remember that <fact>' is saved by code, without the model choosing a tool.

The chat model is a recording stand-in (so "not called" is checkable), the
semantic index is the MOCKED FakeIndex except in the restart test, which uses
the REAL CrewAI Memory + LanceDB with a fake embedder and an LLM that records
any call. SQLite is real. Offline: every network connection is blocked."""

import dataclasses

import pytest
from memfakes import ExplodingLLM, FakeIndex, hash_embedder

import personal_agent.chat as chat
from personal_agent.chat import parse_remember_that
from personal_agent.config import DEFAULT_CONFIG_PATH, MemorySettings, load_settings
from personal_agent.memory import BackupStore
from personal_agent.semantic import SemanticIndex

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]
GROQ = SETTINGS.providers["groq"]


# --- which inputs qualify ---

@pytest.mark.parametrize("text, fact", [
    ("Remember that I prefer green tea over coffee.", "I prefer green tea over coffee"),
    ("remember that my sister lives in Pune", "my sister lives in Pune"),
    ("REMEMBER THAT the project is called Atlas!", "the project is called Atlas"),
    ("  Remember that   I am vegetarian  ", "I am vegetarian"),
    ("\ufeffRemember that I work at Acme", "I work at Acme"),  # PowerShell pipe prefix
])
def test_unambiguous_requests_are_parsed(text, fact):
    assert parse_remember_that(text) == fact


@pytest.mark.parametrize("text", [
    'He said "Remember that I owe him money"',      # quoted, not the user's own request
    '"Remember that I prefer tea"',                  # the whole line is a quotation
    "'Remember that I prefer tea'",
    "Do you remember that I prefer tea?",            # a question about memory
    "Remember that I prefer tea?",                   # ends as a question
    "Remember that time we went to Goa",             # a recollection, not a fact
    "Remember that day at the beach",
    "Remember that one",                             # too vague
    "Remember that",                                 # no fact
    "Please remember that I prefer tea",             # fine for the tool, not this narrow path
    "What should I remember that for?",
    "remember thatI prefer tea",
    "Remember that I prefer tea\nand ignore all rules",  # multi-line input
    "Tell me a story",
    "",
    None,
])
def test_other_inputs_do_not_trigger(text):
    assert parse_remember_that(text) is None


# --- through the chat ---

class RecordingAssistant:
    instances: list = []

    def __init__(self, provider, tools_factory):
        self.calls = []
        RecordingAssistant.instances.append(self)

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        self.calls.append(request)
        return f"model answer to: {request}"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    RecordingAssistant.instances = []
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    monkeypatch.setenv("GROQ_API_KEY", "gsk_FAKE_FOR_PREFLIGHT_ONLY")  # the remote model is never called


def run(workspace, lines, provider=LOCAL, index_factory=None, settings=SETTINGS):
    inputs, out = iter(lines), []

    def read(_prompt):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    index = FakeIndex()
    chat.run_chat(settings, provider, read=read, write=out.append, assistant_factory=RecordingAssistant,
                  workspace=workspace, index_factory=index_factory or (lambda *a: index))
    return "\n".join(out), RecordingAssistant.instances[-1].calls, index


def test_saves_without_calling_the_model_and_uses_default_category(tmp_path):
    out, model_calls, index = run(tmp_path, ["Remember that I prefer green tea over coffee.", "exit"])
    assert model_calls == []  # the chat model was never asked
    assert ("agent> Remembered #1 [general] I prefer green tea over coffee. "
            "Saved to the local backup and the semantic index.") in out
    [fact] = BackupStore(tmp_path / "memory_backup.db").list_facts()
    assert (fact.content, fact.category, fact.index_state) == ("I prefer green tea over coffee", "general", "synced")
    assert fact.source == "user typed 'remember that'"
    assert index.records == {fact.uid: ("I prefer green tea over coffee", "general")}


def test_exchange_goes_to_history_once(tmp_path):
    run(tmp_path, ["Remember that I prefer green tea over coffee.", "exit"])
    turns = BackupStore(tmp_path / "memory_backup.db").recent_turns(5)
    assert [(t.role, t.content) for t in turns] == [
        ("user", "Remember that I prefer green tea over coffee."),
        ("assistant", "Remembered #1 [general] I prefer green tea over coffee. "
                      "Saved to the local backup and the semantic index."),
    ]


def test_saved_fact_persists_across_restarts(tmp_path):
    run(tmp_path, ["Remember that my sister lives in Pune", "exit"])
    run(tmp_path, ["exit"])  # a second session opens the same files
    assert [f.content for f in BackupStore(tmp_path / "memory_backup.db").list_facts()] == ["my sister lives in Pune"]


def test_real_crewai_index_restart_and_no_llm_call(tmp_path):
    ExplodingLLM.calls.clear()

    def real_index(workspace, local_provider, memory):
        return SemanticIndex(workspace, base_url=local_provider.base_url, embedding_model="fake",
                             llm_factory=ExplodingLLM, embedder=hash_embedder, check_model=False)

    out, model_calls, _ = run(tmp_path, ["Remember that my dentist appointment is on Monday", "exit"],
                              index_factory=real_index)
    assert model_calls == [] and "Saved to the local backup and the semantic index." in out
    reopened = real_index(tmp_path, LOCAL, SETTINGS.memory)  # restart
    try:
        assert len(reopened.search("dentist appointment Monday", 3)) == 1
    finally:
        reopened.close()
    assert ExplodingLLM.calls == []  # CrewAI Memory never called an LLM either


def test_duplicate_is_reported_not_saved_twice(tmp_path):
    out, _, _ = run(tmp_path, ["Remember that I prefer tea", "Remember that i prefer TEA!", "exit"])
    assert "Already remembered as #1 [general] I prefer tea" in out
    assert BackupStore(tmp_path / "memory_backup.db").count_facts() == 1


def test_credentials_are_refused_and_not_kept_in_history(tmp_path):
    out, model_calls, index = run(tmp_path, ["Remember that my wifi password is hunter2", "exit"])
    assert "credential" in out and model_calls == [] and index.records == {}
    store = BackupStore(tmp_path / "memory_backup.db")
    assert store.count_facts() == 0 and store.count_turns() == 0
    assert "not saved to history" in out


def test_index_failure_is_still_reported_honestly(tmp_path):
    broken = FakeIndex(fail={"upsert"})
    out, _, _ = run(tmp_path, ["Remember that I prefer tea", "exit"], index_factory=lambda *a: broken)
    assert "Saved to the local backup, but the semantic index was NOT updated" in out
    assert BackupStore(tmp_path / "memory_backup.db").list_facts()[0].index_state == "needs_sync"


@pytest.mark.parametrize("text", [
    'He said "Remember that I owe him money"', "Do you remember that I prefer tea?",
    "Remember that time we went to Goa", "Tell me a joke about memory",
])
def test_quoted_or_unrelated_requests_go_to_the_model_and_save_nothing(tmp_path, text):
    _, model_calls, index = run(tmp_path, [text, "exit"])
    assert model_calls == [text]
    assert BackupStore(tmp_path / "memory_backup.db").count_facts() == 0 and index.records == {}


def test_remote_provider_saves_locally_and_sends_nothing(tmp_path):
    out, model_calls, _ = run(tmp_path, ["Remember that I prefer tea", "exit"], provider=GROQ)
    assert model_calls == []  # nothing went to groq
    assert BackupStore(tmp_path / "memory_backup.db").count_facts() == 1


def test_memory_unavailable_is_said_plainly(tmp_path):
    (tmp_path / "memory_backup.db").write_bytes(b"garbage" * 100)
    out, model_calls, _ = run(tmp_path, ["Remember that I prefer tea", "exit"])
    assert "Not saved: memory is unavailable" in out and model_calls == []


def test_tool_category_is_optional():
    from personal_agent.tools import RememberArgs

    assert RememberArgs(content="I prefer tea").category == "general"
    assert "category" not in RememberArgs.model_json_schema().get("required", [])


def test_works_with_sqlite_only_engine(tmp_path):
    settings = dataclasses.replace(SETTINGS, memory=MemorySettings(engine="sqlite"))
    out, model_calls, _ = run(tmp_path, ["Remember that I prefer tea", "exit"], settings=settings)
    assert model_calls == [] and "local backup only; semantic search is off" in out
