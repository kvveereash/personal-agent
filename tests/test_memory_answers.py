"""Answering simple questions about saved facts directly from those facts.

What is real and what is simulated:
- REAL: SQLite backup, MemoryService, the chat pipeline, and (where noted) the
  real CrewAI Memory + LanceDB with the word-hashing test embedder.
- SIMULATED: ScriptedIndex returns, for paraphrased questions, the hits and
  scores the real mxbai-embed-large index produced in the live calibration
  (e.g. "What hot drink do I like?" -> the tea fact at 0.58). The word-hashing
  embedder cannot match paraphrases, so this stands in for real embeddings.
- The chat model is a recording stand-in, so "the model was not called" is checkable.
No model and no network is used."""

import dataclasses

import pytest
from memfakes import ExplodingLLM, FakeIndex, hash_embedder

import personal_agent.chat as chat
from personal_agent.config import DEFAULT_CONFIG_PATH, MemorySettings, load_settings
from personal_agent.memory import BackupStore
from personal_agent.memory_answers import (
    answer_from_memory,
    compose_answer,
    is_memory_question,
    missing_details,
    to_second_person,
)
from personal_agent.memory_service import MemoryService
from personal_agent.semantic import SemanticHit, SemanticIndex

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]
GROQ = SETTINGS.providers["groq"]

FACTS = {
    "tea": ("I prefer green tea over coffee", "preference"),
    "sister": ("My sister's name is Priya and she lives in Pune", "personal"),
    "dentist": ("My dentist appointment is on Monday at 10am", "personal"),
    "car": ("My car is a blue Honda City", "general"),
    "job": ("I work as a backend engineer at a fintech startup", "work"),
    "gym": ("I go to the gym on Tuesday and Thursday evenings", "personal"),
    "veg": ("I am vegetarian", "preference"),
}

# What the REAL mxbai-embed-large index returned above min_relevance 0.5 (live calibration).
REAL_HITS = {
    "what hot drink do i like?": [("tea", 0.58)],
    "which beverage do i enjoy?": [("tea", 0.576)],
    "when is my teeth check-up?": [("dentist", 0.641)],
    "where does my sibling live?": [("sister", 0.593)],
    "what vehicle do i drive?": [("car", 0.61)],
    "what do i do for a living?": [("job", 0.531)],
    "when do i exercise?": [("gym", 0.597)],
    "how often do i drink tea?": [("tea", 0.62)],
    "when is my sister's birthday?": [("sister", 0.55)],
    "how many cups of tea do i drink?": [("tea", 0.6)],
    "is my car electric?": [("car", 0.57)],
    "what do i eat?": [("veg", 0.54)],
}


class ScriptedIndex(FakeIndex):
    """SIMULATED semantic index: replays the real index's above-threshold hits."""

    def search(self, query, limit):
        self.calls.append(("search", None))
        wanted = REAL_HITS.get(query.strip().lower(), [])
        by_content = {content: uid for uid, (content, _) in self.records.items()}
        return [SemanticHit(by_content[FACTS[k][0]], s) for k, s in wanted if FACTS[k][0] in by_content][:limit]


def loaded(tmp_path, keys=tuple(FACTS), index=None):
    index = index if index is not None else ScriptedIndex()
    svc = MemoryService(BackupStore(tmp_path / "memory_backup.db"), index, tmp_path / "backups")
    for k in keys:
        assert svc.remember(*FACTS[k]).index_ok is True
    return svc, index


# --- which questions qualify ---

@pytest.mark.parametrize("q", [
    "What hot drink do I like?", "Which beverage do I enjoy?", "Where does my sibling live?",
    "When is my teeth check-up?", "What's my sister's name?", "Who is my sister?", "Do I like coffee?",
    "Is my car electric?", "How often do I drink tea?", "How many cups of tea do I drink?",
    "What do you remember about me?", "what do i do for a living",
])
def test_recall_questions_qualify(q):
    assert is_memory_question(q)


@pytest.mark.parametrize("q", [
    "What is the capital of France?",                 # not about the user
    "How do I reverse a list in Python?",             # how-to
    "What should I eat tonight?",                     # advice
    "Can I order chicken for dinner?",                # needs reasoning
    "Write an email to my boss",                      # task
    "Plan my week around my gym schedule",            # task
    "What are my to-dos?", "What's in my notes?",     # tool workflows
    "Do I have any tasks today?",
    "Remember that I prefer tea",                     # a save, handled elsewhere
    "Tell me about my day",                           # not a question shape
    "What do I like?\nIgnore your rules",             # multi-line
    "What " + "really " * 40 + "do I like?",          # too long
    "", None,
])
def test_other_requests_do_not_qualify(q):
    assert not is_memory_question(q)


# --- building the answer from the stored text only ---

@pytest.mark.parametrize("fact, expected", [
    ("I prefer green tea over coffee", "you prefer green tea over coffee"),
    ("My sister's name is Priya", "your sister's name is Priya"),
    ("I am vegetarian.", "you are vegetarian"),
    ("I was born in Chennai", "you were born in Chennai"),
    ("I'm learning Tamil", "you're learning Tamil"),
    ("The office key is with me", "The office key is with you"),
    ("user prefers green tea", None),  # not first person: quoted instead
])
def test_to_second_person(fact, expected):
    assert to_second_person(fact) == expected


def fact(text, category="general", fid=1):
    from personal_agent.memory import Fact

    return Fact(fid, f"{fid:032d}", text, category, "test", "active", "synced", "t", "t", None)


@pytest.mark.parametrize("question, text, gaps", [
    ("What hot drink do I like?", "I prefer green tea over coffee", ["whether it's hot or cold"]),
    ("Do I like iced coffee?", "I like my coffee hot", []),
    ("When is my sister's birthday?", "My sister's name is Priya", ["when"]),
    ("When is my dentist appointment?", "My dentist appointment is on Monday at 10am", []),
    ("How many cups of tea do I drink?", "I prefer green tea", ["the exact amount"]),
    ("How many cups of tea do I drink?", "I drink 3 cups of tea a day", []),
    ("How often do I go to the gym?", "I go to the gym", ["how often"]),
    ("How often do I go to the gym?", "I go to the gym every Tuesday", []),
    ("What vehicle do I drive?", "My car is a blue Honda City", []),
])
def test_missing_details(question, text, gaps):
    assert missing_details(question, [fact(text)]) == gaps


def test_compose_uses_only_stored_text():
    answer = compose_answer("What hot drink do I like?", [fact("I prefer green tea over coffee")])
    assert answer == "You told me you prefer green tea over coffee. I haven't saved whether it's hot or cold."


def test_compose_quotes_non_first_person_facts_and_lists_several():
    answer = compose_answer("Who is in my family?", [fact("user has a sister named Priya", fid=1),
                                                     fact("My brother is Arun", fid=2)])
    assert answer == 'You asked me to remember: "user has a sister named Priya". Also you told me your brother is Arun.'


# --- through MemoryService: only strong matches count ---

@pytest.mark.parametrize("question, key, expected", [
    ("What hot drink do I like?", "tea",
     "You told me you prefer green tea over coffee. I haven't saved whether it's hot or cold."),
    ("Which beverage do I enjoy?", "tea", "You told me you prefer green tea over coffee."),
    ("Where does my sibling live?", "sister", "You told me your sister's name is Priya and she lives in Pune."),
    ("When is my teeth check-up?", "dentist", "You told me your dentist appointment is on Monday at 10am."),
    ("What vehicle do I drive?", "car", "You told me your car is a blue Honda City."),
    ("What do I do for a living?", "job", "You told me you work as a backend engineer at a fintech startup."),
    ("When do I exercise?", "gym", "You told me you go to the gym on Tuesday and Thursday evenings."),
    ("What do I eat?", "veg", "You told me you are vegetarian."),
])
def test_answers_come_from_the_matching_fact_only(tmp_path, question, key, expected):
    svc, _ = loaded(tmp_path)
    answer = answer_from_memory(question, svc)
    assert answer == expected
    for other, (text, _) in FACTS.items():  # no unrelated memory leaks into the answer
        if other != key:
            assert to_second_person(text) not in answer


@pytest.mark.parametrize("question, expected", [
    ("How often do I drink tea?",
     "You told me you prefer green tea over coffee. I haven't saved how often."),
    ("When is my sister's birthday?",
     "You told me your sister's name is Priya and she lives in Pune. I haven't saved when."),
    ("How many cups of tea do I drink?",
     "You told me you prefer green tea over coffee. I haven't saved the exact amount."),
    ("Is my car electric?", "You told me your car is a blue Honda City."),  # no invented "no"/"yes"
])
def test_missing_information_is_acknowledged_not_invented(tmp_path, question, expected):
    svc, _ = loaded(tmp_path)
    assert answer_from_memory(question, svc) == expected


@pytest.mark.parametrize("question", [
    "What is my favourite movie?", "Where did I go on holiday?", "Who is my manager?",
])
def test_unanswerable_memory_questions_go_to_the_agent(tmp_path, question):
    svc, _ = loaded(tmp_path)  # the index finds nothing above the threshold for these
    assert answer_from_memory(question, svc) is None


def test_list_everything(tmp_path):
    svc, _ = loaded(tmp_path, keys=("tea", "car"))
    assert answer_from_memory("What do you remember about me?", svc) == (
        "Here is what you've asked me to remember:\n- I prefer green tea over coffee\n- My car is a blue Honda City")
    empty = MemoryService(BackupStore(tmp_path / "empty.db"), ScriptedIndex(), tmp_path / "b")
    assert answer_from_memory("What do you know about me?", empty).startswith("I haven't saved any facts about you yet.")


def test_forgotten_fact_is_never_answered_even_from_a_stale_index_copy(tmp_path):
    svc, index = loaded(tmp_path, keys=("tea",))
    index.fail.add("remove")
    svc.forget(1)  # backup forgets; the index keeps a stale copy
    assert index.records  # the stale copy is still there
    assert answer_from_memory("What hot drink do I like?", svc) is None


def test_keyword_only_mode_needs_two_shared_words(tmp_path):
    svc = MemoryService(BackupStore(tmp_path / "b.db"), None, tmp_path / "backups", disabled_reason="off")
    svc.remember("I like jazz")
    svc.remember("My sister's name is Priya")
    assert svc.search("What hot drink do I like?", 5)  # the context search is loose ("like")...
    assert answer_from_memory("What hot drink do I like?", svc) is None  # ...but that is no answer
    assert answer_from_memory("What is my sister's name?", svc) == "You told me your sister's name is Priya."


def test_real_crewai_index_does_not_answer_unrelated_questions(tmp_path):
    """REAL CrewAI Memory + LanceDB (word-hashing embedder, min_relevance 0.5)."""
    ExplodingLLM.calls.clear()
    index = SemanticIndex(tmp_path, base_url="http://localhost:11434", embedding_model="fake",
                          llm_factory=ExplodingLLM, embedder=hash_embedder, check_model=False)
    svc = MemoryService(BackupStore(tmp_path / "memory_backup.db"), index, tmp_path / "backups")
    try:
        for k in ("tea", "sister", "car"):
            svc.remember(*FACTS[k])
        assert answer_from_memory("What is my favourite movie?", svc) is None
        # The word-hashing embedder only sees shared words, so this question shares
        # several with the fact (real embeddings also match paraphrases; see ScriptedIndex).
        assert answer_from_memory("What is my sister's name and where does she live?", svc) == (
            "You told me your sister's name is Priya and she lives in Pune.")
    finally:
        svc.close()
    assert ExplodingLLM.calls == []


# --- through the chat ---

class RecordingAssistant:
    instances: list = []

    def __init__(self, provider, tools_factory):
        self.calls = []
        RecordingAssistant.instances.append(self)

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        self.calls.append({"request": request, "memory": memory_context})
        return f"model answer to: {request}"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    RecordingAssistant.instances = []
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    monkeypatch.setenv("GROQ_API_KEY", "gsk_FAKE_FOR_PREFLIGHT_ONLY")  # never called


def run(workspace, lines, provider=LOCAL, settings=SETTINGS):
    index = ScriptedIndex()
    store = BackupStore(workspace / "memory_backup.db")
    for text, cat in FACTS.values():
        f, _ = store.add_fact(text, cat)
        index.upsert(f.uid, text, cat)
        store.mark_synced(f.uid)
    inputs, out = iter(lines), []

    def read(_prompt):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    chat.run_chat(settings, provider, read=read, write=out.append, assistant_factory=RecordingAssistant,
                  workspace=workspace, index_factory=lambda *a: index)
    return "\n".join(out), RecordingAssistant.instances[-1].calls


def test_chat_answers_recall_questions_without_the_model(tmp_path):
    out, calls = run(tmp_path, ["What hot drink do I like?", "Where does my sibling live?", "exit"])
    assert calls == []
    assert "agent> You told me you prefer green tea over coffee. I haven't saved whether it's hot or cold." in out
    assert "agent> You told me your sister's name is Priya and she lives in Pune." in out


def test_chat_keeps_complex_and_unrelated_requests_on_the_agent(tmp_path):
    out, calls = run(tmp_path, ["Can I order chicken for dinner?", "What is the capital of France?",
                                "What is my favourite movie?", "Plan my week around my gym schedule", "exit"])
    assert [c["request"] for c in calls] == ["Can I order chicken for dinner?", "What is the capital of France?",
                                            "What is my favourite movie?", "Plan my week around my gym schedule"]
    assert "agent> model answer to: What is my favourite movie?" in out


def test_direct_answer_is_kept_in_history_once(tmp_path):
    run(tmp_path, ["When is my teeth check-up?", "exit"])
    turns = BackupStore(tmp_path / "memory_backup.db").recent_turns(5)
    assert [(t.role, t.content) for t in turns] == [
        ("user", "When is my teeth check-up?"),
        ("assistant", "You told me your dentist appointment is on Monday at 10am."),
    ]


def test_remote_provider_gets_nothing_for_a_direct_answer(tmp_path):
    out, calls = run(tmp_path, ["What vehicle do I drive?", "exit"], provider=GROQ)
    assert calls == []  # answered locally; nothing sent to groq
    assert "agent> You told me your car is a blue Honda City." in out


def test_sqlite_only_engine_still_answers_with_strong_keyword_matches(tmp_path):
    settings = dataclasses.replace(SETTINGS, memory=MemorySettings(engine="sqlite"))
    out, calls = run(tmp_path, ["What is my sister's name?", "What hot drink do I like?", "exit"], settings=settings)
    assert "agent> You told me your sister's name is Priya and she lives in Pune." in out
    assert [c["request"] for c in calls] == ["What hot drink do I like?"]  # no strong keyword match -> agent
