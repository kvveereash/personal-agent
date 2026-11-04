"""G1b.4: the cloud gateway's local-only check (ChatSession._handled_locally) now reads its matchers from the
capability registry. Its decisions must be exactly those of the code before G1b, kept here word for word as
legacy_handled_locally: on the routing corpus, every registry example, the cloud-gateway test messages, a set of
hand-picked edge cases and several thousand random requests, in sessions with and without memory and on the
hosted app. Offline."""
import random

import pytest
import routing_baseline as baseline
from memfakes import FakeIndex
from test_cloud_gateway import GENERIC, PRIVATE

import personal_agent.chat as chat
from personal_agent.about import about_kind
from personal_agent.calculator import parse_calculation
from personal_agent.capabilities import REGISTRY
from personal_agent.chat import EXIT_WORDS, _match_command, parse_remember_that
from personal_agent.note_commands import parse_note_request
from personal_agent.planner import is_planning_request
from personal_agent.research import is_research_request, verification_request
from personal_agent.research_save import parse_research_task
from personal_agent.todo_commands import parse_todo_request


def legacy_handled_locally(session, message: str) -> bool:
    """ChatSession._handled_locally as it was at 7d71627, before the registry."""
    command = " ".join(message.lower().split())
    return bool(command == "help" or command in EXIT_WORDS or _match_command(command, message, session.commands)
                or parse_remember_that(message) or about_kind(message) or parse_todo_request(message, session.todos)
                or parse_note_request(message) or verification_request(message) or is_research_request(message)
                or is_planning_request(message) or parse_research_task(message)
                or parse_calculation(message) is not None)


EDGE_CASES = [
    "", " ", "HELP", " help ", "Help me", "exit now", "Quit", "memory status please", "memory restore", "MEMORY BACKUP",
    "clear history now", "remember that", "Remember that I like jazz.", "who are you", "WHAT CAN YOU DO?!",
    "add milk", "add milk to my to-dos", "complete #0", "delete #3 and #4", "save a note called x:", "read note",
    "verify", "verify this", "research", "research tea", "look it up online", "plan", "plan my day", "plan my week",
    "what is 1+1", "1+1", "1,5 + 1", "calculate", "10:30", "98765-43210", "/cloud hi", "/backup hi", "yes", "no",
    "find articles about tea", "find reviews of the new phone and add them to my to-dos", "tick off milk",
    "what do you remember about me?", "Summarise my notes", GENERIC, PRIVATE["turn"], PRIVATE["todo"], PRIVATE["fact"],
]
PIECES = ["remember that", "add", "to my to-dos", "show", "my to-dos", "complete", "#1", "delete", "note", "save",
          "a note called", "read note", "list my notes", "verify", "research", "look up", "online", "plan my day",
          ":", "gym", "1h", "what is", "15%", "of 240", "2^10", "calculate", "help", "memory status", "clear history",
          "who are you", "what can you do", "articles", "sources", "and save them", "?", "the", "tea", "milk", "yes",
          "exit", "please", "my", "find", "reviews", "about", "budget"]


def corpus():
    rng = random.Random(20261104)
    texts = [r for _s, r in baseline.CORPUS] + EDGE_CASES
    texts += [e.request for cap in REGISTRY for e in cap.examples + cap.not_examples]
    texts += [" ".join(rng.choice(PIECES) for _ in range(rng.randint(1, 6))) for _ in range(3000)]
    return list(dict.fromkeys(texts))


@pytest.fixture(params=["memory", "no-memory", "hosted"])
def session(request, tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["qwen3.5:2b"])
    monkeypatch.setenv("GROQ_API_KEY", baseline.FAKE_KEY)
    monkeypatch.setenv("GROQ_DEMO_API_KEY", baseline.DEMO_KEY)
    if request.param == "hosted":
        s = baseline._session("hosted", tmp_path, [])
    else:
        settings = baseline._private_settings(web=True)
        s = chat.ChatSession(settings, settings.providers["ollama-local"], lambda q: False, lambda _t: None,
                             assistant_factory=baseline.StandIn, workspace=tmp_path,
                             index_factory=lambda *_: FakeIndex(), memory=request.param == "memory")
    s.todos.add("buy milk")  # the to-do parser reads the store ("tick off buy milk")
    yield s
    s.close()


def test_the_local_only_decisions_are_the_same_as_before(session):
    texts = corpus()
    assert len(texts) > 2500
    different = [t for t in texts if session._handled_locally(t) != legacy_handled_locally(session, t)]
    assert different == []


def test_both_answers_are_seen_so_the_comparison_means_something(session):
    answers = {session._handled_locally(t) for t in corpus()}
    assert answers == {True, False}
