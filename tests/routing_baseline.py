"""The routing baseline (G1b): how today's code answers a fixed corpus of requests, recorded before the capability
registry changes anything, and compared after every G1b milestone (test_routing_baseline.py).

For each request, in three configurations (private app with web research on and with it off, and the hosted app),
it records: the route (ChatSession._route), the reply's kind, which stand-in model methods were used, whether the
cloud gateway would keep the message on this computer (_handled_locally), and how many confirmations were asked.
Offline: a stand-in model, a fake web, the network blocked, a temporary workspace per request.

Record it again only on purpose: PA_RECORD_ROUTING_BASELINE=1 python -m pytest tests/test_routing_baseline.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from memfakes import FakeIndex
from test_research import make_session as make_research
from webfakes import FakeWeb  # noqa: F401  (make_research uses it)

import personal_agent.chat as chat
from personal_agent import evals
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings

BASELINE_PATH = Path(__file__).parent / "baselines" / "routing_baseline.json"
CONFIGS = ("private-web", "private-noweb", "hosted")
FAKE_KEY = "gsk_FAKE_BASELINE_KEY_0123456789"
DEMO_KEY = "gsk_FAKE_DEMO_BASELINE_KEY_012345"

_ALLERGY = "remember that I'm allergic to shellfish"
# (setup messages, request). Setup messages run first in the same session and are not recorded.
CORPUS: tuple[tuple[tuple[str, ...], str], ...] = (
    # commands
    ((), "help"), ((), "exit"), ((), "quit"), ((), "memory status"), ((), "memory backup"), ((), "memory backups"),
    ((), "memory restore memory_backup_20260101-000000.db"), ((), "memory reindex"), ((), "clear history"),
    ((), "/cloud Explain how rainbows form in one sentence."),
    ((), "/backup Explain how rainbows form in one sentence."),
    # code routes
    ((), "remember that I prefer green tea"), ((), "remember that my favourite city is Lisbon"),
    ((), "who are you?"), ((), "what can you do?"), ((), "What is your name?"), ((), "What features do you support?"),
    ((), "what is 15% of 240?"), ((), "calculate 12 * (3 + 4)"), ((), "2^10"), ((), "84 ÷ 12"),
    ((), "add \"buy milk\" to my to-dos"), ((), "add a to-do called water the plants"), ((), "show my to-dos"),
    (("add \"buy milk\" to my to-dos",), "complete #1"), (("add \"buy milk\" to my to-dos",), "delete #1"),
    (("add \"buy milk\" to my to-dos",), "tick off buy milk"),
    (("add \"buy milk\" to my to-dos",), "mark buy milk as done"),
    ((), "save a note called ideas: try the new cafe"),
    (("save a note called ideas: try the new cafe",), "read note ideas"),
    ((), "list my notes"),
    # research and planner
    ((), "verify that the Moon has no air"), ((), "verify"), ((), "research the history of tea"),
    ((), "look up the boiling point of water online"),
    ((), "find articles about the history of tea and save them as a note"),
    ((), "plan my day: gym 1h, groceries 30m"), ((), "plan my day: gym, groceries"),
    (("add \"write the report\" to my to-dos",), "plan my day"),
    (("plan my day: gym 1h, groceries 30m",), "yes"), (("plan my day: gym 1h, groceries 30m",), "no"),
    # memory answers
    (("remember that I prefer green tea",), "what do you remember about me?"),
    (("remember that I prefer green tea",), "what do I prefer to drink?"),
    # chat and agent
    ((), "hi"), ((), "tell me a joke"), ((), "what is a black hole?"), ((), "I'm tired"),
    ((), "In one sentence, what is DNA?"), ((), "summarise my notes"),
    ((), "Put two things on my list for me: email Priya about the slides, and call the plumber."),
    (("add \"call the plumber\" to my to-dos",), "Remove the to-do about the plumber."),
    ((), "forget memory #2"), ((), "remind me to call the bank tomorrow"), ((), "what is 2 + 2 in binary?"),
    ((), "calculate my budget for the trip"), ((), "2026-11-03"), ((), "3-2"), ((), "what is love"),
    ((), "help me plan my day"), ((), "who is the president?"), ((), "what can you tell me about mars?"),
    ((), "Suggest a snack and a drink for my afternoon break."), ((), "what's the weather in Porto tomorrow?"),
    ((), "add 2 + 2 to my to-dos"), ((), "remember that 2 + 2 = 4"), ((), "save a note called sums: 2 + 2"),
)
# G1c.3b.8: food choices with an allergy saved (restricted by code), and their near misses
_FOOD_CHOICES = ("Pho or a burrito?", "What should I cook tonight?", "Which should I choose?", "Can I eat this?")
CORPUS += tuple(((_ALLERGY,), request) for request in _FOOD_CHOICES + (
    "Should I learn React or Vue for my next project?", "What is pho?")) + (((), "What should I cook tonight?"),)
# the requests the old chain sent to a model and the registry now answers by code (the food-choice step)
RESTRICTED_FOOD = frozenset(((_ALLERGY,), request) for request in _FOOD_CHOICES)


class StandIn:
    """A stand-in model: every use is recorded; it never answers from the network."""
    used: list = []

    def __init__(self, provider, tools_factory):
        self.tools_factory = tools_factory

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        StandIn.used.append("ask")
        return "stand-in agent answer"

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        StandIn.used.append("chat")
        return "stand-in chat answer"

    def plan(self, request, *args, **kwargs):
        StandIn.used.append("plan")
        return "1. Gym\n2. Groceries"

    def research(self, request, tools):
        StandIn.used.append("research")
        return "stand-in research answer"


def _private_settings(web: bool):
    env = {"GROQ_API_KEY": FAKE_KEY, "PERSONAL_AGENT_WEB_CONTACT": "tester@example.com"}
    settings = load_settings(DEFAULT_CONFIG_PATH, env=env)
    from dataclasses import replace
    return replace(settings, web=replace(settings.web, enabled=web, contact="tester@example.com"),
                   memory=replace(settings.memory, engine="sqlite"))


def _session(config: str, workspace: Path, asked: list):
    confirm = lambda question: asked.append(question) or False  # noqa: E731  (every confirmation answered No)
    if config == "hosted":
        from personal_agent.demo.config import DemoLimits
        from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
        from personal_agent.demo.sandbox import new_sandbox
        from personal_agent.demo.session import DemoChatSession
        limits = DemoLimits()
        box = new_sandbox(workspace)
        s = DemoChatSession(box, confirm, lambda _t: None, limits, SessionQuota(200),
                            DailyLedger(workspace / "usage.json", 1000), Concurrency(4), assistant_factory=StandIn,
                            research_factory=lambda web: make_research()[0])
    else:
        settings = _private_settings(config == "private-web")
        s = chat.ChatSession(settings, settings.providers["ollama-local"], confirm, lambda _t: None,
                             assistant_factory=StandIn, workspace=workspace, index_factory=lambda *_: FakeIndex(),
                             research_factory=lambda web: make_research()[0])
    s.keep_warm = lambda provider: False
    return s


def observe(config: str, setup: tuple[str, ...], request: str) -> dict:
    """What today's code does with one request in one configuration."""
    asked: list = []
    with tempfile.TemporaryDirectory() as tmp, evals.local_network_only():
        s = _session(config, Path(tmp), asked)
        try:
            for message in setup:
                s.reply(message)
            StandIn.used, asked[:] = [], []
            handled_locally = bool(s._handled_locally(request))
            result = s.reply(request)
            return {"route": s._route, "kind": result.kind, "model": list(StandIn.used),
                    "handled_locally": handled_locally, "confirmations": len(asked)}
        finally:
            s.close()


def key(config: str, setup: tuple[str, ...], request: str) -> str:
    return f"{config} | {' >> '.join(setup)}{' >> ' if setup else ''}{request}"


def observe_all() -> dict[str, dict]:
    return {key(c, setup, r): observe(c, setup, r) for c in CONFIGS for setup, r in CORPUS}


def setup_env() -> None:
    """The environment the configurations need: fake keys only, a temporary demo root, Ollama "running"."""
    os.environ.setdefault("GROQ_API_KEY", FAKE_KEY)
    os.environ["GROQ_DEMO_API_KEY"] = DEMO_KEY
    os.environ["PA_DEMO_ROOT"] = tempfile.mkdtemp(prefix="pa-baseline-demo-")
    chat.ollama_models = lambda *_: ["qwen3.5:2b"]


def record() -> None:
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(json.dumps(observe_all(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load() -> dict[str, dict]:
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
