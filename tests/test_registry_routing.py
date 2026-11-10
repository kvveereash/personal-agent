"""G1b.5: ChatSession._ask routes by the capability registry's top-level steps. Checked here against the hand-written
chain it replaced (legacy_router.py, a verbatim copy): the same route, reply, model use, confirmations and stores for
every request of the routing corpus, for requests that match several steps at once, and in every configuration
(private app with and without web research, hosted app). Plus the registry's step table itself. Offline."""
import dataclasses
import re
import types
from pathlib import Path

import pytest
import routing_baseline as baseline
from legacy_router import legacy_ask

import personal_agent.capabilities as caps
import personal_agent.chat as chat
from personal_agent.capabilities import FALLBACK_STEP, REGISTRY, Execution, route_steps

BACKUP_STAMP = re.compile(r"memory_backup-\d{8}-\d{6}(?:-\d{1,3})?\.db")  # memory_service.BACKUP_NAME
LEGACY_ORDER = ("plan_offer", "remember", "about", "calculator", "todos", "notes", "verify", "research_task",
                "research", "planner", "memory_answer", "chat", "agent")
# G1c.3b.8: the one step added since: food choices with an allergy known, by code, before any step that asks a model
ORDER = LEGACY_ORDER[:6] + ("food_choice",) + LEGACY_ORDER[6:]

# Requests that more than one step could take: the earlier step must win, as in the old chain.
MULTI = [
    ((), "remember that 2 + 2 = 4"),  # remember before the calculator
    ((), "remember that I want to research the history of tea"),  # remember before research
    ((), "add 2 + 2 to my to-dos"),  # to-dos before the calculator? the calculator leaves it, the to-do parser takes it
    ((), "what is 15% of 240?"),  # the calculator before chat
    ((), "what can you do?"),  # about before chat
    ((), "verify the research on green tea"),  # verify before research
    ((), "research the history of tea and save it as a note"),  # the research task before research
    ((), "find articles about how to plan my day"),  # the research task before the planner
    ((), "research how to plan my day"),  # research before the planner
    ((), "plan my day: research tea, gym"),  # the planner
    (("remember that I prefer green tea",), "what do you remember about me?"),  # memory answer before the agent
    (("remember that I prefer green tea",), "remember that I prefer black tea"),
    (("plan my day: gym 1h, groceries 30m",), "yes"),  # the plan offer before everything
    (("plan my day: gym 1h, groceries 30m",), "remember that yes is my answer"),  # an offer, then another message
    (("plan my day: gym 1h, groceries 30m",), "show my to-dos"),
    (('add "buy milk" to my to-dos',), "tick off buy milk"),
    (("save a note called ideas: try the new cafe",), "read note ideas"),
    ((), "hi, what can you do?"), ((), "tell me about the history of tea"), ((), "who are you and what is 2+2?"),
]


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", baseline.FAKE_KEY)
    monkeypatch.setenv("GROQ_DEMO_API_KEY", baseline.DEMO_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "demo"))
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["qwen3.5:2b"])


def run(config, setup, request, tmp_path, legacy: bool) -> dict:
    """One request in a fresh session, routed by the old chain or the registry, and everything it did."""
    asked: list = []
    import tempfile
    root = tmp_path / ("legacy" if legacy else "registry")
    root.mkdir(exist_ok=True)
    workspace = Path(tempfile.mkdtemp(dir=root))  # a fresh folder for every run
    s = baseline._session(config, workspace, asked)
    if legacy:
        s._ask = types.MethodType(legacy_ask, s)
    try:
        for message in setup:
            s.reply(message)
        baseline.StandIn.used, asked[:] = [], []
        result = s.reply(request)
        facts = [f.content for f in s.service.list()] if s.service is not None else []
        text = result.text  # the session's own folder appears in some replies ("memory status"): not routing
        for folder in sorted({str(workspace), str(workspace.resolve()), workspace.as_posix()}, key=len, reverse=True):
            text = text.replace(folder, "<workspace>")
        # "memory backup" names its file by the clock, to the second: the old and new runs can fall either side of
        # a second boundary (seen in the full suite). Only the stamp is replaced; the rest of the reply is compared.
        text = BACKUP_STAMP.sub("memory_backup-<stamp>.db", text)
        return {"route": s._route, "kind": result.kind, "text": text, "model": list(baseline.StandIn.used),
                "confirmations": len(asked), "todos": [(t.title, t.done) for t in s.todos.list(include_done=True)],
                "notes": sorted(s.notes.list()), "facts": facts, "corrections": list(s._corrections),
                "plan_offer": s._plan_offer}
    finally:
        s.close()


@pytest.mark.parametrize("config", baseline.CONFIGS)
def test_the_registry_router_does_what_the_old_chain_did(config, tmp_path):
    with chat_network_blocked():
        for setup, request in list(baseline.CORPUS) + MULTI:
            old = run(config, setup, request, tmp_path, legacy=True)
            new = run(config, setup, request, tmp_path, legacy=False)
            if (setup, request) in baseline.RESTRICTED_FOOD:  # G1c.3b.8: the one deliberate difference
                assert old["model"] and new["model"] == [] and new["route"] == "code", (config, request)
                assert new["text"].startswith("You told me you're allergic to shellfish"), (config, request)
                assert {k: v for k, v in new.items() if k not in ("route", "text", "model")} == {
                    k: v for k, v in old.items() if k not in ("route", "text", "model")}, (config, request)
                continue
            assert new == old, (config, setup, request)


@pytest.mark.parametrize("config", baseline.CONFIGS)
def test_requests_that_match_several_steps_go_to_the_earliest(config, tmp_path):
    expected = {
        "remember that 2 + 2 = 4": "code", "add 2 + 2 to my to-dos": "code", "what is 15% of 240?": "calc",
        "what can you do?": "code",
    }
    with chat_network_blocked():
        for setup, request in MULTI:
            if request in expected and not setup:
                assert run(config, setup, request, tmp_path, legacy=False)["route"] == expected[request], request
    saved = run(config, (), "remember that 2 + 2 = 4", tmp_path, legacy=False)
    assert saved["facts"] == ["2 + 2 = 4"] and saved["model"] == []  # remembered, not calculated


def test_the_step_table_is_the_registry_s_and_keeps_the_old_order():
    assert route_steps() == ORDER and route_steps()[-1] == FALLBACK_STEP
    model_steps = ("verify", "research_task", "research", "planner", "chat", "agent")
    assert all(route_steps().index("food_choice") < route_steps().index(step) for step in model_steps)
    assert set(chat._ROUTE_METHODS) == set(route_steps())
    for step, method in chat._ROUTE_METHODS.items():
        assert callable(getattr(chat.ChatSession, method)), step


def test_only_explicit_top_level_capabilities_are_routes():
    routed = {c.id for c in REGISTRY if c.route_step is not None}
    assert routed == set(caps.TOP_LEVEL_ROUTES)
    assert not any(c.route_step for c in REGISTRY if c.execution in (Execution.TOOL, Execution.CLOUD))
    assert not any(c.route_step for c in REGISTRY if c.gateway == caps.Gateway.COMMAND)
    for cap in REGISTRY:
        if cap.route_step is not None:
            assert cap.route_order == caps.TOP_LEVEL_ROUTES[cap.id][0]


@pytest.mark.parametrize("change,message", [
    (lambda r: tuple(dataclasses.replace(c, route_order=99) if c.id == "todos.list" else c for c in r), "two orders"),
    (lambda r: tuple(dataclasses.replace(c, route_order=2) if c.route_step == "about" else c for c in r), "share"),
    (lambda r: tuple(dataclasses.replace(c, route_order=0) if c.route_step == "agent" else c for c in r), "last"),
])
def test_an_inconsistent_registry_is_refused(monkeypatch, change, message):
    monkeypatch.setattr(caps, "REGISTRY", change(caps.REGISTRY))
    with pytest.raises(ValueError, match=message):
        caps.route_steps()


def test_no_model_takes_part_in_routing(tmp_path):
    """Code routes reach no model at all; the router never asks one which route to take."""
    with chat_network_blocked():
        for setup, request in baseline.CORPUS:
            seen = run("private-web", setup, request, tmp_path, legacy=False)
            if seen["route"] in ("code", "calc"):
                assert seen["model"] == [], request


def chat_network_blocked():
    from personal_agent import evals
    return evals.local_network_only()
