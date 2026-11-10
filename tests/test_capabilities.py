"""G1b.1: the capability registry (capabilities.py) checked against the code it describes. Offline: no model, no
Ollama, no Streamlit, no network. Every field with a counterpart in the code is compared with it, so the registry
cannot drift silently: each tool, its schema and its confirmation; each command; each handler, matcher and schema
reference; and each example, which must be in the recorded routing corpus."""
import inspect
import json
import subprocess
import sys

import pytest
import routing_baseline as baseline
from memfakes import FakeIndex
from pydantic import BaseModel, ValidationError

import personal_agent.chat as chat
from personal_agent import capabilities as caps
from personal_agent import evals
from personal_agent.capabilities import BY_ID, REGISTRY, Confirmation, Execution, Gateway, Privacy, resolve
from personal_agent.cloud_gateway import BACKUP_PREFIX, CLOUD_PREFIX
from personal_agent.memory import BackupStore
from personal_agent.memory_service import MemoryService
from personal_agent.notes import NoteStore
from personal_agent.research import RequestLog
from personal_agent.todos import TodoStore
from personal_agent.tools import MEMORY_TOOL_NAMES, TOOL_NAMES, WEB_TOOL_NAMES, build_tools
from personal_agent.ui.page import ROUTE_CHIPS

KNOWN_CONDITIONS = {"web", "memory", "model_routes", "cloud", "backup_manual", "cli"}
TOOLS = [c for c in REGISTRY if c.execution == Execution.TOOL]


# --- shape ---

def test_ids_are_unique_and_dotted():
    ids = [c.id for c in REGISTRY]
    assert len(ids) == len(set(ids)) == len(BY_ID)
    assert all("." in i and i == i.lower() for i in ids)


def test_the_registry_covers_commands_routes_research_models_and_the_14_tools():
    by = {e: [c.id for c in REGISTRY if c.execution == e] for e in Execution}
    assert len(TOOLS) == 14 == len(TOOL_NAMES | MEMORY_TOOL_NAMES | WEB_TOOL_NAMES)
    assert {"command.help", "command.exit", "memory.status", "memory.backup", "memory.backups", "memory.restore",
            "memory.reindex", "history.clear", "cloud.send", "backup.send"} <= set(BY_ID)
    assert set(by[Execution.RESEARCH]) == {"verify.claim", "research.task", "research.answer"}
    assert set(by[Execution.MODEL]) == {"plan.day", "chat.fast", "agent.general"}
    assert set(by[Execution.CLOUD]) == {"cloud.send", "backup.send"}
    assert len(REGISTRY) == 44  # G1c.3b.8: food.choice_restricted


@pytest.mark.parametrize("cap", REGISTRY, ids=lambda c: c.id)
def test_every_capability_is_complete(cap):
    assert cap.name and cap.description and cap.request_types and cap.key
    assert isinstance(cap.execution, Execution) and isinstance(cap.privacy, Privacy)
    assert isinstance(cap.confirmation, Confirmation) and isinstance(cap.gateway, Gateway)
    assert cap.apps and cap.apps <= caps.BOTH
    assert set(cap.conditions) <= KNOWN_CONDITIONS
    assert cap.route in set(ROUTE_CHIPS) and cap.route in set(evals.ROUTES) | {"cloud"}
    assert (cap.gateway == Gateway.MATCHER) == (cap.gateway_matcher is not None)
    if cap.execution == Execution.TOOL:
        assert cap.tool_args and not cap.examples and cap.request_types == ("tool-call",)
    else:
        assert cap.examples and not cap.tool_args
    if cap.execution == Execution.CODE:
        assert cap.route in ("code", "calc")
    if cap.execution == Execution.CLOUD:
        assert cap.privacy == Privacy.CLOUD_APPROVED and cap.confirmation == Confirmation.APPROVE


def test_importing_the_registry_imports_nothing_else():
    code = ("import sys, personal_agent.capabilities; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in "
            "('personal_agent','crewai','litellm','openai','streamlit','httpx','ollama')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout
    assert json.loads(out.replace("'", '"')) == ["personal_agent", "personal_agent.capabilities"]


# --- references resolve to real code ---

@pytest.mark.parametrize("cap", REGISTRY, ids=lambda c: c.id)
def test_every_reference_names_real_code(cap):
    assert resolve(cap.handler) is not None
    if cap.hosted_handler:
        assert resolve(cap.hosted_handler) is not None
    if cap.gateway_matcher:
        assert callable(resolve(cap.gateway_matcher))
    if cap.input_schema.startswith("text:"):
        assert cap.input_schema[5:]
    else:
        schema = resolve(cap.input_schema)
        assert inspect.isclass(schema)


# --- tools: the same 14, with the same schemas and confirmations ---

@pytest.fixture
def all_tools(tmp_path):
    from test_research import make_session as make_research
    service = MemoryService(BackupStore(tmp_path / "memory_backup.db"), FakeIndex(), tmp_path / "backups")
    research, _web = make_research()
    tools = build_tools(TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes"), facts=service,
                        research=research, research_log=RequestLog(request="x"))
    yield {t.name: t for t in tools}
    service.close()


def test_every_tool_has_one_capability_and_nothing_else_does(all_tools):
    assert set(all_tools) == {c.key for c in TOOLS}
    assert all(c.id == f"tool.{c.key}" for c in TOOLS)


@pytest.mark.parametrize("cap", TOOLS, ids=lambda c: c.id)
def test_each_tool_capability_matches_its_tool(cap, all_tools):
    tool = all_tools[cap.key]
    assert type(tool) is resolve(cap.handler)
    assert tool.args_schema is resolve(cap.input_schema)
    asks = "confirm" in type(tool).model_fields
    assert (cap.confirmation == Confirmation.ASK) == asks, "a tool that asks first must say so, and only then"
    web, memory = cap.key in WEB_TOOL_NAMES, cap.key in MEMORY_TOOL_NAMES
    assert ("web" in cap.conditions) == web and ("memory" in cap.conditions) == memory
    assert cap.privacy == (Privacy.PUBLIC_WEB if web else Privacy.PRIVATE_DATA)


@pytest.mark.parametrize("cap", TOOLS, ids=lambda c: c.id)
def test_tool_arguments_are_checked_by_their_schema(cap):
    schema: type[BaseModel] = resolve(cap.input_schema)
    for args in cap.tool_args:
        schema.model_validate(args)
    for args in cap.bad_tool_args:
        with pytest.raises(ValidationError):
            schema.model_validate(args)


# --- commands ---

def test_the_session_commands_are_exactly_the_registry_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["qwen3.5:2b"])
    settings = baseline._private_settings(web=False)
    s = chat.ChatSession(settings, settings.providers["ollama-local"], lambda q: False, lambda _t: None,
                         assistant_factory=baseline.StandIn, workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    try:
        session_commands = set(s.commands)
    finally:
        s.close()
    registry_commands = {c.key for c in REGISTRY if c.gateway == Gateway.COMMAND} - {"help", "exit"}
    assert session_commands == registry_commands
    assert BY_ID["command.exit"].key in chat.EXIT_WORDS and {"exit", "quit"} == set(chat.EXIT_WORDS)
    assert BY_ID["cloud.send"].key == CLOUD_PREFIX and BY_ID["backup.send"].key == BACKUP_PREFIX


def test_commands_that_change_data_ask_first():
    assert {c.id for c in REGISTRY if c.gateway == Gateway.COMMAND and c.confirmation == Confirmation.ASK} == {
        "memory.restore", "history.clear"}
    source = inspect.getsource(chat._memory_commands)
    assert source.count("confirm(") == 2  # clear history and memory restore, nothing else


# --- examples come from the recorded corpus ---

def test_every_example_is_in_the_routing_corpus():
    corpus = set(baseline.CORPUS)
    for cap in REGISTRY:
        for example in cap.examples + cap.not_examples:
            assert (example.setup, example.request) in corpus, (cap.id, example.request)


def test_the_local_only_matchers_are_the_ones_the_gateway_uses_today():
    source = inspect.getsource(chat.ChatSession._handled_locally)
    for cap in caps.gateway_matchers():
        name = cap.gateway_matcher.split(":")[1]
        assert name in source or "gateway_matchers" in source, cap.id
