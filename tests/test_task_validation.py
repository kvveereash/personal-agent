"""G2.2: deterministic validation of proposed task steps against the capability registry (task_validation.py),
offline. Every registered capability, the not-a-step classes, apps and conditions, the hosted minimal-tool policy,
privacy flow, argument schemas, the confirmation mapping and downgrades, dependencies and cycles, whole-plan
rejection, content-free records, and the hand-over to the G2.1 store. No model, tool, network or cloud is used."""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path

import pytest

import personal_agent.task_validation as tv
from personal_agent import capabilities as caps
from personal_agent.capabilities import BY_ID, HOSTED, PRIVATE, REGISTRY, Confirmation, Execution, Privacy
from personal_agent.task_store import TaskStore, TransitionError
from personal_agent.task_validation import ProposedStep, ValidationContext, validate

ROOT = Path(__file__).resolve().parents[1]
ALL = frozenset({"web", "memory", "model_routes", "cloud", "backup_manual", "cli"})
PRIVATE_CTX = ValidationContext(PRIVATE, conditions=ALL)
HOSTED_CONDITIONS = frozenset({"web", "memory", "model_routes"})  # as test_capability_routes' "hosted"
NOT_STEPS = {
    "command.help": "command_not_a_step", "command.exit": "command_not_a_step",
    "memory.status": "command_not_a_step", "memory.backup": "command_not_a_step",
    "memory.backups": "command_not_a_step", "memory.restore": "command_not_a_step",
    "memory.reindex": "command_not_a_step", "history.clear": "command_not_a_step",
    "cloud.send": "cloud_not_a_step", "backup.send": "cloud_not_a_step",
    "plan.offer_reply": "session_reply_not_a_step", "food.choice_restricted": "restriction_not_a_step",
    "agent.general": "open_agent_not_a_step",
}
DATACLASS_ARGS = {
    "todos.add": {"action": "add", "title": "buy milk"}, "todos.list": {"action": "list"},
    "todos.complete": {"action": "complete", "todo_id": 1}, "todos.delete": {"action": "delete", "todo_id": 1},
    "notes.save": {"action": "create", "name": "ideas", "content": "try the new cafe"},
    "notes.read": {"action": "read", "name": "ideas"}, "notes.list": {"action": "list"},
    "research.task": {"query": "history of tea", "destination": None},
}


def good_args(cap) -> dict:
    if cap.tool_args:
        return dict(cap.tool_args[0])
    if cap.input_schema == "text:none":
        return {}
    if cap.input_schema.startswith("text:"):
        return {"text": "an example"}
    return dict(DATACLASS_ARGS[cap.id])


def step(sid, capability, arguments=None, depends_on=(), confirm=None, description=""):
    cap = BY_ID.get(capability)
    args = good_args(cap) if arguments is None and cap is not None else (arguments or {})
    return ProposedStep(sid, capability, args, tuple(depends_on), confirm, description)


def codes(result) -> list[tuple[str, int | None]]:
    return [(i.code, i.step) for i in result.errors]


# --- every registered capability ---

STEP_CAPS = [c for c in REGISTRY if c.id not in NOT_STEPS]


def test_every_capability_is_classified():
    assert len(REGISTRY) == 44 and len(STEP_CAPS) == 31
    assert set(NOT_STEPS) <= set(BY_ID)


@pytest.mark.parametrize("cap", STEP_CAPS, ids=lambda c: c.id)
def test_every_step_capability_validates_with_its_own_arguments(cap):
    result = validate([step("s", cap.id)], PRIVATE_CTX)
    assert result.ok, result.errors
    (only,) = result.steps
    assert only.capability == cap.id and only.required_confirm == tv.required_confirmation(cap)
    assert only.changes == cap.changes and only.idempotent == (not cap.changes)


@pytest.mark.parametrize("cap_id,reason", sorted(NOT_STEPS.items()))
def test_capabilities_that_can_never_be_steps_are_refused_with_their_reason(cap_id, reason):
    result = validate([step("s", cap_id, {})], PRIVATE_CTX)
    assert not result.ok and codes(result)[0] == (reason, 0)


def test_the_not_a_step_rules_come_from_registry_fields():
    for cap in REGISTRY:
        reason = tv._not_a_step(cap)
        if cap.execution == Execution.CLOUD:
            assert reason == "cloud_not_a_step"
        elif tuple(cap.request_types) == ("command",):
            assert reason == "command_not_a_step"
        assert (reason is not None) == (cap.id in NOT_STEPS), cap.id


@pytest.mark.parametrize("cap", [c for c in REGISTRY if c.tool_args], ids=lambda c: c.id)
def test_every_tool_s_registered_good_and_bad_arguments(cap):
    for good in cap.tool_args:
        assert tv.argument_problems(cap, good) == [], good
    for bad in cap.bad_tool_args:
        assert tv.argument_problems(cap, bad), bad


def test_changes_matches_the_code():
    # every capability that asks first changes something
    for cap in REGISTRY:
        if cap.confirmation == Confirmation.ASK:
            assert cap.changes, cap.id
    # a tool changes data exactly when build_tools hands it the actions list (it reports what it stored)
    source = inspect.getsource(__import__("personal_agent.tools", fromlist=["build_tools"]).build_tools)
    writers = set(re.findall(r"(\w+Tool)\([^()]*actions=actions", source))
    for cap in caps.TOOLS:
        assert BY_ID[cap.id].changes == (cap.handler.split(":")[1] in writers), cap.id
    assert {c.id for c in REGISTRY if c.changes} == caps.CHANGES


def test_route_actions_match_the_routes_own_parsers():
    from personal_agent.note_commands import parse_note_request
    from personal_agent.todo_commands import parse_todo_request
    for cap_id, action in tv.ROUTE_ACTIONS.items():
        parse = parse_todo_request if cap_id.startswith("todos.") else parse_note_request
        for example in BY_ID[cap_id].examples:
            if example.setup:
                continue
            parsed = parse(example.request)
            if parsed is not None:  # "tick off buy milk" needs the store to be recognised
                assert parsed.action == action, (cap_id, example.request)


def test_tool_groups_match_build_tools(tmp_path):
    from personal_agent.notes import NoteStore
    from personal_agent.todos import TodoStore
    from personal_agent.tools import build_tools
    todos, notes = TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes")
    for group in ("todos", "notes", "lookup"):
        built = {f"tool.{t.name}" for t in build_tools(todos, notes, groups=frozenset({group}), full_fallback=False)}
        assert built == {c for c, groups in tv.TOOL_GROUPS.items() if group in groups and
                         "memory" not in BY_ID[c].conditions}, group
    for group, condition in (("memory", "memory"), ("web", "web")):
        assert {c for c, g in tv.TOOL_GROUPS.items() if group in g} == \
               {c.id for c in caps.TOOLS if condition in c.conditions}
    assert set(tv.TOOL_GROUPS) == {c.id for c in caps.TOOLS}


# --- apps, conditions and entries ---

def test_unknown_capabilities_are_refused_without_echoing_the_name():
    result = validate([step("s", "tool.transfer_money_now", {})], PRIVATE_CTX)
    assert codes(result) == [("unknown_capability", 0)]
    assert "transfer" not in repr(result.errors) + repr(result.record())


def test_a_private_only_capability_is_refused_on_the_hosted_app(monkeypatch):
    assert not [c for c in STEP_CAPS if c.apps == frozenset({PRIVATE})]  # none today: the rule is ready for one
    private_only = dataclasses.replace(BY_ID["tool.list_todos"], apps=frozenset({PRIVATE}))
    monkeypatch.setitem(tv.BY_ID, "tool.list_todos", private_only)
    plan = [step("s", "tool.list_todos")]
    hosted = ValidationContext(HOSTED, conditions=HOSTED_CONDITIONS, objective="what's on my to-do list?")
    assert codes(validate(plan, hosted)) == [("not_in_app", 0)]
    assert validate(plan, PRIVATE_CTX).ok
    assert codes(validate([step("s", "cloud.send", {"text": "hi"})], hosted)) == [("cloud_not_a_step", 0)]


@pytest.mark.parametrize("capability,condition", [
    ("tool.search_web", "web"), ("research.answer", "web"), ("tool.remember_fact", "memory"),
    ("memory.answer", "memory"), ("chat.fast", "model_routes"), ("plan.day", "model_routes"),
])
def test_a_capability_whose_condition_does_not_hold_is_unavailable(capability, condition):
    context = ValidationContext(PRIVATE, conditions=ALL - {condition})
    result = validate([step("s", capability)], context)
    assert ("condition_unmet", 0) in codes(result)
    assert any(condition in i.detail for i in result.errors)


@pytest.mark.parametrize("entry", ["cloud", "backup"])
def test_cloud_and_backup_entries_run_no_task(entry):
    result = validate([step("s", "tool.list_todos")], ValidationContext(PRIVATE, entry=entry, conditions=ALL))
    assert codes(result) == [("entry_not_local", None)]


@pytest.mark.parametrize("context", [ValidationContext("public"), ValidationContext(PRIVATE, entry="satellite")])
def test_an_unknown_app_or_entry_is_refused(context):
    assert codes(validate([step("s", "tool.list_todos")], context))[0] == ("invalid_app", None)


# --- the hosted minimal-tool policy (G0.3c) ---

def hosted(objective: str) -> ValidationContext:
    return ValidationContext(HOSTED, conditions=HOSTED_CONDITIONS, objective=objective)


def test_hosted_tool_steps_follow_minimal_tool_groups():
    plan = [step("add", "tool.add_todo"), step("search", "tool.search_web")]
    result = validate(plan, hosted("add buy eggs to my to-dos"))
    assert codes(result) == [("hosted_tool_not_offered", 1)]  # nothing in the objective asks for the web
    assert validate(plan, hosted("look up the best eggs online and add them to my to-dos")).ok
    assert validate(plan, PRIVATE_CTX).ok  # the private app has no minimal-tool rule


def test_a_hosted_general_question_gets_no_tool_steps_but_a_model_step_is_fine():
    assert codes(validate([step("s", "tool.list_todos")], hosted("why is the sky blue?"))) == \
        [("hosted_tool_not_offered", 0)]
    assert validate([step("s", "chat.fast")], hosted("why is the sky blue?")).ok


def test_hosted_lookup_offers_only_the_read_only_tools():
    objective = "what's still open for me today?"
    assert validate([step("s", "tool.list_todos"), step("t", "tool.list_notes")], hosted(objective)).ok
    assert codes(validate([step("s", "tool.delete_todo")], hosted(objective))) == [("hosted_tool_not_offered", 0)]


# --- privacy ---

def test_private_data_never_flows_into_a_web_step():
    plan = [step("read", "tool.read_note"), step("search", "tool.search_web", depends_on=("read",))]
    result = validate(plan, PRIVATE_CTX)
    assert codes(result) == [("private_data_to_web", 1)]
    chained = [step("read", "tool.list_memories"), step("think", "chat.fast", depends_on=("read",)),
               step("fetch", "tool.fetch_webpage", depends_on=("think",))]
    assert codes(validate(chained, PRIVATE_CTX)) == [("private_data_to_web", 2)]  # also through another step


def test_web_first_then_saving_is_allowed():
    plan = [step("search", "tool.search_web"), step("save", "tool.create_note", depends_on=("search",)),
            step("independent", "tool.list_todos")]
    result = validate(plan, PRIVATE_CTX)
    assert result.ok and [s.id for s in result.steps] == ["search", "save", "independent"]


# --- arguments ---

def test_arguments_must_fit_the_schema():
    cases = [
        ("tool.add_todo", {"title": "milk", "priority": "high"}, "1 unknown field(s)"),
        ("tool.complete_todo", {"todo_id": "3"}, "todo_id: invalid"),
        ("tool.delete_todo", {"todo_id": True}, "todo_id: invalid"),
        ("todos.list", {"action": "delete", "todo_id": 3}, "action: must be list"),
        ("todos.add", {"title": "milk"}, "action: required"),
        ("notes.save", {"action": "create", "name": 7, "content": "x"}, "name: wrong type"),
        ("calc.arithmetic", {"text": ""}, "text: one non-empty string"),
        ("calc.arithmetic", {"expression": "2+2"}, "text: one non-empty string"),
        ("about.identity", {"text": "who"}, "takes no arguments"),
        ("tool.list_todos", ["not", "a", "dict"], "not an object"),
    ]
    for capability, arguments, problem in cases:
        result = validate([ProposedStep("s", capability, arguments)], PRIVATE_CTX)
        assert ("invalid_arguments", 0) in codes(result), capability
        assert any(problem in i.detail for i in result.errors), (capability, result.errors)


def test_argument_problems_never_contain_the_values():
    secret = "my bank PIN is 4417"
    result = validate([ProposedStep("s", "tool.add_todo", {"title": "", "note": secret}),
                       ProposedStep("t", "tool.complete_todo", {"todo_id": secret})], PRIVATE_CTX)
    assert not result.ok
    assert "4417" not in repr(result.errors) and "PIN" not in repr(result.errors) and "note" not in repr(result.errors)


# --- confirmation ---

def test_the_confirmation_mapping_over_the_whole_registry():
    for cap in STEP_CAPS:
        expected = "step" if cap.confirmation in (Confirmation.ASK, Confirmation.APPROVE) else \
            "task" if cap.changes else "none"
        assert tv.required_confirmation(cap) == expected, cap.id
    by_level = {level: sorted(c.id for c in STEP_CAPS if tv.required_confirmation(c) == level)
                for level in tv.CONFIRM_LEVELS}
    assert by_level["step"] == ["todos.delete", "tool.delete_todo", "tool.forget_memory", "tool.update_memory"]
    assert by_level["task"] == ["memory.remember", "notes.save", "research.task", "todos.add", "todos.complete",
                                "tool.add_todo", "tool.complete_todo", "tool.create_note", "tool.remember_fact"]
    assert "tool.list_todos" in by_level["none"] and "tool.search_web" in by_level["none"]


def test_read_only_steps_never_ask():
    result = validate([step("s", "tool.list_todos", confirm="step"), step("t", "tool.search_web", confirm="task")],
                      PRIVATE_CTX)
    assert result.ok and [s.confirm for s in result.steps] == ["none", "none"]
    assert [(n.code, n.step) for n in result.notes] == [("confirmation_not_needed", 0), ("confirmation_not_needed", 1)]


def test_task_level_changes_and_a_stronger_proposal():
    result = validate([step("a", "tool.add_todo"), step("b", "tool.create_note", confirm="task"),
                       step("c", "tool.complete_todo", confirm="step")], PRIVATE_CTX)
    assert result.ok and [s.confirm for s in result.steps] == ["task", "task", "step"]
    assert [(n.code, n.step) for n in result.notes] == [("confirmation_raised", 2)]


@pytest.mark.parametrize("capability,proposed", [
    ("tool.delete_todo", "task"), ("tool.delete_todo", "none"), ("tool.forget_memory", "task"),
    ("tool.update_memory", "none"), ("todos.delete", "task"), ("tool.add_todo", "none"), ("notes.save", "none"),
])
def test_a_confirmation_can_never_be_downgraded(capability, proposed):
    result = validate([step("s", capability, confirm=proposed)], PRIVATE_CTX)
    assert codes(result) == [("confirmation_downgrade", 0)]


def test_an_unknown_confirmation_is_refused():
    assert codes(validate([step("s", "tool.add_todo", confirm="auto")], PRIVATE_CTX)) == [("unknown_confirmation", 0)]


def test_validation_never_approves_anything(tmp_path):
    result = validate([step("list", "tool.list_todos"), step("add", "tool.add_todo", depends_on=("list",)),
                       step("delete", "tool.delete_todo", depends_on=("list",))], PRIVATE_CTX)
    store = TaskStore(tmp_path / "tasks.db")
    task = store.create_task("Tidy my list", result.step_specs())
    assert store.submit(task.id).status == "awaiting_confirmation"  # the person must still say yes
    assert store.get_task(task.id).approved_at is None
    store.approve(task.id)
    store.start(task.id)
    listed, add, delete = store.steps(task.id)
    assert (listed.confirm, add.confirm, delete.confirm) == ("none", "task", "step")
    store.start_step(listed.id)
    store.succeed_step(listed.id, {"listed": 0}, effect="none")
    with pytest.raises(TransitionError, match="not been approved"):
        store.start_step(delete.id)  # the task's yes never covers a step that asks on its own
    store.start_step(add.id)


# --- dependencies and step ids ---

@pytest.mark.parametrize("plan,expected", [
    ([step("a", "tool.list_todos", depends_on=("ghost",))], [("missing_dependency", 0)]),
    ([step("a", "tool.list_todos", depends_on=("a",))], [("self_dependency", 0)]),
    ([step("a", "tool.list_todos", depends_on=("b",)), step("b", "tool.list_notes", depends_on=("a",))],
     [("dependency_cycle", 0), ("dependency_cycle", 1)]),
    ([step("a", "tool.list_todos", depends_on=("c",)), step("b", "tool.list_notes", depends_on=("a",)),
      step("c", "chat.fast", depends_on=("b",)), step("d", "tool.add_todo")],
     [("dependency_cycle", 0), ("dependency_cycle", 1), ("dependency_cycle", 2)]),
    ([step("a", "tool.list_todos"), step("a", "tool.list_notes")], [("duplicate_step_id", 1)]),
    ([step("", "tool.list_todos")], [("invalid_step_id", 0)]),
    ([ProposedStep("a", "tool.list_todos", {}, "b")], [("invalid_definition", 0)]),
])
def test_invalid_dependencies_and_ids(plan, expected):
    assert codes(validate(plan, PRIVATE_CTX)) == expected


def test_a_valid_plan_comes_back_in_dependency_order():
    plan = [step("save", "tool.create_note", depends_on=("fetch",)), step("search", "tool.search_web"),
            step("fetch", "tool.fetch_webpage", depends_on=("search",)), step("todo", "tool.add_todo",
                                                                               depends_on=("save",))]
    result = validate(plan, PRIVATE_CTX)
    assert [s.id for s in result.steps] == ["search", "fetch", "save", "todo"]
    specs = result.step_specs()
    assert [s.depends_on for s in specs] == [(), (0,), (1,), (2,)]
    assert [s.capability for s in specs] == ["tool.search_web", "tool.fetch_webpage", "tool.create_note",
                                             "tool.add_todo"]


# --- whole-plan rules ---

def test_one_bad_step_rejects_the_whole_plan():
    plan = [step("ok1", "tool.list_todos"), step("bad", "tool.delete_todo", confirm="none"),
            step("ok2", "tool.add_todo"), step("worse", "cloud.send", {"text": "hi"})]
    result = validate(plan, PRIVATE_CTX)
    assert not result.ok and result.steps == ()
    assert codes(result) == [("confirmation_downgrade", 1), ("cloud_not_a_step", 3)]
    with pytest.raises(ValueError):
        result.step_specs()


@pytest.mark.parametrize("plan,expected", [
    ([], [("empty_plan", None)]),
    (None, [("invalid_definition", None)]),
    ("tool.list_todos", [("invalid_definition", None)]),
    ([{"id": "a", "capability": "tool.list_todos"}], [("invalid_definition", 0)]),
    ([step(f"s{i}", "tool.list_todos") for i in range(21)], [("too_many_steps", None)]),
])
def test_empty_and_invalid_plans(plan, expected):
    assert codes(validate(plan, PRIVATE_CTX)) == expected


def test_the_step_limit_follows_the_context_and_never_passes_the_store_s():
    plan = [step(f"s{i}", "tool.list_todos") for i in range(5)]
    assert codes(validate(plan, ValidationContext(PRIVATE, conditions=ALL, max_steps=4))) == [("too_many_steps", None)]
    big = [step(f"s{i}", "tool.list_todos") for i in range(51)]
    assert codes(validate(big, ValidationContext(PRIVATE, conditions=ALL, max_steps=500))) == \
        [("too_many_steps", None)]


# --- records ---

def test_the_record_is_content_free():
    canary = "Dr Okafor 07700 900417"
    plan = [ProposedStep(f"{canary} step", "tool.add_todo", {"title": canary}, (), None, canary),
            ProposedStep("second", "tool.search_web", {"query": canary}, (f"{canary} step",)),
            ProposedStep("third", f"tool.{canary}", {"x": canary})]
    for result in (validate(plan, ValidationContext(PRIVATE, conditions=ALL, objective=canary)),
                   validate(plan[:1], ValidationContext(HOSTED, conditions=HOSTED_CONDITIONS, objective=canary))):
        text = repr(result.record()) + repr(result.errors) + repr(result.notes)
        for part in ("Okafor", "07700", "900417"):
            assert part not in text, part
    record = validate(plan[:1], PRIVATE_CTX).record()
    assert record == {"ok": True, "app": "private", "entry": "local", "steps": 1, "capabilities": ["tool.add_todo"],
                      "confirm": {"none": 0, "task": 1, "step": 0}, "errors": [], "notes": [], "error_steps": []}


def test_every_reason_code_is_declared():
    source = (ROOT / "src" / "personal_agent" / "task_validation.py").read_text(encoding="utf-8")
    used = set(re.findall(r'Issue\("([a-z_]+)"', source)) | set(tv.NOT_STEP_ROUTES.values()) | \
        {"cloud_not_a_step", "command_not_a_step", "open_agent_not_a_step", "confirmation_not_needed",
         "confirmation_raised", "empty_plan", "invalid_definition"}
    assert used <= tv.ERROR_CODES | tv.NOTE_CODES
    assert not tv.ERROR_CODES & tv.NOTE_CODES


# --- boundaries ---

def test_validation_imports_no_model_network_or_execution_code():
    text = (ROOT / "src" / "personal_agent" / "task_validation.py").read_text(encoding="utf-8")
    for forbidden in ("litellm", "requests", "httpx", "crewai", "personal_agent.llm", "personal_agent.agent",
                      "personal_agent.chat", "personal_agent.tools", "cloud_gateway", "personal_agent.web"):
        assert f"import {forbidden}" not in text and f"from {forbidden}" not in text, forbidden
    src = ROOT / "src" / "personal_agent"
    imports = re.compile(r"^\s*(?:from\s+personal_agent(?:\.task_validation|\s+import\s+[^\n]*task_validation)"
                         r"|import\s+personal_agent\.task_validation)", re.MULTILINE)
    users = {p.name for p in src.rglob("*.py") if p.name != "task_validation.py"
             and imports.search(p.read_text(encoding="utf-8"))}
    assert users <= {"decomposition.py", "task_permissions.py", "task_executor.py", "task_runners.py",
                     "task_service.py"}  # the task engine only (G2.3+); no chat route imports it


def test_the_registry_change_is_only_the_changes_flag():
    assert [f.name for f in dataclasses.fields(caps.Capability)][-1] == "changes"
    assert all(isinstance(c.changes, bool) for c in REGISTRY)
    assert sum(c.changes for c in REGISTRY) == 18
    assert Privacy.PRIVATE_DATA in {BY_ID[c].privacy for c in caps.CHANGES}
