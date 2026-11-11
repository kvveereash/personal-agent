"""G2.2: deterministic validation of a proposed task plan against the capability registry.

A plan (from a code template in G2.3, or a model's proposal) is a list of ProposedStep. validate() checks every step
and the plan as a whole, by code only, and returns a ValidationResult the executor (G2.5) can consume: either every
step is permitted and comes back in dependency order with its confirmation level, or nothing is permitted and every
problem is listed with a reason code. Nothing here runs a tool, calls a model, reads the person's data or sends
anything anywhere. A model never decides whether a capability is allowed.

What is checked, and where each rule comes from (capabilities.py unless named):
- the capability exists (BY_ID) and may be a step at all: not a Cloud or Backup send (Execution.CLOUD: one approved
  message through the gateway), not a session command (request_types ("command",)), not the open-ended agent (the
  fallback route), not a reply to a pending offer or a policy restriction (their route steps);
- it is in the requested app (apps) and its conditions hold in this configuration (conditions), as
  test_capability_routes.available() decides;
- the entry is "local": Cloud and Backup entries are one approved message with no tools;
- on the hosted app a tool step is offered only if routing.minimal_tool_groups() would offer its group for the task's
  objective (G0.3c), the same code the hosted agent uses;
- privacy: a step that reaches the public web never depends on a step that reads the person's data, so private data
  can never become a search query;
- arguments match the capability's input schema (the tool's pydantic model, the route's request dataclass, or the
  "text:" form), with no unknown fields;
- confirmation: the minimum level comes from the registry (Confirmation.ASK or APPROVE -> "step"; a capability that
  changes data -> "task"; otherwise "none"); a proposal may ask for more on a change, never less, and never asks for
  a read; nothing is ever approved here;
- dependencies name existing steps, never themselves, and form no cycle; step ids are unique.

Reason codes and the record are content-free: a step is named by its position in the proposal, a capability only by
its registry id, and an argument problem only by the schema's own field names.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field

from personal_agent.capabilities import (BY_ID, FALLBACK_STEP, HOSTED, PRIVATE, Capability, Confirmation, Execution,
                                         Privacy, resolve)
from personal_agent.task_store import HARD_MAX_STEPS, StepSpec

APPS = (PRIVATE, HOSTED)
ENTRIES = ("local", "cloud", "backup")
CONFIRM_LEVELS = ("none", "task", "step")  # as task_store.CONFIRM_KINDS, weakest first
MAX_TEXT_ARGUMENT = 2000

# Route steps that answer something other than a request for work: a reply to the planner's pending offer, and the
# allergy food-choice restriction (a fixed statement from code). Neither can be a step of a task.
NOT_STEP_ROUTES = {"plan_offer": "session_reply_not_a_step", "food_choice": "restriction_not_a_step"}

# The tool group each tool belongs to, as tools.build_tools builds them (tests check it against build_tools). The
# hosted app offers a tool only when routing.minimal_tool_groups names one of its groups; "lookup" is the read-only
# look at the person's own data.
TOOL_GROUPS: dict[str, frozenset[str]] = {
    "tool.add_todo": frozenset({"todos"}), "tool.list_todos": frozenset({"todos", "lookup"}),
    "tool.complete_todo": frozenset({"todos"}), "tool.delete_todo": frozenset({"todos"}),
    "tool.create_note": frozenset({"notes"}), "tool.read_note": frozenset({"notes"}),
    "tool.list_notes": frozenset({"notes", "lookup"}),
    "tool.remember_fact": frozenset({"memory"}), "tool.search_memory": frozenset({"memory"}),
    "tool.list_memories": frozenset({"memory", "lookup"}), "tool.update_memory": frozenset({"memory"}),
    "tool.forget_memory": frozenset({"memory"}),
    "tool.search_web": frozenset({"web"}), "tool.fetch_webpage": frozenset({"web"}),
}
# The action a parsed to-do or note route stands for (todo_commands.TodoRequest, note_commands.NoteRequest): a step
# naming todos.list may not carry a delete. Tests check each against the route's own parser.
ROUTE_ACTIONS = {"todos.add": "add", "todos.list": "list", "todos.complete": "complete", "todos.delete": "delete",
                 "notes.save": "create", "notes.read": "read", "notes.list": "list"}

# Every reason code validate() can give (errors), and the notes it can add (not errors).
ERROR_CODES = frozenset({
    "invalid_app", "entry_not_local", "empty_plan", "too_many_steps", "invalid_definition",
    "invalid_step_id", "duplicate_step_id", "unknown_capability", "not_in_app", "condition_unmet",
    "cloud_not_a_step", "command_not_a_step", "open_agent_not_a_step", "session_reply_not_a_step",
    "restriction_not_a_step", "hosted_tool_not_offered", "private_data_to_web", "invalid_arguments",
    "unknown_confirmation", "confirmation_downgrade", "missing_dependency", "self_dependency", "dependency_cycle",
    "invalid_description", "invalid_reference",
})
NOTE_CODES = frozenset({"confirmation_not_needed", "confirmation_raised"})


@dataclass(frozen=True)
class ProposedStep:
    """One step as proposed. id: unique in the plan; depends_on: ids of other steps; confirm: the proposer's level
    (None: the registry's)."""
    id: str
    capability: str
    arguments: dict = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    confirm: str | None = None
    description: str = ""


@dataclass(frozen=True)
class ValidationContext:
    """Where the task would run. conditions: the registry conditions that hold here ("web", "memory", "model_routes",
    "cloud", "backup_manual", "cli"). objective: the request, read by routing.minimal_tool_groups on the hosted app
    only; it stays in memory and is never recorded."""
    app: str
    entry: str = "local"
    conditions: frozenset[str] = frozenset()
    objective: str = ""
    max_steps: int = 20


@dataclass(frozen=True)
class Issue:
    """A problem (error) or a change made (note). step: the step's position in the proposal, or None for the plan.
    detail: code-written only (a registry id, a condition name, schema field names, positions)."""
    code: str
    step: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class ValidatedStep:
    index: int  # position in the proposal
    id: str
    capability: str
    arguments: dict
    depends_on: tuple[str, ...]
    confirm: str  # what the step will ask: at least required_confirm
    required_confirm: str  # the registry's minimum
    changes: bool
    idempotent: bool  # a step that changes nothing may be repeated; one that changes data is not, by default
    privacy: str
    execution: str
    description: str


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    steps: tuple[ValidatedStep, ...] = ()  # dependency order; empty unless ok
    errors: tuple[Issue, ...] = ()
    notes: tuple[Issue, ...] = ()
    app: str = ""
    entry: str = ""

    def step_specs(self) -> list[StepSpec]:
        """The steps as task_store.StepSpec, in order, ready for TaskStore.create_task. Only a valid plan has them;
        no confirmation is approved by this."""
        if not self.ok:
            raise ValueError("The plan was not validated; nothing may be stored or run from it.")
        position = {s.id: i for i, s in enumerate(self.steps)}
        return [StepSpec(s.description, s.capability, dict(s.arguments), tuple(position[d] for d in s.depends_on),
                         s.confirm, s.idempotent, ref_id=s.id, privacy=s.privacy) for s in self.steps]

    def record(self) -> dict:
        """For decision records: registry ids, counts and reason codes only; no objective, id, argument or text."""
        confirm = {level: sum(s.confirm == level for s in self.steps) for level in CONFIRM_LEVELS}
        return {"ok": self.ok, "app": self.app, "entry": self.entry, "steps": len(self.steps),
                "capabilities": [s.capability for s in self.steps], "confirm": confirm,
                "errors": sorted({i.code for i in self.errors}), "notes": sorted({i.code for i in self.notes}),
                "error_steps": sorted({i.step for i in self.errors if i.step is not None})}


def required_confirmation(cap: Capability) -> str:
    """The least a step must ask, from the registry: a capability that asks first (or needs approval) asks on its own;
    one that changes data needs the task's approval; one that only reads needs nothing."""
    if cap.confirmation in (Confirmation.ASK, Confirmation.APPROVE):
        return "step"
    return "task" if cap.changes else "none"


def available(cap: Capability, app: str, conditions: frozenset[str]) -> bool:
    """The registry's own availability rule (as test_capability_routes.available)."""
    return app in cap.apps and set(cap.conditions) <= set(conditions)


def _not_a_step(cap: Capability) -> str | None:
    if cap.execution == Execution.CLOUD:
        return "cloud_not_a_step"  # one approved message through the privacy gateway, never a task step
    if tuple(cap.request_types) == ("command",):
        return "command_not_a_step"
    if cap.route_step == FALLBACK_STEP:
        return "open_agent_not_a_step"  # a step is one named capability, not an agent choosing its own tools
    return NOT_STEP_ROUTES.get(cap.route_step or "")


_BASIC = {str: str, int: int, bool: bool}


def _field_ok(value, annotation) -> bool:
    """A JSON value against a dataclass field's annotation: str, int, bool, optionally None."""
    hint = annotation if not isinstance(annotation, str) else {"str": str, "int": int, "bool": bool,
                                                                 "str | None": str | None, "int | None": int | None,
                                                                 "bool | None": bool | None}.get(annotation)
    if hint is None:
        return False
    args = typing.get_args(hint) or (hint,)
    if value is None:
        return type(None) in args
    for kind in args:
        if kind is bool and isinstance(value, bool):
            return True
        if kind in (str, int) and isinstance(value, kind) and not isinstance(value, bool):
            return True
    return False


REFERENCE_KEY = "$result"  # G2.3: {"$result": "<step id>", "field": "<name>"}: a text value an earlier step produces
PLACEHOLDER = "value from an earlier step"


def is_reference(value: object) -> bool:
    return isinstance(value, dict) and REFERENCE_KEY in value and set(value) <= {REFERENCE_KEY, "field"} and \
        isinstance(value.get(REFERENCE_KEY), str) and isinstance(value.get("field", ""), str)


def references(arguments: object) -> list[tuple[str, dict]]:
    """(argument name, reference) for every top-level argument whose value comes from another step's result."""
    if not isinstance(arguments, dict):
        return []
    return [(name, value) for name, value in arguments.items() if is_reference(value)]


def _text_fields(cap: Capability) -> set[str]:
    """The arguments of this capability that take text, the only ones a reference may fill."""
    schema = cap.input_schema
    if schema.startswith("text:"):
        return set() if schema == "text:none" else {"text"}
    target = resolve(schema)
    if dataclasses.is_dataclass(target):
        hints = typing.get_type_hints(target)
        return {f.name for f in dataclasses.fields(target) if f.name != "action"
                and str in (typing.get_args(hints.get(f.name)) or (hints.get(f.name),))}
    return {name for name, f in getattr(target, "model_fields", {}).items() if f.annotation is str}


def argument_problems(cap: Capability, arguments: object) -> list[str]:
    """Why these arguments don't fit the capability's input schema; [] when they do. Only the schema's own field
    names appear, never a value or an unknown key. A reference to another step's result is checked as text."""
    if not isinstance(arguments, dict):
        return ["not an object"]
    refs = dict(references(arguments))
    if refs:
        allowed = _text_fields(cap)
        bad = sorted(name for name in refs if name not in allowed)
        if bad:
            return [f"{len(bad)} reference(s) in a field that does not take text"]
        arguments = {k: (PLACEHOLDER if k in refs else v) for k, v in arguments.items()}
    schema = cap.input_schema
    if schema.startswith("text:"):
        if schema == "text:none":
            return [] if not arguments else ["takes no arguments"]
        text = arguments.get("text")
        if set(arguments) != {"text"} or not isinstance(text, str) or not text.strip():
            return ["text: one non-empty string"]
        return [] if len(text) <= MAX_TEXT_ARGUMENT else ["text: too long"]
    target = resolve(schema)
    if dataclasses.is_dataclass(target):
        fields = {f.name: f for f in dataclasses.fields(target)}
        problems = [f"{len(set(arguments) - set(fields))} unknown field(s)"] if set(arguments) - set(fields) else []
        hints = typing.get_type_hints(target)
        for name, f in fields.items():
            required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
            if name not in arguments:
                if required:
                    problems.append(f"{name}: required")
            elif not _field_ok(arguments[name], hints.get(name, f.type)):
                problems.append(f"{name}: wrong type")
        action = ROUTE_ACTIONS.get(cap.id)
        if action is not None and "action" in fields and arguments.get("action") != action:
            problems.append(f"action: must be {action}")
        return problems
    model_fields = getattr(target, "model_fields", None)
    if model_fields is None:
        return ["no schema to check against"]
    unknown = set(arguments) - set(model_fields)
    problems = [f"{len(unknown)} unknown field(s)"] if unknown else []
    try:
        target.model_validate(arguments, strict=True)
    except Exception as exc:  # pydantic.ValidationError: report its field names, never the values
        errors = getattr(exc, "errors", lambda: [])()
        names = sorted({".".join(str(p) for p in e.get("loc", ())) or "arguments" for e in errors})
        problems += [f"{name}: invalid" for name in names if name not in unknown] or ["invalid"]
    return problems


def validate(plan: object, context: ValidationContext) -> ValidationResult:
    """Every step and the plan as a whole. ok only when there is no error at all: a plan is permitted whole or not."""
    errors: list[Issue] = []
    notes: list[Issue] = []
    app, entry = getattr(context, "app", None), getattr(context, "entry", None)
    if app not in APPS:
        errors.append(Issue("invalid_app"))
    if entry not in ENTRIES:
        errors.append(Issue("invalid_app", detail="entry"))
    elif entry != "local":
        errors.append(Issue("entry_not_local", detail=entry))  # Cloud and Backup: one approved message, no tools
    if not isinstance(plan, (list, tuple)) or not plan:
        errors.append(Issue("empty_plan" if isinstance(plan, (list, tuple)) else "invalid_definition"))
        return ValidationResult(False, errors=tuple(errors), app=str(app), entry=str(entry))
    limit = min(context.max_steps, HARD_MAX_STEPS)
    if len(plan) > limit:
        errors.append(Issue("too_many_steps", detail=f"{len(plan)} of {limit}"))
    if errors and any(e.code in ("invalid_app", "too_many_steps") for e in errors):
        return ValidationResult(False, errors=tuple(errors), app=str(app), entry=str(entry))

    conditions = frozenset(context.conditions)
    hosted_groups = None
    if app == HOSTED:
        from personal_agent.routing import minimal_tool_groups  # code only; the objective never leaves this process
        hosted_groups = minimal_tool_groups(context.objective or "")
    caps: dict[int, Capability] = {}
    ids: dict[str, int] = {}
    for index, step in enumerate(plan):
        if not isinstance(step, ProposedStep):
            errors.append(Issue("invalid_definition", index))
            continue
        if not isinstance(step.id, str) or not step.id.strip() or len(step.id) > 100:
            errors.append(Issue("invalid_step_id", index))
        elif step.id in ids:
            errors.append(Issue("duplicate_step_id", index, f"same as step {ids[step.id]}"))
        else:
            ids[step.id] = index
        if not isinstance(step.description, str) or len(step.description) > 500:
            errors.append(Issue("invalid_description", index))
        cap = BY_ID.get(step.capability) if isinstance(step.capability, str) else None
        if cap is None:
            errors.append(Issue("unknown_capability", index))  # the unknown name itself is never echoed
            continue
        caps[index] = cap
        reason = _not_a_step(cap)
        if reason:
            errors.append(Issue(reason, index, cap.id))
            continue
        if app in APPS and app not in cap.apps:
            errors.append(Issue("not_in_app", index, cap.id))
        missing = sorted(set(cap.conditions) - conditions)
        for condition in missing:
            errors.append(Issue("condition_unmet", index, f"{cap.id} needs {condition}"))
        if hosted_groups is not None and cap.execution == Execution.TOOL and \
                not TOOL_GROUPS.get(cap.id, frozenset()) & hosted_groups:
            errors.append(Issue("hosted_tool_not_offered", index, cap.id))
        for problem in argument_problems(cap, step.arguments):
            errors.append(Issue("invalid_arguments", index, f"{cap.id}: {problem}"))
        deps = set(step.depends_on) if isinstance(step.depends_on, (list, tuple)) else set()
        for _name, ref in references(step.arguments):
            if ref[REFERENCE_KEY] not in deps:  # a result may only come from a step this one waits for
                errors.append(Issue("invalid_reference", index))
        required = required_confirmation(cap)
        proposed = step.confirm
        if proposed is not None and proposed not in CONFIRM_LEVELS:
            errors.append(Issue("unknown_confirmation", index))
        elif proposed is not None and CONFIRM_LEVELS.index(proposed) < CONFIRM_LEVELS.index(required):
            errors.append(Issue("confirmation_downgrade", index, f"{cap.id} needs {required}"))
        elif proposed is not None and proposed != required:
            notes.append(Issue("confirmation_not_needed" if required == "none" else "confirmation_raised", index,
                               cap.id))

    # dependencies: existing, not itself, no cycle (Kahn's algorithm over the steps that have a valid, unique id)
    edges: dict[int, list[int]] = {}
    for index, step in enumerate(plan):
        if not isinstance(step, ProposedStep) or ids.get(step.id) != index:
            continue
        deps = step.depends_on if isinstance(step.depends_on, (list, tuple)) else None
        if deps is None:
            errors.append(Issue("invalid_definition", index, "depends_on"))
            continue
        edges[index] = []
        for dep in deps:
            if dep == step.id:
                errors.append(Issue("self_dependency", index))
            elif not isinstance(dep, str) or dep not in ids:
                errors.append(Issue("missing_dependency", index))
            else:
                edges[index].append(ids[dep])
    order = _topological(edges)
    for index in sorted(set(edges) - set(order)):
        errors.append(Issue("dependency_cycle", index))

    # privacy: nothing that reaches the public web may depend, even indirectly, on a step that reads private data
    ancestors = _ancestors(edges)
    for index, cap in caps.items():
        if cap.privacy == Privacy.PUBLIC_WEB:
            leaks = sorted(a for a in ancestors.get(index, ()) if a in caps and caps[a].privacy == Privacy.PRIVATE_DATA)
            if leaks:
                errors.append(Issue("private_data_to_web", index, "after step " + ", ".join(map(str, leaks))))

    if errors:
        return ValidationResult(False, errors=tuple(errors), notes=tuple(notes), app=str(app), entry=str(entry))
    steps = []
    for index in order:
        step, cap = plan[index], caps[index]
        required = required_confirmation(cap)
        confirm = required if step.confirm is None or required == "none" else step.confirm
        steps.append(ValidatedStep(index, step.id, cap.id, dict(step.arguments), tuple(step.depends_on), confirm,
                                   required, cap.changes, not cap.changes, str(cap.privacy), str(cap.execution),
                                   " ".join(step.description.split()) or cap.name))
    return ValidationResult(True, tuple(steps), notes=tuple(notes), app=str(app), entry=str(entry))


def _topological(edges: dict[int, list[int]]) -> list[int]:
    """The steps in an order where each comes after what it depends on (proposal order breaks ties); steps on a
    cycle are left out."""
    waiting = {i: len(set(deps)) for i, deps in edges.items()}
    dependents: dict[int, list[int]] = {}
    for i, deps in edges.items():
        for d in set(deps):
            dependents.setdefault(d, []).append(i)
    ready = sorted(i for i, n in waiting.items() if n == 0)
    order: list[int] = []
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in dependents.get(i, []):
            waiting[j] -= 1
            if waiting[j] == 0:
                ready.append(j)
                ready.sort()
    return order


def _ancestors(edges: dict[int, list[int]]) -> dict[int, set[int]]:
    out: dict[int, set[int]] = {}

    def visit(i: int, seen: frozenset[int]) -> set[int]:
        if i in out:
            return out[i]
        found: set[int] = set()
        for d in edges.get(i, []):
            if d not in seen:  # cycles are reported separately; never loop on them
                found |= {d} | visit(d, seen | {i})
        out[i] = found
        return found

    for i in edges:
        visit(i, frozenset())
    return out


__all__ = ["APPS", "CONFIRM_LEVELS", "ENTRIES", "ERROR_CODES", "Issue", "NOTE_CODES", "NOT_STEP_ROUTES",
           "ProposedStep", "ROUTE_ACTIONS", "TOOL_GROUPS", "ValidatedStep", "ValidationContext", "ValidationResult",
           "argument_problems", "available", "required_confirmation", "validate"]
