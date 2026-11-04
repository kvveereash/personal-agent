"""G1b.2: capability-specific tests, driven by the registry's own examples and checked against the routing baseline
recorded before G1b (tests/baselines/routing_baseline.json). For each capability, in each configuration where it exists:
every example reaches its route; a code capability uses no model; one with no confirmation asks nothing; the
cloud gateway's local-only decision matches its gateway class; its near misses are left to another route; and a
private-only capability is refused on the hosted app without sending anything. Adding a capability adds its tests."""
import pytest
import routing_baseline as baseline

from personal_agent.capabilities import BOTH, HOSTED, PRIVATE, REGISTRY, Confirmation, Execution, Gateway, resolve

CONDITIONS = {"private-web": {"web", "memory", "model_routes", "cloud", "backup_manual"},
              "private-noweb": {"memory", "model_routes", "cloud", "backup_manual"},
              "hosted": {"web", "memory", "model_routes"}}
APP = {"private-web": PRIVATE, "private-noweb": PRIVATE, "hosted": HOSTED}
ROUTED = [c for c in REGISTRY if c.execution != Execution.TOOL]
# Corpus requests that are deliberately nobody's example: what they show is recorded in the baseline.
UNASSIGNED = {
    "verify": "verify with no topic: a fixed reply by code (verify.claim's no-topic branch)",
    "help me plan my day": "the planner's code branch asks for the tasks",
    "Suggest a snack and a drink for my afternoon break.": "agent or chat, depending on the configuration",
    "what's the weather in Porto tomorrow?": "agent or chat, depending on the configuration",
    "2026-11-03": "the agent in the private app; the hosted app refuses it first as possible personal data",
}
BASELINE = baseline.load()


def record(config, example):
    return BASELINE[baseline.key(config, example.setup, example.request)]


def available(cap, config) -> bool:
    return APP[config] in cap.apps and set(cap.conditions) <= CONDITIONS[config]


def cases():
    for cap in ROUTED:
        for config in baseline.CONFIGS:
            if available(cap, config):
                yield pytest.param(cap, config, id=f"{cap.id}-{config}")


@pytest.mark.parametrize("cap,config", list(cases()))
def test_each_example_reaches_its_capability(cap, config):
    for example in cap.examples:
        seen = record(config, example)
        assert seen["route"] == cap.route, (example.request, seen)
        if cap.execution == Execution.CODE:
            assert seen["model"] == [], (example.request, seen)
        if cap.confirmation == Confirmation.NONE:
            assert seen["confirmations"] == 0, (example.request, seen)
        assert seen["handled_locally"] == (cap.gateway != Gateway.NONE), (example.request, seen)


def _answered_by(cap, example, seen) -> bool:
    """Whether this capability, rather than another one on the same route, answered the request."""
    if seen["route"] != cap.route:
        return False
    if cap.gateway == Gateway.MATCHER:
        matcher = resolve(cap.gateway_matcher)
        if cap.gateway_args == ("message", "todos"):
            return True  # the to-do parser needs the store; the route alone decides here
        return bool(matcher(example.request))
    if cap.gateway == Gateway.COMMAND:
        return " ".join(example.request.lower().split()) == cap.key
    return True


@pytest.mark.parametrize("cap,config", list(cases()))
def test_near_misses_are_left_to_another_route(cap, config):
    for example in cap.not_examples:
        assert not _answered_by(cap, example, record(config, example)), (example.request, config)


@pytest.mark.parametrize("cap", [c for c in ROUTED if c.apps != BOTH], ids=lambda c: c.id)
def test_private_only_capabilities_send_nothing_on_the_hosted_app(cap):
    for example in cap.examples:
        seen = record("hosted", example)
        if cap.id == "command.exit":
            continue  # the command line only; the web UI has no exit
        assert seen["kind"] == "command" and seen["model"] == [] and seen["confirmations"] == 0, seen


def test_confirmations_are_asked_where_the_registry_says_and_nowhere_else():
    asked = {baseline.key(c, s, r): v["confirmations"] for c in baseline.CONFIGS for s, r in baseline.CORPUS
             for v in [BASELINE[baseline.key(c, s, r)]] if v["confirmations"]}
    examples_that_ask = {baseline.key(cfg, e.setup, e.request) for cap in ROUTED for cfg in baseline.CONFIGS
                         for e in cap.examples if cap.confirmation != Confirmation.NONE and available(cap, cfg)}
    assert set(asked) <= examples_that_ask, set(asked) - examples_that_ask


def test_every_corpus_request_belongs_to_a_capability_or_is_explained():
    claimed = {(e.setup, e.request) for cap in REGISTRY for e in cap.examples + cap.not_examples}
    for setup, request in baseline.CORPUS:
        assert (setup, request) in claimed or request in UNASSIGNED, request
