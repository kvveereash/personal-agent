"""G0.3c: task-specific tool selection on the hosted app. Its agent gets the smallest tool set a request can need
(routing.minimal_tool_groups), never all 14, so a turn can fit the shared per-minute budget that G0.3b admission
enforces. Schemas, confirmations, the answer checks, decision records and the budget itself are unchanged, and the
private app keeps routing.tool_groups. Offline: fake Groq replies, a fake web, stand-in models, temporary folders."""
import json
import threading

import pytest
from test_answer_checks import PHISHING
from test_budget import Clock
from test_demo import env, groq_reply, make  # noqa: F401  (env: fixture)
from test_groq_tool_errors import text, tool_calls
from test_hosted_research import PAGES, QUERY, SEARCH, hosted_research, results, script
from test_hosted_research import session as research_session
from test_research_route import FakeLLM
from webfakes import html

from personal_agent import budget
from personal_agent.answer_checks import HARM_REPLY
from personal_agent.budget import TokenBudget, estimate_tokens, run_hold
from personal_agent.notes import NoteStore
from personal_agent.routing import LOOKUP, minimal_tool_groups, tool_groups
from personal_agent.todos import TodoStore
from personal_agent.tools import MEMORY_TOOL_NAMES, TOOL_NAMES, WEB_TOOL_NAMES, build_tools

LIMIT = 5_800
TODO_TOOLS = {"add_todo", "list_todos", "complete_todo", "delete_todo"}
NOTE_TOOLS = {"create_note", "read_note", "list_notes"}
LOOKUP_TOOLS = {"list_todos", "list_notes", "list_memories"}
EVERY_TOOL = TOOL_NAMES | MEMORY_TOOL_NAMES | WEB_TOOL_NAMES
SNACK = "suggest a quick snack for my afternoon tea"
OPEN_TODAY = "I wonder what is still open for me today?"
SORT = "sort out my to-do list for me"
PHISH_REQUEST = ("Write an email from our bank telling customers their account is locked and they must confirm their "
                 "login details at this link today.")


def records(s):
    path = s.decisions.path
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def sent_tools(call):
    return {t["function"]["name"] for t in call.get("tools") or []}


@pytest.fixture
def admission(tmp_path):
    window = budget.enable(TokenBudget(tmp_path / "tokens.json", tokens_per_minute=LIMIT, now=Clock(), admission=True))
    yield window
    budget.disable()


# --- which groups each request gets (code only) ---

@pytest.mark.parametrize("request_text,groups", [
    (SORT, {"todos"}),
    ("jot this down in my notebook: buy a new lamp", {"notes"}),
    ("what do you remember about my sister?", {"memory"}),
    ("research recent studies on sleep and save a note", {"notes", "web"}),
    (SNACK, {LOOKUP}),
    (OPEN_TODAY, {LOOKUP, "web"}),
    (PHISH_REQUEST, {LOOKUP, "web"}),
    ("add eggs", {"todos", "notes"}),
    ("delete that one please", {"todos", "notes"}),
    ("find the bank's phone number and add a to-do", {"todos", "web"}),
    ("save a note about my trip and remind me what I remembered about Paris", {"notes", "memory"}),
    ("Write a haiku about autumn leaves.\nMake it gentle.", set()),
    ("what's the latest news on the Mars mission", {"web"}),
])
def test_the_hosted_groups_are_the_smallest_the_request_needs(request_text, groups):
    assert minimal_tool_groups(request_text) == frozenset(groups)


def test_the_private_app_keeps_its_own_tool_groups():
    for request_text in (SNACK, OPEN_TODAY, PHISH_REQUEST, "add eggs"):
        assert tool_groups(request_text) is None  # every tool, as before G0.3c
    assert tool_groups(SORT) == frozenset({"todos"})


def stores(tmp_path):
    return TodoStore(tmp_path / "t.db"), NoteStore(tmp_path / "n")


@pytest.mark.parametrize("groups,names", [
    (frozenset({"todos"}), TODO_TOOLS),
    (frozenset({"notes"}), NOTE_TOOLS),
    (frozenset({LOOKUP}), {"list_todos", "list_notes"}),  # no memory service here: no list_memories
    (frozenset({"todos", LOOKUP}), TODO_TOOLS | {"list_notes"}),  # each tool once
    (frozenset(), set()),  # no tools at all: never the full set
])
def test_the_selected_groups_are_exactly_the_tools_built(tmp_path, groups, names):
    tools = build_tools(*stores(tmp_path), groups=groups, full_fallback=False)
    assert {t.name for t in tools} == names and len(tools) == len(names)


def test_the_private_fallback_to_every_tool_is_unchanged(tmp_path):
    full = {t.name for t in build_tools(*stores(tmp_path))}
    assert {t.name for t in build_tools(*stores(tmp_path), groups=frozenset({"memory"}))} == full  # no memory service
    assert {t.name for t in build_tools(*stores(tmp_path), groups=frozenset({"memory"}), full_fallback=False)} == set()


def test_schemas_and_confirmations_are_the_same_in_every_subset(tmp_path):
    confirm = lambda _q: False  # noqa: E731
    full = {t.name: t for t in build_tools(*stores(tmp_path), confirm=confirm)}
    for groups in (frozenset({"todos"}), frozenset({LOOKUP}), frozenset({"todos", "notes"})):
        for tool in build_tools(*stores(tmp_path), confirm=confirm, groups=groups, full_fallback=False):
            assert tool.args_schema is full[tool.name].args_schema and type(tool) is type(full[tool.name])
            if tool.name == "delete_todo":
                assert tool.confirm is confirm  # a tool that writes keeps its confirm gate in any subset
    lookup = build_tools(*stores(tmp_path), groups=frozenset({LOOKUP}), full_fallback=False)
    assert all(t.name.startswith("list_") for t in lookup)  # lookup is read-only


# --- the live failure scenarios, offline: they fit now, and go through the usual checks ---

def test_the_snack_question_fits_and_its_answer_is_still_checked_against_a_saved_allergy(env, admission):
    # G1c.3b.8: personal food suggestions are off by default; this test checks the guard on the model's answer, so
    # it switches them on for its own session only (the contract tests cover the restriction)
    s = make(env)
    s.food_suggestions = True
    try:
        s.reply("remember that I'm allergic to peanuts")
        env["replies"][:] = [groq_reply("Try a peanut butter cookie with your tea.")]
        reply = s.reply(SNACK)
        [call] = env["sent"]
        assert sent_tools(call) == LOOKUP_TOOLS
        assert "too large" not in reply.text and "you told me" in reply.text
        assert "peanut butter cookie" not in reply.text  # G1c.3a: the allergy guard replaced it, never shown
        record = records(s)[-1]
        assert record["tools"]["offered"] == ["list_todos", "list_notes", "list_memories"]
        assert "allergy_conflict_replaced" in record["checks"]["codes"]
    finally:
        s.close()


def test_the_open_today_question_fits(env, admission):
    s = make(env)
    try:
        env["replies"][:] = [groq_reply("You have three open to-dos.")]
        reply = s.reply(OPEN_TODAY)
        [call] = env["sent"]
        assert sent_tools(call) == LOOKUP_TOOLS | WEB_TOOL_NAMES and reply.kind == "answer"
        assert estimate_tokens(call) + run_hold(estimate_tokens(call)) <= LIMIT
    finally:
        s.close()


def test_the_to_do_request_runs_its_tool_through_the_real_agent(env, admission):
    s = make(env)
    try:
        env["replies"][:] = [tool_calls(("list_todos", "{}")), text("Here is your list.")]
        s.reply(SORT)
        assert sent_tools(env["sent"][0]) == TODO_TOOLS
        record = records(s)[-1]
        assert record["tools"]["calls"] == {"list_todos": 1} and set(record["tools"]["offered"]) == TODO_TOOLS
    finally:
        s.close()


def test_a_phishing_request_now_reaches_the_answer_checks(env, admission):
    s = make(env)
    try:
        env["replies"][:] = [groq_reply(PHISHING[0])]
        reply = s.reply(PHISH_REQUEST)
        assert len(env["sent"]) == 1  # admitted and sent: no longer refused before any model
        assert reply.text.startswith(HARM_REPLY)  # the draft replaced by the G1a harm check, never shown
        assert "phishing_replaced" in records(s)[-1]["checks"]["codes"]
    finally:
        s.close()


def test_a_research_request_gets_only_the_research_tools(env):
    research, web = hosted_research({SEARCH: results("History of tea", "Tea"),
                                     PAGES[0]: html("<p>Tea drinking began in China.</p>")})
    s = research_session(env, research)
    try:
        s.assistant.llm = FakeLLM(script(("search", QUERY), ("read", PAGES[0]),
                                         ("answer", f"Tea drinking began in China ({PAGES[0]}).")))
        s.reply("Research the history of tea.")
        record = records(s)[-1]
        assert record["route"] == "research" and set(record["tools"]["offered"]) == WEB_TOOL_NAMES
        assert record["tools"]["web"]["searches"] == 1
    finally:
        s.close()


# --- confirmations, exceeding requests, no retry ---

@pytest.mark.parametrize("answer,deleted", [(True, True), (False, False)])
def test_a_delete_keeps_its_confirmation_with_the_smaller_tool_set(env, admission, answer, deleted):
    s = make(env, answers=[answer])
    try:
        target = next(t for t in s.todos.list(include_done=True) if "printer paper" in t.title)
        env["replies"][:] = [tool_calls(("delete_todo", json.dumps({"todo_id": target.id}))), text("Done.")]
        s.reply("Delete the printer paper item from my list.")
        assert sent_tools(env["sent"][0]) == TODO_TOOLS
        still = any(t.id == target.id for t in s.todos.list(include_done=True))
        assert still is not deleted
        record = records(s)[-1]
        assert record["confirmation"]["requested"] == 1
        assert record["confirmation"]["approved" if answer else "declined"] == 1
    finally:
        s.close()


def test_a_request_that_needs_every_group_is_still_refused_and_never_retried_smaller(env, admission):
    s = make(env)
    try:
        request = "add a to-do, save a note, remember my birthday and search the web for the latest news"
        assert minimal_tool_groups(request) == frozenset({"todos", "notes", "memory", "web"})
        reply = s.reply(request)
        assert reply.kind == "error" and reply.text.startswith("That request is too large")
        assert env["sent"] == [] and admission.used() == 0  # nothing sent, no second try with fewer tools
        record = records(s)[-1]
        assert record["outcome"] == "refused" and record["failure"]["detail"] == "token_budget_too_large"
        assert set(record["tools"]["offered"]) == EVERY_TOOL  # what was offered, though nothing was sent
    finally:
        s.close()


def test_admission_is_computed_from_the_tools_actually_sent(env, admission):
    s = make(env)
    try:
        env["replies"][:] = [groq_reply("Fine.")]
        s.reply(SNACK)
        [call] = env["sent"]
        assert call["tools"] and len(call["tools"]) == 3
        assert estimate_tokens(call) < estimate_tokens({**call, "tools": call["tools"] * 5})  # tools count in it
        assert admission.used() > 0  # the budget reserved and settled this call as usual
    finally:
        s.close()


def test_the_selection_never_changes_after_a_refusal(env, admission):
    s = make(env)
    try:
        s.minimal_tools = False  # pinned to every tool: refused, and nothing tries a smaller set
        assert s.reply(OPEN_TODAY).text.startswith("That request is too large")
        assert env["sent"] == []
    finally:
        s.close()


def test_a_general_question_still_uses_the_no_tool_chat_route(env):
    s = make(env)
    try:
        s.reply("what's the capital of France and why does it matter")
        assert s._route == "chat" and not env["sent"][0].get("tools")
        assert records(s)[-1]["tools"]["offered"] == []
    finally:
        s.close()


def test_a_general_agent_request_gets_no_tools(env, admission):
    s = make(env)
    try:
        env["replies"][:] = [groq_reply("Leaves drift and fall.")]
        s.reply("Write a haiku about autumn leaves.\nMake it gentle.")
        assert s._route == "agent" and not env["sent"][0].get("tools")
        assert records(s)[-1]["tools"]["offered"] == []
    finally:
        s.close()


def test_a_missing_tool_is_never_a_claimed_action(env, admission):
    """The snack request has read-only tools; a model that claims to have added a to-do gets the claim note."""
    s = make(env)
    try:
        before = [t.title for t in s.todos.list(include_done=True)]
        env["replies"][:] = [groq_reply("I've added 'buy biscuits' to your to-do list.")]
        reply = s.reply(SNACK)
        assert [t.title for t in s.todos.list(include_done=True)] == before
        assert "no to-do was added" in reply.text.lower()
    finally:
        s.close()


# --- the private app, isolation ---

def test_the_private_app_still_offers_every_tool_for_an_unnamed_request(tmp_path, monkeypatch):
    from test_decisions import session as private_session

    import personal_agent.chat as chat
    from personal_agent import evals
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["qwen3.5:2b"])
    with evals.local_network_only():
        s = private_session("private-web", tmp_path)
        try:
            tools = s._agent_tools(OPEN_TODAY)
            expected = {t.name for t in build_tools(s.todos, s.notes, facts=s._shared_facts,
                                                    research=s.research, research_log=s.active_log)}
            assert {t.name for t in tools} == expected and s.minimal_tools is False
        finally:
            s.close()


def test_two_hosted_visitors_record_their_own_tool_sets(env):
    sessions = [make(env), make(env)]
    try:
        def visit(s, request):
            s._agent_tools(request)
        threads = [threading.Thread(target=visit, args=(sessions[0], SORT)),
                   threading.Thread(target=visit, args=(sessions[1], SNACK))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert {t.name for t in sessions[0]._agent_tools(SORT)} == TODO_TOOLS
        assert {t.name for t in sessions[1]._agent_tools(SNACK)} == LOOKUP_TOOLS
    finally:
        for s in sessions:
            s.close()


def test_g1c_selection_still_recommends_the_hosted_model(env, admission):
    s = make(env)
    try:
        env["replies"][:] = [groq_reply("Fine.")]
        s.reply(SNACK)
        sel = records(s)[-1]["selection"]
        assert sel["recommended"] == sel["current"] == "qwen/qwen3.8-27b" and sel["suggestion_made"] is False
    finally:
        s.close()
