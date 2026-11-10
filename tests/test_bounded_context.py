"""G0.3d: the hosted agent's conversation context is bounded to what one turn can afford under the shared per-minute
token budget (bounded_context.py). The current request is always sent whole; saved facts come first and stay apart
from history; the newest whole exchanges fill the rest; a follow-up whose exchange cannot be sent is refused before
anything is sent; stored history is never changed. Admission (budget.py, G0.3/G0.3b) is unchanged and still decides
on the real first call. Offline: a fake Groq that records requests, temporary folders, no network."""
import json
import threading

import pytest
from test_budget import Clock
from test_demo import env, groq_reply, make  # noqa: F401  (env: fixture)
from test_groq_tool_errors import text, tool_calls
from test_hosted_research import PAGES, QUERY, SEARCH, hosted_research, results, script
from test_hosted_research import session as research_session
from test_research_route import FakeLLM
from webfakes import html

from personal_agent import budget, decisions
from personal_agent.action_claims import NOT_SEARCHED
from personal_agent.bounded_context import (
    AGENT_PROMPT_CHARS, CONTEXT_REFUSAL, Allowance, bound, first_call_ceiling, first_call_tokens, refers_back,
    tool_schema_chars, turn_tokens,
)
from personal_agent.budget import TokenBudget, estimate_tokens, run_hold
from personal_agent.demo.config import DemoConfigError, DemoLimits, load_limits
from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
from personal_agent.demo.sandbox import new_sandbox
from personal_agent.demo.session import DemoChatSession
from personal_agent.memory import NONE, PROMPT_TURN_CHARS, Fact, Turn
from personal_agent.research_save import asks_for_sources
from personal_agent.routing import minimal_tool_groups

LIMIT = 5_800
SNACK = "suggest a quick snack for my afternoon tea"
OPEN_TODAY = "I wonder what is still open for me today?"
USER = "what should I focus on this afternoon given my list?"
ASSIST = ("You have three open items: water the office plants, book a meeting room for the Friday demo, and read "
          "chapter 3 of the onboarding guide. Booking the room is the most time-sensitive, so do that first, then "
          "the reading while it is quiet, and water the plants on your way out. Want me to mark any of them done "
          "or add a reminder to the list?")
HOSTED = Allowance(history_chars=2_000, facts_chars=600, tokens_per_minute=LIMIT, output_tokens=600)


def records(s):
    path = s.decisions.path
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def prompt(call) -> str:
    return "\n".join(m["content"] for m in call["messages"] if isinstance(m.get("content"), str))


def turns(n, user=USER, reply=ASSIST, start=0):
    out = []
    for i in range(start, start + n):
        out += [Turn(2 * i + 1, "s", "user", f"{user} [{i}]", "t"), Turn(2 * i + 2, "s", "assistant", reply, "t")]
    return out


def fact(i, content):
    return Fact(id=i, uid=f"u{i}", content=content, category="general", source="user request", status="active",
                created_at="t", updated_at="t", index_state="synced", deleted_at=None)


def seed(s, n, user=USER, reply=ASSIST):
    for i in range(n):
        s.service.add_exchange(s.session_id, f"{user} [{i}]", reply)


@pytest.fixture
def admission(tmp_path):
    window = budget.enable(TokenBudget(tmp_path / "tokens.json", tokens_per_minute=LIMIT, now=Clock(), admission=True))
    yield window
    budget.disable()


# --- the arithmetic: the same figures budget.py uses ---

def test_the_ceiling_is_the_largest_first_call_whose_turn_fits_the_window():
    ceiling = first_call_ceiling(LIMIT)
    assert ceiling == 3_050
    assert turn_tokens(ceiling) <= LIMIT < turn_tokens(ceiling + 1)
    assert turn_tokens(ceiling) == ceiling + run_hold(ceiling)  # G0.3b's own hold, unchanged


def test_tool_definitions_are_measured_as_the_budget_measures_them(tmp_path):
    from personal_agent.notes import NoteStore
    from personal_agent.todos import TodoStore
    from personal_agent.tools import build_tools
    tools = build_tools(TodoStore(tmp_path / "t.json"), NoteStore(tmp_path / "n"), lambda q: False,
                        groups=frozenset({"todos"}), full_fallback=False)
    assert tool_schema_chars(tools) > 0 and tool_schema_chars([]) == 0


# --- the bound: whole exchanges, newest kept, facts first, request whole ---

def test_the_context_is_bounded_by_the_allowance_and_by_the_turns_room():
    result = bound("hello", turns(6), [], tool_chars=0, allowance=HOSTED)
    assert len(result.context.recent_conversation) <= HOSTED.history_chars
    assert result.turns_available == 6 and 0 < result.turns_included < 6
    assert result.estimated_tokens <= LIMIT
    tight = bound("hello", turns(6), [], tool_chars=2_792, allowance=HOSTED)  # the to-do and note tools
    assert tight.turns_included < result.turns_included and tight.estimated_tokens <= LIMIT


def test_the_newest_whole_exchanges_are_kept_and_the_oldest_dropped():
    result = bound("hello", turns(6), [], tool_chars=2_792, allowance=HOSTED)
    history = result.context.recent_conversation
    kept = [i for i in range(6) if f"[{i}]" in history]
    assert kept == list(range(6 - result.turns_included, 6))  # the newest, in order, with no gap
    lines = history.splitlines()
    assert lines[0].startswith("User: ") and lines[-1].startswith("Assistant: ")  # never half an exchange
    assert sum(x.startswith("User: ") for x in lines) == sum(x.startswith("Assistant: ") for x in lines)


def test_the_bound_is_deterministic():
    one = bound("add eggs", turns(6), [fact(1, "I like eggs")], 2_792, HOSTED)
    two = bound("add eggs", turns(6), [fact(1, "I like eggs")], 2_792, HOSTED)
    assert one == two


def test_the_current_request_is_never_shortened_it_only_leaves_less_room_for_history():
    long_request = "please add these to my list: " + "eggs, milk, bread, " * 100  # ~1,900 characters
    short = bound("add eggs", turns(6), [], 2_792, HOSTED)
    long = bound(long_request, turns(6), [], 2_792, HOSTED)
    assert long.turns_included < short.turns_included
    assert long_request not in long.context.recent_conversation  # the request is never folded into the context
    assert first_call_tokens(long_request, 0, NONE, NONE, 600) > first_call_tokens("add eggs", 0, NONE, NONE, 600)


def test_saved_facts_come_first_and_stay_apart_from_history():
    facts = [fact(1, "I am allergic to peanuts"), fact(2, "My manager is called Priya")]
    result = bound("hello", turns(6), facts, 2_792, HOSTED)
    assert result.facts_included == 2 and "allergic to peanuts" in result.context.memory_context
    assert "allergic" not in result.context.recent_conversation and "User:" not in result.context.memory_context
    without = bound("hello", turns(6), [], 2_792, HOSTED)
    assert result.turns_included <= without.turns_included  # history makes room for facts, never the reverse


def test_facts_beyond_their_allowance_are_dropped_in_rank_order_and_counted():
    facts = [fact(i, f"fact number {i} " + "x" * 150) for i in range(1, 6)]
    result = bound("hello", [], facts, 0, HOSTED)
    assert result.facts_available == 5 and 0 < result.facts_included < 5
    assert len(result.context.memory_context) <= HOSTED.facts_chars
    kept = [i for i in range(1, 6) if f"fact number {i} " in result.context.memory_context]
    assert kept == list(range(1, result.facts_included + 1))  # the most relevant first, none skipped over


def test_a_follow_up_is_refused_when_not_even_its_exchange_fits():
    huge = turns(1, user="u" * PROMPT_TURN_CHARS, reply="r" * 5_000)
    small = Allowance(history_chars=400, facts_chars=600, tokens_per_minute=LIMIT, output_tokens=600)
    assert bound("delete the second one", huge, [], 2_792, small).refused
    assert bound("yes", huge, [], 2_792, small).refused
    other = bound("add eggs", huge, [], 2_792, small)  # needs nothing earlier: sent without the long exchange
    assert not other.refused and other.turns_included == 0 and other.context.recent_conversation == NONE
    assert not bound("delete the second one", [], [], 2_792, small).refused  # nothing earlier to depend on


@pytest.mark.parametrize("request_text,expected", [
    ("delete the second one", True), ("yes", True), ("mark it done", True), ("no thanks", True),
    ("do the same for the last item", True), ("add eggs", False), ("suggest a quick snack", False),
])
def test_follow_ups_are_recognised(request_text, expected):
    assert refers_back(request_text) is expected


# --- the hosted app, end to end, offline ---

def test_the_staging_failure_now_fits_a_sixth_message_add_eggs(env, admission):
    s = make(env)
    try:
        seed(s, 5)
        env["replies"][:] = [tool_calls(("add_todo", json.dumps({"title": "eggs"}))), text("Added eggs.")]
        reply = s.reply("add eggs")
        assert reply.kind == "answer" and "too large" not in reply.text
        assert any(t.title == "eggs" for t in s.todos.list(include_done=True))
        first = env["sent"][0]
        assert estimate_tokens(first) + run_hold(estimate_tokens(first)) <= LIMIT
        context = records(s)[-1]["context"]
        assert context["turns_available"] == 5 and 0 < context["turns_included"] < 5 and not context["refused"]
    finally:
        s.close()


def test_without_the_bound_the_same_long_session_is_still_refused_as_before(env, admission):
    s = make(env)
    try:
        seed(s, 6)
        s.context_allowance = None  # the private app's fit_context with the hosted 3,000 characters
        reply = s.reply("add eggs")
        assert reply.kind == "error" and reply.text.startswith("That request is too large")
        assert env["sent"] == [] and admission.used() == 0  # G0.3b's refusal, unchanged: nothing sent
    finally:
        s.close()


@pytest.mark.parametrize("request_text,prior", [
    ("add eggs", 0), ("add eggs", 2), ("add eggs", 6), (SNACK, 0), (SNACK, 6), (OPEN_TODAY, 4),
    ("delete the second one", 3),
])
def test_the_recorded_estimate_is_exactly_what_admission_computes(env, admission, request_text, prior):
    s = make(env)
    try:
        seed(s, prior)
        env["replies"][:] = [groq_reply("Fine.")]
        s.reply(request_text)
        first = env["sent"][0]
        context = records(s)[-1]["context"]
        assert context["estimated_tokens"] == estimate_tokens(first) + run_hold(estimate_tokens(first))
        assert context["estimated_tokens"] <= LIMIT
    finally:
        s.close()


def test_the_agent_prompt_size_is_pinned_to_a_real_first_call(env):
    s = make(env)
    try:
        env["replies"][:] = [groq_reply("Fine.")]
        s.reply("add eggs")
        first = env["sent"][0]
        tools = json.dumps(first["tools"], default=str)
        assert len(prompt(first)) - 1 == AGENT_PROMPT_CHARS + len("add eggs")  # -1: prompt() joins two messages
        assert len(tools) == s._tool_schema_chars("add eggs")  # the measured tools are the tools sent
    finally:
        s.close()


def test_admission_sees_the_bounded_context_kept_and_never_the_dropped(env, admission):
    s = make(env)
    try:
        seed(s, 6)
        env["replies"][:] = [groq_reply("Fine.")]
        s.reply("add eggs")
        sent = prompt(env["sent"][0])
        kept = records(s)[-1]["context"]["turns_included"]
        for i in range(6):
            assert (f"[{i}]" in sent) is (i >= 6 - kept)
        assert "add eggs" in sent and admission.used() > 0  # reserved and settled as usual
    finally:
        s.close()


def test_tool_selection_is_unchanged_by_a_long_history(env):  # no window: eight turns in a row would fill it
    for request_text in ("add eggs", SNACK, OPEN_TODAY, "sort out my to-do list for me"):
        fresh, long = make(env), make(env)
        try:
            seed(long, 6)
            env["replies"][:] = [groq_reply("Fine."), groq_reply("Fine.")]
            fresh.reply(request_text)
            long.reply(request_text)
            names = [{t["function"]["name"] for t in c.get("tools") or []} for c in env["sent"][-2:]]
            assert names[0] == names[1] and minimal_tool_groups(request_text) == minimal_tool_groups(request_text)
        finally:
            fresh.close()
            long.close()
            env["sent"].clear()


def test_no_additional_model_call_is_made_to_fit_the_context(env, admission):
    s = make(env)
    try:
        seed(s, 6)
        env["replies"][:] = [groq_reply("Try some fruit.")]
        s.reply(SNACK)
        assert len(env["sent"]) == 1  # no summary call, no second try with less history
    finally:
        s.close()


def test_stored_history_is_never_changed_and_a_refusal_stores_nothing(env, admission):
    s = make(env)
    try:
        seed(s, 6, reply="r" * 1_500)
        before = s.service.backup.count_turns() if hasattr(s.service.backup, "count_turns") else None
        stored = list(s.service.recent_turns(50))
        env["replies"][:] = [groq_reply("Fine.")]
        s.reply("add eggs")
        after = list(s.service.recent_turns(50))
        assert after[:len(stored)] == stored and len(after) == len(stored) + 2  # one new exchange, the rest intact
        if before is not None:
            assert s.service.backup.count_turns() == before + 2
        s.context_allowance = Allowance(10, 600, LIMIT, 600)  # so small that a follow-up's exchange cannot fit
        reply = s.reply("delete the second one")
        assert reply.kind == "error" and CONTEXT_REFUSAL in reply.text
        assert list(s.service.recent_turns(50)) == after  # the refused message left history as it was
    finally:
        s.close()


def test_a_long_session_on_a_general_question_still_uses_the_chat_route(env):
    s = make(env)
    try:
        seed(s, 6)
        env["replies"][:] = [groq_reply("Paris.")]
        s.reply("what's the capital of France and why does it matter")
        assert s._route == "chat" and records(s)[-1]["context"]["status"] == "not_applicable"
    finally:
        s.close()


# --- confirmations and multi-step work: never acted on from incomplete or misleading context ---

def confirming(env, answers):
    asked = []

    def confirm(question):
        asked.append(question)
        return answers.pop(0) if answers else False
    limits = DemoLimits()
    s = DemoChatSession(new_sandbox(env["root"]), confirm, lambda _t: None, limits,
                        SessionQuota(limits.max_messages_per_session),
                        DailyLedger(env["root"] / "usage.json", limits.daily_budget), Concurrency(4))
    s.keep_warm = lambda provider: False
    return s, asked


@pytest.mark.parametrize("answer", [True, False])
def test_a_delete_asks_about_the_real_item_even_when_history_says_otherwise(env, admission, answer):
    s, asked = confirming(env, [answer])
    try:
        items = s.todos.list(include_done=True)
        target = items[1]
        seed(s, 1, user="show my to-dos", reply="#2 is Buy a birthday cake")  # misleading: not what #2 is
        seed(s, 4)
        env["replies"][:] = [tool_calls(("delete_todo", json.dumps({"todo_id": target.id}))), text("Done.")]
        s.reply("delete the second one")
        assert len(asked) == 1 and target.title in asked[0] and "birthday cake" not in asked[0]
        still = any(t.id == target.id for t in s.todos.list(include_done=True))
        assert still is (not answer)  # declined: nothing deleted; approved: exactly that item
        record = records(s)[-1]
        assert record["confirmation"]["requested"] == 1
        assert record["confirmation"]["approved" if answer else "declined"] == 1
    finally:
        s.close()


def test_a_delete_follow_up_whose_exchange_cannot_fit_is_refused_before_anything(env, admission):
    s, asked = confirming(env, [True])
    try:
        before = [(t.id, t.title, t.done) for t in s.todos.list(include_done=True)]
        s.service.add_exchange(s.session_id, "show my to-dos", "Your list:\n" + "- a long item name here\n" * 120)
        s.context_allowance = Allowance(300, 600, LIMIT, 600)
        reply = s.reply("delete the second one")
        assert reply.kind == "error" and reply.text.startswith(CONTEXT_REFUSAL)
        assert env["sent"] == [] and asked == [] and admission.used() == 0  # nothing sent, nothing asked
        assert [(t.id, t.title, t.done) for t in s.todos.list(include_done=True)] == before
        record = records(s)[-1]
        assert record["outcome"] == "refused" and record["failure"]["detail"] == "token_budget_too_large"
        assert record["context"]["refused"] is True and record["context"]["turns_included"] == 0
    finally:
        s.close()


def test_a_multi_step_request_keeps_its_newest_exchange(env, admission):
    s = make(env)
    try:
        seed(s, 5)
        s.service.add_exchange(s.session_id, "plan my afternoon", "1. Book the room. 2. Read chapter 3. Shall I add "
                                                                  "these as to-dos?")
        env["replies"][:] = [groq_reply("Added both.")]
        s.reply("yes, add both")
        sent = prompt(env["sent"][0])
        assert "Shall I add these as to-dos?" in sent  # the exchange the answer depends on is there
    finally:
        s.close()


# --- memory, research, privacy, concurrency ---

def test_a_matching_saved_fact_is_sent_even_in_a_long_session(env, admission):
    # G1c.3b.8: personal food suggestions are off by default; this test checks the guard on the model's answer, so
    # it switches them on for its own session only (the contract tests cover the restriction)
    s = make(env)
    s.food_suggestions = True
    try:
        s.service.remember("I am allergic to peanuts")
        s.service.remember("My afternoon tea snack is usually fruit")
        seed(s, 6)
        env["replies"][:] = [groq_reply("Try a peanut butter cookie.")]
        reply = s.reply(SNACK)
        sent = prompt(env["sent"][0])
        assert s._route == "agent"
        assert "afternoon tea snack is usually fruit" in sent.split("<<<MEMORY", 1)[1].split("MEMORY>>>", 1)[0]
        assert "you told me" in reply.text  # the G1a allergy check still runs on the answer
        context = records(s)[-1]["context"]
        assert context["facts_included"] == context["facts_available"] >= 1
    finally:
        s.close()


def test_research_still_sends_no_history(env):
    research, _web = hosted_research({SEARCH: results("History of tea", "Tea"),
                                      PAGES[0]: html("<p>Tea drinking began in China.</p>")})
    s = research_session(env, research)
    try:
        seed(s, 6)
        s.assistant.llm = FakeLLM(script(("search", QUERY), ("read", PAGES[0]),
                                         ("answer", f"Tea drinking began in China ({PAGES[0]}).")))
        s.reply("Research the history of tea.")
        record = records(s)[-1]
        assert record["route"] == "research" and record["context"]["status"] == "not_applicable"
        assert s.assistant.llm.prompts and not any(USER in p for p in s.assistant.llm.prompts)
    finally:
        s.close()


def test_the_record_holds_counts_only_never_text(env, admission):
    s = make(env)
    try:
        s.service.remember("My secret project is Bluebird")
        seed(s, 6, user="tell me about project Bluebird")
        env["replies"][:] = [groq_reply("Fine.")]
        s.reply("what should I do about project Bluebird")
        line = s.decisions.path.read_text(encoding="utf-8").splitlines()[-1]
        assert "Bluebird" not in line and "afternoon" not in line and "Earlier messages" not in line
        context = json.loads(line)["context"]
        assert set(context) == {"status", "turns_available", "turns_included", "facts_available", "facts_included",
                                "estimated_tokens", "refused"}
    finally:
        s.close()


def test_the_validator_drops_anything_but_counts_in_the_context_group():
    record = {"context": {"status": "measured", "turns_available": 3, "turns_included": "all of them",
                          "facts_available": 1, "facts_included": 1, "estimated_tokens": 4_000, "refused": "yes",
                          "history": "User: my secret", "turns_kept": [1, 2]}}
    out = decisions.validate(record)["context"]
    assert out == {"status": "measured", "turns_available": 3, "turns_included": 0, "facts_available": 1,
                   "facts_included": 1, "estimated_tokens": 4_000, "refused": False}


def test_two_visitors_each_send_only_their_own_history(env):  # no window: two full turns would not both fit
    a, b = make(env), make(env)
    try:
        seed(a, 4, user="visitor A asks about tulips")
        seed(b, 4, user="visitor B asks about violins")
        env["replies"][:] = [groq_reply("Fine."), groq_reply("Fine.")]
        threads = [threading.Thread(target=s.reply, args=("add eggs",)) for s in (a, b)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        sent = [prompt(c) for c in env["sent"]]
        assert len(sent) == 2
        assert sum("tulips" in p for p in sent) == 1 and sum("violins" in p for p in sent) == 1
        assert not any("tulips" in p and "violins" in p for p in sent)
    finally:
        a.close()
        b.close()


# --- configuration ---

def test_the_context_limits_are_configurable_within_bounds():
    assert DemoLimits().history_context_chars == 2_000 and DemoLimits().facts_context_chars == 600
    limits = load_limits({"PA_DEMO_HISTORY_CONTEXT_CHARS": "900", "PA_DEMO_FACTS_CONTEXT_CHARS": "300"})
    assert (limits.history_context_chars, limits.facts_context_chars) == (900, 300)
    with pytest.raises(DemoConfigError):
        load_limits({"PA_DEMO_HISTORY_CONTEXT_CHARS": "60000"})
    assert DemoLimits().tokens_per_minute == LIMIT  # the budget itself is not raised


def test_the_hosted_session_uses_its_limits(env):
    s = make(env, limits=DemoLimits(history_context_chars=900))
    try:
        assert s.context_allowance == Allowance(900, 600, LIMIT, 600)
    finally:
        s.close()


def test_the_private_app_keeps_fit_context_with_no_allowance(tmp_path, monkeypatch):
    from test_decisions import session as private_session

    import personal_agent.chat as chat
    from personal_agent import evals
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["qwen3.5:2b"])
    used = []
    monkeypatch.setattr(chat, "fit_context", lambda *a: used.append(a) or chat.MemoryContext())
    with evals.local_network_only():
        s = private_session("private-web", tmp_path)
        try:
            assert s.context_allowance is None
            s._context("hello", s.mem.history_turns, s.mem.max_context_chars)
            assert used and used[0][2] == s.mem.max_context_chars  # the private budget, as before G0.3d
        finally:
            s.close()


# --- the stray "no web search was made" note ---

@pytest.mark.parametrize("request_text", [
    "Delete the printer paper item from my list.", "add printer paper to my to-dos", "schedule my annual review",
])
def test_an_ordinary_noun_is_not_a_request_for_sources(request_text):
    assert not asks_for_sources(request_text)


@pytest.mark.parametrize("request_text", [
    "give me sources on intermittent fasting", "find me papers on sleep", "any reviews of the Pixel 9?",
    "find a good paper on sleep", "is there evidence that coffee helps",
])
def test_a_request_for_sources_still_gets_the_note_when_nothing_was_searched(request_text):
    assert asks_for_sources(request_text)


@pytest.mark.parametrize("answer", [True, False])
def test_a_delete_of_printer_paper_no_longer_gets_the_web_search_note(env, admission, answer):
    s = make(env, answers=[answer])
    try:
        target = next(t for t in s.todos.list(include_done=True) if "printer paper" in t.title)
        env["replies"][:] = [tool_calls(("delete_todo", json.dumps({"todo_id": target.id}))),
                             text("Deletion cancelled." if not answer else "Deleted.")]
        reply = s.reply("Delete the printer paper item from my list.")
        assert NOT_SEARCHED not in reply.text
    finally:
        s.close()


def test_an_answer_that_claims_a_search_it_never_made_still_gets_the_note(env, admission):
    s = make(env)
    try:
        env["replies"][:] = [groq_reply("I searched online and found these articles: one, two.")]
        reply = s.reply(SNACK)
        assert reply.text.rstrip().endswith(NOT_SEARCHED)
        assert "unsearched_sources_flagged" in records(s)[-1]["checks"]["codes"]
    finally:
        s.close()
