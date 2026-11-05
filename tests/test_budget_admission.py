"""G0.3b: agent runs and the shared token budget (budget.run, TokenBudget.admit). One agent turn is several model
calls; with admission on (the hosted app), its first call holds room for its second, so a turn that cannot fit is
refused before anything is sent or done, and a refusal later in a run says the rest was not sent. Offline: a fake
clock, fake Groq replies, and the budget file in pytest's tmp."""
import litellm
import pytest
from test_budget import Clock
from test_demo import env, make  # noqa: F401  (env is a fixture)

from personal_agent import budget
from personal_agent.budget import (
    DEFAULT_OUTPUT_ALLOWANCE,
    RUN_STEP_MARGIN,
    BudgetExhausted,
    TokenBudget,
    run_hold,
)

LIMIT = 5_800


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def window(tmp_path, clock):
    return budget.enable(TokenBudget(tmp_path / "tokens.json", tokens_per_minute=LIMIT, now=clock, admission=True))


def call(chars, max_tokens=600):
    """The parameters of one model call: `chars` characters of prompt (3 per token in the estimate)."""
    return {"messages": [{"role": "user", "content": "x" * chars}], "max_tokens": max_tokens}


def step(params, tokens):
    """One guarded call that Groq answers, reporting `tokens` used."""
    with budget.guarded(params):
        budget.note_usage({"prompt_tokens": tokens, "completion_tokens": 0})


# --- the hold ---

def test_the_hold_is_the_first_prompt_again_plus_the_margin():
    assert run_hold(3_874) == 3_874 - DEFAULT_OUTPUT_ALLOWANCE + RUN_STEP_MARGIN
    assert run_hold(100) == RUN_STEP_MARGIN  # never negative


def test_a_turn_that_can_never_fit_is_refused_before_its_first_call(window):
    big = call(9_822)  # the hosted 14-tool agent step: 3,274 prompt tokens + 600 = 3,874
    with budget.run():
        with pytest.raises(BudgetExhausted) as refused:
            step(big, 2_500)
    assert refused.value.wait_s is None and not refused.value.partial
    assert str(refused.value) == ("That request is too large for the hosted app's per-minute model budget, so "
                                  "nothing was sent. Try a shorter or more specific request.")
    assert window.used() == 0  # nothing counted, nothing held


def test_a_turn_that_fits_completes_and_its_hold_is_given_back(window, clock):
    first = call(6_117)  # 2,039 + 600 = 2,639: the smaller tool set
    with budget.run():
        step(first, 1_558)
        assert window.used() == 1_558 + run_hold(2_639)  # the first call settled; room held for the second
        clock.t += 4
        step(call(6_255), 1_574)  # the second call takes the held room
        assert window.used() == 1_558 + 1_574
    assert window.used() == 1_558 + 1_574  # nothing left held


def test_a_run_that_stops_after_one_call_releases_its_hold(window):
    with budget.run():
        step(call(6_117), 1_558)  # the model answered without a tool: no second call
    assert window.used() == 1_558


def test_the_hold_keeps_another_visitor_from_cutting_a_turn_short(window, clock):
    with budget.run():
        step(call(6_117), 1_558)
        clock.t += 1
        with pytest.raises(BudgetExhausted) as other:  # another visitor's call, outside this run
            window.reserve(LIMIT - window.used() + 1)
        assert other.value.wait_s is not None and not other.value.partial
        step(call(6_255), 1_574)  # this run's second call still fits


def test_a_turn_is_refused_whole_when_the_window_has_no_room_for_both_calls(window, clock):
    window.reserve(2_000)  # another visitor's call, still running
    with budget.run():
        with pytest.raises(BudgetExhausted) as refused:
            step(call(6_117), 1_558)  # 2,639 + 2,339 held = 4,978 does not fit beside 2,000
    assert not refused.value.partial and "nothing was sent" in str(refused.value)
    assert refused.value.wait_s == pytest.approx(60.0)
    assert window.used() == 2_000


def test_a_refusal_later_in_a_run_says_the_rest_was_not_sent(window, clock):
    with budget.run():
        step(call(6_117), 1_558)
        with pytest.raises(BudgetExhausted) as refused:
            step(call(12_000), 4_000)  # a long tool result: far more than the room held
    assert refused.value.partial
    assert "the rest of this answer was not sent" in str(refused.value)
    assert "nothing was sent" not in str(refused.value)
    assert window.used() == 1_558  # the hold was given back with the refusal


def test_a_failed_call_keeps_its_estimate_and_the_run_still_gives_back_its_hold(window):
    with budget.run():
        with pytest.raises(TimeoutError):
            with budget.guarded(call(6_117)):
                raise TimeoutError("no answer within 30 s")
    assert window.used() == 2_639  # the call may have been processed: its estimate stays counted


def test_a_429_gives_back_the_call_and_its_hold(window):
    with budget.run():
        with pytest.raises(litellm.RateLimitError):
            with budget.guarded(call(6_117)):
                raise litellm.RateLimitError("Rate limit reached. Please try again in 5s", llm_provider="groq",
                                             model="qwen/qwen3.8-27b")
    assert window.used() == 0


def test_runs_inside_runs_are_counted_separately(window, clock):
    with budget.run():
        step(call(6_117), 1_558)
        with budget.run():  # a nested agent run starts its own count
            step(call(600), 900)
        step(call(6_255), 1_574)
    assert window.used() == 1_558 + 900 + 1_574


# --- without admission (the private app's budget is off; the benchmark builds its own window) ---

def test_without_admission_a_run_holds_nothing_but_still_words_a_late_refusal_honestly(tmp_path, clock):
    plain = budget.enable(TokenBudget(tmp_path / "tokens.json", tokens_per_minute=LIMIT, now=clock))
    with budget.run():
        step(call(9_822), 2_500)
        assert plain.used() == 2_500  # no hold
        with pytest.raises(BudgetExhausted) as refused:
            step(call(10_000), 3_000)  # 3,334 + 600 beside 2,500 does not fit
    assert refused.value.partial and "partway through this answer" in str(refused.value)


def test_a_call_outside_any_run_is_unchanged(window):
    step(call(6_117), 1_558)
    assert window.used() == 1_558


# --- the wait it states ---

def test_a_running_call_is_never_promised_to_leave_before_it_finishes(window, clock):
    window.reserve(4_000)  # still running at t=0
    clock.t += 20
    with pytest.raises(BudgetExhausted) as refused:
        window.reserve(2_000)
    assert refused.value.wait_s == pytest.approx(60.0)  # it leaves 60 s after it finishes, at the earliest


def test_a_finished_call_leaves_60_s_after_it_finished(window, clock):
    first = window.reserve(4_000)
    clock.t += 5
    window.settle(first, 4_000)
    clock.t += 20
    with pytest.raises(BudgetExhausted) as refused:
        window.reserve(2_000)
    assert refused.value.wait_s == pytest.approx(40.0)


# --- the hosted app ---

def test_the_hosted_app_turns_admission_on():
    import inspect

    from personal_agent.demo import app as hosted

    assert "admission=True" in inspect.getsource(hosted._token_budget)


def test_a_hosted_turn_too_large_for_the_budget_sends_and_does_nothing(env, tmp_path, clock):
    window = budget.enable(TokenBudget(tmp_path / "tokens.json", tokens_per_minute=LIMIT, now=clock,
                                       admission=True))
    s = make(env)
    before = [t.title for t in s.todos.list(include_done=True)]
    s.minimal_tools = False  # pinned to every tool: G0.3c now gives this request 5, which fit (test_tool_selection.py)
    result = s.reply("I wonder what is still open for me today?")  # the agent with all 14 tools
    assert result.kind == "error" and result.text.startswith("That request is too large")
    assert env["sent"] == [] and window.used() == 0  # nothing reached Groq
    assert [t.title for t in s.todos.list(include_done=True)] == before
    s.close()
