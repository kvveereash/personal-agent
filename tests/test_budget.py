"""G0.3: the hosted app's per-minute token budget, shared by every visitor (budget.py). Offline: a fake clock, fake
Groq replies and 429s, and the budget file in pytest's tmp. Nothing is retried and no other model is used."""
import inspect
import time
import threading

import httpx
import litellm
import pytest
from test_demo import env, make  # noqa: F401  (env is a fixture)
from test_hosted_parity import stream_of

from personal_agent import budget
from personal_agent.budget import (
    DEFAULT_OUTPUT_ALLOWANCE,
    UNKNOWN_WAIT_S,
    BudgetExhausted,
    TokenBudget,
    estimate_tokens,
)
from personal_agent.chat import describe_error
from personal_agent.config import ProviderConfig
from personal_agent.demo.config import DemoConfigError, DemoLimits, load_limits
from personal_agent.llm import build_crewai_llm, stream_reply

GROQ = ProviderConfig(name="groq-demo", kind="groq", model="qwen/qwen3.8-27b", hosting="remote", cost="free",
                      timeout_s=30.0, max_retries=0, api_key_env="GROQ_BUDGET_KEY")


class Clock:
    def __init__(self, t=1_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def window(tmp_path, clock):
    return TokenBudget(tmp_path / "tokens.json", tokens_per_minute=5_800, now=clock)


def groq_429(text="Too many requests", headers=None):
    response = httpx.Response(429, headers=headers or {},
                              request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    return litellm.RateLimitError(message=text, llm_provider="groq", model="qwen/qwen3.8-27b", response=response)


def reply(text="ok", prompt=900, completion=40):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": text}}],
                                 usage={"prompt_tokens": prompt, "completion_tokens": completion,
                                        "total_tokens": prompt + completion})


# --- the estimate ---

def test_the_estimate_is_prompt_length_plus_the_output_allowance():
    params = {"messages": [{"role": "user", "content": "x" * 3000}], "max_tokens": 600}
    assert estimate_tokens(params) == 1000 + 600
    with_tools = {**params, "tools": [{"type": "function", "function": {"name": "search_web"}}]}
    assert estimate_tokens(with_tools) > estimate_tokens(params)
    assert estimate_tokens({"messages": []}) == DEFAULT_OUTPUT_ALLOWANCE


def test_the_hosted_budget_is_conservative_and_bounded():
    assert 5_500 <= DemoLimits().tokens_per_minute <= 6_000
    assert load_limits({"PA_DEMO_TOKENS_PER_MINUTE": "5500"}).tokens_per_minute == 5_500
    with pytest.raises(DemoConfigError, match="PA_DEMO_TOKENS_PER_MINUTE"):
        load_limits({"PA_DEMO_TOKENS_PER_MINUTE": "8000"})  # never Groq's own limit: the estimate needs room


# --- exhaustion and the sliding window ---

def test_calls_are_counted_until_the_budget_is_used_up_then_refused_with_the_wait(window, clock):
    window.reserve(2_000)
    clock.t += 10
    window.reserve(2_000)
    clock.t += 10
    with pytest.raises(BudgetExhausted) as refused:
        window.reserve(2_000)  # 6,000 > 5,800
    # Both calls are still running: each is counted from when it finishes, so neither leaves before 60 s from now
    # (counting from when the first started, 40 s, would promise room too early)
    assert refused.value.wait_s == pytest.approx(60.0)
    assert "Try again in about 60 s" in str(refused.value)
    assert window.used() == 4_000  # the refused call was not counted


def test_the_window_frees_as_calls_age_out(window, clock):
    window.reserve(5_000)
    assert window.wait_s(1_000) == pytest.approx(60.0)
    clock.t += 60
    assert window.wait_s(1_000) == 0.0 and window.used() == 0
    window.reserve(5_800)


def test_a_call_larger_than_the_whole_budget_is_never_sent(window):
    with pytest.raises(BudgetExhausted) as refused:
        window.reserve(5_801)
    assert refused.value.wait_s is None and "too large" in str(refused.value)


def test_settling_replaces_the_estimate_and_release_forgets_a_call(window):
    first = window.reserve(1_600)
    window.settle(first, 940)
    assert window.used() == 940
    second = window.reserve(1_600)
    window.release(second)
    assert window.used() == 940


@pytest.mark.parametrize("contents", ["not json", '{"entries": [["a", "soon", 5]]}', '{"entries": 7}', "[]",
                                      '{"entries": [], "groq": {"remaining": "lots"}}'])
def test_a_damaged_budget_file_refuses_calls_for_one_minute_then_starts_afresh(tmp_path, clock, contents):
    path = tmp_path / "tokens.json"
    path.write_text(contents, encoding="utf-8")
    window = TokenBudget(path, now=clock)
    with pytest.raises(BudgetExhausted) as refused:
        window.reserve(100)
    assert refused.value.wait_s == pytest.approx(60.0) and "nothing was sent" in str(refused.value)
    clock.t += 60
    window.reserve(100)  # the damaged file was replaced; it does not stop the app for good


def test_a_budget_file_that_cannot_be_locked_refuses_the_call_without_a_long_wait(tmp_path, clock):
    from filelock import FileLock

    window = TokenBudget(tmp_path / "tokens.json", now=clock)
    window._lock = FileLock(str(window.path) + ".lock", timeout=0.2)
    held, release = threading.Event(), threading.Event()

    def other_visitor():
        with FileLock(str(window.path) + ".lock"):
            held.set()
            release.wait(10)

    thread = threading.Thread(target=other_visitor)
    thread.start()
    held.wait(10)
    try:
        with pytest.raises(BudgetExhausted) as refused:
            window.reserve(100)
        assert refused.value.reason == "unavailable"
    finally:
        release.set()
        thread.join()
    assert budget.LOCK_TIMEOUT_S <= 5  # the only wait anywhere in the budget


# --- shared by every visitor ---

def test_two_sessions_on_the_same_server_share_one_budget(tmp_path, clock):
    path = tmp_path / "tokens.json"
    visitor_a, visitor_b = TokenBudget(path, now=clock), TokenBudget(path, now=clock)  # e.g. two processes
    visitor_a.reserve(5_000)
    with pytest.raises(BudgetExhausted):
        visitor_b.reserve(1_000)
    assert visitor_b.used() == 5_000


def test_concurrent_visitors_never_exceed_the_budget_together(tmp_path, clock):
    path = tmp_path / "tokens.json"
    granted, refused = [], []

    def visitor():
        try:
            granted.append(TokenBudget(path, tokens_per_minute=5_800, now=clock).reserve(1_000))
        except BudgetExhausted:
            refused.append(1)

    threads = [threading.Thread(target=visitor) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(granted) == 5 and len(refused) == 15
    assert TokenBudget(path, now=clock).used() == 5_000


# --- 429 and reset ---

@pytest.mark.parametrize("error,wait", [
    (groq_429(headers={"retry-after": "21"}), 21.0),
    (groq_429("... on tokens per minute (TPM): Limit 8000, Used 6785, Requested 3927. Please try again in 20.1s."),
     20.1),
    (groq_429(), UNKNOWN_WAIT_S),
])
def test_a_429_releases_the_call_and_holds_everyone_until_groqs_retry_after(window, clock, error, wait):
    budget.enable(window)
    with pytest.raises(litellm.RateLimitError):
        with budget.guarded({"messages": [{"role": "user", "content": "x" * 300}], "max_tokens": 600}):
            raise error
    assert window.used() == 0  # Groq refused it: no tokens were spent
    with pytest.raises(BudgetExhausted) as refused:
        window.reserve(100)
    assert refused.value.wait_s == pytest.approx(wait)
    clock.t += wait  # reset: after Groq's wait, calls are allowed again
    window.reserve(100)


def test_other_failures_keep_the_estimate(window):
    budget.enable(window)
    with pytest.raises(TimeoutError):
        with budget.guarded({"messages": [], "max_tokens": 600}):
            raise TimeoutError("no answer")
    assert window.used() == 600  # the call may have been processed


# --- the call points ---

@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("GROQ_BUDGET_KEY", "gsk_FAKE_BUDGET_KEY")


def test_off_by_default_nothing_is_reserved(key, monkeypatch):
    assert budget.active() is None
    with budget.guarded({"messages": [], "max_tokens": 99_999}):
        pass
    monkeypatch.setattr(litellm, "completion", lambda **k: reply())
    build_crewai_llm(GROQ).call([{"role": "user", "content": "hi"}])


def test_an_agent_step_is_reserved_first_and_settled_to_groqs_usage(key, window, monkeypatch):
    budget.enable(window)
    monkeypatch.setattr(litellm, "completion", lambda **k: reply(prompt=3051, completion=65))
    build_crewai_llm(GROQ).call([{"role": "user", "content": "hi"}])
    assert window.used() == 3051 + 65


def test_an_agent_step_that_does_not_fit_is_not_sent(key, window, monkeypatch):
    budget.enable(window)
    window.reserve(5_500)
    sent = []
    monkeypatch.setattr(litellm, "completion", lambda **k: sent.append(k) or reply())
    with pytest.raises(BudgetExhausted):
        build_crewai_llm(GROQ).call([{"role": "user", "content": "hi"}])
    assert sent == []


class FakeStream:
    def __init__(self, chunks):
        self._chunks, self._hidden_params = chunks, {}

    def __iter__(self):
        return iter(self._chunks)


def test_a_streamed_reply_is_settled_from_its_final_usage(key, window, monkeypatch):
    budget.enable(window)
    last = litellm.ModelResponseStream(choices=[])
    last.usage = litellm.Usage(prompt_tokens=700, completion_tokens=20, total_tokens=720)
    sent = []
    monkeypatch.setattr(litellm, "completion", lambda **k: sent.append(k) or FakeStream(
        [litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": "Hi"}}]), last]))
    assert stream_reply(GROQ, [{"role": "user", "content": "hello"}], 300) == "Hi"
    assert sent[0]["stream_options"] == {"include_usage": True} and window.used() == 720


# --- what the visitor sees ---

def test_the_visitor_is_told_nothing_was_sent_and_how_long_to_wait():
    text = describe_error(BudgetExhausted(12.2), GROQ)
    assert text == ("The hosted app's shared per-minute model budget is used up, so nothing was sent. "
                    "Try again in about 13 s.")


def test_the_hosted_page_turns_the_budget_on_and_the_private_app_does_not():
    from personal_agent.demo import app as hosted
    from personal_agent.ui import page

    assert "_token_budget(" in inspect.getsource(hosted.DemoProfile.setup)
    assert "budget" not in inspect.getsource(page).replace("daily_budget", "")


def test_a_visitor_is_refused_without_a_model_call_when_another_used_the_minute(env, tmp_path, clock):
    shared = budget.enable(TokenBudget(tmp_path / "tokens.json", tokens_per_minute=5_800, now=clock))
    other_visitor = make(env)
    shared.reserve(5_500)  # what another visitor's research used in this minute
    visitor = make(env)
    result = visitor.reply("Tell me a fun fact about octopuses")
    assert result.kind == "error" and "shared per-minute model budget is used up" in result.text
    assert env["sent"] == []  # nothing reached Groq
    clock.t += 60
    env["replies"].append(stream_of("Octopuses have three hearts."))
    assert visitor.reply("Tell me a fun fact about octopuses").text == "Octopuses have three hearts."  # minute passed
    assert len(env["sent"]) == 1
    other_visitor.close()
    visitor.close()


def test_code_commands_still_work_when_the_budget_is_used_up(env, tmp_path, clock):
    shared = budget.enable(TokenBudget(tmp_path / "tokens.json", tokens_per_minute=5_800, now=clock))
    shared.reserve(5_800)
    s = make(env)
    assert s.reply("show my todos").kind != "error"  # handled by code: no model call to refuse
    assert env["sent"] == []
    s.close()


# --- final review (2026-11-02): reconciliation, Groq's own view, restarts, malformed input, holds ---

def test_a_settled_call_counts_from_when_it_finished(window, clock):
    """Groq counts a call when it processes it: a 25 s call stays in the window until 60 s after it ended."""
    call = window.reserve(5_000)
    clock.t += 25
    window.settle(call, 4_200)
    clock.t += 40  # 65 s after it started, 40 s after it finished
    assert window.used() == 4_200 and window.wait_s(2_000) == pytest.approx(20.0)


def test_a_call_without_reported_usage_keeps_its_estimate(window):
    budget.enable(window)
    with budget.guarded({"messages": [{"role": "user", "content": "x" * 300}], "max_tokens": 600}):
        budget.note_usage(None)  # e.g. a stream whose last chunk had no usage
    assert window.used() == 100 + 600


def test_every_successful_call_is_settled_to_the_reported_usage(window):
    budget.enable(window)
    for prompt in (900, 1_200, 1_500):
        with budget.guarded({"messages": [{"role": "user", "content": "x" * 3_000}], "max_tokens": 600}):
            budget.note_usage({"prompt_tokens": prompt, "completion_tokens": 50})
    assert window.used() == 900 + 1_200 + 1_500 + 3 * 50  # the three 1,600-token estimates are gone


def test_bookkeeping_that_fails_after_a_call_never_loses_the_answer(window, monkeypatch):
    budget.enable(window)

    def broken(*args):
        raise BudgetExhausted(None, "unavailable")

    monkeypatch.setattr(window, "settle", broken)
    with budget.guarded({"messages": [], "max_tokens": 600}):
        answer = "the model's answer"
    assert answer == "the model's answer" and window.used() == 600  # the estimate stays counted
    monkeypatch.setattr(window, "release", broken)
    with pytest.raises(litellm.RateLimitError):  # the provider's own error, not hidden by the budget's
        with budget.guarded({"messages": [], "max_tokens": 600}):
            raise groq_429(headers={"retry-after": "5"})


class HeaderStream(FakeStream):
    def __init__(self, chunks, headers):
        super().__init__(chunks)
        self._hidden_params = {"additional_headers": headers}


def streamed(monkeypatch, headers, prompt=700):
    last = litellm.ModelResponseStream(choices=[])
    last.usage = litellm.Usage(prompt_tokens=prompt, completion_tokens=20, total_tokens=prompt + 20)
    monkeypatch.setattr(litellm, "completion", lambda **k: HeaderStream(
        [litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": "Hi"}}]), last], headers))
    return stream_reply(GROQ, [{"role": "user", "content": "hello"}], 300)


def test_fewer_remaining_tokens_in_the_headers_make_the_budget_stricter(key, window, clock, monkeypatch):
    """Tokens spent through the account's other keys (local development) are invisible to this window; the
    remaining-tokens header shows them."""
    budget.enable(window)
    streamed(monkeypatch, {"llm_provider-x-ratelimit-remaining-tokens": "1200",
                           "llm_provider-x-ratelimit-reset-tokens": "9.5s"})
    assert window.used() == 720  # the window alone would allow 5,080 more
    window.reserve(1_000)  # comes off the 1,200 as well
    with pytest.raises(BudgetExhausted) as refused:
        window.reserve(500)  # fits the window, not what the provider had left
    assert refused.value.wait_s == pytest.approx(9.5)
    clock.t += 9.5  # the provider's reset: the window alone decides again
    window.reserve(500)


def test_more_remaining_tokens_in_the_headers_never_loosen_the_window(key, window, monkeypatch):
    budget.enable(window)
    window.reserve(5_000)
    streamed(monkeypatch, {"llm_provider-x-ratelimit-remaining-tokens": "7900",
                           "llm_provider-x-ratelimit-reset-tokens": "0.5s"}, prompt=50)
    with pytest.raises(BudgetExhausted):
        window.reserve(1_000)


@pytest.mark.parametrize("headers", [
    {},
    {"llm_provider-x-ratelimit-remaining-tokens": "12"},  # no reset time: cannot be bounded, so ignored
    {"llm_provider-x-ratelimit-remaining-tokens": "-5", "llm_provider-x-ratelimit-reset-tokens": "9s"},
    {"llm_provider-x-ratelimit-remaining-tokens": "12", "llm_provider-x-ratelimit-reset-tokens": "soon"},
    {"llm_provider-x-ratelimit-remaining-tokens": "lots", "llm_provider-x-ratelimit-reset-tokens": "9s"},
])
def test_missing_or_malformed_headers_leave_the_window_to_decide(key, window, monkeypatch, headers):
    budget.enable(window)
    assert streamed(monkeypatch, headers) == "Hi"
    window.reserve(5_000)  # 720 + 5,000 fits the 5,800 window; nothing from the headers was used


def test_a_huge_or_malformed_retry_after_is_capped_and_never_waited_for(window, clock):
    budget.enable(window)
    started = time.monotonic()
    with pytest.raises(litellm.RateLimitError):
        with budget.guarded({"messages": [], "max_tokens": 600}):
            raise groq_429(headers={"retry-after": "999999"})
    assert time.monotonic() - started < 2  # refused work is never waited for or retried
    with pytest.raises(BudgetExhausted) as refused:
        window.reserve(100)
    assert refused.value.wait_s == pytest.approx(budget.MAX_HOLD_S)
    clock.t += budget.MAX_HOLD_S
    window.reserve(100)
    with pytest.raises(litellm.RateLimitError):
        with budget.guarded({"messages": [], "max_tokens": 600}):
            raise groq_429(headers={"retry-after": "in a while"})  # not a duration: the text's wait, else a minute
    assert window.wait_s(100) == pytest.approx(UNKNOWN_WAIT_S)


def test_the_budget_survives_a_process_restart_on_the_same_disk(tmp_path, clock):
    path = tmp_path / "tokens.json"
    before = TokenBudget(path, now=clock)
    before.reserve(4_000)
    before.rate_limited(30)
    after = TokenBudget(path, now=clock)  # a new process: only the file carries over
    assert after.used() == 4_000 and after.wait_s(100) == pytest.approx(30.0)


def test_a_wiped_disk_starts_an_empty_window(tmp_path, clock):
    """A redeploy, reboot or sleep that wipes the disk forgets the last minute: the provider's 429 is then the only
    guard for that minute. This is the temporary ledger's limit; it is not a durable quota."""
    path = tmp_path / "tokens.json"
    TokenBudget(path, now=clock).reserve(5_000)
    path.unlink()
    assert TokenBudget(path, now=clock).used() == 0


def test_times_in_the_future_count_as_now_and_holds_are_capped(tmp_path, clock):
    path = tmp_path / "tokens.json"
    path.write_text('{"entries": [["a", 999999999999, 3000, true]], "blocked_until": 999999999999}', encoding="utf-8")
    window = TokenBudget(path, now=clock)
    assert window.used() == 3_000 and window.wait_s(100) == pytest.approx(budget.MAX_HOLD_S)
    clock.t += budget.MAX_HOLD_S
    assert window.used() == 0 and window.wait_s(100) == 0.0


def test_enable_replaces_so_a_reloaded_module_keeps_the_budget_on(tmp_path, clock):
    first = budget.enable(TokenBudget(tmp_path / "tokens.json", now=clock))
    first.reserve(5_000)
    second = budget.enable(TokenBudget(tmp_path / "tokens.json", now=clock))  # the page's next run
    assert budget.active() is second and second.used() == 5_000


def test_the_hosted_page_turns_the_budget_on_every_run_not_from_a_cache():
    from personal_agent.demo import app as hosted

    source = inspect.getsource(hosted)
    assert "def _token_budget(" in source and "@st.cache_resource\ndef _token_budget" not in source


def test_a_budget_refusal_is_not_mistaken_for_a_rate_limit_by_crewai():
    from crewai.llms.retry import _ThrottlingErrorClassifier

    for refusal in (BudgetExhausted(12.0), BudgetExhausted(None), BudgetExhausted(None, "unavailable")):
        assert not _ThrottlingErrorClassifier.is_throttling_error(refusal)


def test_a_research_step_refused_mid_request_stops_it_and_sends_nothing_more(env, tmp_path, clock, monkeypatch):
    from test_hosted_research import QUERY, SEARCH, hosted_research, results, session, tool_call

    shared = budget.enable(TokenBudget(tmp_path / "tokens.json", tokens_per_minute=5_800, now=clock))
    research, _web = hosted_research({SEARCH: results("History of tea", "Tea")})
    s = session(env, research)
    sent = []

    def completion(**kwargs):  # while this first step runs, another visitor takes the rest of the minute
        sent.append(kwargs)
        shared.reserve(5_800 - shared.used() - 100)
        return tool_call("search_web", {"query": QUERY})

    monkeypatch.setattr(litellm, "completion", completion)
    result = s.reply("Research the history of tea.")
    # the first step was sent, so the visitor is not told that nothing was
    assert result.kind == "error" and "budget ran out partway through this answer" in result.text
    assert "the rest of this answer was not sent" in result.text and "nothing was sent" not in result.text
    assert len(sent) == 1  # the second step was never sent, and nothing was retried
    s.close()
