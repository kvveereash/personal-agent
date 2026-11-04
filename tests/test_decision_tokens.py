"""G1b.6b.2: the tokens in a decision record, from what each model stage reported, never an estimate. The agent
and the research crew from the CrewAI model object's own counters (a before/after snapshot); the hosted app's
streamed routes from the stream's last chunk (one guarded line in llm.py, beside the budget's own note); Cloud and
Backup from the request's result. What is sent and the token budget's accounting are unchanged. Offline: fake
Groq replies and streams, stand-in models, temporary workspaces."""
import json
import threading
from types import SimpleNamespace

import litellm
import pytest
from test_demo import DEMO_KEY, env, groq_reply, make  # noqa: F401  (env: fixture)

import personal_agent.decisions as decisions
from personal_agent import budget, llm
from personal_agent.budget import TokenBudget
from personal_agent.decisions import Recorder, note_usage, validate

CANARY = "QZXCANARY"


def records(s) -> list[dict]:
    path = s.decisions.path
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def chunk(text=None, usage=None):
    choices = [SimpleNamespace(delta=SimpleNamespace(content=text))] if text is not None else []
    return SimpleNamespace(choices=choices, usage=usage)


def stream(*parts, usage=None):
    def fake(**kwargs):
        for part in parts:
            yield chunk(part)
        yield chunk(usage=usage)  # Groq's last chunk: no text, the usage
    return fake


@pytest.fixture
def window(tmp_path):
    """The hosted app's token budget, on: the remote stream then asks for usage (llm.py counting)."""
    token_budget = budget.enable(TokenBudget(tmp_path / "tokens.json", 100_000))
    yield token_budget
    budget.disable()


# --- the sink and the readers ---

@pytest.mark.parametrize("usage,expected", [
    (SimpleNamespace(prompt_tokens=12, completion_tokens=3), {"prompt": 12, "completion": 3, "calls": 1}),
    ({"prompt_tokens": 7, "completion_tokens": 2}, {"prompt": 7, "completion": 2, "calls": 1}),
    ({"prompt_eval_count": 9, "eval_count": 4}, {"prompt": 9, "completion": 4, "calls": 1}),  # Ollama's names
    (SimpleNamespace(prompt_tokens=-5, completion_tokens=CANARY), {"prompt": 0, "completion": 0, "calls": 0}),
    (None, {"prompt": 0, "completion": 0, "calls": 0}),
    ({"prompt_tokens": True, "completion_tokens": None}, {"prompt": 0, "completion": 0, "calls": 0}),
])
def test_usage_is_read_as_whole_numbers_only(usage, expected):
    previous = decisions.begin_usage()
    note_usage(usage)
    assert decisions.end_usage(previous) == expected


def test_usage_with_no_open_sink_is_dropped_and_nothing_ever_raises():
    class Hostile:
        def __getattr__(self, name):
            raise RuntimeError("no")
    note_usage(SimpleNamespace(prompt_tokens=5, completion_tokens=1))  # no sink: dropped
    note_usage(Hostile())
    previous = decisions.begin_usage()
    note_usage(Hostile())
    assert decisions.end_usage(previous) == {"prompt": 0, "completion": 0, "calls": 0}


def test_the_token_status_rules():
    def tokens(*stages, refused=False, partial=False, model=True):
        r = Recorder("0" * 32, "private", "chat")
        if model:
            r.model(SimpleNamespace(name="groq", model="openai/gpt-oss-120b", is_local=False))
        for stage in stages:
            r.usage(*stage)
        r.refused_in_reply, r.partial_work = refused, partial
        return r._tokens()
    assert tokens(model=False) == {"status": "not_applicable"}
    assert tokens((10, 5, 1), (20, 4, 2)) == {"status": "measured", "prompt": 30, "completion": 9, "calls": 3}
    assert tokens((10, 5, 1), (0, 0, 0)) == {"status": "partial", "prompt": 10, "completion": 5, "calls": 1,
                                             "unreported_stages": 1}
    assert tokens((0, 0, 0)) == {"status": "not_reported"}
    assert tokens() == {"status": "unavailable"}
    assert tokens((0, 0, 0), refused=True) == {"status": "measured", "prompt": 0, "completion": 0, "calls": 0}
    assert tokens((0, 0, 0), refused=True, partial=True) == {"status": "not_reported"}


def test_the_validator_keeps_only_token_numbers():
    r = Recorder("0" * 32, "private", "chat")
    record = r.finish("code", "answer")
    record["tokens"] = {"status": "partial", "prompt": 5, "completion": -1, "calls": CANARY,
                        "unreported_stages": 2, "text": CANARY}
    assert validate(record)["tokens"] == {"status": "partial", "prompt": 5, "completion": 0, "calls": 0,
                                          "unreported_stages": 2}
    record["tokens"] = {"status": "not_reported", "prompt": 5}
    assert validate(record)["tokens"] == {"status": "not_reported"}


# --- the hosted app ---

def test_a_hosted_stream_s_tokens_come_from_its_last_chunk(env, window):  # noqa: F811
    s = make(env)
    env["replies"].append(stream("Octopuses have ", "three hearts.",
                                 usage=SimpleNamespace(prompt_tokens=30, completion_tokens=7))())
    try:
        assert s.reply("Tell me a fun fact about octopuses").kind == "answer"
        [record] = records(s)
        assert record["route"] == "chat"
        assert record["tokens"] == {"status": "measured", "prompt": 30, "completion": 7, "calls": 1}
    finally:
        s.close()


def test_a_hosted_agent_turn_s_tokens_come_from_the_model_object(env):  # noqa: F811
    s = make(env)
    env["replies"].append(groq_reply("Your list looks fine."))  # usage 10 + 5 in test_demo's fake
    try:
        s.reply("sort out my to-do list for me")
        [record] = records(s)
        assert record["route"] == "agent"
        assert record["tokens"] == {"status": "measured", "prompt": 10, "completion": 5, "calls": 1}
    finally:
        s.close()


def test_what_is_sent_and_the_budget_s_accounting_are_the_same_with_recording_on_and_off(env, tmp_path,  # noqa: F811
                                                                                        monkeypatch):
    def run(off: bool):
        if off:
            monkeypatch.setenv(decisions.SWITCH_ENV, "off")
        else:
            monkeypatch.delenv(decisions.SWITCH_ENV, raising=False)
        token_budget = budget.enable(TokenBudget(tmp_path / f"tokens-{off}.json", 100_000))
        try:
            s = make(env)
            env["sent"].clear()
            env["replies"].append(stream("Tides follow ", "the moon.",
                                         usage=SimpleNamespace(prompt_tokens=30, completion_tokens=7))())
            reply = s.reply("Tell me a fun fact about tides")
            s.close()
            sent = [{k: v for k, v in kw.items() if k != "messages"} for kw in env["sent"]]
            assert reply.kind == "answer"  # a real streamed answer, not two identical failures
            return reply.kind, reply.text, sent, token_budget.used()
        finally:
            budget.disable()
    assert run(False) == run(True)


def test_a_failure_inside_the_usage_reader_changes_nothing(env, window, monkeypatch):  # noqa: F811
    def boom(*_a, **_k):
        raise RuntimeError("the record's reader broke")
    s = make(env)
    env["replies"].append(stream("Octopuses have ", "three hearts.",
                                 usage=SimpleNamespace(prompt_tokens=30, completion_tokens=7))())
    monkeypatch.setattr(decisions, "note_usage_counts", boom)  # inside note_usage, which must swallow it
    try:
        reply = s.reply("Tell me a fun fact about octopuses")
        assert reply.kind == "answer" and "three hearts" in reply.text
        assert records(s)[-1]["tokens"] == {"status": "not_reported"}
        assert window.used() > 0  # the budget settled on the real usage as before
    finally:
        s.close()


def test_a_budget_refusal_before_the_first_call_is_measured_zero(env):  # noqa: F811
    class BudgetExhausted(Exception):
        wait_s, reason, partial = 12.0, "full", False
    s = make(env)

    def refuse(*_a, **_k):
        raise BudgetExhausted("no room")
    s.assistant.ask = refuse
    try:
        s.reply("sort out my to-do list for me")
        [record] = records(s)
        assert record["outcome"] == "refused"
        assert record["tokens"] == {"status": "measured", "prompt": 0, "completion": 0, "calls": 0}
    finally:
        s.close()


def test_visitors_streaming_at_once_keep_their_own_tokens(env, window, monkeypatch):  # noqa: F811
    tokens_by_thread = {}

    def fake(**kwargs):
        prompt = tokens_by_thread[threading.current_thread().name]
        return stream("An answer ", "for you.", usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=3))()
    monkeypatch.setattr(litellm, "completion", fake)
    sessions = [make(env) for _ in range(3)]
    try:
        def visit(s, n):
            tokens_by_thread[threading.current_thread().name] = 100 + n
            for _ in range(4):
                s.reply("Tell me a fun fact about octopuses")
        threads = [threading.Thread(target=visit, args=(s, n), name=f"visitor-{n}") for n, s in enumerate(sessions)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for n, s in enumerate(sessions):
            seen = records(s)
            assert len(seen) == 4
            assert all(r["tokens"] == {"status": "measured", "prompt": 100 + n, "completion": 3, "calls": 1}
                       for r in seen)
    finally:
        for s in sessions:
            s.close()


# --- the private app ---

def test_a_local_stream_is_not_reported_and_its_request_is_unchanged(tmp_path, monkeypatch):
    """The local stream asks for no usage (llm.py counting is off in the private app): nothing sent changes, and the
    record says the tokens were not reported, never 0."""
    seen = []

    class FakeClient:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            seen.append(kwargs)
            return Stream([chunk("Hello there."), chunk(usage=None)])

    class Stream(list):
        def close(self):
            pass
    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
    local = load_settings(DEFAULT_CONFIG_PATH, env={}).providers["ollama-local"]
    previous = decisions.begin_usage()
    assert llm.stream_reply(local, [{"role": "user", "content": "hi"}], 50) == "Hello there."
    assert decisions.end_usage(previous) == {"prompt": 0, "completion": 0, "calls": 0}
    assert "stream_options" not in seen[0]


def test_a_failure_partway_keeps_the_tokens_already_reported(tmp_path, monkeypatch):
    from test_groq_tool_errors import KEY, SETTINGS, GROQ, text, tool_calls
    from memfakes import FakeIndex
    import personal_agent.chat as chat
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    script = [tool_calls(("add_todo", '{"title": "buy milk"}')),
              litellm.RateLimitError("Rate limit reached", llm_provider="groq", model=GROQ.model)]

    def fake(**kwargs):
        step = script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step
    monkeypatch.setattr(litellm, "completion", fake)
    s = chat.ChatSession(SETTINGS, GROQ, lambda _q: False, lambda _t: None, workspace=tmp_path,
                         index_factory=lambda *_: FakeIndex())
    s.keep_warm = lambda provider: False
    try:
        s.reply("Put 'buy milk' and 'post the letter' on my list.")
        record = records(s)[-1]
        assert record["outcome"] == "partial"
        assert record["tokens"] == {"status": "measured", "prompt": 10, "completion": 5, "calls": 1}
    finally:
        s.close()
    assert text  # imported for the fixture module's helpers


def test_cloud_tokens_come_from_the_request_s_result(tmp_path, monkeypatch):
    from test_cloud_gateway import GENERIC, KEY, LOCAL, SETTINGS, LocalModel
    from memfakes import FakeIndex
    import personal_agent.chat as chat
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    monkeypatch.setattr(litellm, "completion", lambda **_k: litellm.ModelResponse(
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Tides."}}],
        usage={"prompt_tokens": 44, "completion_tokens": 6, "total_tokens": 50}))
    s = chat.ChatSession(SETTINGS, LOCAL, lambda _q: True, lambda _t: None, assistant_factory=LocalModel,
                         workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    s.keep_warm = lambda provider: False
    try:
        reply = s.reply(GENERIC, cloud=True)
        assert reply.kind == "answer", (reply.text, records(s)[-1])
        assert records(s)[-1]["tokens"] == {"status": "measured", "prompt": 44, "completion": 6, "calls": 1}
        s.reply("Explain how rainbows form in one sentence.", backup=True)  # a new question: not this chat's
        assert records(s)[-1]["reason"] == "backup_sent", records(s)[-1]["reason"]
        assert records(s)[-1]["tokens"] == {"status": "measured", "prompt": 44, "completion": 6, "calls": 1}
    finally:
        s.close()
    assert DEMO_KEY not in (tmp_path / "logs" / "decisions.jsonl").read_text(encoding="utf-8")
