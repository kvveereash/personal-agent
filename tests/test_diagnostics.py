"""diagnostics.py: safe facts about each remote model call (status, model, tokens, latency, Groq's rate-limit
headers and the numbers in its 429 text), never keys, prompts or private text. Off unless turned on; the hosted app
turns it on. Offline: litellm.completion is faked."""
import inspect

import httpx
import litellm
import pytest

from personal_agent import diagnostics
from personal_agent.config import ProviderConfig
from personal_agent.diagnostics import Diagnostics, duration_s, parse_rate_limit, rate_headers
from personal_agent.llm import ProviderUnavailable, build_crewai_llm, single_request, stream_reply

KEY = "gsk_FAKE_DIAG_KEY_0123456789"
PRIVATE = "my private note about Alice's account"
GROQ = ProviderConfig(name="groq-demo", kind="groq", model="qwen/qwen3.8-27b", hosting="remote", cost="free",
                      timeout_s=30.0, max_retries=0, api_key_env="GROQ_DIAG_KEY")
TPM_TEXT = ('GroqException - {"error":{"message":"Rate limit reached for model `qwen/qwen3.8-27b` in organization '
            '`org_01SECRETORG` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 6785, '
            'Requested 3927. Please try again in 20.1s.","type":"tokens","code":"rate_limit_exceeded"}}')
RPD_TEXT = ("Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_x` service tier `on_demand` on "
            "requests per day (RPD): Limit 1000, Used 1000, Requested 1. Please try again in 2m59.56s.")


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("GROQ_DIAG_KEY", KEY)


def reply(text="ok", prompt=120, completion=8):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": text}}],
                                 usage={"prompt_tokens": prompt, "completion_tokens": completion,
                                        "total_tokens": prompt + completion})


def rate_limited(text=TPM_TEXT, headers=None):
    headers = {"retry-after": "21", "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "0",
               "x-ratelimit-reset-tokens": "7.66s", "set-cookie": "session=abc", **(headers or {})}
    response = httpx.Response(429, headers=headers,
                              request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    return litellm.RateLimitError(message=text, llm_provider="groq", model="qwen/qwen3.8-27b", response=response)


def messages():
    return [{"role": "system", "content": "Be brief."}, {"role": "user", "content": PRIVATE}]


def only(recorder, kind):
    """This test's own call: recording is per process, so a page worker left running by an earlier test could add
    one of its own."""
    return [r for r in recorder.recent() if r.kind == kind]


def assert_safe(line):
    for private in (KEY, PRIVATE, "Be brief", "org_01SECRETORG", "session=abc", "Rate limit reached", "Alice"):
        assert private not in line, private


# --- parsing ---

@pytest.mark.parametrize("text,seconds", [("20.1s", 20.1), ("2m59.56s", 179.56), ("250ms", 0.25), ("7", 7.0),
                                          ("1h", 3600.0), ("", None), (None, None), ("soon", None), ("1s; x=y", None)])
def test_durations(text, seconds):
    assert duration_s(text) == seconds


def test_groq_429_text_gives_the_limit_and_its_numbers_only():
    tpm = parse_rate_limit(TPM_TEXT)
    assert (tpm.limit_type, tpm.limit, tpm.used, tpm.requested, tpm.retry_after_s) == ("TPM", 8000, 6785, 3927, 20.1)
    rpd = parse_rate_limit(RPD_TEXT)
    assert (rpd.limit_type, rpd.limit, rpd.used, rpd.requested, rpd.retry_after_s) == ("RPD", 1000, 1000, 1, 179.56)
    unknown = parse_rate_limit("Too many requests")
    assert unknown.limit_type is None and unknown.retry_after_s is None


def test_only_rate_limit_headers_with_safe_values_are_kept():
    headers = {"X-RateLimit-Remaining-Tokens": "512", "llm_provider-x-ratelimit-reset-requests": "2m59.56s",
               "retry-after": "21", "x-ratelimit-limit-tokens": "8000; drop table", "authorization": f"Bearer {KEY}",
               "set-cookie": "session=abc", "x-request-id": "req_123"}
    assert rate_headers(headers) == {"x-ratelimit-remaining-tokens": "512", "x-ratelimit-reset-requests": "2m59.56s",
                                     "retry-after": "21"}
    assert rate_headers(None) == {}


# --- off by default (the private app) ---

def test_recording_is_off_unless_turned_on(key, monkeypatch):
    sent = []
    monkeypatch.setattr(litellm, "completion", lambda **k: sent.append(k) or reply())
    assert diagnostics.active() is None
    with diagnostics.observe("single", {"model": "m", "messages": []}) as seen:
        assert seen is None
    single_request(GROQ, messages(), 50)
    assert diagnostics.active() is None and len(sent) == 1


def test_the_hosted_page_turns_recording_on_and_the_private_app_does_not():
    from personal_agent.demo import app as hosted
    from personal_agent.ui import page

    assert "diagnostics.enable()" in inspect.getsource(hosted.DemoProfile.setup)
    assert "diagnostics" not in inspect.getsource(page)


def test_enable_keeps_the_recorder_already_on():
    first = diagnostics.enable(Diagnostics(emit=None))
    assert diagnostics.enable(Diagnostics(emit=None)) is first and diagnostics.enable() is first


# --- what is recorded ---

def test_a_plain_request_records_status_tokens_latency_and_shape(key, monkeypatch):
    recorder = diagnostics.enable(Diagnostics(emit=None))
    monkeypatch.setattr(litellm, "completion", lambda **k: reply(prompt=321, completion=12))
    single_request(GROQ, messages(), 50)
    [record] = only(recorder, "single")
    assert (record.kind, record.model, record.status, record.outcome) == ("single", "groq/qwen/qwen3.8-27b", 200, "ok")
    assert (record.prompt_tokens, record.completion_tokens, record.max_tokens) == (321, 12, 50)
    assert (record.messages, record.message_chars, record.tools) == (2, len("Be brief.") + len(PRIVATE), None)
    assert record.latency_ms >= 0 and record.limit_type is None
    assert_safe(record.line())


def test_a_429_records_the_limit_type_retry_wait_and_headers_and_is_not_retried(key, monkeypatch):
    lines, sent = [], []
    recorder = diagnostics.enable(Diagnostics(emit=lines.append))

    def refuse(**kwargs):
        sent.append(kwargs)
        raise rate_limited()

    monkeypatch.setattr(litellm, "completion", refuse)
    with pytest.raises(ProviderUnavailable, match="rate limit"):
        single_request(GROQ, messages(), 50)
    [record] = only(recorder, "single")
    assert len(sent) == 1
    assert (record.status, record.outcome, record.limit_type) == (429, "RateLimitError", "TPM")
    assert (record.limit, record.used, record.requested) == (8000, 6785, 3927)
    assert record.retry_after_s == 21.0  # the header wins over the text's 20.1 s
    assert record.headers == {"retry-after": "21", "x-ratelimit-limit-tokens": "8000",
                              "x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "7.66s"}
    assert record.line() in lines and lines[0].startswith("pa-diagnostics {")
    assert_safe(lines[0])


def test_without_a_retry_after_header_the_wait_comes_from_groqs_text(key, monkeypatch):
    recorder = diagnostics.enable(Diagnostics(emit=None))
    error = rate_limited(RPD_TEXT)
    error.response = httpx.Response(429, request=error.response.request)  # no headers at all

    def refuse(**kwargs):
        raise error

    monkeypatch.setattr(litellm, "completion", refuse)
    with pytest.raises(ProviderUnavailable):
        single_request(GROQ, messages(), 50)
    [record] = only(recorder, "single")
    assert (record.limit_type, record.retry_after_s, record.headers) == ("RPD", 179.56, {})


class FakeStream:
    def __init__(self, chunks, headers):
        self._chunks, self._hidden_params = chunks, {"additional_headers": headers}

    def __iter__(self):
        return iter(self._chunks)


def chunk(text=None, usage=None):
    out = litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": text}}] if text else [])
    if usage:
        out.usage = litellm.Usage(**usage)
    return out


def test_a_streamed_reply_records_its_headers_and_final_usage(key, monkeypatch):
    recorder = diagnostics.enable(Diagnostics(emit=None))
    sent = []
    headers = {"llm_provider-x-ratelimit-remaining-tokens": "7100", "llm_provider-x-ratelimit-reset-tokens": "6.7s"}

    def stream(**kwargs):
        sent.append(kwargs)
        return FakeStream([chunk("Hello"), chunk(" there"),
                           chunk(usage={"prompt_tokens": 900, "completion_tokens": 3, "total_tokens": 903})], headers)

    monkeypatch.setattr(litellm, "completion", stream)
    assert stream_reply(GROQ, messages(), 300) == "Hello there"
    [record] = only(recorder, "stream")
    assert sent[0]["stream_options"] == {"include_usage": True}
    assert (record.kind, record.prompt_tokens, record.completion_tokens, record.max_tokens) == ("stream", 900, 3, 300)
    assert record.headers == {"x-ratelimit-remaining-tokens": "7100", "x-ratelimit-reset-tokens": "6.7s"}


def test_with_recording_off_a_streamed_request_is_unchanged(key, monkeypatch):
    sent = []
    monkeypatch.setattr(litellm, "completion", lambda **k: sent.append(k) or FakeStream([chunk("Hi")], {}))
    assert stream_reply(GROQ, messages(), 300) == "Hi"
    assert "stream_options" not in sent[0]


def test_each_crewai_agent_step_is_recorded_with_its_usage(key, monkeypatch):
    recorder = diagnostics.enable(Diagnostics(emit=None))
    monkeypatch.setattr(litellm, "completion", lambda **k: reply("Final answer", prompt=3051, completion=65))
    llm = build_crewai_llm(GROQ)
    assert type(llm).__name__ == "LiteLLMWithoutCacheMarker"
    llm.call(messages())
    [record] = only(recorder, "agent")
    assert (record.kind, record.status, record.prompt_tokens, record.completion_tokens) == ("agent", 200, 3051, 65)
    assert record.messages == 2
    assert_safe(record.line())


def test_crewai_still_has_the_methods_the_recorder_wraps():
    """If CrewAI renames these, agent steps would silently stop being recorded."""
    from crewai import LLM

    for name in ("_handle_non_streaming_response", "_track_token_usage_internal"):
        assert callable(getattr(LLM, name, None)), name


def test_a_log_that_cannot_be_written_never_breaks_an_answer(key, monkeypatch):
    def broken(line):
        raise OSError("disk full")

    recorder = diagnostics.enable(Diagnostics(emit=broken))
    monkeypatch.setattr(litellm, "completion", lambda **k: reply("fine"))
    assert single_request(GROQ, messages(), 50).text == "fine"
    assert len(only(recorder, "single")) == 1


def test_only_the_most_recent_records_are_kept():
    recorder = Diagnostics(emit=None, keep=3)
    for i in range(5):
        recorder.add(diagnostics.CallRecord(kind="single", model="m", status=200, outcome="ok", latency_ms=i))
    assert [r.latency_ms for r in recorder.recent()] == [2, 3, 4]
