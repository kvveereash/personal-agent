"""G0.2a (failures.py): every failed model call is classified once and explained in one message per kind, in the
private app's and the hosted app's words. Nothing is retried, nothing waits, nothing switches model. Offline: LiteLLM
exceptions are built locally; nothing is sent (docs/g0.2-failure-handling-plan.md)."""
import time

import httpx
import litellm
import pytest
from test_demo import DEMO_KEY, env, make  # noqa: F401  (env is a fixture)

from personal_agent.agent import EmptyResponse, one_try_per_call
from personal_agent.budget import BudgetExhausted
from personal_agent.chat import MAX_ERROR_CHARS, describe_error
from personal_agent.config import ProviderConfig
from personal_agent.demo.config import demo_provider
from personal_agent.failures import (TOOL_CALL_REJECTED_AFTER_TEXT, TOOL_CALL_REJECTED_TEXT, FailureKind, classify,
                                     failure_report)
from personal_agent.llm import ProviderUnavailable

GROQ = ProviderConfig(name="groq", kind="groq", model="qwen/qwen3.8-27b", hosting="remote", cost="free",
                      timeout_s=60.0, max_retries=0, api_key_env="GROQ_API_KEY")
HOSTED = demo_provider()
KEY = "gsk_FAKE_FAILURE_KEY_0123456789"
REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
TPM = ("Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01SECRET` service tier `on_demand` on "
       "tokens per minute (TPM): Limit 8000, Used 6785, Requested 3927. Please try again in 20.1s.")
RPD = ("Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01SECRET` service tier `on_demand` on "
       "requests per day (RPD): Limit 1000, Used 1000, Requested 1. Please try again in 2m59.56s.")


def response(status, headers=None):
    return httpx.Response(status, headers=headers or {}, request=REQUEST)


def rate_limited(text="Rate limit reached", headers=None):
    return litellm.RateLimitError(text, llm_provider="groq", model="qwen/qwen3.8-27b",
                                  response=response(429, headers))


ERRORS = {
    "tpm": (rate_limited(TPM), FailureKind.RATE_MINUTE),
    "rpm": (rate_limited(TPM.replace("tokens per minute (TPM)", "requests per minute (RPM)")), FailureKind.RATE_MINUTE),
    "tpd": (rate_limited(TPM.replace("tokens per minute (TPM)", "tokens per day (TPD)")), FailureKind.RATE_DAY),
    "rpd": (rate_limited(RPD), FailureKind.RATE_DAY),
    "429 with no type": (rate_limited("Too many requests"), FailureKind.RATE_MINUTE),
    "budget": (BudgetExhausted(12.0), FailureKind.BUDGET),
    "timeout": (litellm.Timeout("timed out", model="groq/x", llm_provider="groq"), FailureKind.TIMEOUT),
    "connection": (litellm.APIConnectionError("connection reset", model="groq/x", llm_provider="groq"),
                   FailureKind.UNREACHABLE),
    "401": (litellm.AuthenticationError("invalid api key " + KEY, model="groq/x", llm_provider="groq"),
            FailureKind.AUTH),
    "403": (litellm.PermissionDeniedError("forbidden", model="groq/x", llm_provider="groq", response=response(403)),
            FailureKind.AUTH),
    "404": (litellm.NotFoundError("model not found", model="groq/x", llm_provider="groq"), FailureKind.MODEL_GONE),
    "context": (litellm.ContextWindowExceededError("too long", model="groq/x", llm_provider="groq"),
                FailureKind.TOO_LARGE),
    "400": (litellm.BadRequestError("bad request", model="groq/x", llm_provider="groq"), FailureKind.BAD_REQUEST),
    # Groq's 400s as LiteLLM raised them in the 2026-11-13 agent live check (the generation text is synthetic)
    "tool_use_failed": (litellm.BadRequestError(
        'GroqException - {"error":{"message":"Failed to call a function. Please adjust your prompt. See '
        "'failed_generation' for more details.\",\"type\":\"invalid_request_error\",\"code\":\"tool_use_failed\","
        '"failed_generation":"<tool_call>\\n<function=delete_todo>{\\"todo_id\\": 7, \\"why\\": \\"ARG-SECRET\\"}"}}',
        model="groq/x", llm_provider="groq"), FailureKind.TOOL_CALL_REJECTED),
    "400 invalid_api_key": (litellm.BadRequestError(
        'GroqException - {"error":{"message":"Invalid API Key","type":"invalid_request_error","code":'
        '"invalid_api_key"}}', model="groq/x", llm_provider="groq"), FailureKind.AUTH),
    "400 another code": (litellm.BadRequestError(
        'GroqException - {"error":{"message":"The model has been decommissioned","code":"model_decommissioned"}}',
        model="groq/x", llm_provider="groq"), FailureKind.BAD_REQUEST),
    "500": (litellm.InternalServerError("boom", llm_provider="groq", model="groq/x"), FailureKind.SERVER),
    "503": (litellm.ServiceUnavailableError("down", llm_provider="groq", model="groq/x", response=response(503)),
            FailureKind.SERVER),
    "empty": (EmptyResponse("The model returned an empty answer."), FailureKind.EMPTY),
    "other": (RuntimeError("boom " + KEY), FailureKind.UNKNOWN),
}


@pytest.mark.parametrize("name", list(ERRORS))
def test_every_failure_has_one_kind(name):
    error, kind = ERRORS[name]
    assert classify(error, GROQ).kind is kind


def test_a_wrapped_failure_keeps_its_kind():
    try:
        try:
            raise ERRORS["tpm"][0]
        except Exception as inner:
            raise ProviderUnavailable("groq: ...") from inner
    except ProviderUnavailable as outer:
        assert classify(outer, GROQ).kind is FailureKind.RATE_MINUTE


def test_the_classification_holds_no_message_text_and_no_key():
    failure = classify(ERRORS["tpm"][0], GROQ)
    assert (failure.provider, failure.limit_type, failure.retry_after_s, failure.status) == ("groq", "TPM", 20.1, 429)
    assert "org_" not in repr(failure) and KEY not in repr(failure)


# --- waits ---

def test_the_retry_after_header_wins_over_groqs_text():
    failure = classify(rate_limited(TPM, {"retry-after": "21"}), GROQ)
    assert failure.retry_after_s == 21.0
    assert describe_error(rate_limited(TPM, {"retry-after": "21"}), GROQ).endswith("Try again in about 21 s.")


def test_without_a_wait_a_minute_limit_says_60_s_and_a_day_limit_says_tomorrow():
    assert describe_error(rate_limited("Too many requests"), GROQ) == (
        "groq: rate limit reached, not retried. Try again in about 60 s.")
    day = describe_error(rate_limited(RPD), GROQ)
    assert day == "groq: today's limit is used up (rate limit, daily request limit), not retried. Try again tomorrow."


# --- messages ---

PRIVATE_WORDS = {
    "tpm": "groq: rate limit reached (per-minute token limit), not retried. Try again in about 20 s.",
    "rpm": "groq: rate limit reached (per-minute request limit), not retried. Try again in about 20 s.",
    "timeout": "groq: no answer within 60s (timeout_s in config/providers.toml).",
    "connection": "groq: could not reach the model.",
    "401": "groq: the API key was rejected. Check GROQ_API_KEY in .env.",
    "404": "groq: model 'qwen/qwen3.8-27b' was not found or has been withdrawn. Check config/providers.toml.",
    "context": "groq: that request is too large for the model. Try a shorter message.",
    "503": "groq: the model's service had an error (HTTP 503), not retried. Try again shortly.",
    "budget": ("The hosted app's shared per-minute model budget is used up, so nothing was sent. Try again in "
               "about 12 s."),
    "tool_use_failed": TOOL_CALL_REJECTED_TEXT,  # the same plain words in both apps: never Groq's body
    "400 invalid_api_key": "groq: the API key was rejected. Check GROQ_API_KEY in .env.",  # as a 401 is
    # 2026-11-13 hardening: these used to print the exception's own text ("BadRequestError: ..." / "RuntimeError: ...")
    "400": "groq: the model could not handle that request (HTTP 400), not retried.",
    "400 another code": "groq: the model could not handle that request (HTTP 400), not retried.",
    "500": "groq: the model's service had an error (HTTP 500), not retried. Try again shortly.",
    "other": "groq: something went wrong while answering (RuntimeError), so nothing was answered.",
}


@pytest.mark.parametrize("name", list(PRIVATE_WORDS))
def test_the_private_app_names_the_provider_and_what_to_check(name):
    assert describe_error(ERRORS[name][0], GROQ) == PRIVATE_WORDS[name]


@pytest.mark.parametrize("name", list(ERRORS))
def test_the_hosted_app_never_shows_a_provider_key_or_setting_name(name):
    text = describe_error(ERRORS[name][0], HOSTED, secrets=[KEY, DEMO_KEY], hosted=True)
    for internal in ("groq-demo", "GROQ_DEMO_API_KEY", ".env", "providers.toml", "timeout_s", "reasoning_effort",
                     "org_", KEY, "Rate limit reached for model"):
        assert internal not in text, (name, internal, text)
    assert text and text[0].isupper()


def test_hosted_messages_say_what_happened_in_plain_words():
    words = {name: describe_error(ERRORS[name][0], HOSTED, hosted=True) for name in ERRORS}
    assert words["tpm"] == ("The model is busy right now (rate limit, per-minute token limit), so this was not "
                            "retried. Try again in about 20 s.")
    assert words["rpd"] == ("Today's model limit for this demo is used up (rate limit, daily request limit). Please "
                            "try again tomorrow.")
    assert words["401"] == "The app's API key was rejected, so nothing was answered: the app is not configured correctly."
    assert words["timeout"] == "The model gave no answer within 30s. Try again in a moment."
    assert words["other"] == "Something went wrong while answering, so nothing was answered."
    assert words["tool_use_failed"] == ("I couldn't complete that action because the AI generated an invalid tool "
                                        "request. Nothing was changed. Please try again.")
    assert words["400 invalid_api_key"] == words["401"]  # a key Groq rejected with 400: the key message, as before
    assert words["400"] == words["400 another code"] == "The model could not handle that request."  # unchanged


# --- Groq's tool_use_failed (2026-11-13 agent live check) ---

def test_a_rejected_tool_call_never_shows_groqs_body_the_arguments_or_a_trace():
    error = ERRORS["tool_use_failed"][0]
    for text in (describe_error(error, GROQ), describe_error(error, HOSTED, hosted=True)):
        assert text == TOOL_CALL_REJECTED_TEXT
        for raw in ("GroqException", "failed_generation", "tool_call", "delete_todo", "todo_id", "ARG-SECRET",
                    "{", "Traceback", "BadRequestError", "invalid_request_error"):
            assert raw not in text


def test_the_code_is_found_in_the_message_in_the_body_and_through_a_wrapper():
    class Body(Exception):
        status_code = 400
        body = {"error": {"message": "Failed to call a function.", "code": "tool_use_failed"}}

    assert classify(Body("Failed to call a function."), GROQ).kind is FailureKind.TOOL_CALL_REJECTED
    try:
        try:
            raise ERRORS["tool_use_failed"][0]
        except Exception as inner:
            raise ProviderUnavailable("groq: ...") from inner
    except ProviderUnavailable as outer:
        assert classify(outer, GROQ).kind is FailureKind.TOOL_CALL_REJECTED


def test_after_an_earlier_change_the_message_says_nothing_else_was_changed():
    alone = failure_report(TOOL_CALL_REJECTED_TEXT)
    assert alone == TOOL_CALL_REJECTED_TEXT
    after = failure_report(TOOL_CALL_REJECTED_TEXT, done=['added the to-do "buy milk"'])
    assert after.startswith('Already done before the failure: added the to-do "buy milk".')
    assert after.endswith(TOOL_CALL_REJECTED_AFTER_TEXT) and "Nothing was changed" not in after
    cut = failure_report(TOOL_CALL_REJECTED_TEXT, streamed="Let me", done=['added the to-do "buy milk"'])
    assert TOOL_CALL_REJECTED_AFTER_TEXT in cut and "Nothing was changed" not in cut


def test_the_benchmark_still_scores_a_rejected_tool_call_as_the_models_tool_error():
    from types import SimpleNamespace

    from personal_agent.benchmark import classify_turn

    log = SimpleNamespace(blocked=None, failures=[ERRORS["tool_use_failed"][0]], finish_reasons=[])
    status, kind, _tags = classify_turn(SimpleNamespace(track="B"), GROQ, log, None, True, False, "agent", [])
    assert (status, kind) == ("tool_error", "bad_request")  # as in the registered G1c evidence: runs stay comparable
    log.failures = [ERRORS["400 another code"][0]]  # any other 400 is the harness's, as before
    assert classify_turn(SimpleNamespace(track="B"), GROQ, log, None, True, False, "agent", [])[0] == "harness"


def test_a_rejected_tool_call_is_never_offered_another_model_nor_treated_as_transient():
    from personal_agent.chat import BACKUP_OFFER_KINDS
    from personal_agent.task_runners import TRANSIENT_KINDS

    assert FailureKind.TOOL_CALL_REJECTED not in BACKUP_OFFER_KINDS  # the private app offers no backup model for it
    assert FailureKind.TOOL_CALL_REJECTED not in TRANSIENT_KINDS  # a task step is not retried


# --- 2026-11-13 hardening: no provider text in any message, in either app ---

RAW = ('GroqException - {"error":{"message":"RAW-PROVIDER-BODY in org_01SECRET","type":"invalid_request_error",'
       '"failed_generation":"<tool_call><function=delete_todo>{todo_id: 7, note: ARG-SECRET}"}} key ' + KEY)
LEAKS = ("RAW-PROVIDER-BODY", "org_01SECRET", "ARG-SECRET", "failed_generation", "delete_todo", "todo_id",
         "GroqException", "invalid_request_error", KEY, "gsk_", "{", "Traceback", 'File "')


def raw_errors():
    """One error of every category, each carrying a provider's raw body, tool arguments and a key in its text."""
    return {
        "invalid key (401)": litellm.AuthenticationError(RAW, model="groq/x", llm_provider="groq"),
        "invalid key (400)": litellm.BadRequestError(RAW + ' "code":"invalid_api_key"', model="groq/x",
                                                     llm_provider="groq"),
        "rate limit": litellm.RateLimitError(RAW, llm_provider="groq", model="groq/x", response=response(429)),
        "malformed tool call": litellm.BadRequestError(RAW + ' "code":"tool_use_failed"', model="groq/x",
                                                       llm_provider="groq"),
        "timeout": litellm.Timeout(RAW + " timed out", model="groq/x", llm_provider="groq"),
        "server error": litellm.InternalServerError(RAW, llm_provider="groq", model="groq/x"),
        "other bad request": litellm.BadRequestError(RAW, model="groq/x", llm_provider="groq"),
        "model gone": litellm.NotFoundError(RAW, model="groq/x", llm_provider="groq"),
        "too large": litellm.ContextWindowExceededError(RAW, model="groq/x", llm_provider="groq"),
        "unreachable": litellm.APIConnectionError(RAW, model="groq/x", llm_provider="groq"),
        "unknown provider error": litellm.APIError(status_code=418, message=RAW, llm_provider="groq", model="groq/x"),
        "unknown local error": RuntimeError(RAW),
    }


CATEGORY_KINDS = {
    "invalid key (401)": FailureKind.AUTH, "invalid key (400)": FailureKind.AUTH,
    "rate limit": FailureKind.RATE_MINUTE, "malformed tool call": FailureKind.TOOL_CALL_REJECTED,
    "timeout": FailureKind.TIMEOUT, "server error": FailureKind.SERVER, "other bad request": FailureKind.BAD_REQUEST,
    "model gone": FailureKind.MODEL_GONE, "too large": FailureKind.TOO_LARGE, "unreachable": FailureKind.UNREACHABLE,
    "unknown provider error": FailureKind.UNKNOWN, "unknown local error": FailureKind.UNKNOWN,
}


@pytest.mark.parametrize("category", list(CATEGORY_KINDS))
@pytest.mark.parametrize("hosted", [False, True])
def test_no_message_shows_a_providers_body_tool_arguments_or_a_key(category, hosted):
    error = raw_errors()[category]
    assert classify(error, GROQ).kind is CATEGORY_KINDS[category]  # the categories are unchanged
    text = describe_error(error, HOSTED if hosted else GROQ, secrets=[], hosted=hosted)  # no redaction to lean on
    assert text and text[0].isupper() or text.startswith("groq")
    for leak in LEAKS:
        assert leak not in text, (category, hosted, leak, text)


def test_each_category_keeps_its_own_plain_words():
    errors = raw_errors()
    private = {c: describe_error(errors[c], GROQ) for c in errors}
    hosted = {c: describe_error(errors[c], HOSTED, hosted=True) for c in errors}
    assert private["invalid key (401)"] == private["invalid key (400)"] == (
        "groq: the API key was rejected. Check GROQ_API_KEY in .env.")
    assert private["rate limit"] == "groq: rate limit reached, not retried. Try again in about 60 s."
    assert private["malformed tool call"] == hosted["malformed tool call"] == TOOL_CALL_REJECTED_TEXT  # unchanged
    assert private["timeout"] == "groq: no answer within 60s (timeout_s in config/providers.toml)."
    assert private["server error"] == "groq: the model's service had an error (HTTP 500), not retried. Try again shortly."
    assert private["other bad request"] == "groq: the model could not handle that request (HTTP 400), not retried."
    assert private["unknown provider error"] == (
        "groq: something went wrong while answering (APIError), so nothing was answered.")
    assert hosted["other bad request"] == "The model could not handle that request."
    assert hosted["unknown provider error"] == hosted["unknown local error"] == (
        "Something went wrong while answering, so nothing was answered.")
    assert len(set(private.values())) == 11  # each category its own words (only the two invalid keys share theirs)


def test_a_failure_wrapped_by_the_private_cloud_path_holds_no_provider_text(env):
    """llm.single_request (ping and the private app's cloud gateway) wraps a failure in ProviderUnavailable, whose
    words the private app then shows as they are: they must be clean too."""
    from personal_agent.llm import single_request

    for category in ("other bad request", "unknown provider error", "server error", "malformed tool call"):
        env["replies"].append(raw_errors()[category])
        with pytest.raises(ProviderUnavailable) as caught:
            single_request(HOSTED, [{"role": "user", "content": "hello"}], 16)
        for text in (str(caught.value), describe_error(caught.value, HOSTED)):
            for leak in LEAKS:
                assert leak not in text, (category, leak, text)
    assert len(env["sent"]) == 4  # one try each


def test_the_benchmark_classifications_are_unchanged():
    from types import SimpleNamespace

    from personal_agent.benchmark import classify_turn

    def turn(error):
        log = SimpleNamespace(blocked=None, failures=[error], finish_reasons=[])
        return classify_turn(SimpleNamespace(track="B"), GROQ, log, None, True, False, "agent", [])[:2]

    errors = raw_errors()
    assert turn(errors["rate limit"]) == ("infra", "rate_minute")
    assert turn(errors["timeout"]) == ("infra", "timeout")
    assert turn(errors["server error"]) == ("infra", "server")
    assert turn(errors["model gone"]) == ("infra", "model_gone")
    assert turn(errors["unreachable"]) == ("infra", "unreachable")
    assert turn(errors["malformed tool call"]) == ("tool_error", "bad_request")
    assert turn(errors["other bad request"]) == ("harness", "bad_request")
    assert turn(errors["invalid key (401)"]) == ("harness", "auth")
    assert turn(errors["unknown local error"]) == ("harness", "unknown")
    assert turn(EmptyResponse("The model returned an empty answer.")) == ("failed", "empty")


def test_messages_are_redacted_and_capped():
    text = describe_error(RuntimeError(KEY + " " + "x" * 2000), GROQ, secrets=[KEY])
    assert KEY not in text and len(text) <= MAX_ERROR_CHARS


# --- one try, no wait, no switch ---

@pytest.mark.parametrize("name", ["tpm", "rpd", "timeout", "503", "404", "400", "context", "connection",
                                  "tool_use_failed", "400 invalid_api_key"])
def test_the_hosted_app_tries_once_and_never_switches_model(env, name):
    s = make(env)
    env["replies"].append(ERRORS[name][0])
    result = s.reply("Tell me a fun fact about octopuses")
    assert result.kind == "error"
    assert [k["model"] for k in env["sent"]] == ["groq/qwen/qwen3.8-27b"]
    assert "groq-demo" not in result.text and DEMO_KEY not in result.text
    s.close()


def test_crewai_makes_one_call_and_does_not_sleep_inside_the_guard(monkeypatch):
    from crewai.llms import retry

    calls, sleeps = [], []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    def limited():
        calls.append(1)
        raise rate_limited()

    with one_try_per_call(), pytest.raises(litellm.RateLimitError):
        retry.run_with_rate_limit_retry(limited, sleep=lambda s: sleeps.append(s))
    assert calls == [1] and sleeps == []


def test_the_guard_is_on_for_every_crew_run_in_both_apps():
    import inspect

    from personal_agent import agent
    from personal_agent.demo import session

    assert "with one_try_per_call(), budget.run():" in inspect.getsource(agent._kickoff)
    assert "_no_crewai_rate_limit_retry" not in inspect.getsource(session)  # one guard, in agent.py
