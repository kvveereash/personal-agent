"""G0.5a: the calculator in the chat. Plain arithmetic is answered by code with no model call in both apps; anything
that might be something else (a date, a time, a phone number, a version, a score, a word problem, a to-do) keeps its
route; Cloud and Backup mode keep a calculation on this computer; the page says "Calculated by code" and names no
model (docs/g0.5-calculator-plan.md). Offline: fake models, fake Groq, Streamlit's AppTest."""
import json

import pytest
from memfakes import FakeIndex
from test_cloud_gateway import LocalModel, cloud  # noqa: F401  (cloud is a fixture)
from test_demo import env, make  # noqa: F401  (env is a fixture)
from test_ui import chips, fresh_fakes, page, send, streamlit_test  # noqa: F401  (fixtures)

import personal_agent.chat as chat
from personal_agent import diagnostics
from personal_agent.about import CALCULATOR, Status, about_reply
from personal_agent.calculator import DONE_BY_CODE, parse_calculation
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.demo.session import HOSTED_HELP
from personal_agent.ui.page import ROUTE_CHIPS

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={"GROQ_API_KEY": "gsk_FAKE_CALC_KEY_0123456789"})
LOCAL = SETTINGS.providers["ollama-local"]
KEPT_REASON = "it is a command or a request about your own data, which this computer handles"


class Recorder:
    """Records every model route a request used."""

    calls: list = []

    def __init__(self, provider, tools_factory):
        self.provider = provider

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        Recorder.calls.append(("agent", request))
        return "agent answer"

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        Recorder.calls.append(("chat", request))
        return "chat answer"

    def research(self, request, tools):
        Recorder.calls.append(("research", request))
        return "research answer"


@pytest.fixture
def s(tmp_path, monkeypatch):
    Recorder.calls = []
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    session = chat.ChatSession(SETTINGS, LOCAL, lambda q: False, lambda _t: None, assistant_factory=Recorder,
                               workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    session.keep_warm = lambda provider: False
    yield session
    session.close()


# --- which requests the calculator answers ---

INTERCEPTED = [
    ("what is 15% of 240?", "15% of 240"), ("What's 12 * 7?", "12 * 7"), ("what’s 2^10", "2^10"),
    ("how much is 1,200 + 35", "1,200 + 35"), ("calculate 12 * (3 + 4)", "12 * (3 + 4)"),
    ("Compute: 84 ÷ 12", "84 ÷ 12"), ("evaluate 2 ** 10", "2 ** 10"), ("work out 240 + 15%", "240 + 15%"),
    ("please calculate 3 x 4", "3 x 4"), ("can you calculate 10 / 4 please?", "10 / 4"), ("12 * 7", "12 * 7"),
    ("2+2", "2+2"), ("(3 + 4) * 2 =", "(3 + 4) * 2"), ("5 - 3", "5 - 3"), ("1/2", "1/2"), ("10 % 3", "10 % 3"),
    ("15% of 240", "15% of 240"), ("what is 15%?", "15%"), ("what percent of 120 is 30?", "what percent of 120 is 30"),
    ("30 is what percent of 120", "30 is what percent of 120"),
    ("what is the percentage change from 80 to 100?", "the percentage change from 80 to 100"),
    ("increase 80 by 25%", "increase 80 by 25%"), ("calculate 3-2", "3-2"), ("calculate 2026-11-03", "2026-11-03"),
    ("what is 2 * 3-1", "2 * 3-1"), ("1,5 + 1", "1,5 + 1"),
]


@pytest.mark.parametrize("text,expression", INTERCEPTED)
def test_plain_arithmetic_is_a_calculation(text, expression):
    assert parse_calculation(text) == expression


NOT_INTERCEPTED = [
    # dates, times, phone numbers, versions, scores and ranges: checked before anything is parsed
    "2026-11-03", "3/11/2026", "11.03.2026", "10/12/24", "what is 2026-11-03", "10:30", "what is 10:30 + 5",
    "98765-43210", "+91 98765 43210", "(555) 123-4567", "555-0100", "1.2.3", "what is 1.2.3", "3-2", "10-12",
    "what is 3-2", "-3-2", "98765 43210", "0x1F + 1", "what is 0x10 * 2",
    # not a question: a number on its own
    "42", "-5", "15%", "1,234", "",
    # other words: the model or another route
    "what is 2 + 2 in binary?", "add 2 + 2 to my to-dos", "remind me to pay 15% of 240", "calculate my budget",
    "what is 17 times 3?", "what is love", "calculate 3 items at 4.50 plus 18% tax", "2 + 2 = 5?", "2+2=4",
    "what is the square root of 16", "what is 5 plus 3", "x + 1", "remember that 2 + 2 = 4",
    "research 15% of 240", "save a note called sums: 2 + 2", "what is 15% of 240 dollars", "$240 + 15%",
    "calculate", "what is", "12 * 7 and 3 + 4", "1 + 1 " * 200,
]


@pytest.mark.parametrize("text", NOT_INTERCEPTED)
def test_anything_that_might_be_something_else_is_not_a_calculation(text):
    assert parse_calculation(text) is None


# --- in the chat: answered by code, no model call ---

@pytest.mark.parametrize("text,headline", [
    ("what is 15% of 240?", "**15% of 240 = 36**"), ("calculate 12 * (3 + 4)", "**12 × (3 + 4) = 84**"),
    ("2^10", "**2^10 = 1,024**"), ("0.1 + 0.2", "**0.1 + 0.2 = 0.3**"), ("240 + 15%", "**240 + 15% = 276**"),
])
def test_a_calculation_is_answered_by_code_with_no_model_call(s, text, headline):
    result = s.reply(text)
    assert result.kind == "answer" and result.text.startswith(headline) and result.text.endswith(DONE_BY_CODE)
    assert Recorder.calls == []
    assert s._route == "calc" and s.answered_by() == ""
    assert [t.content for t in s.service.recent_turns(1)] == [text, result.text]


def test_a_refused_calculation_is_answered_in_words_and_not_by_the_model(s):
    result = s.reply("what is 10 / 0")
    assert result.kind == "answer" and result.text.startswith("Can't divide by zero")
    assert Recorder.calls == [] and s._route == "calc" and s.answered_by() == ""


def test_the_timings_log_records_no_model(s):
    s.reply("12 * 7")
    line = json.loads(s.timings_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["route"] == "calc" and line["model"] is None and line["ok"] is True


@pytest.mark.parametrize("text", ["what is 2 + 2 in binary?", "3-2", "2026-11-03", "98765-43210", "1.2.3",
                                  "what is 17 times 3?", "calculate 3 items at 4.50 plus 18% tax"])
def test_requests_that_are_not_calculations_keep_their_model_route(s, text):
    s.reply(text)
    assert [request for _route, request in Recorder.calls] == [text]
    assert s._route != "calc"


def test_remember_that_still_saves_a_fact(s):
    s.reply("remember that 2 + 2 = 4")
    assert any("2 + 2 = 4" in f.content for f in s.service.backup.all_facts())
    assert Recorder.calls == [] and s._route != "calc"


def test_a_to_do_with_arithmetic_is_still_a_to_do(s):
    s.reply("add 2 + 2 to my to-dos")
    assert [t.title for t in s.todos.list(include_done=True)] == ["2 + 2"]
    assert Recorder.calls == [] and s._route != "calc"


def test_who_are_you_is_unchanged(s):
    assert s.reply("who are you?").text.startswith("I'm Personal Agent")
    assert s._route == "code"


# --- the hosted app: no Groq call ---

def test_the_hosted_app_answers_a_calculation_with_no_groq_call(env):
    recorder = diagnostics.enable(diagnostics.Diagnostics(emit=None))
    before = len(recorder.recent())
    s = make(env)
    left = s.quota.left
    result = s.reply("what is 15% of 240?")
    assert result.kind == "answer" and result.text.startswith("**15% of 240 = 36**")
    assert env["sent"] == [] and len(recorder.recent()) == before  # nothing sent, nothing to record
    assert s.quota.left == left - 1  # the visitor's message quota counts it, like every code answer
    assert s._route == "calc" and s.answered_by() == ""
    s.close()


def test_the_hosted_help_and_capabilities_name_the_calculator(env):
    s = make(env)
    assert "what is 15% of 240?" in s.help_text() and "what is 15% of 240?" in HOSTED_HELP
    assert CALCULATOR in s.reply("what can you do?").text and env["sent"] == []
    s.close()


# --- Cloud and Backup mode: a calculation stays on this computer ---

def test_cloud_mode_keeps_a_calculation_local_and_this_computer_answers_it(cloud):
    result = cloud.reply("12 * 7", cloud=True)
    assert result.text.startswith("Kept on this computer: nothing was sent to the cloud") and KEPT_REASON in result.text
    assert cloud.sent == [] and cloud.asked == [] and not LocalModel.calls
    answer = cloud.reply("12 * 7")  # "Answer on this computer"
    assert answer.text.startswith("**12 × 7 = 84**") and cloud.sent == [] and not LocalModel.calls


def test_the_cloud_command_keeps_a_calculation_local(cloud):
    result = cloud.reply("/cloud what is 15% of 240?")
    assert result.text.startswith("Kept on this computer") and KEPT_REASON in result.text
    assert cloud.sent == [] and cloud.asked == []


def test_backup_mode_keeps_a_calculation_local(cloud):
    for result in (cloud.reply("calculate 2 ** 10", backup=True), cloud.reply("/backup 240 + 15%")):
        assert result.text.startswith("Kept on this computer") and KEPT_REASON in result.text
    assert cloud.sent == [] and cloud.asked == [] and not LocalModel.calls


def test_a_message_that_is_not_a_calculation_can_still_be_offered_to_the_cloud(cloud):
    cloud.answers[:] = ["yes"]
    result = cloud.reply("what is 2 + 2 in binary?", cloud=True)
    assert len(cloud.asked) == 1 and len(cloud.sent) == 1 and result.kind == "answer"


# --- the page and the capability text ---

def test_the_page_shows_calculated_by_code_and_no_model(page):
    at = page()
    send(at, "what is 15% of 240?")
    [calc_chips] = chips(at)
    assert ">Calculated by code</span>" in calc_chips and "pa-chip-model" not in calc_chips
    assert ROUTE_CHIPS["calc"] == ("calculate", "Calculated by code", "Calculated by code")


def test_the_private_help_and_capabilities_name_the_calculator():
    assert "what is 15% of 240?" in chat.HELP and "calculate 12 * (3 + 4)" in chat.HELP
    for local in (True, False):
        text = about_reply("capabilities", Status(model="m", local=local, provider_name="p", memory=True,
                                                  memory_in_chat=True, keyword_only=False, research=True,
                                                  search_name="wikipedia", search_off=False))
        assert CALCULATOR in text
