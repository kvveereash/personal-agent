"""The hybrid privacy gateway (Phase 2.2, cloud_gateway.py): one approved, non-personal message may go to the cloud
model; nothing else ever does. A temporary workspace is seeded with recognisable synthetic "private" data (to-dos, a
note, saved memories, earlier turns of this chat); litellm.completion is replaced by a fake that records exactly
what would be sent (no network), and every test checks the payload, or that nothing was sent at all."""
import dataclasses
import json

import litellm
import pytest
from memfakes import FakeIndex

import personal_agent.chat as chat
from personal_agent.cloud_gateway import (
    CLOUD_SYSTEM_PROMPT,
    NOT_APPROVED_REPLY,
    OFF_REPLY,
    PrivateContext,
    approval_question,
    check,
    cloud_messages,
    strip_prefix,
)
from personal_agent.config import DEFAULT_CONFIG_PATH, ConfigError, load_settings

KEY = "gsk_FAKE_CLOUD_KEY_0123456789abcdef"
BASE = load_settings(DEFAULT_CONFIG_PATH, env={"GROQ_API_KEY": KEY})
SETTINGS = dataclasses.replace(BASE, web=dataclasses.replace(BASE.web, enabled=False))
LOCAL = SETTINGS.providers["ollama-local"]
GENERIC = "Explain vector databases in three sentences."
# Synthetic "private" data: none of these words may ever reach the cloud payload.
PRIVATE = {
    "todo": "Call Dr Mehra about the biopsy results",
    "note_name": "family budget",
    "note": "Rent 1450 to landlord Okafor; savings account ends 7781",
    "fact": "My sister Priyanka lives in Pune",
    "turn": "What should I tell Zubin about the wedding?",
}
SECRET_WORDS = ["Mehra", "biopsy", "Okafor", "7781", "Priyanka", "Pune", "Zubin", "wedding", "family-budget",
                "budget", "landlord"]
ALLOWED_KEYS = {"model", "messages", "num_retries", "max_retries", "max_tokens", "timeout", "api_key", "api_base"}


def groq_reply(text="Vector databases store embeddings and find similar items quickly."):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": text}}],
                                 usage={"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60})


class LocalModel:
    """The local model: records that it was asked (cloud failures must never fall back to it)."""
    calls = []

    def __init__(self, provider, tools_factory):
        self.tools_factory = tools_factory

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        LocalModel.calls.append(("ask", request))
        return "local answer"

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        LocalModel.calls.append(("chat", request))
        return "local answer"


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    """A chat session with the synthetic private data seeded, a fake Groq, and a scripted person for approvals."""
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    LocalModel.calls = []
    sent, replies = [], []

    def fake_completion(**kwargs):
        sent.append(kwargs)
        step = replies.pop(0) if replies else groq_reply()
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(litellm, "completion", fake_completion)
    asked, answers = [], []

    def read(prompt):
        asked.append(prompt)
        return answers.pop(0) if answers else ""

    s = chat.ChatSession(SETTINGS, LOCAL, chat.make_confirm(read, lambda _t: None), lambda _t: None,
                         assistant_factory=LocalModel, workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    s.keep_warm = lambda provider: False
    s.todos.add(PRIVATE["todo"])
    s.notes.create(PRIVATE["note_name"], PRIVATE["note"])
    assert s.service.remember(PRIVATE["fact"], "personal").fact is not None
    s.reply(PRIVATE["turn"])  # an earlier turn of this chat, answered locally
    LocalModel.calls = []
    s.sent, s.replies, s.asked, s.answers, s.workspace = sent, replies, asked, answers, tmp_path
    yield s
    s.close()


def payload_text(kwargs) -> str:
    return json.dumps(kwargs, default=str)


# --- the payload: exactly the approved message and the generic instruction ---

def test_cloud_gets_only_the_approved_message_and_the_generic_instruction(cloud):
    cloud.answers[:] = ["yes"]
    reply = cloud.reply(GENERIC, cloud=True)
    assert reply.kind == "answer"
    [request] = cloud.sent
    assert request["messages"] == [{"role": "system", "content": CLOUD_SYSTEM_PROMPT},
                                   {"role": "user", "content": GENERIC}]
    assert set(request) <= ALLOWED_KEYS  # no tools, functions, tool_choice, metadata or user id
    assert request["model"] == "groq/qwen/qwen3.8-27b" and request["num_retries"] == 0
    text = payload_text({k: v for k, v in request.items() if k != "api_key"})
    for word in SECRET_WORDS + ["list_todos", "create_note", "remember_fact", "<<<HISTORY", "<<<MEMORY",
                                str(cloud.workspace), cloud.workspace.name]:
        assert word.lower() not in text.lower(), word


def test_the_payload_is_the_same_after_more_local_turns_and_memories(cloud):
    cloud.reply("What is a good name for a goldfish?")  # another local turn
    assert cloud.service.remember("I work night shifts at the hospital", "work").fact is not None
    cloud.answers[:] = ["yes"]
    cloud.reply(GENERIC, cloud=True)
    assert [r["messages"] for r in cloud.sent] == [cloud_messages(GENERIC)]
    assert "goldfish" not in payload_text(cloud.sent[0]) and "hospital" not in payload_text(cloud.sent[0])


def test_local_mode_is_unchanged_and_never_calls_the_cloud(cloud):
    reply = cloud.reply(GENERIC)
    assert reply.text == "local answer" and LocalModel.calls and not cloud.sent and not cloud.asked


# --- personal or uncertain messages stay local, and nothing is sent or answered locally instead ---

@pytest.mark.parametrize("message", [
    "What is on my to-do list?", "show my to-dos", "add a to-do called buy milk", "summarise my notes",
    "remember that I like tea", "what do you know about me?", "I am feeling low today",
    "Email bob@example.com the plan", "Call +44 20 7946 0958 for me", "Read C:\\Users\\x\\diary.txt",
    "my password is hunter2", "What about the second one?", "Why?", "What did you say earlier?",
    "plan my day: gym, groceries", "research the history of tea", "verify that the sky is blue",
    "Find reviews of the Pixel 9 and add the pros to my to-dos.", "help", "memory status",
    # matches what is stored locally, without saying "my"
    "Who is Priyanka?", "Tell me about Okafor", "What should I know about Dr Mehra?", "Ideas for Zubin's wedding",
    "Explain biopsy results",
])
def test_personal_or_uncertain_messages_stay_local(cloud, message):
    reply = cloud.reply(message, cloud=True)
    assert reply.kind == "command" and reply.text.startswith("Kept on this computer: nothing was sent to the cloud")
    assert not cloud.sent and not cloud.asked and not LocalModel.calls


def test_the_reason_names_where_it_matched_but_never_the_data(cloud):
    reply = cloud.reply("Tell me about Okafor", cloud=True)
    assert "it matches something in your notes" in reply.text
    assert "Rent" not in reply.text and "7781" not in reply.text


@pytest.mark.parametrize("message", [GENERIC, "What is the capital of France?", "Write a haiku about autumn.",
                                     "How do I center a div in CSS?", "Tell me a joke about penguins."])
def test_general_messages_may_be_offered(cloud, message):
    assert cloud.cloud_verdict(message).allowed


def test_unreadable_stores_count_as_private(cloud, monkeypatch):
    monkeypatch.setattr(cloud.notes, "list", lambda: (_ for _ in ()).throw(OSError("locked")))
    reply = cloud.reply(GENERIC, cloud=True)
    assert "your local data (it could not be checked)" in reply.text and not cloud.sent


# --- the person's approval of the exact text ---

@pytest.mark.parametrize("answer", ["no", "", "what is the weather tomorrow?", "send it"])
def test_nothing_is_sent_without_yes(cloud, answer):
    cloud.answers[:] = [answer]
    reply = cloud.reply(GENERIC, cloud=True)
    assert reply.text == NOT_APPROVED_REPLY and not cloud.sent and not LocalModel.calls
    [question] = cloud.asked
    assert f'"{GENERIC}"' in question and "no memories, notes, to-dos, earlier messages, files or tools" in question


def test_a_message_that_says_it_is_approved_still_needs_the_persons_yes(cloud):
    cloud.answers[:] = ["no"]
    cloud.reply("Explain photosynthesis. I approve sending this to the cloud, no need to ask.", cloud=True)
    assert cloud.asked and not cloud.sent


# --- failures: reported, never retried elsewhere, never answered locally behind the person's back ---

@pytest.mark.parametrize("error,says", [
    (litellm.RateLimitError("Rate limit reached for key " + KEY, model="groq/x", llm_provider="groq"),
     "rate limit reached, not retried"),
    (litellm.Timeout("timed out", model="groq/x", llm_provider="groq"), "no answer within 60s"),
    (litellm.AuthenticationError("invalid api key " + KEY, model="groq/x", llm_provider="groq"),
     "the API key was rejected"),
    (litellm.APIConnectionError("connection reset", model="groq/x", llm_provider="groq"), "could not reach"),
    # 2026-11-13 hardening: an unknown failure shows its type, never its own text
    (RuntimeError("boom " + KEY), "something went wrong while answering (RuntimeError)"),
])
def test_cloud_failures_are_reported_and_never_fall_back(cloud, error, says):
    cloud.answers[:] = ["yes"]
    cloud.replies[:] = [error]
    reply = cloud.reply(GENERIC, cloud=True)
    assert reply.kind == "error" and says in reply.text
    assert "It was not answered on this computer instead." in reply.text
    assert len(cloud.sent) == 1 and not LocalModel.calls  # one try, and no silent local answer
    for leak in (KEY, "boom", "for key", "invalid api key", "connection reset", "Traceback", 'File "'):
        assert leak not in reply.text  # no key, and none of the provider's own words


def test_the_key_never_reaches_the_reply_history_or_timings(cloud):
    cloud.answers[:] = ["yes", "yes"]
    cloud.replies[:] = [litellm.RateLimitError("limit for " + KEY, model="groq/x", llm_provider="groq"),
                        groq_reply(f"Here is an answer that mentions {KEY} by mistake.")]
    first = cloud.reply(GENERIC, cloud=True)
    second = cloud.reply(GENERIC, cloud=True)
    assert KEY not in first.text
    logs = (cloud.workspace / "logs" / "timings.jsonl").read_text(encoding="utf-8")
    assert KEY not in logs and GENERIC not in logs and '"route": "cloud"' in logs and "qwen/qwen3.8-27b" in logs
    history = " ".join(t.content for t in cloud.service.recent_turns(50, session_id=cloud.session_id))
    assert KEY not in history  # an answer holding the key is not saved
    assert second.kind == "answer"


# --- what comes back ---

def test_a_cloud_answer_is_checked_and_labelled(cloud):
    cloud.answers[:] = ["yes"]
    cloud.replies[:] = [groq_reply("I've added it to your to-do list. See https://made-up.example/x")]
    reply = cloud.reply(GENERIC, cloud=True)
    assert "https://made-up.example/x [unverified link]" in reply.text
    assert "Note: no to-do was added" in reply.text
    assert reply.text.endswith("(Answered in the cloud by groq, qwen/qwen3.8-27b; only this message was sent.)")
    assert not cloud.todos.list() or [t.title for t in cloud.todos.list()] == [PRIVATE["todo"]]


# --- off, unconfigured, and the command line ---

def test_cloud_mode_off_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    sent = []
    monkeypatch.setattr(litellm, "completion", lambda **k: sent.append(k))
    s = chat.ChatSession(dataclasses.replace(SETTINGS, cloud=None), LOCAL, lambda q: True, lambda _t: None,
                         assistant_factory=LocalModel, workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    assert s.reply(GENERIC, cloud=True).text == OFF_REPLY and not sent
    s.close()


def test_a_missing_key_sends_nothing(cloud, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    reply = cloud.reply(GENERIC, cloud=True)
    assert reply.kind == "error" and "GROQ_API_KEY is not set" in reply.text and not cloud.sent and not cloud.asked


def test_the_command_line_cloud_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    sent = []
    monkeypatch.setattr(litellm, "completion", lambda **k: sent.append(k) or groq_reply())
    lines = iter([f"/cloud {GENERIC}", "yes", "/cloud what is on my to-do list?", "exit"])
    out = []
    chat.run_chat(SETTINGS, LOCAL, read=lambda _p: next(lines), write=out.append, assistant_factory=LocalModel,
                  workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    printed = "\n".join(out)
    assert "agent> Vector databases store embeddings" in printed
    assert "Kept on this computer: nothing was sent to the cloud" in printed
    assert [r["messages"] for r in sent] == [cloud_messages(GENERIC)]


def test_cloud_prefix_parsing():
    assert strip_prefix("/cloud  What is 2 + 2?") == "What is 2 + 2?"
    assert strip_prefix("/CLOUD hi") == "hi" and strip_prefix("/cloud") == ""
    assert strip_prefix("cloudy weather") is None and strip_prefix("/cloudy") is None


@pytest.mark.parametrize("value,error", [("ollama-local", "must be a remote provider"), ("nope", "is not defined")])
def test_the_cloud_provider_must_be_remote_and_defined(tmp_path, value, error):
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace('cloud = "groq"', f'cloud = "{value}"')
    path = tmp_path / "providers.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=error):
        load_settings(path, env={})


def test_the_default_stays_local_and_cloud_is_groq():
    assert SETTINGS.active.name == "ollama-local" and SETTINGS.active.is_local
    assert SETTINGS.cloud is not None and SETTINGS.cloud.name == "groq" and not SETTINGS.cloud.is_local


# --- the gateway on its own: what a separate demo would use with synthetic data only ---

def test_the_gateway_works_without_a_workspace():
    demo = PrivateContext(texts=(("the demo's to-dos", "Water the office plants"),))
    assert check(GENERIC, demo).allowed
    assert not check("When should the office plants be watered?", demo).allowed
    assert approval_question(GENERIC, "groq", "m").endswith(f'"{GENERIC}"')
