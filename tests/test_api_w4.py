"""W4: chat through the API (api/chat.py), on the hosted engine, offline.

The real DemoChatSession runs behind the API, with every limit and check it has on the hosted app; only the model is
fake: `litellm.completion` is replaced by a script that records each call (nothing reaches Groq, and the suite's
socket guard would stop it anyway). Two synthetic people, Alice and Bob, share one SQLite database. Identity comes
from the W2 fake source, except in the CSRF test, which signs in through W3's session.

Checked: the SSE stream (start, status, delta, confirm, done); sign-in required; deterministic replies make no model
call; personal data and long messages are refused before any call; two people's chats, data, history, usage and
questions stay apart; usage and cost are recorded once per call; the app-wide concurrency limit and the session
quota; a provider failure and a malformed or rejected tool call give the plain message, one try, no other model; a
client that disconnects leaves the engine to finish, save and account normally; chats persist across a new chat and
an app restart; a browser-supplied tenant id is refused or ignored."""

from __future__ import annotations

import asyncio
import datetime
import json
import threading
import time

import litellm
import pytest
from fastapi.testclient import TestClient
from test_api_w2 import FAKE_KEY, PEOPLE, FakeIdentity, claims, env_for, tenant

from personal_agent import budget
from personal_agent.api import create_app
from personal_agent.api import chat as api_chat
from personal_agent.api.config import load_config
from personal_agent.demo.config import DEMO_KEY_ENV, demo_provider
from personal_agent.sql_store import SqlStore, sqlite_connector

MODEL = demo_provider().litellm_model
SECRET_IN_ERROR = "provider-internal-detail-91c2"


def groq_text(text="Done.", prompt=10, completion=5):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": text}}],
                                 usage={"prompt_tokens": prompt, "completion_tokens": completion,
                                        "total_tokens": prompt + completion})


class FakeStream:
    """A streamed Groq reply. `pause_s` spaces the chunks as a real provider does, so the API's stream (which reads
    the reply so far every POLL_S) sees them arrive; without it the whole reply may land between two reads."""

    def __init__(self, chunks, pause_s=0.0):
        self._chunks, self._hidden_params, self.pause_s = chunks, {}, pause_s

    def __iter__(self):
        for chunk in self._chunks:
            yield chunk
            if self.pause_s:
                time.sleep(self.pause_s)


def groq_stream(parts, prompt=40, completion=12, pause_s=0.0):
    chunks = [litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": p}}]) for p in parts]
    last = litellm.ModelResponseStream(choices=[])
    last.usage = litellm.Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)
    return FakeStream(chunks + [last], pause_s)


def tool_calls(*calls):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": arguments}}
            for i, (name, arguments) in enumerate(calls)]}}],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


def tool_use_failed():
    return litellm.BadRequestError(
        'GroqException - {"error":{"message":"Failed to call a function. Please adjust your prompt.","type":'
        '"invalid_request_error","code":"tool_use_failed","failed_generation":"<tool_call><function=delete_todo>'
        '{todo_id: 1}"}}', model=MODEL, llm_provider="groq")


class Model:
    """The fake Groq: `script` is what the next calls return or raise; `sent` is every call that reached it.
    `gate`, when set, holds each call until the test opens it."""

    def __init__(self):
        self.script, self.sent, self.gate = [], [], None

    def __call__(self, **kwargs):
        self.sent.append(kwargs)
        if self.gate is not None:
            assert self.gate.wait(30), "the test never released the model"
        step = self.script.pop(0) if self.script else groq_text()
        if isinstance(step, BaseException):
            raise step
        return step


@pytest.fixture()
def model(monkeypatch):
    fake = Model()
    monkeypatch.setattr(litellm, "completion", fake)
    yield fake
    if fake.gate is not None:
        fake.gate.set()


def build(tmp_path, monkeypatch, identity=None, **overrides):
    env = env_for(tmp_path, **overrides)
    # the engine reads its key and root from the process environment, as on the hosted app
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", env["PA_DEMO_ROOT"])
    for name in ("GROQ_API_KEY", "PA_DEMO_WEB_CONTACT"):
        monkeypatch.delenv(name, raising=False)
    cfg = load_config(env)
    identity = identity or FakeIdentity()
    app = create_app(cfg, identity=identity)
    client = TestClient(app, raise_server_exceptions=False)
    return cfg, identity, client


@pytest.fixture()
def world(tmp_path, monkeypatch, model):
    cfg, identity, client = build(tmp_path, monkeypatch)
    yield cfg, identity, client, model
    client.app.state.chat_hub.close()
    budget.disable()


def as_(world, who):
    world[1].current = claims(who) if who else None
    return world[2]


def parse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.split("\n\n"):
        lines = [line for line in block.splitlines() if line and not line.startswith(":")]
        if not lines:
            continue
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
        out.append((event, data))
    return out


def send(client, text, **kw) -> list[tuple[str, dict]]:
    r = client.post("/api/chat/messages", json={"text": text}, **kw)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream") and r.headers["Cache-Control"] == "no-store"
    events = parse(r.text)
    assert events[0][0] == "start" and events[-1][0] == "done"
    assert FAKE_KEY not in r.text
    return events


def done(events) -> dict:
    return events[-1][1]


def store(cfg, who) -> SqlStore:
    return SqlStore(sqlite_connector(cfg.storage.path), tenant(who))


def wait_idle(client, timeout=30.0) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        state = client.get("/api/chat").json()
        if not state["busy"]:
            return state
        time.sleep(0.05)
    raise AssertionError("the chat never finished")


def wait_question(client, timeout=30.0) -> str:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        question = client.get("/api/chat").json()["pending_confirmation"]
        if question:
            return question
        time.sleep(0.05)
    raise AssertionError("no question was asked")


# --- sign-in and the request itself ---

@pytest.mark.parametrize("method,path,body", [
    ("POST", "/api/chat/messages", {"text": "help"}), ("POST", "/api/chat/confirm", {"answer": True}),
    ("POST", "/api/chat/new", None), ("GET", "/api/chat", None), ("GET", "/api/chat/history", None)])
def test_chat_needs_a_signed_in_person(world, method, path, body):
    client = as_(world, None)
    r = client.request(method, path, json=body)
    assert r.status_code == 401 and r.json()["error"]["code"] == "not_signed_in"
    assert world[3].sent == [] and client.app.state.chat_hub.peek is not None


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "hi", "tenant_id": "0" * 64},
                                  {"text": "hi", "user_id": "bob"}, {"text": "hi", "model": "openai/gpt-x"},
                                  {"text": "x" * (api_chat.MAX_BODY_CHARS + 1)}])
def test_the_body_takes_text_only(world, body):
    r = as_(world, "alice").post("/api/chat/messages", json=body)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    assert world[3].sent == []


def test_a_tenant_id_from_the_browser_is_never_used(world):
    cfg = world[0]
    client = as_(world, "alice")
    bob = tenant("bob").id
    events = send(client, "add a to-do called pick up parcel", headers={"X-Tenant-ID": bob},
                  params={"tenant": bob, "tenant_id": bob})
    assert done(events)["text"].startswith("Added #1")
    assert [t.title for t in store(cfg, "alice").list_todos()] == ["pick up parcel"]
    assert store(cfg, "bob").list_todos() == []


# --- deterministic replies: answered by code, no model call ---

@pytest.mark.parametrize("text,start", [
    ("help", "This is the hosted Personal Agent"),
    ("add a to-do called renew passport", "Added #1"),
    ("show my to-dos", None),
    ("save a note called trip: train at 8:15", None),
    ("Remember that I prefer window seats", None),
    ("list my notes", None),
])
def test_deterministic_paths_make_no_model_call(world, text, start):
    events = send(as_(world, "alice"), text)
    reply = done(events)
    assert reply["kind"] != "error" and reply["route"] in ("code", "")
    assert start is None or reply["text"].startswith(start)
    assert world[3].sent == [] and reply["model"] == ""


def test_personal_data_is_refused_before_any_model_call(world):
    cfg, _identity, client, model = world
    reply = done(send(as_(world, "alice"), "my card number is 4111 1111 1111 1111, remember it"))
    assert reply["kind"] == "command" and reply["text"].startswith("Not sent")
    assert model.sent == [] and "4111" not in json.dumps(client.get("/api/chat/history").json())
    assert store(cfg, "alice").count_turns() == 0


def test_a_message_over_the_hosted_limit_is_refused_for_free(world):
    model = world[3]
    reply = done(send(as_(world, "alice"), "y" * (world[0].limits.max_input_chars + 1)))
    assert reply["kind"] == "error" and "too long" in reply["text"] and model.sent == []


# --- a streamed answer, with its usage ---

def test_a_streamed_answer_arrives_as_deltas_then_done(world):
    cfg, _identity, client, model = world
    model.script.append(groq_stream(["Why did the cat sit ", "on the keyboard? ", "To keep an eye on the mouse."],
                                    pause_s=0.4))
    events = send(as_(world, "alice"), "tell me a short joke")
    kinds = [e for e, _ in events]
    assert kinds[0] == "start" and kinds.count("delta") >= 2 and kinds[-1] == "done"
    streamed = "".join(d["text"] for e, d in events if e == "delta")
    reply = done(events)
    assert reply["kind"] == "answer" and "keep an eye on the mouse" in reply["text"]
    assert "Why did the cat sit on the keyboard?" in streamed  # the reply so far, in order, before done
    assert reply["text"].startswith(streamed.split("?")[0])
    assert reply["model"] and reply["route"] == "chat"
    assert len(model.sent) == 1 and model.sent[0]["model"] == MODEL and model.sent[0]["stream"] is True
    assert events[0][1]["chat_id"] and len(events[0][1]["chat_id"]) == 32
    # the engine saved the exchange and recorded the call: tokens as the provider reported them, a cost
    records = store(cfg, "alice").usage(datetime.datetime.now(datetime.timezone.utc).date())
    assert [(r.outcome, r.input_tokens, r.output_tokens) for r in records] == [("ok", 40, 12)]
    assert records[0].cost_usd > 0
    usage = client.get("/api/usage").json()
    assert usage["today"]["requests"] == 1 and usage["calls_today"] == 1
    assert store(cfg, "alice").count_turns() == 2


def test_usage_is_per_person(world):
    cfg, _identity, client, model = world
    model.script.append(groq_stream(["A short one."]))
    send(as_(world, "alice"), "tell me a short joke")
    bob = as_(world, "bob").get("/api/usage").json()
    assert bob["today"]["requests"] == 0 and bob["calls_today"] == 0
    assert store(cfg, "bob").usage(datetime.datetime.now(datetime.timezone.utc).date()) == []


# --- two people at once ---

def test_two_people_have_separate_chats_data_and_history(world):
    cfg, _identity, client, model = world
    a = send(as_(world, "alice"), "add a to-do called water the plants")
    b = send(as_(world, "bob"), "add a to-do called fix the bike")
    assert a[0][1]["chat_id"] != b[0][1]["chat_id"]
    assert done(a)["text"].startswith("Added #1") and done(b)["text"].startswith("Added #1")  # each one's numbering
    assert [t["title"] for t in as_(world, "alice").get("/api/todos").json()["todos"]] == ["water the plants"]
    assert [t["title"] for t in as_(world, "bob").get("/api/todos").json()["todos"]] == ["fix the bike"]
    alice_history = json.dumps(as_(world, "alice").get("/api/chat/history").json())
    bob_history = json.dumps(as_(world, "bob").get("/api/chat/history").json())
    assert "water the plants" in alice_history and "fix the bike" not in alice_history
    assert "fix the bike" in bob_history and "water the plants" not in bob_history
    assert model.sent == []


def test_one_persons_question_can_only_be_answered_by_them(world):
    cfg, _identity, client, _model = world
    store(cfg, "bob").add_todo("old receipt")
    result = {}
    bob_client = TestClient(client.app, raise_server_exceptions=False)
    bob_identity = FakeIdentity()
    bob_identity.current = claims("bob")
    client.app.state.identity = lambda request: (bob_identity.current if request.headers.get("X-Who") == "bob"
                                                 else world[1].current)
    world[1].current = claims("alice")
    thread = threading.Thread(target=lambda: result.setdefault(
        "r", bob_client.post("/api/chat/messages", json={"text": "delete #1"}, headers={"X-Who": "bob"})))
    thread.start()
    end = time.monotonic() + 30
    while not bob_client.get("/api/chat", headers={"X-Who": "bob"}).json()["pending_confirmation"]:
        assert time.monotonic() < end
        time.sleep(0.05)
    # Alice can't see or answer Bob's question
    assert client.get("/api/chat").json()["pending_confirmation"] is None
    r = client.post("/api/chat/confirm", json={"answer": True})
    assert r.status_code == 409 and r.json()["error"]["code"] == "nothing_to_confirm"
    assert [t.title for t in store(cfg, "bob").list_todos()] == ["old receipt"]
    assert bob_client.post("/api/chat/confirm", json={"answer": False}, headers={"X-Who": "bob"}).status_code == 204
    thread.join(30)
    reply = done(parse(result["r"].text))
    assert "was not deleted" in reply["text"] and [t.title for t in store(cfg, "bob").list_todos()] == ["old receipt"]


# --- confirmations, busy, concurrency, quota ---

def run_in_thread(client, text):
    box = {}
    thread = threading.Thread(target=lambda: box.setdefault("r", client.post("/api/chat/messages",
                                                                             json={"text": text})))
    thread.start()
    return thread, box


def test_a_confirmation_round_trip(world, monkeypatch):
    cfg, _identity, client, model = world
    for title in ("buy stamps", "old receipt"):
        store(cfg, "alice").add_todo(title)
    as_(world, "alice")
    produced, asked = [], threading.Event()  # what the stream has sent, so the test answers only after it asked

    def recording_sse(event, data, _real=api_chat.sse):
        produced.append(event)
        if event == "confirm":
            asked.set()
        return _real(event, data)

    monkeypatch.setattr(api_chat, "sse", recording_sse)
    thread, box = run_in_thread(client, "delete #2")
    assert asked.wait(30), "the stream never asked the question"
    question = wait_question(client)
    assert "#2" in question
    again = client.post("/api/chat/messages", json={"text": "help"})  # one message at a time per person
    assert again.status_code == 409 and again.json()["error"]["code"] == "busy"
    assert client.post("/api/chat/confirm", json={"answer": True}).status_code == 204
    thread.join(30)
    events = parse(box["r"].text)
    assert ("confirm", {"question": question}) in events
    assert done(events)["text"].startswith("Deleted #2")
    assert [t.title for t in store(cfg, "alice").list_todos()] == ["buy stamps"] and model.sent == []
    r = client.post("/api/chat/confirm", json={"answer": True})
    assert r.status_code == 409  # nothing is waiting any more


def test_the_app_wide_concurrency_limit_refuses_without_a_model_call(tmp_path, monkeypatch, model):
    cfg, identity, client = build(tmp_path, monkeypatch, PA_DEMO_MAX_CONCURRENT="1", PA_USAGE_CONTROLS=None,
                                  PA_USAGE_PRICE_INPUT_PER_M=None, PA_USAGE_PRICE_OUTPUT_PER_M=None)
    try:
        store(cfg, "alice").add_todo("old receipt")
        identity.current = claims("alice")
        thread, box = run_in_thread(client, "delete #1")  # holds the app's only slot while it waits for Alice
        wait_question(client)
        identity.current = claims("bob")
        reply = done(send(client, "tell me a short joke"))
        assert reply["kind"] == "error" and "busy" in reply["text"] and "Nothing was sent" in reply["text"]
        assert model.sent == []
        identity.current = claims("alice")
        client.post("/api/chat/confirm", json={"answer": False})
        thread.join(30)
        identity.current = claims("bob")
        model.script.append(groq_stream(["Now there is room."]))
        assert done(send(client, "tell me a short joke"))["kind"] == "answer" and len(model.sent) == 1
    finally:
        client.app.state.chat_hub.close()
        budget.disable()


def test_the_session_quota_holds_across_a_new_chat(tmp_path, monkeypatch, model):
    cfg, identity, client = build(tmp_path, monkeypatch, PA_DEMO_MAX_MESSAGES_PER_SESSION="2")
    try:
        identity.current = claims("alice")
        send(client, "add a to-do called one thing")
        send(client, "add a to-do called another thing")
        assert "used all 2 messages" in done(send(client, "add a to-do called third thing"))["text"]
        client.post("/api/chat/new", headers={})
        assert "used all 2 messages" in done(send(client, "add a to-do called third thing"))["text"]
        assert len(store(cfg, "alice").list_todos()) == 2 and model.sent == []
        assert client.get("/api/chat").json()["messages_left"] == 0
    finally:
        client.app.state.chat_hub.close()
        budget.disable()


def test_a_full_process_refuses_new_chats(world):
    hub = world[2].app.state.chat_hub
    hub.max_chats = 1
    send(as_(world, "alice"), "help")
    r = as_(world, "bob").post("/api/chat/messages", json={"text": "help"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "busy"
    hub.idle_s = 0  # once Alice's chat has been idle long enough, it is closed for Bob's
    assert done(send(as_(world, "bob"), "help"))["kind"] == "help"


# --- failures ---

@pytest.mark.parametrize("error", [
    litellm.ServiceUnavailableError(f"GroqException - upstream {SECRET_IN_ERROR} {FAKE_KEY}", model=MODEL,
                                    llm_provider="groq"),
    litellm.RateLimitError(f"GroqException - rate limit {SECRET_IN_ERROR}", model=MODEL, llm_provider="groq"),
    litellm.APIConnectionError(f"connection reset {SECRET_IN_ERROR}", model=MODEL, llm_provider="groq"),
    litellm.Timeout(f"timed out {SECRET_IN_ERROR}", model=MODEL, llm_provider="groq"),
])
def test_a_provider_failure_is_one_try_on_one_model_with_a_plain_message(world, error):
    cfg, _identity, client, model = world
    model.script.append(error)
    reply = done(send(as_(world, "alice"), "tell me a short joke"))
    assert reply["kind"] == "error"
    for raw in (SECRET_IN_ERROR, FAKE_KEY, "GroqException", "litellm", "Traceback"):
        assert raw not in reply["text"]
    assert len(model.sent) == 1 and {k["model"] for k in model.sent} == {MODEL}  # never retried, never switched
    model.script.append(groq_stream(["Back to normal."]))
    after = done(send(client, "tell me a short joke"))
    if isinstance(error, litellm.RateLimitError):  # G0.3: the shared budget waits out a 429; it never retries
        assert after["kind"] == "error" and "nothing was sent" in after["text"] and len(model.sent) == 1
    else:
        assert after["kind"] == "answer" and len(model.sent) == 2  # the chat goes on
    assert store(cfg, "alice").count_turns() == (0 if after["kind"] == "error" else 2)  # a failure saves nothing


def test_a_tool_call_the_provider_rejects_gets_the_plain_message(world):
    from personal_agent.failures import TOOL_CALL_REJECTED_TEXT

    cfg, _identity, client, model = world
    store(cfg, "alice").add_todo("buy stamps")
    model.script.append(tool_use_failed())
    reply = done(send(as_(world, "alice"), "Delete to-do #1 from my list and tidy it up"))
    assert reply["kind"] == "error" and reply["text"] == TOOL_CALL_REJECTED_TEXT
    assert len(model.sent) == 1
    for raw in ("failed_generation", "delete_todo", "todo_id", "GroqException"):
        assert raw not in reply["text"]
    assert [t.title for t in store(cfg, "alice").list_todos()] == ["buy stamps"]


@pytest.mark.parametrize("arguments", ['{"todo_id": 1', '{"todo_id": "abc"}', '{"nope": true}'])
def test_malformed_tool_arguments_change_nothing_and_are_never_shown(world, arguments):
    cfg, _identity, client, model = world
    store(cfg, "alice").add_todo("buy stamps")
    model.script[:] = [tool_calls(("complete_todo", arguments)), groq_text("I've completed #1.")]
    reply = done(send(as_(world, "alice"), "I bought the stamps, so tick that one off my to-do list please"))
    assert arguments not in reply["text"] and "todo_id" not in reply["text"]
    assert [t.done for t in store(cfg, "alice").list_todos(include_done=True)] == [False]
    assert len(model.sent) == 2 and {k["model"] for k in model.sent} == {MODEL}  # the tool's refusal went back once
    told = [str(m.get("content")) for m in model.sent[1]["messages"] if m.get("role") == "tool"]
    assert told and ("Error" in told[0])  # the tool refused the arguments; nothing ran
    assert "no to-do was added, completed or deleted" in reply["text"]  # the model's claim was not let through
    assert "I've completed #1" not in reply["text"]


# --- a client that goes away ---

def test_a_disconnected_client_leaves_history_and_usage_whole(world):
    cfg, identity, client, model = world
    identity.current = claims("alice")
    hub = client.app.state.chat_hub
    from personal_agent.auth import identify

    user = identify(identity.current, cfg.auth)
    chat = hub.get(user)
    model.gate = threading.Event()
    model.script.append(groq_stream(["The reply nobody read, ", "kept anyway."], prompt=33, completion=9))

    async def read_start_then_leave():
        await hub.ready(chat)
        hub.submit(chat, "tell me a short joke")
        stream = hub.stream(chat)
        first = await stream.__anext__()
        await stream.aclose()  # what the server does when the browser disconnects
        return first

    first = asyncio.run(read_start_then_leave())
    assert first.startswith("event: start")
    model.gate.set()  # the model answers after the client has gone
    state = wait_idle(client)
    assert state["last"]["kind"] == "answer" and "kept anyway" in state["last"]["text"]
    assert len(model.sent) == 1
    records = store(cfg, "alice").usage(datetime.datetime.now(datetime.timezone.utc).date())
    assert [(r.outcome, r.input_tokens, r.output_tokens) for r in records] == [("ok", 33, 9)]
    assert store(cfg, "alice").count_turns() == 2  # the exchange is saved once, whole
    assert hub.ledger.remaining() == cfg.limits.daily_budget - 1
    model.gate = None
    assert done(send(client, "help"))["kind"] == "help"  # and the chat takes the next message


def test_an_unread_question_still_times_out_safely(world, monkeypatch):
    """A client that leaves while a question waits: no answer means no (the hosted app's rule), nothing deleted."""
    import personal_agent.ui.worker as worker_module

    cfg, identity, client, model = world
    monkeypatch.setattr(worker_module, "CONFIRM_TIMEOUT_S", 0.5)
    store(cfg, "alice").add_todo("old receipt")
    identity.current = claims("alice")
    thread, box = run_in_thread(client, "delete #1")
    thread.join(30)
    assert "was not deleted" in done(parse(box["r"].text))["text"]
    assert [t.title for t in store(cfg, "alice").list_todos()] == ["old receipt"]


# --- persistence ---

def test_chats_persist_across_a_new_chat_and_a_restart(tmp_path, monkeypatch, model):
    cfg, identity, client = build(tmp_path, monkeypatch)
    try:
        identity.current = claims("alice")
        first = send(client, "add a to-do called first chat item")[0][1]["chat_id"]
        new = client.post("/api/chat/new")
        assert new.status_code == 200 and new.json()["chat_id"] != first
        send(client, "add a to-do called second chat item")
        chats = client.get("/api/chat/history").json()["chats"]
        assert len(chats) == 2 and "first chat item" in chats[0][0]["text"] and chats[0][0]["role"] == "user"
        assert chats[0][1]["role"] == "assistant" and chats[0][1]["text"].startswith("Added #1")
    finally:
        client.app.state.chat_hub.close()
        budget.disable()
    _cfg, identity2, again = build(tmp_path, monkeypatch)  # a new process on the same database
    try:
        identity2.current = claims("alice")
        assert len(again.get("/api/chat/history").json()["chats"]) == 2
        assert again.get("/api/chat").json()["chat_id"] is None  # no open chat until the next message
        identity2.current = claims("bob")
        assert again.get("/api/chat/history").json()["chats"] == []
    finally:
        again.app.state.chat_hub.close()
        budget.disable()


def test_new_chat_is_refused_while_a_message_is_being_answered(world):
    cfg, identity, client, _model = world
    store(cfg, "alice").add_todo("old receipt")
    identity.current = claims("alice")
    thread, box = run_in_thread(client, "delete #1")
    wait_question(client)
    r = client.post("/api/chat/new")
    assert r.status_code == 409 and r.json()["error"]["code"] == "busy"
    client.post("/api/chat/confirm", json={"answer": False})
    thread.join(30)


# --- the CSRF check covers chat (with real sign-in) ---

def test_chat_writes_need_the_csrf_header_and_origin(tmp_path, monkeypatch, model):
    from test_api_w3 import APP, build as build_signed_in, no_outgoing_http, sign_in  # noqa: F401

    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    world3 = build_signed_in(tmp_path)
    client = world3[2]
    try:
        assert sign_in(world3, "alice").status_code == 303
        for path, body in (("/api/chat/messages", {"text": "help"}), ("/api/chat/new", None),
                           ("/api/chat/confirm", {"answer": True})):
            r = client.post(path, json=body)
            assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"
            r = client.post(path, json=body, headers={"X-PA-CSRF": "1", "Origin": "https://evil.example"})
            assert r.status_code == 403
        events = send(client, "help", headers={"X-PA-CSRF": "1", "Origin": APP})
        assert done(events)["kind"] == "help" and model.sent == []
        assert client.get("/api/chat").json()["busy"] is False  # reads need no header
    finally:
        client.app.state.chat_hub.close()
        budget.disable()


def test_the_shared_limits_use_the_hosted_apps_files(world):
    cfg = world[0]
    send(as_(world, "alice"), "help")
    hub = world[2].app.state.chat_hub
    assert hub.ledger.path == cfg.root / "usage.json"
    assert budget.active() is not None and budget.active().path == cfg.root / "tokens.json"
    assert budget.active().admission is True
    # a backup model is counted in its own window, so the budget must know which model is the primary one
    assert budget.active().primary_model == MODEL
