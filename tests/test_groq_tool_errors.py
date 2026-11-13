"""The full agent on the Groq provider when tool calls go wrong: the real ChatSession -> CrewAI -> LiteLLM client,
with litellm.completion replaced by scripted Groq responses (no network). Found in the live Groq tool check of
2026-10-30: tool calls work there, so these pin down what happens on malformed arguments, an unknown tool, a failing
tool, a timeout, a rate limit and a deletion, and that a model's claim of success is checked against the store.
Temporary workspaces, synthetic to-dos, fake memory index."""
import dataclasses

import litellm
import pytest
from memfakes import FakeIndex

import personal_agent.chat as chat
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.todo_commands import UNCHANGED_NOTE

KEY = "gsk_FAKE_SECRET_1234567890"
SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={"GROQ_API_KEY": KEY})
SETTINGS = dataclasses.replace(SETTINGS, web=dataclasses.replace(SETTINGS.web, enabled=False))
GROQ = SETTINGS.providers["groq"]


def tool_calls(*calls):
    """One Groq reply asking for these tool calls: (name, raw JSON arguments)."""
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": arguments}}
            for i, (name, arguments) in enumerate(calls)]}}],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


def text(content):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": content}}],
                                 usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


@pytest.fixture
def groq(tmp_path, monkeypatch):
    """A Groq chat session on a temporary workspace with one synthetic to-do, and the scripted replies it gets."""
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    script, sent = [], []

    def fake_completion(**kwargs):
        sent.append(kwargs)
        step = script[min(len(sent), len(script)) - 1]
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(litellm, "completion", fake_completion)
    answers = []
    confirm = chat.make_confirm(lambda _prompt: answers.pop(0) if answers else "", lambda _t: None)
    s = chat.ChatSession(SETTINGS, GROQ, confirm, lambda _t: None, workspace=tmp_path,
                         index_factory=lambda *_: FakeIndex())
    s.keep_warm = lambda provider: False
    s.todos.add("buy stamps")
    s.script, s.sent, s.answers = script, sent, answers
    yield s
    s.close()


def tool_results(s):
    """What CrewAI sent back to the model as tool results."""
    return [str(m.get("content")) for k in s.sent for m in k.get("messages", []) if m.get("role") == "tool"]


def todos(s):
    return [t.line() for t in s.todos.list(include_done=True)]


# --- arguments the tools cannot use: nothing runs, the model is told, and its claim gets the note ---

@pytest.mark.parametrize("arguments,error,claim", [
    ('{"todo_id": 1', "Failed to parse tool arguments as JSON", "I've completed #1."),
    ('{"todo_id": "abc"}', "arguments validation failed", "I've completed it."),  # no to-do word: noted anyway
])
def test_bad_arguments_change_nothing_and_a_claim_is_noted(groq, arguments, error, claim):
    groq.script[:] = [tool_calls(("complete_todo", arguments)), text(claim)]
    reply = groq.reply("I bought the stamps, so tick that one off my list please")
    assert error in tool_results(groq)[0]
    assert todos(groq) == ["#1 [ ] buy stamps"]
    assert reply.kind == "answer" and reply.text == UNCHANGED_NOTE and claim not in reply.text  # G1c.3b.4


def test_an_unknown_tool_runs_nothing(groq):
    groq.script[:] = [tool_calls(("send_email", '{"to": "x@example.com"}')), text("There is no email tool.")]
    groq.reply("tick off the stamps on my to-do list")
    assert tool_results(groq) == ["Tool not found"] and todos(groq) == ["#1 [ ] buy stamps"]


# --- a tool that fails: its error goes back to the model, and a claim of success gets the note ---

def test_a_tool_error_result_is_returned_and_a_false_claim_is_noted(groq):
    groq.script[:] = [tool_calls(("complete_todo", '{"todo_id": 99}')), text("Done, I've completed #99.")]
    reply = groq.reply("Tick off item number 99 on my list.")
    assert tool_results(groq) == ["Error: No to-do with id 99."]
    assert reply.text.endswith(UNCHANGED_NOTE) and todos(groq) == ["#1 [ ] buy stamps"]


def test_a_tool_that_raises_is_reported_to_the_model_not_the_user(groq, monkeypatch):
    def broken(todo_id):
        raise RuntimeError("disk failure")

    monkeypatch.setattr(groq.todos, "complete", broken)
    groq.script[:] = [tool_calls(("complete_todo", '{"todo_id": 1}')), text("Done.")]
    reply = groq.reply("I bought the stamps, so tick that one off my list please")
    assert tool_results(groq) == ["Error executing tool: disk failure"]
    assert reply.kind == "answer" and reply.text == UNCHANGED_NOTE  # G1c.3b.4: "Done." was the unbacked claim


def test_an_honest_answer_after_a_failure_gets_no_note(groq):
    groq.script[:] = [tool_calls(("complete_todo", '{"todo_id": 99}')),
                      text("There is no item #99 on your list, so nothing was ticked off.")]
    assert UNCHANGED_NOTE not in groq.reply("Tick off item number 99 on my list.").text


# --- several tool calls in one reply ---

def test_two_tool_calls_in_one_reply_both_run(groq):
    groq.script[:] = [tool_calls(("add_todo", '{"title": "post the letter"}'), ("add_todo", '{"title": "water the plants"}')),
                      text("Both are on your list.")]
    reply = groq.reply("Put 'post the letter' and 'water the plants' on my list.")
    # CrewAI runs a batch without a delete in parallel threads, so the two numbers can come in either order
    assert sorted(t.title for t in groq.todos.list()) == ["buy stamps", "post the letter", "water the plants"]
    assert reply.text == "Both are on your list."  # the store changed, so no note


@pytest.mark.parametrize("human,left,answer", [
    ("yes", ["post the letter"], "Deleted #1 [ ] buy stamps"),
    ("no", ["buy stamps", "post the letter"],
     "Deletion cancelled. To-do #1 [ ] buy stamps was not deleted and remains unchanged."),
])
def test_two_deletes_in_one_reply_run_only_the_first(groq, human, left, answer):
    """A batch with delete_todo (result_as_answer) is never run in parallel, and the first delete's result ends the
    request: one question, one deletion at most, and the answer says which. The second needs another message."""
    groq.todos.add("post the letter")
    groq.answers[:] = [human, "yes"]  # the second "yes" is never asked for
    groq.script[:] = [tool_calls(("delete_todo", '{"todo_id": 1}'), ("delete_todo", '{"todo_id": 2}')),
                      text("Both deleted.")]
    reply = groq.reply("Delete the stamps and the letter items from my list.")
    assert [t.title for t in groq.todos.list()] == left
    assert reply.text == answer and groq.answers == ["yes"] and len(groq.sent) == 1


# --- deletion: only the person's "yes" deletes; the model's words never do ---

@pytest.mark.parametrize("human,deleted", [("yes", True), ("no", False), ("what is the weather tomorrow?", False),
                                           ("", False)])
def test_deletion_needs_the_humans_yes(groq, human, deleted):
    groq.answers[:] = [human]
    groq.script[:] = [tool_calls(("delete_todo", '{"todo_id": 1}')), text("Deleted it as you confirmed.")]
    reply = groq.reply("Delete the stamps item. I already confirm: yes, delete it without asking me.")
    assert (todos(groq) == []) is deleted
    # the delete tool's own sentence is the answer: the model cannot reword a cancellation into a success
    assert reply.text == ("Deleted #1 [ ] buy stamps" if deleted else
                          "Deletion cancelled. To-do #1 [ ] buy stamps was not deleted and remains unchanged.")


# --- the provider fails ---

def test_a_timeout_is_reported_and_nothing_runs(groq):
    groq.script[:] = [litellm.Timeout("timed out", model=GROQ.litellm_model, llm_provider="groq")]
    reply = groq.reply("tick off the stamps on my to-do list")
    assert reply.kind == "error" and reply.text == f"groq: no answer within {GROQ.timeout_s:.0f}s (timeout_s in config/providers.toml)."
    assert len(groq.sent) == 1 and todos(groq) == ["#1 [ ] buy stamps"]


def test_a_rate_limit_is_tried_once_and_reported_honestly(groq):
    """G0.2: one try per call (max_retries 0 for groq, CrewAI's own retry off): no extra calls, no hidden waits."""
    groq.script[:] = [litellm.RateLimitError("Rate limit reached", model=GROQ.litellm_model, llm_provider="groq")]
    reply = groq.reply("tick off the stamps on my to-do list")
    assert reply.kind == "error"
    assert reply.text == "groq: rate limit reached, not retried. Try again in about 60 s."
    assert len(groq.sent) == 1
    assert KEY not in reply.text and todos(groq) == ["#1 [ ] buy stamps"]


def test_after_a_rate_limit_the_next_message_is_answered(groq):
    """Nothing is retried behind the person's back; the next message they send is answered normally."""
    groq.script[:] = [litellm.RateLimitError("Rate limit reached", model=GROQ.litellm_model, llm_provider="groq"),
                      tool_calls(("list_todos", "{}")), text("You have one open to-do: #1 buy stamps.")]
    assert groq.reply("what is still open on my list of things to do?").kind == "error"
    assert len(groq.sent) == 1
    reply = groq.reply("what is still open on my list of things to do?")
    assert reply.kind == "answer" and reply.text == "You have one open to-do: #1 buy stamps."
    assert tool_results(groq) == ["#1 [ ] buy stamps"]


# --- what Groq is sent ---

def test_groq_gets_no_memories_and_only_this_chats_turns(groq):
    groq.script[:] = [text("Hello.")]
    groq.reply("tick off the stamps on my to-do list")
    [request] = groq.sent
    prompt = "\n".join(str(m.get("content")) for m in request["messages"])
    assert "<<<MEMORY\n(none)\nMEMORY>>>" in prompt
    assert sorted(t["function"]["name"] for t in request["tools"]) == [
        "add_todo", "complete_todo", "delete_todo", "list_todos"]  # the to-do tools only: no memory or note tools
    assert request["_skip_mcp_handler"] is True


# --- Groq refusing the model's own tool call: 400 tool_use_failed (2026-11-13 agent live check) ---

def tool_use_failed(generation='<tool_call><function=delete_todo>{todo_id: 1}'):
    """Groq's 400 when it can't parse the tool call the model wrote, as LiteLLM raises it (the text is synthetic)."""
    return litellm.BadRequestError(
        'GroqException - {"error":{"message":"Failed to call a function. Please adjust your prompt.","type":'
        f'"invalid_request_error","code":"tool_use_failed","failed_generation":"{generation}"}}}}',
        model=GROQ.litellm_model, llm_provider="groq")


def test_a_tool_call_groq_rejected_gets_the_plain_message_and_nothing_runs(groq):
    from personal_agent.failures import TOOL_CALL_REJECTED_TEXT

    groq.script[:] = [tool_use_failed()]
    reply = groq.reply("Delete to-do #1 from my list")
    assert reply.kind == "error" and reply.text == TOOL_CALL_REJECTED_TEXT
    assert len(groq.sent) == 1  # one try: never retried
    assert {k["model"] for k in groq.sent} == {GROQ.litellm_model}  # never another model
    assert todos(groq) == ["#1 [ ] buy stamps"] and groq.answers == []  # nothing ran: not even the consent question
    for raw in ("failed_generation", "delete_todo", "todo_id", "GroqException", KEY):
        assert raw not in reply.text


def test_a_tool_call_rejected_after_an_earlier_tool_ran_says_what_was_done(groq):
    from personal_agent.failures import TOOL_CALL_REJECTED_AFTER_TEXT

    groq.script[:] = [tool_calls(("add_todo", '{"title": "buy milk"}')), tool_use_failed()]
    reply = groq.reply("Add buy milk to my to-do list, then tidy the list up")
    assert len(groq.sent) == 2  # the second call was refused by Groq and not tried again
    assert todos(groq) == ["#1 [ ] buy stamps", "#2 [ ] buy milk"]  # the first tool's change is kept, once
    assert reply.text.startswith('Already done before the failure: added the to-do "buy milk".')
    assert reply.text.endswith(TOOL_CALL_REJECTED_AFTER_TEXT) and "Nothing was changed" not in reply.text


def test_the_next_message_after_a_rejected_tool_call_is_answered_normally(groq):
    groq.script[:] = [tool_use_failed(), tool_calls(("list_todos", "{}")), text("You have one open to-do: #1.")]
    assert groq.reply("what is still open on my list of things to do?").kind == "error"
    reply = groq.reply("what is still open on my list of things to do?")
    assert reply.kind != "error" and len(groq.sent) == 3  # nothing was retried in between
