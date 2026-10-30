"""Plain note requests handled by code. Offline, in temporary workspaces.

Regression for the 2026-10-27 UI smoke test: "Save a note called pa-smoke-test: ..." went to the
model, took 69 s and saved nothing; "Read note pa-smoke-test" took 66 s. The assistant here fails the
test if a model route is used where none should be.
"""

import pytest
from memfakes import FakeIndex

import personal_agent.chat as chat
from personal_agent.config import DEFAULT_CONFIG_PATH, WORKSPACE_DIR, load_settings
from personal_agent.note_commands import NoteRequest, parse_note_request, run_note_request
from personal_agent.notes import NoteStore

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]
SMOKE = "This is a temporary note created to test Personal Agent note creation and reading."


class NoModel:
    """Fails the test if any model route is used."""

    def __init__(self, provider, tools_factory):
        pass

    def ask(self, *args, **kwargs):
        pytest.fail("the full agent must not be called")

    def chat(self, *args, **kwargs):
        pytest.fail("the chat route must not be called")

    def research(self, *args, **kwargs):
        pytest.fail("the research route must not be called")


class Recorder:
    calls: list = []

    def __init__(self, provider, tools_factory):
        pass

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        Recorder.calls.append(("agent", request))
        return "agent answer"

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        Recorder.calls.append(("chat", request))
        return "chat answer"

    def research(self, request, tools):
        Recorder.calls.append(("research", request))
        return "research answer"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    Recorder.calls = []
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])


def session(tmp_path, assistant=NoModel):
    return chat.ChatSession(SETTINGS, LOCAL, lambda q: False, lambda _t: None, assistant_factory=assistant,
                            workspace=tmp_path, index_factory=lambda *_: FakeIndex())


def files(tmp_path):
    return {p.name: p.read_text(encoding="utf-8") for p in sorted((tmp_path / "notes").glob("*"))}


# --- which requests are handled by code -----------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    (f"Save a note called pa-smoke-test: {SMOKE}", NoteRequest("create", "pa-smoke-test", SMOKE)),
    ("Create a note called Trip ideas: visit Kyoto in spring", NoteRequest("create", "Trip ideas", "visit Kyoto in spring")),
    ("please write a new note named 'groceries': milk, eggs", NoteRequest("create", "groceries", "milk, eggs")),
    ("Save a note called plan:\nstep 1\n  step 2", NoteRequest("create", "plan", "step 1\n  step 2")),
    ("Read note pa-smoke-test", NoteRequest("read", "pa-smoke-test")),
    ("read my note Trip ideas", NoteRequest("read", "Trip ideas")),
    ('show me the note called "trip ideas"', NoteRequest("read", "trip ideas")),
    ("open note ideas.md", NoteRequest("read", "ideas.md")),
    ("List my notes", NoteRequest("list")),
    ("show all my notes", NoteRequest("list")),
    ("what notes do I have?", NoteRequest("list")),
    ("notes", NoteRequest("list")),
    ("save a note called ideas", NoteRequest("missing_content", "ideas")),
    ("save a note called ideas:   ", NoteRequest("missing_content", "ideas")),
    ("save a note: buy milk", NoteRequest("missing_name")),
    ("save a note called : buy milk", NoteRequest("missing_name")),
])
def test_plain_requests_are_recognised(text, expected):
    assert parse_note_request(text) == expected


@pytest.mark.parametrize("text", [
    "", "summarise my notes", "read note ideas and tell me what to do first", "save a note about tea",
    "take note that the meeting moved", "note that I like tea", "delete note ideas", "edit note ideas",
    "what is in my notes about Kyoto?", "read note", "read the news", "show my to-dos", "remember that I like tea",
    "research note-taking apps", "Please jot down a note called x: y", "read note ../secret",
])
def test_everything_else_goes_to_the_agent(text):
    assert parse_note_request(text) is None


# --- the smoke-test sequence, with no model ---------------------------------------------------------------

def test_create_read_and_list_with_no_model(tmp_path):
    s = session(tmp_path)
    saved = s.reply(f"Save a note called pa-smoke-test: {SMOKE}").text
    read = s.reply("Read note pa-smoke-test").text
    listed = s.reply("List my notes").text
    assert saved == "Saved note 'pa-smoke-test'."
    assert files(tmp_path) == {"pa-smoke-test.md": SMOKE}  # exact name and content
    assert read == f"Note 'pa-smoke-test':\n\n{SMOKE}"
    assert listed == "- pa-smoke-test"
    turns = s.service.recent_turns(3)  # saved to history like any other answer
    assert [t.content for t in turns] == [f"Save a note called pa-smoke-test: {SMOKE}", saved,
                                          "Read note pa-smoke-test", read, "List my notes", listed]
    s.close()


def test_content_is_kept_as_typed(tmp_path):
    s = session(tmp_path)
    s.reply("Create a note called plan:\n# Plan\n- step 1\n  - detail: $5 *now*")
    assert files(tmp_path) == {"plan.md": "# Plan\n- step 1\n  - detail: $5 *now*"}
    assert s.reply("read note plan").text == "Note 'plan':\n\n# Plan\n- step 1\n  - detail: $5 *now*"
    s.close()


def test_punctuation_in_the_text_is_kept_exactly(tmp_path):
    text = 'Q3: revenue up 5% (est.) - see https://example.org/a?b=1&c=2, "draft"; ok? #2 [x] it\'s fine!'
    s = session(tmp_path)
    assert parse_note_request(f"Save a note called Meeting notes: {text}") == NoteRequest("create", "Meeting notes", text)
    assert s.reply(f"Save a note called Meeting notes: {text}").text == "Saved note 'meeting-notes'."
    assert files(tmp_path) == {"meeting-notes.md": text}
    assert s.reply("read note Meeting notes").text == f"Note 'meeting-notes':\n\n{text}"
    s.close()


def test_an_existing_note_is_never_overwritten(tmp_path):
    s = session(tmp_path)
    s.reply("save a note called ideas: first version")
    reply = s.reply("save a note called Ideas: second version").text
    assert reply == ("Error: A note named 'ideas' already exists. Choose another name. "
                     "Notes are never overwritten, so the existing note is unchanged.")
    assert files(tmp_path) == {"ideas.md": "first version"}
    s.close()


@pytest.mark.parametrize("request_text,answer", [
    ("save a note called ideas", 'What should the note "ideas" say? Nothing was saved.'),
    ("save a note: buy milk", "What should the note be called? Nothing was saved."),
    ("save a note called : buy milk", "What should the note be called? Nothing was saved."),
])
def test_a_missing_name_or_text_changes_nothing(tmp_path, request_text, answer):
    s = session(tmp_path)
    assert s.reply(request_text).text.startswith(answer)
    assert files(tmp_path) == {}
    s.close()


def test_invalid_names_are_refused_by_the_store(tmp_path):
    s = session(tmp_path)
    assert s.reply("save a note called con: x").text == "Error: 'con' is a reserved name on Windows; choose another."
    assert s.reply("save a note called a/b: x").text.startswith("Error: Note names may only use letters")
    assert files(tmp_path) == {}
    s.close()


def test_reading_a_missing_note_says_so(tmp_path):
    s = session(tmp_path)
    assert s.reply("Read note pa-smoke-test").text == "Error: No note named 'pa-smoke-test'."
    assert s.reply("List my notes").text == "There are no notes yet."
    s.close()


def test_listing_shows_every_note_as_a_list(tmp_path):
    store = NoteStore(tmp_path / "notes")
    store.create("b", "x")
    store.create("A note", "y")
    assert run_note_request(NoteRequest("list"), store) == "- a-note\n- b"


def test_the_command_line_gets_the_same_answers(tmp_path):
    inputs = iter([f"Save a note called pa-smoke-test: {SMOKE}", "Read note pa-smoke-test", "exit"])
    out = []
    chat.run_chat(SETTINGS, LOCAL, read=lambda _p: next(inputs), write=out.append, assistant_factory=NoModel,
                  workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    assert "agent> Saved note 'pa-smoke-test'." in out
    assert f"agent> Note 'pa-smoke-test':\n\n{SMOKE}" in out


def test_progress_never_mentions_the_model_for_a_plain_note_request(tmp_path):
    s = session(tmp_path)
    seen = []
    s.notes.create = lambda name, content, _create=s.notes.create: seen.append(s.using_model) or _create(name, content)
    s.reply("save a note called tea: green")
    assert seen == [False]
    s.close()


# --- other messages keep their routes ---------------------------------------------------------------------

@pytest.mark.parametrize("request_text,route", [
    ("summarise my notes", "agent"),
    ("read note ideas and tell me what to do first", "agent"),
    ("Please jot down a note called x: y", "agent"),
    ("research note-taking apps", "research"),
    ("what is a black hole?", "chat"),
    ("Save a note called x: y", None),
    ("add a to-do called tea", None),
])
def test_routes(tmp_path, request_text, route):
    s = session(tmp_path, Recorder)
    s.reply(request_text)
    assert [c[0] for c in Recorder.calls] == ([] if route is None else [route])
    s.close()


def test_the_web_page_gives_the_same_answers_with_no_model(tmp_path, monkeypatch):
    pytest.importorskip("streamlit", reason="the web UI needs the ui extra")
    import time

    from streamlit import config as st_config
    from streamlit.testing.v1 import AppTest

    from personal_agent.ui import launch
    from personal_agent.ui import worker as backend

    st_config.set_option("server.address", "127.0.0.1")
    monkeypatch.setattr(backend, "start_worker",
                        lambda settings: backend.ChatWorker(lambda confirm, write: session(tmp_path)))
    monkeypatch.setattr(backend, "check_health", lambda settings: backend.Health(True, (), ()))
    at = AppTest.from_file(str(launch.APP), default_timeout=30)
    requests = [f"Save a note called pa-smoke-test: {SMOKE}", "Read note pa-smoke-test", "List my notes",
                "save a note called pa-smoke-test: something else"]
    try:
        at.run()
        w = at.session_state["worker"]
        assert w.ready.wait(10)
        at.run()
        for request in requests:
            at.chat_input[0].set_value(request).run()
            end = time.monotonic() + 10
            while w.busy and time.monotonic() < end:
                time.sleep(0.02)
            at.run()
        replies = [m["text"] for m in at.session_state["messages"] if m["role"] == "assistant"]
        assert replies == [
            "Saved note 'pa-smoke-test'.",
            f"Note 'pa-smoke-test':\n\n{SMOKE}",
            "- pa-smoke-test",
            "Error: A note named 'pa-smoke-test' already exists. Choose another name. "
            "Notes are never overwritten, so the existing note is unchanged.",
        ]
        assert files(tmp_path) == {"pa-smoke-test.md": SMOKE}
        assert [m.markdown[0].value for m in at.chat_message if m.name == "assistant"][2] == "- pa-smoke-test"
    finally:
        at.session_state["worker"].stop()
        st_config.set_option("server.address", None)


def test_the_real_notes_folder_is_never_used(tmp_path):
    s = session(tmp_path)
    assert s.notes.notes_dir == (tmp_path / "notes").resolve() != (WORKSPACE_DIR / "notes").resolve()
    s.close()
