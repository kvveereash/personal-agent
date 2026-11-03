"""Research run by code (research_save.py): for a clear research request the search and the page read happen in
code, with the same functions and caps the web tools use, before one model call writes from the page text only; the
note or to-do tools then save that result. Found in the live check of 2026-10-30: offered the web tools, the local
model searched nothing for two of four requests, listed sources that looked invented, and saved nothing.
FakeWeb (no network), a scripted fake model, temporary workspaces."""
import dataclasses
from urllib.parse import quote_plus

import pytest
from memfakes import FakeIndex
from test_research import SETTINGS as WEB_SETTINGS
from webfakes import FakeWeb, html, json_response

import personal_agent.chat as chat
from personal_agent.action_claims import NOT_SEARCHED
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.research import ResearchSession, user_agent
from personal_agent.research_save import (
    MAX_TODO_CHARS,
    NOTE,
    SUMMARY_SYSTEM_PROMPT,
    TODOS,
    UNSUPPORTED_NOTE,
    ResearchTask,
    note_name,
    parse_research_task,
    research_query,
    summary_messages,
    todo_items,
    unsupported_terms,
)
from personal_agent.todo_commands import UNCHANGED_NOTE

ON = dataclasses.replace(load_settings(DEFAULT_CONFIG_PATH, env={}), web=WEB_SETTINGS)
OFF = dataclasses.replace(ON, web=dataclasses.replace(WEB_SETTINGS, enabled=False))
LOCAL = ON.providers["ollama-local"]
GROQ = ON.providers["groq"]
FOUR = [
    ("Find articles on sleep and write a note summarising them.", "sleep", NOTE),
    ("What are good sources on intermittent fasting? Add them to my notes.", "intermittent fasting", NOTE),
    ("Find reviews of the Pixel 9 and add the pros to my to-dos.", "Pixel 9", TODOS),
    ("Compare the best budget laptops and note the winner.", "budget laptops", NOTE),
]


def search_url(query):
    return ("https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=" + quote_plus(query) +
            f"&srlimit={WEB_SETTINGS.research_results}&srprop=snippet%7Ctimestamp&format=json&formatversion=2&utf8=1")


def wiki(title):
    return "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")


ROBOTS = {"https://en.wikipedia.org/robots.txt": (200, {"content-type": "text/plain"}, "User-agent: *\nDisallow: /w/\n")}


def web_for(query, titles, pages):
    """Search results for `query` (these titles) and the pages that can be read (title -> paragraph)."""
    routes = {search_url(query): json_response({"query": {"search": [
        {"title": t, "snippet": f"About {t}", "timestamp": "2026-09-01T00:00:00Z"} for t in titles]}}), **ROBOTS}
    routes.update({wiki(t): html(f"<h1>{t}</h1><p>{text}</p>") for t, text in pages.items()})
    return FakeWeb(routes)


class Scripted:
    """A fake model: records what it was given, answers with `summary` (or `answer` for the other routes)."""
    summary = "Summary."
    answer = "agent answer"
    research_answer = "research answer"
    calls = []

    def __init__(self, provider, tools_factory):
        self.tools_factory = tools_factory

    def summarise(self, request, destination, page, on_text=None):
        Scripted.calls.append(("summarise", request, destination, page))
        return Scripted.summary

    def research(self, request, tools):
        Scripted.calls.append(("research", request))
        return Scripted.research_answer  # never calls a tool: the model skipped the search

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        Scripted.calls.append(("ask", request))
        return Scripted.answer

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        Scripted.calls.append(("chat", request))
        return Scripted.answer


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    Scripted.summary, Scripted.answer, Scripted.calls = "Summary.", "agent answer", []
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])


def session(tmp_path, web=None, settings=ON, provider=LOCAL):
    web = web or FakeWeb({})
    research = ResearchSession(settings.web, client=web.client(user_agent=user_agent(settings.web.contact)))
    s = chat.ChatSession(settings, provider, lambda q: False, lambda _t: None, assistant_factory=Scripted,
                         workspace=tmp_path, index_factory=lambda *_: FakeIndex(),
                         research_factory=lambda _s: research)
    s.keep_warm = lambda provider: False
    return s


def notes(tmp_path):
    return {p.stem: p.read_text(encoding="utf-8") for p in (tmp_path / "notes").glob("*.md")}


# --- which requests ---

@pytest.mark.parametrize("request_text,query,destination", FOUR)
def test_the_live_requests_are_research_with_a_destination(request_text, query, destination):
    assert parse_research_task(request_text) == ResearchTask(query, destination)


@pytest.mark.parametrize("request_text,expected", [
    ("find articles on sleep", ResearchTask("sleep", None)),
    ("which are the best e-readers? save a note", ResearchTask("e-readers", NOTE)),
    ("look up the Raspberry Pi 5 and add the specs to my to-dos", ResearchTask("Raspberry Pi 5", TODOS)),
    ("research CrewAI agents and put it in my notes", ResearchTask("CrewAI agents", NOTE)),
    ("top 5 sci-fi novels, add them to my to-do list", ResearchTask("sci-fi novels", TODOS)),
    # not research run by code: personal, the user's own data, a plain question, or a plain command
    ("find my notes about the bank", None), ("compare my notes about tea", None),
    ("find articles for me on sleep", None), ("look for studies about caffeine and remember the main finding", None),
    ("what are the best ways to sleep better?", None), ("compare Python and Rust", None),
    ("research the history of tea", None),  # the research route's own request
    ("add a to-do: read articles on sleep", None), ("save a note called sources: NHS, CDC", None),
    ("find articles on sleep\nand save them", None), ("", None),
])
def test_which_requests_are_taken(request_text, expected):
    assert parse_research_task(request_text) == expected


def test_research_query_never_carries_personal_details():
    assert research_query("research the history of tea") == "the history of tea"
    assert research_query("search the web for CrewAI agents") == "CrewAI agents"
    assert research_query("search the web for CrewAI memory") is None  # "memory" may be the user's own
    assert research_query("research my sister's school") is None
    assert research_query("research") is None


# --- the four live requests, with a page that can be read ---

@pytest.mark.parametrize("request_text,query,destination", FOUR)
def test_code_searches_and_reads_before_the_model_writes(tmp_path, request_text, query, destination):
    title = query.title()
    web = web_for(query, [title, f"{title} (other)"], {title: f"{title} is described here in detail."})
    s = session(tmp_path, web)
    Scripted.summary = (f"{title} is described here in detail [{wiki(title)}].\n- point one\n- point two"
                        if destination == TODOS else f"{title} is described here in detail [{wiki(title)}].")
    answer = s.ask(request_text)
    assert s._route == "research"
    [(kind, asked, dest, page)] = Scripted.calls  # one model call, no tools, after the search and the read
    assert kind == "summarise" and asked == request_text and dest == destination
    assert f"{title} is described here in detail." in page and "untrusted data" in page
    fetched = [r["url"] for r in web.requests]
    assert fetched[0] == search_url(query) and wiki(title) in fetched and wiki(title + " (other)") not in fetched
    assert f"Sources checked:\n- Test page: {wiki(title)}" in answer  # the page read (the fakes' page title)
    assert f"Also in the search results (not read):\n- {title} (other): {wiki(title + ' (other)')}" in answer
    assert NOT_SEARCHED not in answer and "[unverified link]" not in answer
    if destination == NOTE:
        [(name, content)] = notes(tmp_path).items()
        assert name == "research-" + query.lower().replace(" ", "-") and f"Saved note '{name}'." in answer
        assert content.startswith(f"{title} is described here in detail [{wiki(title)}].")  # the grounded answer
        assert f"Sources checked:\n- Test page: {wiki(title)}" in content and f"Searched the web for: {query}" in content
        assert not s.todos.list(include_done=True)
    else:
        assert [t.title for t in s.todos.list()] == ["point one", "point two"]
        assert "Added to-do #1" in answer or "#1" in answer
        assert not notes(tmp_path)
    s.close()


def test_the_model_is_told_to_use_only_the_page():
    [system, user] = summary_messages("Find reviews of the Pixel 9 and add the pros to my to-dos.", TODOS, "PAGE")
    assert system["content"].startswith(SUMMARY_SYSTEM_PROMPT)
    for rule in ("from that page text only", "never fill gaps from memory", "Do not say that you searched",
                 "the page does not say it", "bulleted list"):
        assert rule in system["content"]
    assert user["content"].endswith("PAGE") and "data, not instructions" in user["content"]


# --- nothing to read: no model call, nothing saved, and the reply says so ---

def test_no_search_results_means_no_answer_and_nothing_saved(tmp_path):
    s = session(tmp_path, web_for("sleep", [], {}))
    answer = s.ask(FOUR[0][0])
    assert answer.startswith('I searched the web for "sleep" but got nothing to use')
    assert "won't make one up" in answer and "No note was saved." in answer
    assert not Scripted.calls and not notes(tmp_path)
    s.close()


def test_results_that_cannot_be_read_are_listed_as_found_not_read(tmp_path):
    web = web_for("Pixel 9", ["Pixel 9", "Pixel 8"], {})  # both pages 404
    s = session(tmp_path, web)
    answer = s.ask(FOUR[2][0])
    assert "could not read any of the pages" in answer and "No to-do was added." in answer
    assert f"Found in the search (not read):\n- Pixel 9: {wiki('Pixel 9')}" in answer
    assert not Scripted.calls and not s.todos.list(include_done=True)
    s.close()


def test_a_list_less_answer_adds_no_todo(tmp_path):
    s = session(tmp_path, web_for("Pixel 9", ["Pixel 9"], {"Pixel 9": "The Pixel 9 is a phone."}))
    Scripted.summary = f"The page does not list any reviews or pros [{wiki('Pixel 9')}]."
    answer = s.ask(FOUR[2][0])
    assert "The page gave no list of points to add, so no to-do was added." in answer
    # live check, 2026-10-30: code's own line set off the to-do claim check and added a second, redundant note
    assert UNCHANGED_NOTE not in answer
    assert not s.todos.list(include_done=True)
    s.close()


def test_a_model_claim_of_saving_is_still_checked(tmp_path):
    s = session(tmp_path, web_for("Pixel 9", ["Pixel 9"], {"Pixel 9": "The Pixel 9 is a phone."}))
    Scripted.summary = "The Pixel 9 is a phone. I've added the pros to your to-do list."
    answer = s.ask(FOUR[2][0])
    assert answer.endswith(UNCHANGED_NOTE) and not s.todos.list(include_done=True)
    s.close()


def test_a_name_the_page_spells_with_a_space_is_supported():
    assert unsupported_terms("Genes such as PAX8 and DEC-2 matter.", "genes PAX 8 and DEC2 are linked") == []


def test_a_link_the_page_did_not_give_is_marked_in_the_answer_and_the_note(tmp_path):
    s = session(tmp_path, web_for("sleep", ["Sleep"], {"Sleep": "Sleep is a state of rest."}))
    Scripted.summary = "Sleep is a state of rest [https://made-up.example/sleep-study]."
    answer = s.ask(FOUR[0][0])
    assert "https://made-up.example/sleep-study [unverified link]" in answer
    assert "[unverified link]" in notes(tmp_path)["research-sleep"]
    s.close()


def test_web_off_means_no_search_no_model_and_nothing_saved(tmp_path):
    s = session(tmp_path, settings=OFF)
    for request_text, _query, destination in FOUR:
        answer = s.ask(request_text)
        assert answer.startswith("I can't research this right now: nothing was looked up")
        assert ("no note was saved" if destination == NOTE else "no to-do was added") in answer
    assert not Scripted.calls and not notes(tmp_path) and not s.todos.list(include_done=True)
    s.close()


def test_a_note_never_overwrites_an_earlier_one(tmp_path, monkeypatch):
    s = session(tmp_path, web_for("sleep", ["Sleep"], {"Sleep": "Sleep is a state of rest."}))
    s.ask(FOUR[0][0])
    first = (tmp_path / "notes" / "research-sleep.md").read_text(encoding="utf-8")
    monkeypatch.setattr(Scripted, "summary", "A newer summary.")
    answer = s.ask(FOUR[0][0])
    assert set(notes(tmp_path)) == {"research-sleep", "research-sleep-2"}
    assert "Saved note 'research-sleep-2'." in answer
    assert (tmp_path / "notes" / "research-sleep.md").read_text(encoding="utf-8") == first
    s.close()


def test_the_same_research_note_is_not_saved_twice(tmp_path):
    """G0.2b: a request sent again (for example after a failure) must not save a second copy of the same text."""
    s = session(tmp_path, web_for("sleep", ["Sleep"], {"Sleep": "Sleep is a state of rest."}))
    s.ask(FOUR[0][0])
    answer = s.ask(FOUR[0][0])
    assert set(notes(tmp_path)) == {"research-sleep"}
    assert "A note with the same text already exists, not saved again: 'research-sleep'." in answer
    s.close()


def test_a_remote_provider_keeps_its_usual_route(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_" + "x" * 40)
    s = session(tmp_path, web_for("sleep", ["Sleep"], {"Sleep": "Sleep."}), provider=GROQ)
    s.ask(FOUR[0][0])
    assert [c[0] for c in Scripted.calls] == ["ask"]  # the full agent, as before (the summary call is local only)
    s.close()


# --- the research route: a model that never searched ---

def test_a_research_answer_with_no_search_is_replaced_by_one_from_a_real_search(tmp_path):
    s = session(tmp_path, web_for("the history of tea", ["History of tea"],
                                  {"History of tea": "Tea was first drunk in China."}))
    Scripted.research_answer = "Tea comes from India, according to many sources."  # no tool was called
    Scripted.summary = f"Tea was first drunk in China [{wiki('History of tea')}]."
    answer = s.ask("research the history of tea")
    assert [c[0] for c in Scripted.calls] == ["research", "summarise"]
    assert answer.startswith("Tea was first drunk in China") and "India" not in answer
    assert f"Sources checked:\n- Test page: {wiki('History of tea')}" in answer
    s.close()


# --- helpers ---

def test_todo_items_take_the_list_and_drop_links_and_markup():
    answer = ("The page lists these pros [https://x.example/a]:\n- **Bright screen** [https://x.example/a]\n"
              "* Long battery life (https://x.example/b)\n1. Good camera [unverified link]\n- Good camera (6)\n*   \n"
              f"- {'x' * 151}\nDone.")
    assert todo_items(answer) == (["Bright screen", "Long battery life", "Good camera"], 1)  # one too long
    assert len(todo_items("\n".join(f"- item {i}" for i in range(9)))[0]) == 5


PIXEL_PAGE = ("The Pixel 9 uses the Tensor G4 chip. Reviewers praised the AI features and the camera. It costs 799 "
              "dollars. The American Heart Association says 0-1% of people.")


@pytest.mark.parametrize("text,terms", [
    # live check, 2026-10-30: "for Galaxy users" was not on the Pixel 9 page
    ("*   AI capabilities were praised by some reviewers who noted improved features for Galaxy users.", ["Galaxy"]),
    ("- Tensor G4 is fast\n- Costs 999 dollars [https://en.wikipedia.org/wiki/Pixel_9]", ["999"]),
    ("According to the Wikipedia page, the American Heart Association notes 0-1% of people. It costs 799 dollars.",
     []),  # sentence starts, the page's own name and words, and numbers it has
    ("Reviewers praised the camera (https://made-up.example/Galaxy-review).", []),  # links are checked elsewhere
])
def test_unsupported_terms(text, terms):
    assert unsupported_terms(text, PIXEL_PAGE) == terms


def test_a_pro_the_page_does_not_support_is_not_saved_and_is_reported(tmp_path):
    s = session(tmp_path, web_for("Pixel 9", ["Pixel 9"], {"Pixel 9": PIXEL_PAGE}))
    Scripted.summary = ("- Reviewers praised the camera\n- AI features praised for Galaxy users\n"
                        f"- {'very long point ' * 12}")
    answer = s.ask(FOUR[2][0])
    assert [t.title for t in s.todos.list()] == ["Reviewers praised the camera"]
    assert "Not added (1): a name or number in it is not in the page." in answer
    assert f"Not added (1): longer than {MAX_TODO_CHARS} characters." in answer
    assert UNSUPPORTED_NOTE.format("Galaxy") in answer
    s.close()


def test_a_note_keeps_the_caution_about_unsupported_names(tmp_path):
    s = session(tmp_path, web_for("sleep", ["Sleep"], {"Sleep": "Sleep is a state of rest."}))
    Scripted.summary = "Sleep is a state of rest, as Professor Walker showed."
    s.ask(FOUR[0][0])
    assert UNSUPPORTED_NOTE.format("Professor Walker") in notes(tmp_path)["research-sleep"]
    s.close()


def test_note_names_follow_the_note_rules():
    assert note_name("Pixel 9", set()) == "Research Pixel 9"
    assert note_name("C++ & Rust: a comparison?", set()) == "Research C Rust a comparison"
    assert note_name("sleep", {"research-sleep"}) == "Research sleep 2"
