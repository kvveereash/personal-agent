"""Phase F regressions (live run, 2026-10-23): correct Markdown citations [URL](URL) were marked
unverified, and a quotation that is not on the fetched page passed unnoticed. Offline only: the
answer and the page text below are the ones captured in that run."""

import pytest

from personal_agent.research import (
    SNIPPET_QUOTE,
    UNCHECKED_QUOTE,
    UNVERIFIED,
    UNVERIFIED_QUOTE,
    WRONG_PAGE_QUOTE,
    RequestLog,
    finalize_answer,
    mark_quotes,
)
from personal_agent.web import Page

LIST = "https://en.wikipedia.org/wiki/List_of_Python_software"
PYTHON = "https://en.wikipedia.org/wiki/Python_(programming_language)"
SEARCH_RESULTS = [LIST, "https://en.wikipedia.org/wiki/Julia_(programming_language)",
                  "https://en.wikipedia.org/wiki/Web_scraping"]

# The model's answer, exactly as qwen3.5:4b wrote it in the Phase F run.
LIVE_ANSWER = (
    'The Python programming language is commonly used for two main purposes:\n\n'
    '1. **Data analysis and machine learning**: Although the specific phrase "data analysis and machine learning" '
    'was not found in the fetched text, the page states Python is used for "numerical computations, symbolic '
    'mathematics, visualization, web development, scientific research, automation, and software scripting," which '
    f'are key areas of application [{LIST}]({LIST}).\n\n'
    '2. **Commercial software**: Python is actively used in the backend of major companies, with "Instagram\'s '
    'backend is written in Python" and "YouTube uses Python \'to produce maintainable features in record times\'" '
    f'[{LIST}]({LIST}). Additionally, Reddit was rewritten in Python in 2005 [{LIST}]({LIST}).\n\n'
    f'The page also notes NASA uses Python for CAD/CAE/PDM repository and model management systems [{LIST}].')
FABRICATED = ("numerical computations, symbolic mathematics, visualization, web development, scientific research, "
              "automation, and software scripting,")

# Part of the evidence the model was given for that page (its opening line and "Commercial uses").
LIVE_EVIDENCE = (
    "The Python programming language is actively used by many people, both in industry and academia, for a wide "
    "variety of purposes.\n\n[...]\n\n## Commercial uses\n\n"
    "CCP Games uses Stackless Python in both its server-side and client-side applications for its MMO Eve Online.\n\n"
    "Instagram's backend is written in Python.\n\n"
    "NASA is using Python to implement a CAD/CAE/PDM repository and model management, integration, and "
    "transformation system which will be the core infrastructure for its next-generation collaborative engineering "
    "environment.\n\n"
    "Reddit was originally written in Common Lisp, but was rewritten in Python in 2005.\n\n[...]\n\n"
    'YouTube uses Python "to produce maintainable features in record times, with a minimum of developers".')


def live_log(*pages, snippets=()):
    log = RequestLog(searches=1, search_results=3, fetches=len(pages) or 1)
    for url in SEARCH_RESULTS:
        log.allow(url)
    for url, title, text in pages or [(LIST, "List of Python software - Wikipedia", LIVE_EVIDENCE)]:
        log.allow(url)
        log.pages.append(Page(url=url, title=title, text=text, truncated=True))
    log.search_snippets.extend(snippets)  # (url, title + snippet)
    return log


# === the Phase F answer ===

def test_the_live_answers_markdown_citations_are_all_verified():
    out = finalize_answer(LIVE_ANSWER, live_log())
    assert UNVERIFIED not in out and "link(s) marked" not in out
    assert out.count(f"[{LIST}]({LIST})") == 3  # left exactly as written


def test_the_live_answers_made_up_quotation_is_flagged():
    out = finalize_answer(LIVE_ANSWER, live_log())
    assert f'"{FABRICATED}" {UNVERIFIED_QUOTE} which' in out
    # The model's own phrase is not on the page either; it is flagged too (the answer says as much).
    assert f'"data analysis and machine learning" {UNVERIFIED_QUOTE}' in out
    assert out.count(UNVERIFIED_QUOTE) == 2 + 1  # two markers, and the note names the marker once
    assert "Note: 2 quotation(s) marked [unverified quote] do not appear in the text retrieved" in out


def test_the_live_answers_genuine_quotations_are_accepted():
    out = finalize_answer(LIVE_ANSWER, live_log())
    assert '"Instagram\'s backend is written in Python" and' in out  # no marker after it
    # Nested single quotes are only typography: the page has the same words in double quotes.
    assert '"YouTube uses Python \'to produce maintainable features in record times\'" [' in out


def test_nothing_is_rewritten_only_marked():
    out = finalize_answer(LIVE_ANSWER, live_log())
    body = out.split("\n\nSources checked:")[0]
    assert body.replace(f" {UNVERIFIED_QUOTE}", "") == LIVE_ANSWER


# === Markdown links ===

@pytest.mark.parametrize("text", [
    f"See [the list]({LIST}).",
    f"See [{LIST}]({LIST}).",
    f"See [Python]({PYTHON}).",  # parentheses inside the target
    f"See [{PYTHON}]({PYTHON}).",  # ...and inside the label
    f"See [Python]({PYTHON}#Uses).",  # a fragment
    f"Bare: {PYTHON}.",
    f"Bracketed: [{PYTHON}].",
    f"In brackets ({PYTHON}).",
])
def test_retrieved_links_are_verified_in_every_format(text):
    out = finalize_answer(text, live_log((PYTHON, "Python", "text"), (LIST, "List", "text")))
    assert UNVERIFIED not in out and out.startswith(text)


def test_query_strings_must_match():
    log = live_log(("https://docs.example.org/search?q=python&lang=en", "Search", "text"))
    assert UNVERIFIED not in finalize_answer("[docs](https://docs.example.org/search?q=python&lang=en)", log)
    out = finalize_answer("[docs](https://docs.example.org/search?q=java&lang=en)", log)
    assert f"[docs](https://docs.example.org/search?q=java&lang=en) {UNVERIFIED}" in out  # a different query


def test_an_invented_markdown_link_is_flagged_after_the_link():
    out = finalize_answer("Built with [Django](https://www.djangoproject.com/).", live_log())
    assert f"[Django](https://www.djangoproject.com/) {UNVERIFIED}." in out
    assert "Note: 1 link(s)" in out


def test_a_retrieved_label_cannot_vouch_for_an_invented_target():
    out = finalize_answer(f"[{LIST}](https://evil.example/page)", live_log())
    assert f"[{LIST}](https://evil.example/page) {UNVERIFIED}" in out and out.count(UNVERIFIED) == 1 + 1


def test_an_invented_parenthesised_target_is_flagged_whole():
    java = "https://en.wikipedia.org/wiki/Java_(programming_language)"
    out = finalize_answer(f"Like [Java]({java}).", live_log())
    assert f"[Java]({java}) {UNVERIFIED}." in out


@pytest.mark.parametrize("text, flagged", [
    (f"[list]({LIST}", 0),  # closing parenthesis missing: still the retrieved URL
    (f"[list] ({LIST})", 0),  # a space between the parts
    ("[list](not-a-url)", 0),  # no URL at all: nothing to check
    ("[list](https://invented.example/x", 1),  # malformed and invented
])
def test_malformed_markdown_links(text, flagged):
    out = finalize_answer(text, live_log())
    assert out.split("\n\nSources checked:")[0].count(UNVERIFIED) == flagged


# === quotations ===

def test_a_quotation_found_on_the_page_is_accepted():
    out = finalize_answer('The page says "Reddit was originally written in Common Lisp".', live_log())
    assert UNVERIFIED_QUOTE not in out


def test_whitespace_case_and_quotation_marks_are_normalised():
    text = "It says “Instagram’s   backend\nIS written in Python.” and «the core infrastructure»."
    check = mark_quotes(text, [(LIST, LIVE_EVIDENCE)], [])
    assert (check.text, check.counts, check.unpaired) == (text, {}, False)


@pytest.mark.parametrize("quote", [
    "Instagram's backend is mostly written in Python",  # one word added
    "Reddit was rewritten in Python in 2006",  # one fact changed
    "Instagram's frontend is written in Python",  # one word swapped
    "Reddit was originally written in Common Lisp, and was rewritten in Python in 2005",  # but -> and
])
def test_a_small_wording_change_is_rejected(quote):
    out = finalize_answer(f'The page says "{quote}".', live_log())
    assert f'"{quote}" {UNVERIFIED_QUOTE}' in out


def test_a_quotation_across_a_line_break_is_accepted_but_not_across_a_gap():
    across_lines = 'It says "NASA is using Python to implement\na CAD/CAE/PDM repository".'
    assert UNVERIFIED_QUOTE not in finalize_answer(across_lines, live_log())
    # The [...] in the evidence marks text the model never saw: a quotation cannot run through it.
    across_gap = 'It says "for a wide variety of purposes. Commercial uses CCP Games".'
    assert UNVERIFIED_QUOTE in finalize_answer(across_gap, live_log())


def test_an_ellipsis_joins_parts_that_appear_in_order():
    ok = 'It says "Reddit was originally written in Common Lisp ... rewritten in Python in 2005".'
    assert UNVERIFIED_QUOTE not in finalize_answer(ok, live_log())
    swapped = 'It says "rewritten in Python in 2005 … Reddit was originally written in Common Lisp".'
    assert UNVERIFIED_QUOTE in finalize_answer(swapped, live_log())


def test_an_ellipsis_between_very_short_parts_is_not_counted_as_verified():
    # Both words are on the page, far apart: "Python ... 2005" would match almost anything.
    out = finalize_answer('It says "Python ... 2005".', live_log())
    assert f'"Python ... 2005" {UNCHECKED_QUOTE}' in out and "too fragmentary" in out


def test_any_fetched_page_can_support_a_quotation_that_cites_no_page():
    log = live_log((LIST, "List", LIVE_EVIDENCE), (PYTHON, "Python", "Python is a high-level programming language."))
    text = '"Instagram\'s backend is written in Python" and "Python is a high-level programming language".'
    assert finalize_answer(text, log).split("\n\nSources checked:")[0] == text


def test_an_answer_without_quotations_is_unchanged():
    text = f"Python is used for scripting [{LIST}]."
    out = finalize_answer(text, live_log())
    assert out == f"{text}\n\nSources checked:\n- List of Python software - Wikipedia: {LIST}"


def test_quotations_are_not_checked_when_nothing_was_retrieved():
    # e.g. the main assistant quoting the user's own note: there is no web text to compare with
    text = 'Your note says "buy milk".'
    assert finalize_answer(text, RequestLog()) == text


def test_a_quotation_longer_than_anything_retrieved_is_reported_not_verified():
    long_quote = "Instagram's backend is written in Python " * 40
    out = finalize_answer(f'It says "{long_quote.strip()}".', live_log())
    assert UNCHECKED_QUOTE in out and "could not be checked" in out


def test_unpaired_quotation_marks_are_reported_and_not_guessed_at():
    # Three straight quotation marks: which two belong together is unknowable, so none are checked.
    out = finalize_answer('He said "Instagram\'s backend is written in Python" and then "nothing.', live_log())
    assert UNVERIFIED_QUOTE not in out.split("\n\nSources checked:")[0]
    assert "quotation marks in this answer are unpaired" in out


# === M1: a quotation is tied to the page cited next to it; search snippets are not page evidence ===

TWO_PAGES = ((LIST, "List", LIVE_EVIDENCE), (PYTHON, "Python", "Python is a high-level programming language."))


def test_a_quotation_on_the_cited_page_is_accepted():
    text = f'"Python is a high-level programming language" [{PYTHON}].'
    assert finalize_answer(text, live_log(*TWO_PAGES)).split("\n\nSources checked:")[0] == text


def test_a_quotation_on_another_page_than_the_one_cited_is_marked():
    text = f'Page A says "Python is a high-level programming language" [{LIST}].'
    out = finalize_answer(text, live_log(*TWO_PAGES))
    assert f'"Python is a high-level programming language" {WRONG_PAGE_QUOTE} [{LIST}]' in out
    assert "are not on the page cited next to them (they appear on another fetched page)" in out


def test_a_link_earlier_in_the_paragraph_counts_as_the_citation():
    ok = f'According to [{PYTHON}]({PYTHON}), "Python is a high-level programming language".'
    assert WRONG_PAGE_QUOTE not in finalize_answer(ok, live_log(*TWO_PAGES))
    wrong = f'According to [{LIST}]({LIST}), "Python is a high-level programming language".'
    assert WRONG_PAGE_QUOTE in finalize_answer(wrong, live_log(*TWO_PAGES))


def test_a_citation_in_another_paragraph_does_not_count():
    text = f'"Python is a high-level programming language".\n\nSee also [{LIST}].'
    assert WRONG_PAGE_QUOTE not in finalize_answer(text, live_log(*TWO_PAGES))  # found on a fetched page


def test_a_quotation_only_in_a_search_snippet_is_marked():
    julia = "https://en.wikipedia.org/wiki/Julia_(programming_language)"
    log = live_log(snippets=[(julia, "Julia (programming language)\nJulia is a dynamic programming language")])
    for text in ('A result says "Julia is a dynamic programming language".',
                 f'"Julia is a dynamic programming language" [{julia}].'):  # cited to the (unread) result
        out = finalize_answer(text, log)
        assert f'"Julia is a dynamic programming language" {SNIPPET_QUOTE}' in out
        assert "appear only in a search result snippet, not on a fetched page" in out


def test_a_quotation_on_a_fetched_page_wins_over_a_snippet():
    log = live_log(snippets=[(LIST, "List of Python software\nInstagram's backend is written in Python")])
    out = finalize_answer('"Instagram\'s backend is written in Python".', log)
    assert SNIPPET_QUOTE not in out and UNVERIFIED_QUOTE not in out


# === M2: inch and seconds marks do not switch the check off or shift the pairing ===

def test_one_inch_mark_does_not_hide_a_made_up_quotation():
    out = finalize_answer('A 27" screen; the page says "Python cures colds".', live_log())
    assert f'"Python cures colds" {UNVERIFIED_QUOTE}.' in out
    assert "unpaired" not in out  # an inch mark is not a stray quotation mark


def test_two_inch_marks_do_not_shift_the_pairing():
    text = 'A 27" screen; the page says "Python cures colds" and 32" ones too.'
    out = finalize_answer(text, live_log())
    body = out.split("\n\nSources checked:")[0]
    assert body == f'A 27" screen; the page says "Python cures colds" {UNVERIFIED_QUOTE} and 32" ones too.'


def test_a_quotation_ending_in_a_number_still_closes():
    out = finalize_answer('It says "but was rewritten in Python in 2005" [%s].' % LIST, live_log())
    assert UNVERIFIED_QUOTE not in out and "unpaired" not in out


def test_a_stray_mark_is_reported_and_the_other_quotations_are_still_checked():
    out = finalize_answer('He wrote" nothing. The page says "Python cures colds".', live_log())
    assert f'"Python cures colds" {UNVERIFIED_QUOTE}' in out
    assert "quotation marks in this answer are unpaired" in out


# === M3: URL schemes in any letter case are links ===

@pytest.mark.parametrize("text", ["[x](HTTPS://invented.example/a)", "See Https://invented.example/a.",
                                  "[x](hTtP://invented.example/a)"])
def test_an_invented_link_with_an_uppercase_scheme_is_flagged(text):
    assert UNVERIFIED in finalize_answer(text, live_log()).split("\n\nSources checked:")[0]


def test_a_retrieved_link_with_an_uppercase_scheme_and_host_is_verified():
    text = "[list](HTTPS://EN.WIKIPEDIA.ORG/wiki/List_of_Python_software)"
    assert UNVERIFIED not in finalize_answer(text, live_log())


# === attribution is never guessed; the user's own words are not web claims ===

JULIA = "https://en.wikipedia.org/wiki/Julia_(programming_language)"  # a search result that was not fetched
GENUINE = "Python is a high-level programming language"


def body_of(out):
    return out.split("\n\nSources checked:")[0]


def test_several_links_and_no_clear_source_is_not_checked():
    text = f'Both [{LIST}] and [{PYTHON}] were read. One of them says "{GENUINE}", the other is a list.'
    out = finalize_answer(text, live_log(*TWO_PAGES))
    assert f'"{GENUINE}" {UNCHECKED_QUOTE},' in out and "no clear source" in out


def test_several_links_and_a_quotation_found_nowhere_is_still_unverified():
    text = f'Both [{LIST}] and [{PYTHON}] were read. One says "Python cures colds".'
    assert f'"Python cures colds" {UNVERIFIED_QUOTE}' in finalize_answer(text, live_log(*TWO_PAGES))


def test_a_link_right_after_the_quotation_settles_the_source_even_with_several_links():
    ok = f'[{LIST}] lists software, and "{GENUINE}" [{PYTHON}].'
    assert body_of(finalize_answer(ok, live_log(*TWO_PAGES))) == ok
    wrong = f'[{PYTHON}] is the main article, and "{GENUINE}" [{LIST}].'
    assert f'"{GENUINE}" {WRONG_PAGE_QUOTE}' in finalize_answer(wrong, live_log(*TWO_PAGES))


@pytest.mark.parametrize("gap", [" [{u}]", ", [{u}]", " ([{u}])", " [Python]({u})", " ({u})"])
def test_link_forms_that_count_as_directly_after_the_quotation(gap):
    text = f'[{LIST}] lists software, and "{GENUINE}"' + gap.format(u=PYTHON) + "."
    assert UNCHECKED_QUOTE not in finalize_answer(text, live_log(*TWO_PAGES))


def test_a_quotation_cited_to_an_unfetched_page_is_never_verified_by_another_page():
    log = live_log(*TWO_PAGES)  # JULIA is a search result (allowed URL) but was not fetched
    out = finalize_answer(f'"{GENUINE}" [{JULIA}].', log)
    assert f'"{GENUINE}" {WRONG_PAGE_QUOTE}' in out
    invented = "https://invented.example/python"
    out = finalize_answer(f'"{GENUINE}" [{invented}].', log)
    assert f'"{GENUINE}" {WRONG_PAGE_QUOTE}' in out and UNVERIFIED in out  # and the link itself is flagged


def test_a_quotation_whose_fetched_source_is_known_is_verified():
    for text in (f'"{GENUINE}" [{PYTHON}].', f'"{GENUINE}" [Python]({PYTHON}).',
                 f'The article [{PYTHON}] opens: "{GENUINE}".'):  # the only link in the paragraph
        assert body_of(finalize_answer(text, live_log(*TWO_PAGES))) == text


def test_a_phrase_quoted_from_the_users_request_is_not_flagged():
    log = live_log()
    log.request = 'Research "two common uses" of Python and cite the page.'
    text = f'You asked for "two common uses". Instagram\'s backend is written in Python [{LIST}].'
    assert body_of(finalize_answer(text, log)) == text


def test_a_phrase_from_the_users_note_or_memory_is_not_flagged():
    log = live_log()
    log.user_texts += ["Buy oat milk and call the dentist.", "- #1 [personal] My bike colour is red"]
    text = (f'Your note says "buy oat milk", and your memory says "my bike colour is red". '
            f'The page notes that Instagram\'s backend is written in Python [{LIST}].')
    assert body_of(finalize_answer(text, log)) == text


def test_the_users_words_presented_as_a_pages_words_are_still_checked():
    log = live_log()
    log.request = 'Research whether "Python cures colds".'
    out = finalize_answer(f'The page says "Python cures colds" [{LIST}].', log)  # cited right after: a web claim
    assert f'"Python cures colds" {UNVERIFIED_QUOTE}' in out


def test_the_phase_f_fabricated_quotation_is_still_flagged_with_user_text_present():
    log = live_log()
    log.request = ("Research: Python programming language: explain its two common uses using web search and at "
                   "least one fetched source.")
    out = finalize_answer(LIVE_ANSWER, log)
    assert f'"{FABRICATED}" {UNVERIFIED_QUOTE}' in out
    assert '"Instagram\'s backend is written in Python" and' in out and UNVERIFIED not in out


def test_notes_and_memories_read_by_tools_are_recorded_as_user_text(tmp_path):
    from personal_agent.memory import BackupStore
    from personal_agent.memory_service import MemoryService
    from personal_agent.notes import NoteStore
    from personal_agent.todos import TodoStore
    from personal_agent.tools import build_tools

    notes = NoteStore(tmp_path / "notes")
    notes.create("Shopping", "Buy oat milk")
    service = MemoryService(BackupStore(tmp_path / "m.db"), None, tmp_path / "b", disabled_reason="off")
    service.remember("My bike colour is red", "personal")
    log = RequestLog()
    tools = {t.name: t for t in build_tools(TodoStore(tmp_path / "t.db"), notes, facts=service, research_log=log)}
    tools["read_note"].run(name="Shopping")
    tools["list_memories"].run()
    tools["search_memory"].run(query="bike colour")
    assert "Buy oat milk" in log.user_texts[0] and log.user_texts.count("My bike colour is red") == 2
    service.close()


def test_the_main_assistant_passes_the_users_saved_facts_to_the_check(tmp_path, monkeypatch):
    import personal_agent.chat as chat
    from memfakes import FakeIndex
    from test_research import make_session
    from personal_agent.config import DEFAULT_CONFIG_PATH, WebSettings, load_settings
    import dataclasses

    settings = dataclasses.replace(load_settings(DEFAULT_CONFIG_PATH, env={}),
                                   web=WebSettings(contact="tester@example.com", min_seconds_between_requests=0))
    local = settings.providers["ollama-local"]
    session, _ = make_session()
    seen = {}

    class QuotingAssistant:
        def __init__(self, provider, tools_factory):
            self.tools_factory = tools_factory

        def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
            tools = {t.name: t for t in self.tools_factory(request)}
            tools["fetch_webpage"].run(url="https://en.wikipedia.org/wiki/CrewAI")  # web text was retrieved
            seen["memory"] = memory_context
            return 'You saved "my dentist appointment is on Monday".'

    monkeypatch.setattr(chat, "ollama_models", lambda *_: [local.model])
    index = FakeIndex()
    lines = iter(["Remember that my dentist appointment is on Monday", "Plan my week around the dentist", "exit"])
    out = []
    chat.run_chat(settings, local, read=lambda _p: next(lines), write=out.append,
                  assistant_factory=QuotingAssistant, workspace=tmp_path, index_factory=lambda *a: index,
                  research_factory=lambda _s: session)
    assert "dentist appointment is on Monday" in seen["memory"]
    answer = next(line for line in out if line.startswith('agent> You saved'))
    assert UNVERIFIED_QUOTE not in answer
