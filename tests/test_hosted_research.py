"""Hosted research sized for Groq's shared 8,000 tokens per minute (2026-11-02 staging: three research calls sent
6,785 input tokens in 22 s and the fourth was refused with 429). The hosted app shows three search results, reads
one page, keeps a short extract and says when its answer rests on less than the search found; the private app is
unchanged. Offline: fake web (webfakes.py), a scripted fake model, and every visitor folder in pytest's tmp."""
import dataclasses
import inspect
import json

import httpx
import litellm
import pytest
from test_demo import DEMO_KEY, env, groq_reply  # noqa: F401  (env is a fixture)
from test_hosted_parity import make_limits
from test_research_route import FakeLLM
from webfakes import FakeWeb, html, json_response

from personal_agent import diagnostics
from personal_agent.agent import RESEARCH_MAX_ITER, Assistant
from personal_agent.chat import ChatSession
from personal_agent.config import ProviderConfig, WebSettings
from personal_agent.demo.config import (
    HOSTED_EVIDENCE_CHARS,
    HOSTED_PAGE_READS,
    HOSTED_RESEARCH_MAX_ITER,
    HOSTED_SEARCH_RESULTS,
    HOSTED_SEARCHES,
    WEB_CONTACT_ENV,
    demo_settings,
)
from personal_agent.demo.sandbox import new_sandbox
from personal_agent.demo.session import DemoChatSession
from personal_agent.research import UNVERIFIED, RequestLog, ResearchSession, coverage_note, user_agent
from personal_agent.web import Page

QUERY = "tea history"
SEARCH = ("https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=tea+history&srlimit=3"
          "&srprop=snippet%7Ctimestamp&format=json&formatversion=2&utf8=1")
PAGES = ["https://en.wikipedia.org/wiki/History_of_tea", "https://en.wikipedia.org/wiki/Tea",
         "https://en.wikipedia.org/wiki/Tea_culture"]
ROBOTS = ("https://en.wikipedia.org/robots.txt", (200, {"content-type": "text/plain"}, "User-agent: *\nDisallow: /w/\n"))
LONG_PAGE = "".join(f"<p>Paragraph {i}: tea history in China and the tea trade with Europe, century {i}.</p>"
                    for i in range(400))  # about 30,000 characters of text


def results(*titles):
    return json_response({"query": {"search": [{"title": t, "snippet": f"{t} <b>snippet</b>",
                                                "timestamp": "2026-09-01T00:00:00Z"} for t in titles]}})


def hosted_research(routes):
    """A research session with the hosted app's own web settings (and the fake web)."""
    web_settings = dataclasses.replace(demo_settings({WEB_CONTACT_ENV: "demo@example.org"}).web,
                                       min_seconds_between_requests=0)
    web = FakeWeb(dict([ROBOTS, *routes.items()]))
    return ResearchSession(web_settings, client=web.client(user_agent=user_agent(web_settings.contact))), web


def session(env, research):
    box = new_sandbox(env["root"])
    s = DemoChatSession(box, lambda q: False, lambda _t: None, *make_limits(env),
                        research_factory=lambda _web: research)
    s.keep_warm = lambda provider: False
    return s


def script(*steps):
    """The fake model's replies: ("search", query), ("read", url) or ("answer", text)."""
    out = []
    for kind, value in steps:
        if kind == "search":
            out.append(f'Thought: search.\nAction: search_web\nAction Input: {{"query": "{value}"}}')
        elif kind == "read":
            out.append(f'Thought: read.\nAction: fetch_webpage\nAction Input: {{"url": "{value}"}}')
        else:
            out.append(f"Thought: done.\nFinal Answer: {value}")
    return out


def fetched(web):
    return [r["url"] for r in web.requests if r["url"] in PAGES]


# --- the settings: smaller on the hosted app only ---

def test_hosted_research_is_three_results_one_search_one_page_and_a_short_extract():
    web = demo_settings({WEB_CONTACT_ENV: "demo@example.org"}).web
    assert (web.max_results, web.research_results) == (HOSTED_SEARCH_RESULTS, HOSTED_SEARCH_RESULTS) == (3, 3)
    assert web.max_searches_per_request == HOSTED_SEARCHES == 1
    assert web.max_fetches_per_request == web.local_research_fetches == HOSTED_PAGE_READS == 1
    assert web.max_text_chars == HOSTED_EVIDENCE_CHARS == 2000
    assert HOSTED_RESEARCH_MAX_ITER == 4 < RESEARCH_MAX_ITER


def test_the_private_app_keeps_its_research_settings_and_answers(tmp_path):
    defaults = WebSettings()
    assert (defaults.max_results, defaults.research_results, defaults.max_searches_per_request,
            defaults.max_fetches_per_request, defaults.max_text_chars) == (5, 3, 2, 3, 3000)
    provider = ProviderConfig(name="local", kind="ollama", model="qwen3.5:2b", hosting="local", cost="free",
                              base_url="http://localhost:11434", timeout_s=120.0, max_retries=0)
    assert Assistant(provider).research_max_iter == RESEARCH_MAX_ITER
    assert "self.coverage_notes = False" in inspect.getsource(ChatSession.__init__)  # answers unchanged


def test_the_hosted_session_uses_fewer_agent_steps_and_reports_coverage(env):
    research, _ = hosted_research({})
    s = session(env, research)
    assert s.assistant.research_max_iter == HOSTED_RESEARCH_MAX_ITER and s.coverage_notes is True
    s.close()


# --- research with one page ---

def test_research_reads_one_page_and_says_what_it_did_not_read(env):
    research, web = hosted_research({SEARCH: results("History of tea", "Tea", "Tea culture"),
                                     PAGES[0]: html("<p>Tea drinking began in China.</p>"),
                                     PAGES[1]: html("<p>Tea is a drink.</p>")})
    s = session(env, research)
    s.assistant.llm = FakeLLM(script(("search", QUERY), ("read", PAGES[0]), ("read", PAGES[1]),
                                     ("answer", f"Tea drinking began in China ({PAGES[0]}).")))
    reply = s.reply("Research the history of tea.").text
    assert fetched(web) == [PAGES[0]]  # the second read was refused by the tool's limit, nothing was requested
    assert f"Sources checked:\n- Test page: {PAGES[0]}" in reply
    assert "Research coverage is limited: this answer rests on one page; 2 other search results were not read." in reply
    assert [p.url for p in s._sources] == [PAGES[0]]  # one source card, for the page read
    s.close()


def test_research_by_code_reads_at_most_one_page(env):
    research, web = hosted_research({SEARCH: results("History of tea", "Tea"),
                                     PAGES[0]: (500, {"content-type": "text/html"}, "server error"),
                                     PAGES[1]: html("<p>Tea is a drink.</p>")})
    s = session(env, research)
    from personal_agent.research_save import ResearchTask
    reply = s._researched("find articles about tea history", ResearchTask(QUERY, None))
    assert fetched(web) == [PAGES[0]]  # the first page failed; the hosted app does not try a second one
    assert "could not read any of the pages" in reply and s._sources == []
    assert len(env["sent"]) == 0  # no page, so the model writes nothing
    s.close()


def test_the_extract_of_a_long_page_is_bounded_and_marked_as_selected(env):
    research, web = hosted_research({SEARCH: results("History of tea"), PAGES[0]: html(LONG_PAGE)})
    s = session(env, research)
    s.assistant.llm = FakeLLM(script(("search", QUERY), ("read", PAGES[0]),
                                     ("answer", f"Tea was traded with Europe ({PAGES[0]}).")))
    reply = s.reply("Research the history of tea.").text
    [page] = s._sources
    assert len(page.text) <= HOSTED_EVIDENCE_CHARS and page.truncated
    tool_output = s.assistant.llm.prompts[-1]
    block = tool_output.split("<<<WEBPAGE", 1)[1].split("WEBPAGE>>>", 1)[0]
    assert len(block) <= HOSTED_EVIDENCE_CHARS + 100  # the page text plus the "(selected passages)" label
    assert "rests on one page (selected passages, not the whole page)" in reply
    s.close()


def test_the_last_research_prompt_stays_well_under_the_per_minute_budget(env):
    """Every result and page read is sent again on each call: the biggest prompt is the last one. About 4 characters
    per token: 2,400 tokens leaves room for the output allowance and another visitor in the same minute."""
    research, _ = hosted_research({SEARCH: results("History of tea", "Tea", "Tea culture"), PAGES[0]: html(LONG_PAGE)})
    s = session(env, research)
    s.assistant.llm = FakeLLM(script(("search", QUERY), ("read", PAGES[0]), ("answer", f"Tea ({PAGES[0]}).")))
    s.reply("Research the history of tea.")
    prompts = s.assistant.llm.prompts
    assert len(prompts) == 3 and max(len(p) for p in prompts) < 2_400 * 4
    s.close()


# --- missing results and failed reads: no invented sources, no source cards ---

def test_no_search_results_gives_no_sources_and_no_coverage_note(env):
    research, web = hosted_research({SEARCH: results()})
    s = session(env, research)
    s.assistant.llm = FakeLLM(script(("search", QUERY), ("answer", "I found nothing about that.")))
    reply = s.reply("Research the history of tea.").text
    assert "Sources checked: none (no search results were retrieved)." in reply
    assert "Research coverage" not in reply and s._sources == [] and fetched(web) == []
    s.close()


def test_a_failed_page_read_gives_no_source_card_and_marks_an_invented_link(env):
    research, web = hosted_research({SEARCH: results("History of tea", "Tea"),
                                     PAGES[0]: (500, {"content-type": "text/html"}, "server error")})
    s = session(env, research)
    s.assistant.llm = FakeLLM(script(("search", QUERY), ("read", PAGES[0]),
                                     ("answer", "Tea began in China (https://invented.example/tea).")))
    reply = s.reply("Research the history of tea.").text
    assert fetched(web) == [PAGES[0]] and s._sources == []
    assert "Sources checked: none (only search results were seen; no page was read)." in reply
    assert f"https://invented.example/tea {UNVERIFIED}" in reply
    assert "Research coverage" not in reply
    s.close()


# --- source cards ---

def test_the_source_card_is_the_page_read_with_its_title_and_address(env):
    research, _ = hosted_research({SEARCH: results("History of tea", "Tea"),
                                   PAGES[0]: html("<p>Tea drinking began in China.</p>",
                                                  f'<link rel="canonical" href="{PAGES[0]}">')})
    s = session(env, research)
    s.assistant.llm = FakeLLM(script(("search", QUERY), ("read", PAGES[0]),
                                     ("answer", f'"Tea drinking began in China" ({PAGES[0]}).')))
    reply = s.reply("Research the history of tea.").text
    [card] = s._sources
    assert (card.url, card.title, card.canonical_url) == (PAGES[0], "Test page", PAGES[0])
    assert "Tea drinking began in China" in card.text
    assert f"({PAGES[0]})" in reply and UNVERIFIED not in reply and "[unverified quote]" not in reply
    s.close()


def test_coverage_note_counts_only_and_is_empty_when_nothing_is_missing():
    full = Page(url=PAGES[0], text="Tea.", truncated=False, title="History of tea")
    log = RequestLog(pages=[full], search_snippets=[(PAGES[0], "History of tea\nsnippet")])
    assert coverage_note(log) == "" and coverage_note(None) == "" and coverage_note(RequestLog()) == ""
    log.search_snippets.append((PAGES[1], "Tea\nsnippet"))
    note = coverage_note(log)
    assert note == ("Research coverage is limited: this answer rests on one page; 1 other search result was not read. "
                    "Points the page does not cover are not answered here.")
    assert "Tea." not in note and PAGES[1] not in note  # counts, never page text or addresses


# --- a 429 during research: reported, not retried, and recorded ---

def tool_call(name, arguments):
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)}}]}}],
        usage={"prompt_tokens": 506, "completion_tokens": 6, "total_tokens": 512})


def groq_429(message):
    response = httpx.Response(429, headers={"retry-after": "21", "x-ratelimit-remaining-tokens": "0",
                                            "set-cookie": "session=abc"},
                              request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    return litellm.RateLimitError(message=message, llm_provider="groq", model="qwen/qwen3.8-27b", response=response)


TPM_TEXT = ('GroqException - {"error":{"message":"Rate limit reached for model `qwen/qwen3.8-27b` in organization '
            '`org_01SECRETORG` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 6785, '
            'Requested 3927. Please try again in 20.1s.","type":"tokens","code":"rate_limit_exceeded"}}')


def test_a_rate_limit_mid_research_is_reported_once_not_retried_and_recorded(env):
    recorder = diagnostics.enable(diagnostics.Diagnostics(emit=None))
    research, web = hosted_research({SEARCH: results("History of tea", "Tea")})
    s = session(env, research)
    env["replies"].extend([tool_call("search_web", {"query": QUERY}), groq_429(TPM_TEXT)])
    reply = s.reply("Research the history of tea.")
    assert reply.kind == "error" and "rate limit" in reply.text and len(env["sent"]) == 2  # no retry
    first, refused = [r for r in recorder.recent() if r.kind == "agent"]  # this visitor's research steps
    assert (first.status, first.prompt_tokens, first.completion_tokens, first.tools) == (200, 506, 6, 2)
    assert (refused.status, refused.outcome, refused.limit_type) == (429, "RateLimitError", "TPM")
    assert (refused.limit, refused.used, refused.requested, refused.retry_after_s) == (8000, 6785, 3927, 21.0)
    assert refused.headers == {"retry-after": "21", "x-ratelimit-remaining-tokens": "0"}
    line = refused.line()
    for private in (DEMO_KEY, "org_01SECRETORG", "history of tea", "session=abc", "Rate limit reached"):
        assert private not in line
    s.close()
