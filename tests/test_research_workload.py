"""Phase E: a smaller research workload for the local model. Fewer search results and (on a local
model) fewer page reads stay in the prompt, and answers are capped at 250 tokens. Offline only."""

import dataclasses

import pytest
from test_acceptance import ARTICLE, SETTINGS as ACCEPTANCE_SETTINGS, Chat, act, final, results, search_url
from test_evidence_selection import long_article
from test_research import make_session

import personal_agent.chat as chat
from personal_agent.agent import RESEARCH_MAX_OUTPUT_TOKENS
from personal_agent.config import DEFAULT_CONFIG_PATH, ConfigError, WebSettings, load_settings
from personal_agent.research import RequestLog
from personal_agent.tools import build_research_tools, build_tools

SETTINGS = dataclasses.replace(load_settings(DEFAULT_CONFIG_PATH, env={}),
                               web=WebSettings(contact="tester@example.com", min_seconds_between_requests=0))
LOCAL, GROQ = SETTINGS.providers["ollama-local"], SETTINGS.providers["groq"]
SECOND = "https://en.wikipedia.org/wiki/List_of_Python_software"


# --- configuration ---

def test_defaults_in_the_real_config():
    web = load_settings(DEFAULT_CONFIG_PATH, env={}).web
    assert (web.research_results, web.local_research_fetches) == (3, 1)
    assert (web.max_results, web.max_fetches_per_request) == (5, 3)  # the main assistant's limits are unchanged
    assert RESEARCH_MAX_OUTPUT_TOKENS == 250


@pytest.mark.parametrize("line", ["local_research_fetches = 0", "local_research_fetches = 3",
                                  "research_results = 0", "research_results = 11", 'research_results = "3"'])
def test_out_of_range_values_are_rejected(tmp_path, line):
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    key = line.split("=")[0].strip()
    kept = [l for l in text.splitlines() if l.split("=")[0].strip() != key]
    path = tmp_path / "providers.toml"
    path.write_text("\n".join(kept).replace("[web]", f"[web]\n{line}", 1), encoding="utf-8")
    with pytest.raises(ConfigError, match=rf"\[web\] {key} must be a number from"):
        load_settings(path, env={})


def test_two_page_reads_are_allowed(tmp_path):
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace("local_research_fetches = 1",
                                                                   "local_research_fetches = 2")
    path = tmp_path / "providers.toml"
    path.write_text(text, encoding="utf-8")
    assert load_settings(path, env={}).web.local_research_fetches == 2


# --- which limits each route gets ---

class CapturingAssistant:
    seen: list = []

    def __init__(self, provider, tools_factory):
        self.tools_factory = tools_factory

    def research(self, request, tools):
        CapturingAssistant.seen.append({t.name: t for t in tools})
        return "ok"

    def ask(self, request, **context):
        CapturingAssistant.seen.append({t.name: t for t in self.tools_factory(request)})
        return "ok"


def limits_for(provider, request, monkeypatch, tmp_path):
    CapturingAssistant.seen = []
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    monkeypatch.setenv("GROQ_API_KEY", "gsk_FAKE_FOR_PREFLIGHT_ONLY")  # never used: the assistant is a fake
    session, _ = make_session()
    lines = iter([request, "exit"])
    chat.run_chat(SETTINGS, provider, read=lambda _p: next(lines), write=lambda _s: None,
                  assistant_factory=CapturingAssistant, workspace=tmp_path, index_factory=lambda *a: None,
                  research_factory=lambda _s: session)
    tools = CapturingAssistant.seen[-1]
    return tools["fetch_webpage"].max_usage_count, tools["search_web"].max_results


def test_local_research_reads_one_page_and_sees_three_results(monkeypatch, tmp_path):
    assert limits_for(LOCAL, "Research what Python is used for", monkeypatch, tmp_path) == (1, 3)


def test_remote_research_keeps_its_page_reads_but_sees_three_results(monkeypatch, tmp_path):
    assert limits_for(GROQ, "Research what Python is used for", monkeypatch, tmp_path) == (3, 3)


def test_the_main_assistant_keeps_its_limits(monkeypatch, tmp_path):
    assert limits_for(LOCAL, "Plan my afternoon", monkeypatch, tmp_path) == (3, None)  # None: max_results (5)


def test_route_limits_can_only_lower_the_configured_ones():
    session, _ = make_session()
    search, fetch = build_research_tools(session, RequestLog(), max_fetches=5, max_results=9)
    assert fetch.max_usage_count == SETTINGS.web.max_fetches_per_request  # 3, not 5
    assert search.max_results == 9  # and ResearchSession.search caps it at max_results:
    seen = []
    session.provider.search = lambda query, limit: seen.append(limit) or []
    session.search("python uses", RequestLog(), max_results=9)
    session.search("python uses", RequestLog(), max_results=2)
    assert seen == [SETTINGS.web.max_results, 2]


# --- end to end: the real chat, crew and tools; scripted model; fake web ---

@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])
    return Chat(tmp_path / "workspace")


def test_a_second_page_read_is_refused_on_a_local_model(env):
    env.web.routes.update({search_url("Python uses"): results(("Python", ARTICLE), ("List", SECOND), ("Other", ARTICLE)),
                           ARTICLE: long_article(), SECOND: long_article()})
    result = env.run(["Research what Python is used for", "exit"],
                     [act("search_web", query="Python uses"), act("fetch_webpage", url=ARTICLE),
                      act("fetch_webpage", url=SECOND),  # the model tries a second page
                      final(f"Python is used for web development [{ARTICLE}].")])
    assert "usage limit" in result.llm.prompts[3]  # the tool refused it
    fetched = [r["url"] for r in env.web.requests if "/wiki/" in r["url"]]
    assert fetched == [ARTICLE]  # only one page was downloaded
    search_output = result.llm.prompts[1]
    assert "[3]" in search_output and "[4]" not in search_output  # three results, not five
    searches = [r["url"] for r in env.web.requests if "/w/api.php" in r["url"]]
    assert len(searches) == 1 and f"&srlimit={ACCEPTANCE_SETTINGS.web.research_results}&" in searches[0]


def test_a_local_research_prompt_stays_small(env):
    env.web.routes.update({search_url("Python uses"): results(*[("Python", ARTICLE)] * 3), ARTICLE: long_article()})
    result = env.run(["Research what Python is used for", "exit"],
                     [act("search_web", query="Python uses"), act("fetch_webpage", url=ARTICLE),
                      final(f"Python is used for web development [{ARTICLE}].")])
    # Measured in the scripted run (text-format prompts): the final call carries one page's evidence
    # (at most max_text_chars) plus three search results.
    final_prompt = result.llm.prompts[-1]
    assert final_prompt.count("<<<WEBPAGE") == 1
    assert len(final_prompt) < len(result.llm.prompts[0]) + SETTINGS.web.max_text_chars + 2_500
