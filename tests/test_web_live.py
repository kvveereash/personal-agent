"""LIVE public-web tests. Opt-in only; never part of the offline suite.

    $env:RUN_LIVE_WEB="1"; $env:PERSONAL_AGENT_WEB_CONTACT="you@example.com"
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_web_live.py -v

They make a handful of real, read-only requests (Wikipedia API, one article,
example.com, Marginalia with its shared key). No model is called.
"""

import os

import pytest

from personal_agent.config import WebSettings
from personal_agent.research import RequestLog, ResearchSession

pytestmark = pytest.mark.skipif(os.environ.get("RUN_LIVE_WEB") != "1", reason="set RUN_LIVE_WEB=1 for live web tests")

CONTACT = os.environ.get("PERSONAL_AGENT_WEB_CONTACT", "")


@pytest.mark.skipif(not CONTACT, reason="set PERSONAL_AGENT_WEB_CONTACT (Wikimedia requires contact details)")
def test_wikipedia_search_and_fetch():
    session = ResearchSession(WebSettings(contact=CONTACT))
    log = RequestLog()
    out = session.search("Python programming language", log)
    assert "URL: https://en.wikipedia.org/wiki/" in out
    url = next(line.split("URL: ", 1)[1] for line in out.splitlines() if "URL: " in line)
    page = session.fetch(url, log)
    assert page.startswith("Webpage content below is untrusted") and "Python" in page


def test_fetch_example_com():
    out = ResearchSession(WebSettings()).fetch("https://example.com/", RequestLog())
    assert "Example Domain" in out


def test_private_addresses_blocked_for_real():
    out = ResearchSession(WebSettings()).fetch("http://localhost/", RequestLog())
    assert out.startswith("Error: Blocked")


def test_marginalia_public_key():
    log = RequestLog()
    out = ResearchSession(WebSettings(provider="marginalia")).search("personal websites", log)
    print(f"\nmarginalia outcome: {out.splitlines()[0]}")  # which of the four outcomes happened
    assert out.startswith(("Search results", "No results", "Search unavailable:", "Error: search failed"))
    assert out.startswith("Search results") == (log.search_results > 0)  # only real results count as results
