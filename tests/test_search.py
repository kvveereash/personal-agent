"""Search providers parse real-shaped API responses, keep sources exact, and never invent.
Simulated API responses via FakeWeb; no network."""

from urllib.parse import parse_qs, urlsplit

import pytest
from webfakes import FakeWeb, json_response

from personal_agent.search import MarginaliaSearch, SearchError, WikipediaSearch, strip_html
from personal_agent.web import RawResponse

WIKI_API = "https://en.wikipedia.org/w/api.php"


def wiki_route(web, data, status=200):
    """Serve `data` for whatever Wikipedia API query is made (the query string varies)."""
    def transport(scheme, host, port, ip, target, headers, timeout):
        web.requests.append({"url": f"{scheme}://{host}{target}", "headers": headers})
        status_, hdrs, body = json_response(data, status)
        stream = [body.encode()]
        return RawResponse(status_, hdrs, lambda n: stream.pop() if stream else b"")
    return transport


def wiki(data, status=200):
    web = FakeWeb()
    client = web.client()
    client._transport = wiki_route(web, data, status)
    return WikipediaSearch(client), web


def test_wikipedia_results_are_parsed_exactly():
    data = {"query": {"search": [
        {"title": "CrewAI", "snippet": 'Open-source <span class="searchmatch">agent</span> framework &amp; more',
         "timestamp": "2026-10-01T12:00:00Z"},
        {"title": "Large language model", "snippet": "A <b>model</b>"},
    ]}}
    provider, web = wiki(data)
    results = provider.search("crewai agents", 5)
    assert [(r.title, r.url, r.snippet, r.date) for r in results] == [
        ("CrewAI", "https://en.wikipedia.org/wiki/CrewAI", "Open-source agent framework & more", "2026-10-01"),
        ("Large language model", "https://en.wikipedia.org/wiki/Large_language_model", "A model", ""),
    ]
    query = parse_qs(urlsplit(web.requests[0]["url"]).query)
    assert query["action"] == ["query"] and query["list"] == ["search"] and query["srlimit"] == ["5"]
    assert query["srsearch"] == ["crewai agents"] and query["format"] == ["json"]


def test_wikipedia_missing_titles_and_snippets():
    data = {"query": {"search": [{"snippet": "no title"}, {"title": ""}, {"title": "Kept"}, "garbage", {"title": 5}]}}
    provider, _ = wiki(data)
    results = provider.search("x", 5)
    assert [(r.title, r.snippet) for r in results] == [("Kept", "")]


def test_wikipedia_special_characters_in_titles():
    provider, _ = wiki({"query": {"search": [{"title": "C++ (programming language)"}, {"title": "Café Society"}]}})
    urls = [r.url for r in provider.search("x", 5)]
    assert urls == ["https://en.wikipedia.org/wiki/C%2B%2B_(programming_language)",
                    "https://en.wikipedia.org/wiki/Caf%C3%A9_Society"]


@pytest.mark.parametrize("data", [{"query": {"search": []}}, {"query": {}}, {}, {"batchcomplete": True}])
def test_wikipedia_empty_results(data):
    provider, _ = wiki(data)
    assert provider.search("zzzz", 5) == []


def test_wikipedia_errors_never_become_results():
    provider, _ = wiki({"error": {"code": "badquery", "info": "Bad query"}})
    with pytest.raises(SearchError, match="Bad query"):
        provider.search("x", 5)
    provider, _ = wiki({"x": 1}, status=503)
    with pytest.raises(SearchError, match="HTTP 503"):
        provider.search("x", 5)


def test_wikipedia_unreadable_json():
    web = FakeWeb({})
    client = web.client()
    body = [b"<html>not json</html>"]
    client._transport = lambda *a: RawResponse(200, {"content-type": "application/json"}, lambda n: body.pop() if body else b"")
    with pytest.raises(SearchError, match="unreadable"):
        WikipediaSearch(client).search("x", 5)


@pytest.mark.parametrize("lang", ["", "EN", "en.evil.com", "../x", "e"])
def test_wikipedia_language_is_validated(lang):
    with pytest.raises(SearchError):
        WikipediaSearch(FakeWeb().client(), lang)


def marginalia(data, status=200):
    web = FakeWeb()
    route = f"https://api2.marginalia-search.com/search?query=small+web&count=3"
    web.routes[route] = json_response(data, status)
    return MarginaliaSearch(web.client()), web


def test_marginalia_results_and_public_key():
    provider, web = marginalia({"query": "small web", "license": "CC-BY-NC-SA 4.0", "results": [
        {"url": "https://blog.example.net/post", "title": "A <i>post</i>", "description": "About &quot;small&quot; web"},
        {"url": "https://other.example.net/", "title": "", "description": None},
    ]})
    results = provider.search("small web", 3)
    assert [(r.title, r.url, r.snippet) for r in results] == [
        ("A post", "https://blog.example.net/post", 'About "small" web'),
        ("other.example.net", "https://other.example.net/", ""),  # missing title -> the site's name
    ]
    assert web.requests[0]["headers"]["API-Key"] == "public"


@pytest.mark.parametrize("bad", [{"title": "no url"}, {"url": "javascript:alert(1)", "title": "x"},
                                 {"url": "ftp://files.example/x"}, {"url": 42}, "junk"])
def test_marginalia_drops_results_without_a_safe_url(bad):
    provider, _ = marginalia({"results": [bad, {"url": "https://ok.example/", "title": "OK"}]})
    assert [r.url for r in provider.search("small web", 3)] == ["https://ok.example/"]


def test_marginalia_rate_limit():
    provider, _ = marginalia({}, status=503)
    with pytest.raises(SearchError, match="HTTP 503"):
        provider.search("small web", 3)


def test_duplicate_urls_are_removed():
    provider, _ = marginalia({"results": [{"url": "https://a.example/", "title": "A"},
                                          {"url": "https://a.example/", "title": "A again"}]})
    assert len(provider.search("small web", 3)) == 1


def test_strip_html():
    assert strip_html('<span class="x">a</span> &amp; <script>b</script>') == "a & b"
    assert strip_html(None) == "" and strip_html(5) == ""
