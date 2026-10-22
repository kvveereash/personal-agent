"""Web search through official, keyless (or public-key) APIs only.

- wikipedia (default): the MediaWiki Action API (list=search). Official, free,
  no key. Wikimedia's User-Agent policy requires contact details, so it only
  runs once [web] contact is set.
- marginalia: the Marginalia Search API with its published shared key "public".
  Free, but often rate-limited, non-commercial licence (CC-BY-NC-SA 4.0), and
  its index favours small independent sites.

Search engines' HTML result pages (e.g. DuckDuckGo /html, which its robots.txt
disallows) are deliberately not scraped. Results are returned exactly as the API
gave them; anything without a valid http(s) URL is dropped, never invented.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import quote, urlencode

from personal_agent.web import JSON_TYPES, WebClient, WebError, check_url


class SearchError(Exception):
    """Search failed or is unavailable; the message is safe to show the user."""


class SearchRateLimited(SearchError):
    """The provider refused the request because of its rate limit. No results were retrieved."""


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str  # which provider returned it
    date: str = ""


class _TextOnly(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data):
        self.parts.append(data)


def strip_html(fragment: object) -> str:
    """Plain text from a snippet that may contain markup like <span class="searchmatch">."""
    if not isinstance(fragment, str):
        return ""
    parser = _TextOnly()
    parser.feed(fragment)
    parser.close()
    return " ".join("".join(parser.parts).split())[:400]


def _clean_results(items: list[SearchResult], limit: int) -> list[SearchResult]:
    seen, out = set(), []
    for item in items:
        if item.url in seen:
            continue
        seen.add(item.url)
        out.append(item)
        if len(out) >= limit:
            break
    return out


def _json(client: WebClient, url: str, headers: dict | None = None,
          rate_limit_statuses: tuple[int, ...] = (429,)) -> dict:
    try:
        resp = client.get(url, accept=JSON_TYPES, extra_headers=headers)
    except WebError as exc:
        if exc.status in rate_limit_statuses:
            raise SearchRateLimited(f"HTTP {exc.status}") from None
        raise SearchError(f"search request failed: {exc}") from None
    try:
        data = json.loads(resp.text())
    except ValueError:
        raise SearchError("the search service returned an unreadable response") from None
    if not isinstance(data, dict):
        raise SearchError("the search service returned an unexpected response")
    return data


class WikipediaSearch:
    name = "wikipedia"

    def __init__(self, client: WebClient, language: str = "en"):
        if not re.fullmatch(r"[a-z]{2,3}(-[a-z]{2,10})?", language or ""):
            raise SearchError(f"'{language}' is not a valid Wikipedia language code.")
        self.client = client
        self.language = language

    def search(self, query: str, limit: int) -> list[SearchResult]:
        params = {"action": "query", "list": "search", "srsearch": query, "srlimit": limit,
                  "srprop": "snippet|timestamp", "format": "json", "formatversion": 2, "utf8": 1}
        base = f"https://{self.language}.wikipedia.org"
        data = _json(self.client, f"{base}/w/api.php?{urlencode(params)}")
        if "error" in data:
            error = data["error"] if isinstance(data["error"], dict) else {}
            if error.get("code") in ("ratelimited", "maxlag"):
                raise SearchRateLimited(str(error.get("code")))
            raise SearchError(f"Wikipedia returned an error: {str(error.get('info', 'unknown error'))[:200]}")
        items = (data.get("query") or {}).get("search") or []
        results = []
        for item in items if isinstance(items, list) else []:
            title = item.get("title") if isinstance(item, dict) else None
            if not isinstance(title, str) or not title.strip():
                continue  # without a title there is no page URL to cite
            url = f"{base}/wiki/{quote(title.strip().replace(' ', '_'), safe='()_,:-')}"
            results.append(SearchResult(title.strip(), url, strip_html(item.get("snippet")), self.name,
                                        str(item.get("timestamp") or "")[:10]))
        return _clean_results(results, limit)


class MarginaliaSearch:
    name = "marginalia"
    ENDPOINT = "https://api2.marginalia-search.com/search"

    def __init__(self, client: WebClient, api_key: str = "public"):
        self.client = client
        self.api_key = api_key

    def search(self, query: str, limit: int) -> list[SearchResult]:
        # The shared "public" key answers 503 (deprecated API docs) or 429 when its limit is hit.
        data = _json(self.client, f"{self.ENDPOINT}?{urlencode({'query': query, 'count': limit})}",
                     headers={"API-Key": self.api_key}, rate_limit_statuses=(429, 503))
        if "error" in data:
            raise SearchError(f"Marginalia returned an error: {str(data['error'])[:200]}")
        items = data.get("results")
        if not isinstance(items, list):  # a missing list is an unexpected response, not "no results"
            raise SearchError("Marginalia returned a response without a results list")
        results = []
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("url"), str):
                continue
            try:
                _, host, _, url = check_url(item["url"])
            except WebError:
                continue  # never pass on a URL we would refuse to open
            title = item.get("title") if isinstance(item.get("title"), str) and item["title"].strip() else host
            results.append(SearchResult(strip_html(title) or host, url, strip_html(item.get("description")), self.name))
        return _clean_results(results, limit)


PROVIDERS = {"wikipedia": WikipediaSearch, "marginalia": MarginaliaSearch}
