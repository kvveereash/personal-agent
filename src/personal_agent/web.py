"""Read-only fetching of public web pages, defended against SSRF.

Every request goes through WebClient.get():
1. The URL must be http(s), on port 80/443, with no user:password part.
2. The host is resolved ONCE and every address must be public (not loopback,
   private, link-local such as 169.254.169.254, CGNAT, multicast or reserved).
3. The connection is made to that checked address (TLS still verifies the real
   host name), so a DNS answer that changes later cannot redirect us inward.
4. Redirects are followed by hand, each new URL checked again, at most 5.
5. Only text/HTML responses are read, up to a byte limit, with timeouts.
Only GET is ever sent: no forms, logins, cookies or scripts.

Pages are reduced to readable text by a small HTML parser that drops scripts,
styles, navigation and hidden elements (a common place to hide injected text).
Standard library only.
"""

from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

ALLOWED_SCHEMES = {"http": 80, "https": 443}
REDIRECT_CODES = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 5
TEXT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
JSON_TYPES = ("application/json",)
MAX_URL_CHARS = 2048
ROBOTS_MAX_BYTES = 200_000


class WebError(Exception):
    """A request was refused or failed; the message is safe to show the user.
    `status` is the HTTP status when the server answered with an error."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Response:
    url: str  # final URL after redirects
    status: int
    content_type: str
    body: bytes
    charset: str | None = None

    def text(self) -> str:
        return self.body.decode(self.charset or "utf-8", errors="replace")


@dataclass(frozen=True)
class RawResponse:
    """What a transport returns: status, lower-cased headers, and a body reader."""

    status: int
    headers: dict[str, str]
    read: Callable[[int], bytes]  # read(n) -> up to n bytes, b"" at the end


Resolver = Callable[[str, int], list[str]]
Transport = Callable[..., RawResponse]


def _system_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return sorted({info[4][0] for info in infos})


def is_public_address(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


def check_url(url: str) -> tuple[str, str, int, str]:
    """Validate a URL. Returns (scheme, host, port, normalised url) or raises WebError."""
    if not isinstance(url, str) or not url.strip():
        raise WebError("The URL is empty.")
    url = url.strip()
    if len(url) > MAX_URL_CHARS or any(c in url for c in "\r\n\t "):
        raise WebError("That is not a valid URL.")
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise WebError("Only http:// and https:// web pages can be fetched.")
    if parts.username or parts.password or "@" in parts.netloc:
        raise WebError("URLs with a user name or password are not allowed.")
    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise WebError("The URL has no host name.")
    try:
        port = parts.port or ALLOWED_SCHEMES[scheme]
    except ValueError:
        raise WebError("The URL has an invalid port.") from None
    if port not in (80, 443):
        raise WebError("Only the standard web ports (80 and 443) are allowed.")
    try:
        host.encode("idna")
    except UnicodeError:
        raise WebError("The host name is not valid.") from None
    clean = urlunsplit((scheme, parts.netloc.lower(), parts.path or "/", parts.query, ""))
    return scheme, host, port, clean


def _real_transport(scheme: str, host: str, port: int, ip: str, target: str, headers: dict, timeout: float) -> RawResponse:
    """GET over a socket connected to the already-checked IP address."""
    sock = socket.create_connection((ip, port), timeout=timeout)
    try:
        if scheme == "https":
            context = ssl.create_default_context()  # certificate checked against the real host name
            sock = context.wrap_socket(sock, server_hostname=host)
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=context)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.sock = sock  # http.client uses our pinned, validated connection instead of resolving again
        conn.request("GET", target, headers=headers)
        resp = conn.getresponse()
    except Exception:
        sock.close()
        raise

    def read(n: int) -> bytes:
        chunk = resp.read(n)
        if not chunk:
            conn.close()
        return chunk

    return RawResponse(resp.status, {k.lower(): v for k, v in resp.getheaders()}, read)


class WebClient:
    def __init__(
        self,
        user_agent: str,
        *,
        timeout_s: float = 10.0,
        max_bytes: int = 2_000_000,
        min_interval_s: float = 1.0,
        resolver: Resolver | None = None,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.user_agent = user_agent
        self.timeout_s = timeout_s
        self.max_bytes = max_bytes
        self.min_interval_s = min_interval_s
        self._resolve = resolver or _system_resolver
        self._transport = transport or _real_transport
        self._clock, self._sleep = clock, sleep
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser | None] = {}
        self.requests_made = 0

    def _pace(self, host: str) -> None:
        """Be polite: at most one request per host per min_interval_s."""
        last = self._last_request.get(host)
        if last is not None:
            wait = self.min_interval_s - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)
        self._last_request[host] = self._clock()

    def _public_ip(self, host: str, port: int) -> str:
        try:
            ipaddress.ip_address(host)
            addresses = [host]
        except ValueError:
            try:
                addresses = self._resolve(host, port)
            except (OSError, UnicodeError):
                raise WebError(f"Could not find the website '{host}'.") from None
        if not addresses:
            raise WebError(f"Could not find the website '{host}'.")
        if not all(is_public_address(a) for a in addresses):
            raise WebError("Blocked: that address is local, private or otherwise not on the public internet.")
        return addresses[0]

    def check_public(self, url: str) -> tuple[str, str]:
        """Validate the URL and that its host resolves only to public addresses, without
        sending anything. Returns (host, normalised url) or raises WebError("Blocked: ...").
        get() repeats this for every hop; calling it first gives a clear refusal early."""
        _, host, port, url = check_url(url)
        self._public_ip(host, port)
        return host, url

    def get(self, url: str, accept: tuple[str, ...] = TEXT_TYPES, max_bytes: int | None = None,
            extra_headers: dict | None = None) -> Response:
        limit = max_bytes or self.max_bytes
        for _ in range(MAX_REDIRECTS + 1):
            scheme, host, port, url = check_url(url)
            ip = self._public_ip(host, port)
            parts = urlsplit(url)
            target = parts.path + (f"?{parts.query}" if parts.query else "")
            headers = {"User-Agent": self.user_agent, "Accept": ", ".join(accept) + ", */*;q=0.1",
                       "Accept-Encoding": "gzip, identity", "Connection": "close", **(extra_headers or {})}
            self._pace(host)
            self.requests_made += 1
            try:
                raw = self._transport(scheme, host, port, ip, target, headers, self.timeout_s)
            except (TimeoutError, socket.timeout):
                raise WebError(f"{host} did not answer within {self.timeout_s:.0f}s.") from None
            except ssl.SSLError:
                raise WebError(f"Could not make a secure connection to {host}.") from None
            except OSError as exc:
                raise WebError(f"Could not connect to {host} ({type(exc).__name__}).") from None
            if raw.status in REDIRECT_CODES:
                location = raw.headers.get("location")
                if not location:
                    raise WebError("The website sent a redirect without a destination.")
                url = urljoin(url, location)  # checked again at the top of the loop
                continue
            return self._read(url, raw, accept, limit)
        raise WebError(f"Too many redirects (more than {MAX_REDIRECTS}).")

    def _read(self, url: str, raw: RawResponse, accept: tuple[str, ...], limit: int) -> Response:
        if raw.status == 429:
            raise WebError("The website is rate-limiting requests; try again later.", status=429)
        if raw.status >= 400:
            raise WebError(f"The website returned HTTP {raw.status}.", status=raw.status)
        ctype_header = raw.headers.get("content-type", "")
        ctype = ctype_header.split(";", 1)[0].strip().lower()
        if ctype not in accept:
            raise WebError(f"Not a readable page (content type '{ctype or 'unknown'}'); files are never downloaded.")
        declared = raw.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            raise WebError(f"The page is too large ({int(declared):,} bytes, limit {limit:,}).")
        body = bytearray()
        while True:
            chunk = raw.read(65536)
            if not chunk:
                break
            body.extend(chunk)
            if len(body) > limit:
                raise WebError(f"The page is too large (over {limit:,} bytes).")
        data = bytes(body)
        encoding = raw.headers.get("content-encoding", "identity").lower()
        if encoding == "gzip":
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            data = decomp.decompress(data, limit + 1)
            if len(data) > limit or decomp.unconsumed_tail:
                raise WebError(f"The page is too large when decompressed (limit {limit:,} bytes).")
        elif encoding not in ("identity", ""):
            raise WebError(f"Unsupported content encoding '{encoding}'.")
        match = re.search(r"charset=([\w.-]+)", ctype_header, re.IGNORECASE)
        return Response(url, raw.status, ctype, data, match.group(1) if match else None)

    def robots_allows(self, url: str) -> bool:
        """Honour the site's robots.txt for our user agent (fetched once per host)."""
        scheme, host, port, url = check_url(url)
        key = f"{scheme}://{host}:{port}"
        if key not in self._robots:
            try:
                resp = self.get(f"{scheme}://{host}/robots.txt", accept=("text/plain", "text/html"),
                                max_bytes=ROBOTS_MAX_BYTES)
                parser = RobotFileParser()
                parser.parse(resp.text().splitlines())
                self._robots[key] = parser
            except WebError as exc:
                text = str(exc)
                if re.search(r"HTTP 4\d\d", text) or "content type" in text:
                    self._robots[key] = None  # no robots.txt: allowed (standard behaviour)
                else:
                    raise WebError(f"Could not check {host}/robots.txt ({text}); not fetching.") from None
        parser = self._robots[key]
        return True if parser is None else parser.can_fetch(self.user_agent, url)


# --- readable text ------------------------------------------------------------

SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "canvas", "iframe", "object", "embed",
             "nav", "footer", "aside", "form", "button", "select", "textarea", "head"}
BLOCK_TAGS = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table",
              "section", "article", "main", "pre", "blockquote", "dd", "dt", "figcaption", "hr"}
VOID_TAGS = {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "source", "wbr", "track", "param"}
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0", re.IGNORECASE)
# Page furniture that is not marked up as <nav>: ARIA landmarks, and class/id names
# whose parts (split on - and _) name a menu, sidebar, language list and so on.
BOILERPLATE_ROLES = {"navigation", "banner", "contentinfo", "search", "menu", "menubar", "complementary"}
BOILERPLATE_NAME_PARTS = {"menu", "navbox", "navbar", "sidebar", "breadcrumb", "breadcrumbs", "interlanguage",
                          "portlet", "jump", "noprint", "toc", "cookie", "editsection"}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
CELL_TAGS = {"th", "td"}
_EDIT_LABEL = re.compile(r"\[\s*edit\s*\]", re.IGNORECASE)  # a line that is only a wiki "[edit]" link
# A list this long whose text is (almost) all link text is a menu or link directory.
LINK_LIST_MIN_ITEMS = 8
LINK_LIST_MIN_RATIO = 0.8
# Never boilerplate: they wrap the whole page or its content. Wikipedia puts page-wide
# settings classes such as "vector-feature-main-menu-pinned-disabled" on <html> and <body>.
PAGE_LEVEL_TAGS = {"html", "body", "main", "article"}


def _is_boilerplate(tag: str, attrs: dict) -> bool:
    if tag in PAGE_LEVEL_TAGS:
        return False
    if attrs.get("role", "").lower() in BOILERPLATE_ROLES:
        return True
    names = f"{attrs.get('class', '')} {attrs.get('id', '')}".lower()
    return any(part in BOILERPLATE_NAME_PARTS for token in names.split() for part in re.split(r"[-_]", token))


def _is_reference_marker(tag: str, attrs: dict) -> bool:
    """Wikipedia-style footnote markers such as [38] or [a]: <sup class="reference">."""
    return tag == "sup" and "reference" in attrs.get("class", "").lower().split()


@dataclass
class Page:
    url: str
    title: str = ""
    canonical_url: str = ""
    description: str = ""
    published: str = ""
    text: str = ""
    truncated: bool = False
    # The lines of `text` that came from real <h1>-<h6> tags ("## Uses"), so a code comment
    # or a Markdown line that merely starts with "#" is never mistaken for a section heading.
    headings: tuple[str, ...] = ()


class _Extractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip_stack: list[str] = []
        self.parts: list[str] = []
        self.headings: list[str] = []
        self.heading_start: int | None = None  # index in self.parts where the open heading began
        self.title = ""
        self.in_title = False
        self.canonical = ""
        self.description = ""
        self.published = ""
        self.link_depth = 0
        # One frame per open <ul>/<ol>: where its text starts in self.parts, and its counts.
        self.lists: list[dict] = []

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "title" and not self.title:
            self.in_title = True
        if tag == "link" and "canonical" in a.get("rel", "").lower().split():
            self.canonical = self.canonical or a.get("href", "")
        if tag == "meta":
            name = (a.get("name") or a.get("property") or a.get("itemprop") or "").lower()
            if name in ("description", "og:description") and not self.description:
                self.description = a.get("content", "")
            if name in ("article:published_time", "datepublished", "date", "dc.date", "publish-date") and not self.published:
                self.published = a.get("content", "")
        if tag == "time" and not self.published and a.get("datetime"):
            self.published = a["datetime"]
        if tag in VOID_TAGS:
            if tag in BLOCK_TAGS and not self.skip_stack:
                self.parts.append("\n")
            return
        hidden = "hidden" in a or a.get("aria-hidden", "").lower() == "true" or _HIDDEN_STYLE.search(a.get("style", ""))
        if self.skip_stack or tag in SKIP_TAGS or hidden or _is_boilerplate(tag, a) or _is_reference_marker(tag, a):
            self.skip_stack.append(tag)
            return
        if tag in ("ul", "ol"):
            self.lists.append({"start": len(self.parts), "items": 0, "text": 0, "link": 0})
        elif tag == "li" and self.lists:
            self.lists[-1]["items"] += 1
        elif tag == "a":
            self.link_depth += 1
        if tag in BLOCK_TAGS:
            self.parts.append("\n")
        if tag in HEADING_TAGS:  # "## Uses": lets research.select_evidence() find sections
            self.heading_start = len(self.parts)
            self.parts.append("#" * int(tag[1]) + " ")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if self.skip_stack:
            if tag in self.skip_stack:
                while self.skip_stack and self.skip_stack.pop() != tag:
                    pass
            return
        if tag == "a":
            self.link_depth = max(0, self.link_depth - 1)
        elif tag in ("ul", "ol") and self.lists:
            self._close_list(self.lists.pop())
        if tag in HEADING_TAGS and self.heading_start is not None:
            line = " ".join("".join(self.parts[self.heading_start:]).split())  # as _tidy() will write it
            if line.strip("#"):
                self.headings.append(line)
            self.heading_start = None
        if tag in BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in CELL_TAGS:  # "Designed by Guido", not "Designed byGuido"
            self.parts.append(" ")

    def _close_list(self, frame: dict) -> None:
        """Drop a long list that is nearly all links (a menu), and take its text out of outer lists."""
        if (frame["items"] >= LINK_LIST_MIN_ITEMS and frame["text"]
                and frame["link"] / frame["text"] >= LINK_LIST_MIN_RATIO):
            del self.parts[frame["start"]:]
            for outer in self.lists:
                outer["text"] -= frame["text"]
                outer["link"] -= frame["link"]

    def handle_data(self, data):
        if self.in_title:
            self.title += data
            return
        if not self.skip_stack:
            self.parts.append(data)
            size = len(data.strip())
            for frame in self.lists:
                frame["text"] += size
                if self.link_depth:
                    frame["link"] += size


def _tidy(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = ["" if _EDIT_LABEL.fullmatch(line) else line for line in lines]
    out, blank = [], False
    for line in lines:
        if line.strip("#"):  # a heading with no text leaves only "#"s
            out.append(line)
            blank = False
        elif not blank and out:
            out.append("")
            blank = True
    return "\n".join(out).strip()


def extract_page(resp: Response, max_chars: int = 6000) -> Page:
    """Readable text plus title, canonical URL, description and publication date."""
    if resp.content_type == "text/plain":
        text = _tidy(resp.text())
        return Page(url=resp.url, text=text[:max_chars], truncated=len(text) > max_chars)
    parser = _Extractor()
    try:
        parser.feed(resp.text())
        parser.close()
    except Exception:  # malformed HTML: keep whatever was parsed
        pass
    text = _tidy("".join(parser.parts))
    canonical = ""
    if parser.canonical:
        joined = urljoin(resp.url, parser.canonical.strip())
        canonical = joined if urlsplit(joined).scheme in ALLOWED_SCHEMES else ""
    return Page(
        url=resp.url,
        title=" ".join(parser.title.split())[:300],
        canonical_url=canonical,
        description=" ".join(parser.description.split())[:500],
        published=parser.published.strip()[:40],
        text=text[:max_chars],
        truncated=len(text) > max_chars,
        headings=tuple(parser.headings),
    )
