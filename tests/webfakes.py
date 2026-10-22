"""Fake DNS and HTTP for the web tests. Nothing here opens a socket."""

import gzip
import json

from personal_agent.web import RawResponse, WebClient


class FakeWeb:
    """routes: url -> (status, headers, body). Records every request made."""

    def __init__(self, routes=None, dns=None, fail=None):
        self.routes = dict(routes or {})
        self.dns = {"example.com": ["93.184.216.34"], "en.wikipedia.org": ["185.15.59.224"],
                    "api2.marginalia-search.com": ["46.246.112.11"], "news.example.org": ["93.184.216.35"],
                    **(dns or {})}
        self.fail = fail  # an exception to raise from the transport
        self.requests = []

    def resolver(self, host, port):
        if host not in self.dns:
            raise OSError("name not found")
        return list(self.dns[host])

    def transport(self, scheme, host, port, ip, target, headers, timeout):
        url = f"{scheme}://{host}{target}"
        self.requests.append({"url": url, "ip": ip, "headers": dict(headers), "timeout": timeout})
        if self.fail is not None:
            raise self.fail
        status, hdrs, body = self.routes.get(url, (404, {"content-type": "text/html"}, b"not found"))
        body = body.encode() if isinstance(body, str) else body
        stream = [body]

        def read(n):
            if not stream:
                return b""
            data = stream.pop()
            return data

        return RawResponse(status, {k.lower(): v for k, v in hdrs.items()}, read)

    def client(self, user_agent="test-agent/0.1 (tests)", **kwargs):
        kwargs.setdefault("min_interval_s", 0)
        return WebClient(user_agent, resolver=self.resolver, transport=self.transport, **kwargs)


def html(body, extra_head=""):
    return (200, {"content-type": "text/html; charset=utf-8"},
            f"<html><head><title>Test page</title>{extra_head}</head><body>{body}</body></html>")


def json_response(data, status=200):
    return (status, {"content-type": "application/json; charset=utf-8"}, json.dumps(data))


def gzipped(body: bytes):
    return (200, {"content-type": "text/html", "content-encoding": "gzip"}, gzip.compress(body))
