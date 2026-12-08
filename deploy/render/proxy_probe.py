"""TEMPORARY diagnostic for Render: which addresses does a request arrive with? Not part of the app.

Set it as the service's Start Command for a few minutes (`python deploy/render/proxy_probe.py`), look, then put the
app's start command back. It answers each caller with that caller's own connection address and forwarded-address
headers, nothing else: no environment, no cookies, no other header. It logs nothing."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HEADERS = ("x-forwarded-for", "x-forwarded-proto", "true-client-ip", "cf-connecting-ip", "x-real-ip", "forwarded")


def seen(peer: str, headers) -> dict:
    """What one request showed. `headers` is the request's own message object: every value of each listed name."""
    return {"peer": peer, **{name: headers.get_all(name) for name in HEADERS if headers.get_all(name)}}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"status": "ok"} if self.path == "/healthz" else seen(self.client_address[0], self.headers),
                          indent=2).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002 - never an address in the host's logs
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "10000"))), Handler).serve_forever()
