"""A stand-in for the Ollama on this computer, for the load test only (deploy/local-demo/loadtest/ramp.py).

It answers the one request the gate passes on, POST /v1/chat/completions, the way Ollama's OpenAI endpoint does:

- stream: true   server-sent chunks (chat.completion.chunk), one word at a time after a first-token delay, a last chunk with
                 finish_reason, a usage chunk when stream_options.include_usage is set, then "data: [DONE]";
- otherwise      one chat.completion JSON body with usage, after the same delays. A request that carries tools is answered
                 with plain text (no tool call) and counted ("tools" in the log): the load test sends none.

The delays are settings, not measurements (first token about 5 s, then 6-8 tokens a second, 100-140 tokens, so about 20-25 s
an answer). It notices a client that goes away, while it waits and while it streams, and says so in the log: that is how a
cancelled message shows up end to end.

It runs in its own container on an internal network with no way out (compose.loadtest.yaml). Nothing it receives is kept or
logged but sizes and timings: one JSON line a request on stdout, never a message, a header or an address. TEST ONLY."""

from __future__ import annotations

import json
import os
import random
import select
import signal
import socket
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PATH = "/v1/chat/completions"
MAX_BODY = 512 * 1024
WORDS = ("calm", "light", "water", "green", "slow", "evening", "quiet", "paper", "garden", "window", "morning", "soft",
         "warm", "river", "stone", "cloud", "gentle", "bright", "simple", "steady", "breeze", "lantern", "fern", "tea")


@dataclass(frozen=True)
class Settings:
    ttft_s: float = 5.0  # first token, before jitter
    ttft_jitter: float = 0.3  # +- this share
    rate_min: float = 6.0  # tokens a second
    rate_max: float = 8.0
    tokens_min: int = 100
    tokens_max: int = 140
    speed: float = 1.0  # every wait is multiplied by this: 0.01 makes a test a hundred times faster, 0 removes the waits
    seed: int | None = None


def settings_from(env) -> Settings:
    low, _, high = str(env.get("PA_STANDIN_TOKENS", "100-140")).partition("-")
    rates = str(env.get("PA_STANDIN_RATE", "6-8")).split("-")
    seed = env.get("PA_STANDIN_SEED")
    return Settings(ttft_s=float(env.get("PA_STANDIN_TTFT_S", 5.0)), rate_min=float(rates[0]),
                    rate_max=float(rates[-1]), tokens_min=int(low), tokens_max=int(high or low),
                    speed=float(env.get("PA_STANDIN_SPEED", 1.0)), seed=int(seed) if seed else None)


def event(**fields) -> None:
    print(json.dumps({"t": round(time.time(), 3), **fields}), flush=True)


class ClientGone(Exception):
    pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "standin"
    sys_version = ""

    def log_message(self, format, *args):  # noqa: A002 - never the request line or a header
        pass

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode("ascii")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _not_allowed(self):
        self._json(405, {"error": {"code": "method_not_allowed"}})

    do_GET = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _not_allowed

    def do_POST(self):
        server = self.server
        if self.path != PATH:
            self._json(404, {"error": {"code": "path_not_allowed"}})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise ValueError
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body["messages"] if isinstance(body, dict) else None
            if not isinstance(messages, list) or not messages:
                raise ValueError
        except (ValueError, KeyError, UnicodeDecodeError):
            with server.lock:
                server.stats["rejected"] += 1
            self._json(400, {"error": {"code": "bad_request"}})
            return
        with server.lock:
            server.stats["requests"] += 1
            number = server.stats["requests"]
            server.stats["in_flight"] += 1
            server.stats["peak_in_flight"] = max(server.stats["peak_in_flight"], server.stats["in_flight"])
            in_flight = server.stats["in_flight"]
            if body.get("tools"):
                server.stats["tools"] += 1
        started = time.monotonic()
        sent = 0
        try:
            sent = self._answer(number, body, messages, in_flight, started)
            with server.lock:
                server.stats["done"] += 1
            event(event="done", id=number, tokens=sent, seconds=round(time.monotonic() - started, 3))
        except (ClientGone, OSError):
            with server.lock:
                server.stats["disconnected"] += 1
            event(event="disconnected", id=number, after_s=round(time.monotonic() - started, 3), tokens_sent=sent)
            self.close_connection = True
        finally:
            with server.lock:
                server.stats["in_flight"] -= 1

    # --- one answer --------------------------------------------------------------------------------------------------

    def _gone(self) -> bool:
        readable, _, _ = select.select([self.connection], [], [], 0)
        if not readable:
            return False
        try:
            return not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def _wait(self, seconds: float) -> None:
        """Wait, looking every 0.2 s for a client that has left."""
        end = time.monotonic() + seconds
        while True:
            if self._gone():
                raise ClientGone()
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(0.2, left))

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _answer(self, number: int, body: dict, messages: list, in_flight: int, started: float) -> int:
        cfg: Settings = self.server.settings
        rng = random.Random(f"{cfg.seed}-{number}" if cfg.seed is not None else None)
        stream = bool(body.get("stream"))
        usage_wanted = bool((body.get("stream_options") or {}).get("include_usage"))
        prompt = sum(len(str(m.get("content") or "")) for m in messages if isinstance(m, dict)) // 4 + 8
        cap = body.get("max_tokens")
        count = min(rng.randint(cfg.tokens_min, cfg.tokens_max), cap if isinstance(cap, int) and cap > 0 else 4096)
        ttft = cfg.ttft_s * (1 + rng.uniform(-cfg.ttft_jitter, cfg.ttft_jitter)) * cfg.speed
        rate = rng.uniform(cfg.rate_min, cfg.rate_max)
        words = [rng.choice(WORDS) for _ in range(count)]
        model = str(body.get("model") or "standin")
        base = {"id": f"chatcmpl-standin-{number}", "created": int(time.time()), "model": model}
        names = [str((tool.get("function") or {}).get("name"))[:40] for tool in body.get("tools") or []
                 if isinstance(tool, dict)]  # the names of the app's own tools, never anything a person wrote
        event(event="start", id=number, stream=stream, tools=bool(body.get("tools")), prompt_tokens=prompt,
              max_tokens=cap, in_flight=in_flight, messages=len(messages), tool_names=names[:12])
        usage = {"prompt_tokens": prompt, "completion_tokens": count, "total_tokens": prompt + count}
        if not stream:
            self._wait(ttft + count / rate * cfg.speed)
            out = json.dumps({**base, "object": "chat.completion", "usage": usage, "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": " ".join(words)}}]})
            data = out.encode("ascii")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
            return count

        self._wait(ttft)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def sse(delta: dict, finish=None, **extra) -> bytes:
            chunk = {**base, "object": "chat.completion.chunk", **extra,
                     "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(chunk)}\n\n".encode("ascii")

        self._chunk(sse({"role": "assistant", "content": ""}))
        event(event="first_token", id=number, after_s=round(time.monotonic() - started, 3))
        sent = 0
        for word in words:
            self._chunk(sse({"content": word + " "}))
            sent += 1
            self._wait(1 / rate * cfg.speed)
        self._chunk(sse({}, finish="stop"))
        if usage_wanted:
            self._chunk(sse(None, usage=usage))
        self._chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        return sent


class StandIn(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, address, settings: Settings | None = None):
        super().__init__(address, Handler)
        self.settings = settings or Settings()
        self.lock = threading.Lock()
        self.stats = {"requests": 0, "in_flight": 0, "peak_in_flight": 0, "done": 0, "disconnected": 0, "tools": 0,
                      "rejected": 0}

    def handle_error(self, request, client_address):  # the type only: never a traceback with request text
        event(event="error", kind=type(sys.exc_info()[1]).__name__)


def main() -> int:
    bind, port = os.environ.get("PA_STANDIN_BIND", "127.0.0.1"), int(os.environ.get("PA_STANDIN_PORT", 11434))
    settings = settings_from(os.environ)
    server = StandIn((bind, port), settings)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    event(event="ready", bind=bind, port=port, ttft_s=settings.ttft_s, rate=[settings.rate_min, settings.rate_max],
          tokens=[settings.tokens_min, settings.tokens_max], speed=settings.speed)
    server.serve_forever()
    event(event="stopped", **server.stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
