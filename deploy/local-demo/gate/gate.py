"""The demo's one way in and the app's one way to its model (compose.yaml, service "gate").

The app sits on internal Docker networks with no route to this computer or to the internet. This program is the only
container on a network with a way out. At start it closes that way, as root, to everything but this computer's Ollama
port and the app (egress.py), then gives up root. It does exactly two things:

- ingress: connections to port 8080 (published on 127.0.0.1 only) go to the app, bytes unchanged;
- model: on the internal network it answers as "ollama" and passes on one request, POST /v1/chat/completions for the
  one configured model, to the Ollama on this computer. Everything else is refused here, before anything is sent. The
  address it sends to is fixed below: nothing in a request can change it.

A request is parsed, checked field by field and written out again, so Ollama reads exactly what was checked. Nothing is
stored, and no request body or header is ever logged. Standard library only: it runs on the plain Python image."""

from __future__ import annotations

import asyncio
import http.client
import ipaddress
import json
import os
import re
import select
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP = ("app", 8080)
OLLAMA = ("host.docker.internal", 11434)  # the Ollama on this computer
RUN_AS = 10002  # the user the gate serves as, once its firewall is set
MUST_BE_DROPPED_PORT = 5432  # a port on this computer the gate must not reach, tried at every start
PATH = "/v1/chat/completions"
INGRESS_PORT, MODEL_PORT = 8080, 11434

MAX_BODY = 256 * 1024  # the app's largest request is a few tens of kilobytes
MAX_TOKENS = 4096  # the longest answer that may be asked for
MAX_IN_FLIGHT = 4  # the app runs at most two answers at once
MAX_CONNECTIONS = 200  # ingress
READ_TIMEOUT_S = 30.0  # a request that dribbles in
CONNECT_TIMEOUT_S = 5.0
ANSWER_TIMEOUT_S = 200.0  # longer than the app's own 180 s, so the app gives up first

# What the app sends (captured from the product, 2026-12-01), plus tool_choice. Exact names: Ollama reads JSON field
# names without regard to case, so "Model" must be refused rather than passed on beside "model".
FIELDS = frozenset({"model", "messages", "tools", "tool_choice", "stream", "stream_options", "max_tokens",
                    "temperature", "stop", "reasoning_effort"})
MESSAGE_FIELDS = frozenset({"role", "content", "name", "tool_call_id", "tool_calls"})
ROLES = frozenset({"system", "user", "assistant", "tool"})
_MODEL = re.compile(r"[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)*:[a-z0-9][a-z0-9._-]*", re.IGNORECASE)


def log(line: str) -> None:
    print(line, flush=True)


# --- the model side --------------------------------------------------------------------------------------------------

class Refused(Exception):
    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


class ClientGone(Exception):
    pass


def _once_each(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("a name given twice")
    return dict(pairs)


def _no_constant(name):
    raise ValueError(name)  # NaN and Infinity are not JSON


def check_request(raw: bytes, model: str) -> bytes:
    """The request as it will be sent on, or Refused."""
    try:
        body = json.loads(raw.decode("utf-8"), object_pairs_hook=_once_each, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        raise Refused(400, "not_json") from None
    if not isinstance(body, dict):
        raise Refused(400, "not_an_object")
    if set(body) - FIELDS:
        raise Refused(400, "field_not_allowed")
    if body.get("model") != model:
        raise Refused(403, "model_not_allowed")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise Refused(400, "bad_messages")
    for message in messages:
        if (not isinstance(message, dict) or set(message) - MESSAGE_FIELDS
                or not isinstance(message.get("role"), str) or message["role"] not in ROLES
                # text only: no images, files or links for Ollama to open
                or not isinstance(message.get("content"), (str, type(None)))):
            raise Refused(400, "bad_messages")
    limit = body.get("max_tokens")
    if limit is not None and (type(limit) is not int or not 1 <= limit <= MAX_TOKENS):
        raise Refused(400, "bad_max_tokens")
    try:
        return json.dumps(body, allow_nan=False).encode("ascii")
    except (ValueError, RecursionError):
        raise Refused(400, "not_json") from None


class ModelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "gate"
    sys_version = ""
    timeout = READ_TIMEOUT_S

    def log_message(self, format, *args):  # noqa: A002 - never the request line or a header
        pass

    def send_error(self, code, message=None, explain=None):  # the base class's own refusals, without echoing anything
        self._refuse(Refused(code, "bad_request"))

    def _refuse(self, refusal: Refused) -> None:
        log(f"model refused {refusal.status} {refusal.reason}")
        body = json.dumps({"error": {"message": f"The gate refused this request ({refusal.reason}).",
                                     "type": "gate_refused"}}).encode()
        self.close_connection = True
        try:
            self.send_response(refusal.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except OSError:
            pass

    def _not_allowed(self):
        self._refuse(Refused(405, "method_not_allowed"))

    do_GET = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = do_CONNECT = do_TRACE = _not_allowed

    def do_POST(self):
        try:
            checked = check_request(self._body(), self.server.model)
            if not self.server.slots.acquire(blocking=False):
                raise Refused(503, "busy")
        except Refused as refusal:
            self._refuse(refusal)
            return
        except OSError:  # the client stopped sending
            self.close_connection = True
            return
        try:
            self._forward(checked)
        finally:
            self.server.slots.release()

    def _body(self) -> bytes:
        words = self.requestline.split()
        if len(words) != 3 or words[1] != PATH:  # the target exactly as sent: no query, no other host, no variants
            raise Refused(404, "path_not_allowed")
        if self.request_version != "HTTP/1.1":
            raise Refused(505, "http_version")
        if self.headers.defects or self.headers.get("Transfer-Encoding") is not None:
            raise Refused(400, "bad_headers")
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,9}", lengths[0].strip()):
            raise Refused(411, "length_required")
        length = int(lengths[0])
        if length > MAX_BODY:
            raise Refused(413, "too_large")
        if self.headers.get_content_type() != "application/json":
            raise Refused(415, "not_json_content")
        body = self.rfile.read(length)
        if len(body) != length:
            raise Refused(400, "short_body")
        return body

    def _client_left(self) -> bool:
        readable, _, _ = select.select([self.connection], [], [], 0)
        if not readable:
            return False
        try:
            return not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def _await_answer(self, sock) -> None:
        """Wait for Ollama's first byte, giving up as soon as the app does: closing the connection to Ollama is what
        stops it generating."""
        deadline = time.monotonic() + ANSWER_TIMEOUT_S
        while time.monotonic() < deadline:
            if select.select([sock], [], [], 0.25)[0]:
                return
            if self._client_left():
                raise ClientGone()
        raise TimeoutError()

    def _forward(self, checked: bytes) -> None:
        started, status, sent_headers = time.monotonic(), 502, False
        self.close_connection = True
        upstream = http.client.HTTPConnection(*self.server.upstream, timeout=CONNECT_TIMEOUT_S)
        try:
            upstream.connect()
            upstream.sock.settimeout(ANSWER_TIMEOUT_S)
            # these two headers and http.client's own Content-Length: nothing of the app's is passed on. Host names
            # this computer as Ollama expects, whatever address the connection goes to
            upstream.request("POST", PATH, body=checked, headers={"Host": f"{OLLAMA[0]}:{self.server.upstream[1]}",
                                                                  "Content-Type": "application/json"})
            sock = upstream.sock
            self._await_answer(sock)
            answer = upstream.getresponse()
            status = answer.status
            self.send_response(status)
            self.send_header("Content-Type", answer.getheader("Content-Type", "application/json"))
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            sent_headers = True
            while chunk := answer.read1(65536):  # each piece as it arrives: streaming stays streaming
                if self._client_left():
                    raise ClientGone()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            if answer.length:  # cut short: leave the answer unfinished, so the app sees it is incomplete
                raise ConnectionError()
            self.wfile.write(b"0\r\n\r\n")
            log(f"model forwarded {status} {time.monotonic() - started:.1f}s")
        except ClientGone:
            log(f"model dropped by the app after {time.monotonic() - started:.1f}s")
        except (OSError, http.client.HTTPException) as exc:
            log(f"model failed {type(exc).__name__} after {time.monotonic() - started:.1f}s")
            if not sent_headers:
                self._refuse(Refused(504 if isinstance(exc, TimeoutError) else 502, "model_unreachable"))
        finally:
            upstream.close()


class ModelServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, model: str, upstream=OLLAMA):
        if not _MODEL.fullmatch(model) or model.lower().endswith("cloud") or ":cloud" in model.lower():
            raise ValueError("the gate needs one local model name with its tag")
        super().__init__(address, ModelHandler)
        self.model, self.upstream = model, upstream
        self.slots = threading.BoundedSemaphore(MAX_IN_FLIGHT)

    def handle_error(self, request, client_address):  # the type only: a traceback could hold request text
        log(f"model error {sys.exc_info()[0].__name__}")


# --- the way in ------------------------------------------------------------------------------------------------------

async def _pipe(reader, writer) -> None:
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()


async def _connection(reader, writer, upstream, open_now: set) -> None:
    up_writer = None
    try:
        if len(open_now) >= MAX_CONNECTIONS:
            return
        open_now.add(writer)
        try:
            up_reader, up_writer = await asyncio.wait_for(asyncio.open_connection(*upstream), CONNECT_TIMEOUT_S)
        except (OSError, asyncio.TimeoutError):
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return
        to_app = asyncio.create_task(_pipe(reader, up_writer))
        to_client = asyncio.create_task(_pipe(up_reader, writer))
        done, _ = await asyncio.wait({to_app, to_client}, return_when=asyncio.FIRST_COMPLETED)
        if to_client not in done and to_app.exception() is None:
            await asyncio.wait({to_client})  # the client finished sending: the answer still comes
        for task in (to_app, to_client):
            task.cancel()
        await asyncio.gather(to_app, to_client, return_exceptions=True)
    except OSError:
        pass
    finally:
        open_now.discard(writer)
        for side in (writer, up_writer):
            if side is not None:
                side.close()


async def start_ingress(host: str, port: int, upstream=APP):
    open_now: set = set()
    return await asyncio.start_server(lambda r, w: _connection(r, w, upstream, open_now), host, port)


async def _serve_ingress() -> None:
    async with await start_ingress("0.0.0.0", INGRESS_PORT) as server:
        await server.serve_forever()


# --- running it ------------------------------------------------------------------------------------------------------

def _confine(bind: str) -> tuple[str, int]:
    """Only Ollama and the app may be reached from here on (egress.py); then root is given up for good. Returns
    the address the firewall lets Ollama be reached at (IPv4; the hosts file also lists an IPv6 one)."""
    import egress  # beside this file; not needed where gate.py is only imported

    # both from the container's hosts file (compose extra_hosts): the gate has no DNS once the firewall is set
    host, app = socket.gethostbyname(OLLAMA[0]), socket.gethostbyname(APP[0])
    egress.restrict((host, OLLAMA[1]), (app, APP[1]), bind)
    os.setgroups([])
    os.setgid(RUN_AS)
    os.setuid(RUN_AS)
    with open("/proc/self/status", encoding="ascii") as status:
        held = [line.split()[1] for line in status if line.startswith(("CapPrm:", "CapEff:"))]
    if os.getuid() != RUN_AS or any(int(capabilities, 16) for capabilities in held):
        raise RuntimeError("the gate still holds privileges")
    # fail closed: another port on this computer, an address on the internet (RFC 5737's, which nothing uses) and
    # Docker's DNS server must all be stopped here, before the gate serves anything
    for target in ((host, MUST_BE_DROPPED_PORT), ("192.0.2.1", 443), ("127.0.0.11", 53)):
        if not egress.dropped(target):
            raise RuntimeError(f"the gate's outbound firewall does not stop {target[0]}:{target[1]}")
    log(f"outbound: only {host}:{OLLAMA[1]} (this computer's Ollama) and {app}:{APP[1]} (the app)")
    return host, OLLAMA[1]


def main(argv: list[str]) -> int:
    bind = os.environ.get("PA_GATE_MODEL_BIND", "")
    address = ipaddress.ip_address(bind)  # the gate's address on the internal network, and no other
    if not address.is_private or address.is_unspecified or address.is_loopback:
        raise ValueError("PA_GATE_MODEL_BIND must be the gate's own private address on the internal network")
    if "--check" in argv:  # the container's health check: both doors are open (nothing is asked of Ollama)
        for target in (("127.0.0.1", INGRESS_PORT), (bind, MODEL_PORT)):
            socket.create_connection(target, timeout=3).close()
        return 0
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    ollama = _confine(bind)
    server = ModelServer((bind, MODEL_PORT), os.environ.get("PA_GATE_MODEL", ""), upstream=ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"gate ready: 8080 to the app; {bind}:{MODEL_PORT} to Ollama, {server.model} only")
    asyncio.run(_serve_ingress())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
