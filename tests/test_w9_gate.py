"""The demo's gate (deploy/local-demo/gate/gate.py) and the Compose file that puts it in front of everything: the gate
passes exactly one model request to one fixed address and cannot be used to reach anything else; browser connections go
to the app unchanged; and compose.yaml publishes one port and keeps the app and database on networks with no way out.
Everything runs on 127.0.0.1 against stand-ins (no Docker, no model)."""

from __future__ import annotations

import asyncio
import contextlib
import faulthandler
import importlib.util
import io
import ipaddress
import json
import re
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy" / "local-demo"
MODEL = "qwen3.5:2b-8k"


def load_gate(name="gate"):
    spec = importlib.util.spec_from_file_location(f"demo_{name}", DEPLOY / "gate" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    wrote, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = wrote
    return module


gate, egress = load_gate(), load_gate("egress")
pytestmark = pytest.mark.loopback


def body(**changes) -> dict:
    request = {"model": MODEL, "messages": [{"role": "system", "content": "be brief"},
                                            {"role": "user", "content": "hello"}],
               "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 300, "temperature": 0.2,
               "reasoning_effort": "none", "stop": ["\nObservation:"]}
    request.update(changes)
    return request


# --- stand-ins --------------------------------------------------------------------------------------------------------

class Upstream:
    """A stand-in Ollama that notes every request it gets. `answer` decides the reply."""

    def __init__(self):
        self.seen = []
        self.answer = self.short
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def anything(self):
                length = int(self.headers.get("Content-Length") or 0)
                outer.seen.append({"method": self.command, "path": self.path, "body": self.rfile.read(length),
                                   "headers": {k.lower(): v for k, v in self.headers.items()}})
                self.close_connection = True
                outer.answer(self)

            do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_PATCH = do_OPTIONS = anything

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()
        self.address = ("127.0.0.1", self.server.server_port)

    @staticmethod
    def short(handler, status=200, content=b'{"ok": true}'):
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(content)))
        handler.send_header("X-Upstream-Secret", "not for the app")
        handler.end_headers()
        handler.wfile.write(content)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@contextlib.contextmanager
def model_gate(upstream_address):
    server = gate.ModelServer(("127.0.0.1", 0), MODEL, upstream_address)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def world():
    upstream = Upstream()
    with model_gate(upstream.address) as server:
        yield upstream, ("127.0.0.1", server.server_port)
    upstream.close()


def exchange(address, raw: bytes, timeout=10.0) -> tuple[int, dict, bytes]:
    """Send exactly these bytes; (status, headers, body) of the first answer, read until the gate closes."""
    with socket.create_connection(address, timeout=timeout) as sock:
        sock.sendall(raw)
        data = b""
        while chunk := sock.recv(65536):
            data += chunk
    head, _, rest = data.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    headers = {k.lower(): v.strip() for k, _, v in (line.partition(":") for line in lines[1:])}
    return int(lines[0].split()[1]), headers, rest


def request(target="/v1/chat/completions", method="POST", payload=None, headers=None, version="HTTP/1.1") -> bytes:
    content = payload if isinstance(payload, bytes) else json.dumps(body() if payload is None else payload).encode()
    head = {"Host": "ollama:11434", "Content-Type": "application/json", "Content-Length": str(len(content))}
    head.update(headers or {})
    lines = [f"{method} {target} {version}"] + [f"{k}: {v}" for k, v in head.items() if v is not None]
    return "\r\n".join(lines).encode("latin-1") + b"\r\n\r\n" + content


def unchunk(data: bytes) -> tuple[bytes, bool]:
    """(the content, whether the closing chunk arrived)."""
    out = b""
    while data:
        size, _, data = data.partition(b"\r\n")
        count = int(size, 16)
        if count == 0:
            return out, True
        out, data = out + data[:count], data[count + 2:]
    return out, False


# --- the one request that passes --------------------------------------------------------------------------------------

def test_the_one_allowed_request_reaches_ollama_rewritten_and_with_nothing_of_the_callers(world):
    upstream, address = world
    spaced = json.dumps(body(), indent=4).encode()
    status, headers, data = exchange(address, request(payload=spaced, headers={
        "Authorization": "Bearer something", "Cookie": "a=b", "X-Forwarded-Host": "evil.example",
        "Origin": "http://evil.example", "Host": "evil.example"}))
    assert status == 200 and unchunk(data) == (b'{"ok": true}', True)
    assert headers["content-type"] == "application/json" and "x-upstream-secret" not in headers
    [seen] = upstream.seen
    assert (seen["method"], seen["path"]) == ("POST", "/v1/chat/completions")
    assert json.loads(seen["body"]) == body() and seen["body"] != spaced  # parsed and written out again
    # sent to the fixed address whatever Host said, naming this computer as Ollama expects
    assert seen["headers"]["host"] == f"host.docker.internal:{upstream.address[1]}"
    assert set(seen["headers"]) <= {"host", "content-type", "content-length", "accept-encoding"}


def test_the_address_it_sends_to_is_fixed_in_the_code():
    assert gate.OLLAMA == ("host.docker.internal", 11434) and gate.APP == ("app", 8080)
    assert gate.PATH == "/v1/chat/completions" and gate.MODEL_PORT == 11434 and gate.INGRESS_PORT == 8080


def test_a_streamed_answer_is_passed_on_piece_by_piece(world):
    upstream, address = world
    first_arrived = threading.Event()

    def stream(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        for n, piece in enumerate((b"data: one\n\n", b"data: [DONE]\n\n")):
            handler.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
            handler.wfile.flush()
            if n == 0:  # the rest is held back until the caller has the first piece
                assert first_arrived.wait(10)
        handler.wfile.write(b"0\r\n\r\n")

    upstream.answer = stream
    with socket.create_connection(address, timeout=10) as sock:
        sock.sendall(request())
        data = b""
        while b"data: one" not in data:
            data += sock.recv(65536)
        assert b"[DONE]" not in data
        first_arrived.set()
        while chunk := sock.recv(65536):
            data += chunk
    assert b"text/event-stream" in data
    assert unchunk(data.partition(b"\r\n\r\n")[2]) == (b"data: one\n\ndata: [DONE]\n\n", True)


@pytest.mark.parametrize("framing", ["chunked", "length"])
def test_an_answer_cut_short_is_not_made_to_look_complete(world, framing):
    upstream, address = world

    def cut(handler):
        handler.send_response(200)
        if framing == "chunked":
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            handler.wfile.write(b"5\r\nhalf \r\n")
        else:
            handler.send_header("Content-Length", "10")
            handler.end_headers()
            handler.wfile.write(b"half ")
        handler.wfile.flush()  # and the connection closes before the rest

    upstream.answer = cut
    status, _headers, data = exchange(address, request())
    assert status == 200 and unchunk(data) == (b"half ", False)


def test_ollamas_own_refusal_is_passed_on(world):
    upstream, address = world
    upstream.answer = lambda handler: Upstream.short(handler, 404, b'{"error": "model not found"}')
    status, _headers, data = exchange(address, request())
    assert status == 404 and unchunk(data)[0] == b'{"error": "model not found"}'


# --- everything else is refused before anything is sent ---------------------------------------------------------------

@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS", "TRACE", "CONNECT",
                                    "PROPFIND"])
def test_no_other_method_passes(world, method):
    upstream, address = world
    # with the body and headers of a request that would pass as a POST: only the method is wrong
    status, _headers, _data = exchange(address, request(method=method))
    assert status in (405, 501) and upstream.seen == []


@pytest.mark.parametrize("target", [
    "/api/delete", "/api/pull", "/api/create", "/api/push", "/api/copy", "/api/show", "/api/tags", "/api/ps",
    "/api/version", "/api/generate", "/api/chat", "/api/embed", "/api/blobs/sha256:0", "/api/web_search", "/",
    "/v1/models", "/v1/completions", "/v1/embeddings", "/v1/responses", "/v1/chat/completions/",
    "/v1/chat/completions?x=1", "/v1/chat/completions#x", "//v1/chat/completions", "/V1/chat/completions",
    "/v1/chat/%63ompletions", "/v1/chat/../../api/pull", "/v1/chat/completions/../../../api/delete",
    "http://evil.example/v1/chat/completions", "http://host.docker.internal:11434/api/pull",
    "http://169.254.169.254/latest/meta-data", "evil.example:443", "*"])
def test_no_other_target_passes(world, target):
    upstream, address = world
    status, _headers, _data = exchange(address, request(target=target))
    assert status in (400, 404) and upstream.seen == []


def test_a_tunnel_cannot_be_opened_through_it(world):
    upstream, address = world
    status, _headers, _data = exchange(address, b"CONNECT api.example.com:443 HTTP/1.1\r\nHost: x\r\n\r\n")
    assert status == 405 and upstream.seen == []


CONTENT = json.dumps(body()).encode()


@pytest.mark.parametrize("raw", [
    request(headers={"Transfer-Encoding": "chunked"}),
    request(headers={"Content-Length": None}),
    request(headers={"Content-Length": "-1"}),
    request(headers={"Content-Length": "+5"}),
    request(headers={"Content-Length": "0"}, payload=b""),
    request(headers={"Content-Length": "999999999999"}),
    b"POST /v1/chat/completions HTTP/1.1\r\nHost: o\r\nContent-Type: application/json\r\n"
    b"Content-Length: 2\r\nContent-Length: 40\r\n\r\n{}",
    request(headers={"Content-Type": "text/plain"}),
    request(headers={"Content-Type": None}),
    request(version="HTTP/1.0"),
    b"POST /v1/chat/completions\r\n\r\n",
    b"garbage\r\n\r\n",
])
def test_no_oddly_framed_request_passes(world, raw):
    upstream, address = world
    try:
        status, _headers, _data = exchange(address, raw)
    except (IndexError, ValueError):  # an HTTP/0.9 style refusal has no status line
        status = 400
    assert status >= 400 and upstream.seen == []


def test_a_body_shorter_than_announced_is_refused(world):
    upstream, address = world
    with socket.create_connection(address, timeout=10) as sock:
        sock.sendall(request(headers={"Content-Length": str(len(CONTENT) + 50)}))
        sock.shutdown(socket.SHUT_WR)
        data = sock.recv(65536)
    assert b" 400 " in data.split(b"\r\n")[0] + b" " and upstream.seen == []


def test_a_second_request_on_the_same_connection_is_never_handled(world):
    upstream, address = world
    smuggled = request(target="/api/pull", payload=b'{"model": "x"}')
    status, headers, _data = exchange(address, request() + smuggled)
    assert status == 200 and headers["connection"] == "close"
    assert [s["path"] for s in upstream.seen] == ["/v1/chat/completions"]


def test_an_oversized_body_is_refused_without_being_read(world):
    upstream, address = world
    with socket.create_connection(address, timeout=10) as sock:
        sock.sendall(request(headers={"Content-Length": str(gate.MAX_BODY + 1)}, payload=b""))
        data = sock.recv(65536)  # answered although not one byte of the body was sent
    assert data.startswith(b"HTTP/1.1 413") and upstream.seen == []


@pytest.mark.parametrize("payload", [
    body(model="qwen3.5:2b"), body(model="qwen3.5:4b"), body(model="llama3.2:latest"), body(model="gpt-oss:120b-cloud"),
    body(model="openai/qwen3.5:2b-8k"), body(model=None), body(model=[MODEL]),
    {**body(), "Model": "gpt-oss:120b-cloud"}, {**body(), "MODEL": "x"},
    body(keep_alive=-1), body(options={"num_ctx": 999999}), body(format="json"), body(think=True),
    body(url="http://example.com"), body(n=100), body(files=["C:/secret"]),
    body(messages=[]), body(messages="hello"), body(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://169.254.169.254/"}}]}]),
    body(messages=[{"role": "user", "content": "x", "images": ["aGk="]}]),
    body(messages=[{"role": "user", "Content": "x"}]), body(messages=[{"role": "admin", "content": "x"}]),
    body(messages=[{"role": ["user"], "content": "x"}]), body(messages=["hello"]),
    body(max_tokens=100_000), body(max_tokens=0), body(max_tokens=True), body(max_tokens="300"),
])
def test_no_other_model_field_or_content_passes(world, payload):
    upstream, address = world
    status, _headers, _data = exchange(address, request(payload=payload))
    assert status in (400, 403) and upstream.seen == []


@pytest.mark.parametrize("payload", [
    b"", b"not json", b"[1]", b'"text"', b"\xff\xfe", b'{"model": "qwen3.5:2b-8k", "model": "x:cloud"}',
    b'{"model": "qwen3.5:2b-8k", "messages": [{"role": "user", "content": "x", "content": "y"}]}',
    b'{"model": "qwen3.5:2b-8k", "messages": [{"role": "user", "content": "x"}], "temperature": NaN}',
    b"[" * 100_000,
], ids=["empty", "not-json", "array", "string", "not-utf8", "model-twice", "content-twice", "nan", "deep"])
def test_nothing_that_is_not_one_clear_json_object_passes(world, payload):
    upstream, address = world
    status, _headers, _data = exchange(address, request(payload=payload, headers={"Content-Length": str(len(payload))}))
    assert status in (400, 411) and upstream.seen == []


@pytest.mark.parametrize("name", ["gpt-oss:120b-cloud", "glm-4.6:cloud", "qwen3.5", "", "a b:c"])
def test_the_gate_will_not_start_for_a_cloud_or_unclear_model(name):
    with pytest.raises(ValueError):
        gate.ModelServer(("127.0.0.1", 0), name)


def test_nothing_of_a_request_is_logged(world, capsys):
    _upstream, address = world
    secret = "SENTINEL-do-not-log-4417"
    exchange(address, request(payload=body(messages=[{"role": "user", "content": secret}]),
                              headers={"Authorization": f"Bearer {secret}"}))
    exchange(address, request(target=f"/api/{secret}", payload=body(model=secret)))
    exchange(address, request(payload=body(model=secret)))
    exchange(address, request(method=secret))
    out = capsys.readouterr()
    assert secret not in out.out + out.err and "model refused 404 path_not_allowed" in out.out


# --- limits and failures ---------------------------------------------------------------------------------------------

def test_only_a_few_requests_reach_ollama_at_once(world):
    upstream, address = world
    release = threading.Event()

    def held(handler):
        release.wait(20)
        Upstream.short(handler)

    upstream.answer = held
    results = []
    threads = [threading.Thread(target=lambda: results.append(exchange(address, request(), timeout=30)[0]))
               for _ in range(gate.MAX_IN_FLIGHT)]
    for thread in threads:
        thread.start()
    for _ in range(200):
        if len(upstream.seen) == gate.MAX_IN_FLIGHT:
            break
        time.sleep(0.05)
    try:
        assert exchange(address, request())[0] == 503 and len(upstream.seen) == gate.MAX_IN_FLIGHT
    finally:
        release.set()
        for thread in threads:
            thread.join(30)
    assert results == [200] * gate.MAX_IN_FLIGHT and exchange(address, request())[0] == 200


def test_when_the_app_gives_up_the_request_to_ollama_is_dropped(world):
    upstream, address = world
    dropped = threading.Event()

    def slow(handler):  # Ollama still working: it notices its caller has gone
        handler.connection.settimeout(15)
        with contextlib.suppress(OSError):
            if handler.connection.recv(1) == b"":
                dropped.set()

    upstream.answer = slow
    sock = socket.create_connection(address, timeout=10)
    sock.sendall(request())
    for _ in range(200):
        if upstream.seen:
            break
        time.sleep(0.05)
    sock.close()
    assert dropped.wait(10), "the gate kept its request to Ollama open"


def test_an_unreachable_ollama_is_a_clear_failure():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        nowhere = ("127.0.0.1", free.getsockname()[1])
    with model_gate(nowhere) as server:
        status, _headers, data = exchange(("127.0.0.1", server.server_port), request(), timeout=30)
    assert status in (502, 504) and b"gate_refused" in data


# --- the way in -------------------------------------------------------------------------------------------------------

async def _talk(upstream_handler, client):
    """Run a stand-in app and the ingress on free ports, then client(port)."""
    app = await asyncio.start_server(upstream_handler, "127.0.0.1", 0)
    app_port = app.sockets[0].getsockname()[1]
    ingress = await gate.start_ingress("127.0.0.1", 0, ("127.0.0.1", app_port))
    try:
        return await asyncio.wait_for(client(ingress.sockets[0].getsockname()[1]), 20)
    finally:
        ingress.close()
        app.close()


def test_the_way_in_passes_bytes_both_ways_as_they_come():
    got, release = [], None

    async def app(reader, writer):
        got.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: first\n\n")
        await writer.drain()
        await release.wait()
        writer.write(b"data: second\n\n")
        await writer.drain()
        writer.close()

    async def client(port):
        nonlocal release
        release = asyncio.Event()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /api/chat/stream HTTP/1.1\r\nHost: localhost:8080\r\nX-Forwarded-For: 203.0.113.7\r\n\r\n")
        await writer.drain()
        first = await reader.readuntil(b"data: first\n\n")  # before the app has sent the rest
        release.set()
        return first, await reader.read()

    first, rest = asyncio.run(_talk(app, client))
    assert first.startswith(b"HTTP/1.1 200 OK") and rest == b"data: second\n\n"
    # the app gets the browser's bytes as they were: its own checks (Origin, Host, forwarding headers) still work
    assert got == [b"GET /api/chat/stream HTTP/1.1\r\nHost: localhost:8080\r\nX-Forwarded-For: 203.0.113.7\r\n\r\n"]


def test_the_way_in_leads_to_the_app_only_whatever_is_asked():
    got = []

    async def app(reader, writer):
        got.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        await writer.drain()
        writer.close()

    async def client(port):
        answers = []
        for raw in (b"GET http://evil.example/ HTTP/1.1\r\nHost: evil.example\r\n\r\n",
                    b"CONNECT host.docker.internal:11434 HTTP/1.1\r\nHost: x\r\n\r\n"):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(raw)
            await writer.drain()
            answers.append(await reader.read())
            writer.close()
        return answers

    answers = asyncio.run(_talk(app, client))
    assert all(a.startswith(b"HTTP/1.1 404") for a in answers) and len(got) == 2  # the app answered both


def test_the_way_in_says_so_when_the_app_is_down():
    async def client():
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            nowhere = free.getsockname()[1]
        ingress = await gate.start_ingress("127.0.0.1", 0, ("127.0.0.1", nowhere))
        try:
            reader, _writer = await asyncio.open_connection("127.0.0.1", ingress.sockets[0].getsockname()[1])
            return await asyncio.wait_for(reader.read(), 20)
        finally:
            ingress.close()

    assert asyncio.run(client()).startswith(b"HTTP/1.1 502")


# --- compose.yaml -----------------------------------------------------------------------------------------------------

def compose() -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load((DEPLOY / "compose.yaml").read_text(encoding="utf-8"))


def networks_of(service) -> set:
    return set(service["networks"])


def test_only_the_gate_publishes_a_port_and_only_on_this_computer():
    services = compose()["services"]
    assert set(services) == {"app", "gate", "db"}  # no Ollama container
    assert services["gate"]["ports"] == ["127.0.0.1:8080:8080"]
    for name in ("app", "db"):
        assert "ports" not in services[name] and "network_mode" not in services[name]
    assert "11434" not in json.dumps([s.get("ports", []) for s in services.values()])


def test_the_app_and_the_database_have_no_way_out():
    config = compose()
    services, networks = config["services"], config["networks"]
    internal = {name for name, n in networks.items() if (n or {}).get("internal")}
    assert internal == {"inner", "data"}
    assert networks_of(services["app"]) == {"inner", "data"} and networks_of(services["db"]) == {"data"}
    assert "cap_add" not in services["app"] and "cap_add" not in services["db"]
    assert networks_of(services["gate"]) == {"front", "inner"}
    assert [name for name, s in services.items() if "front" in s["networks"]] == ["gate"]
    for name, service in services.items():
        assert (name == "gate" or "extra_hosts" not in service) and not service.get("privileged")
        assert not any("docker.sock" in str(v) for v in service.get("volumes", []))


def test_the_app_asks_the_gate_for_the_one_model_the_gate_allows():
    services = compose()["services"]
    app, gate_env = services["app"]["environment"], services["gate"]["environment"]
    assert app["PA_OLLAMA_BASE_URL"] == "http://ollama:11434" and app["PA_OLLAMA_MODEL"] == MODEL
    assert gate_env["PA_GATE_MODEL"] == MODEL
    inner = services["gate"]["networks"]["inner"]
    assert inner["aliases"] == ["ollama"] and gate_env["PA_GATE_MODEL_BIND"] == inner["ipv4_address"] == "172.30.1.2"
    assert "PA_OIDC_CLIENT_ID" not in app  # guest only: the app needs no way to a sign-in provider


def test_the_gate_runs_with_nothing_it_does_not_need():
    service = compose()["services"]["gate"]
    assert service["read_only"] is True and service["cap_drop"] == ["ALL"]
    assert service["security_opt"] == ["no-new-privileges:true"]
    # root only to set its firewall and to give root up; the serving user is checked below
    assert service["user"] == "0:0" and service["cap_add"] == ["NET_ADMIN", "SETUID", "SETGID"]
    assert service["command"] == ["python", "-E", "-s", "-B", "-u", "/gate/gate.py"]
    assert gate.RUN_AS == 10002
    assert service["healthcheck"]["test"][1:6] == ["setpriv", "--reuid=10002", "--regid=10002", "--clear-groups",
                                                   "--no-new-privs"]
    assert service["volumes"] == ["./gate:/gate:ro"] and service["mem_limit"] and service["pids_limit"]
    # the image the app is built on, by the same digest: nothing else to download
    assert f"FROM {service['image']} AS runtime" in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_the_gates_two_destinations_are_named_where_its_firewall_and_its_proxy_read_them():
    config = compose()
    services = config["services"]
    app_address = services["app"]["networks"]["inner"]["ipv4_address"]
    inner = config["networks"]["inner"]["ipam"]["config"][0]
    assert services["gate"]["extra_hosts"] == ["host.docker.internal:host-gateway", f"app:{app_address}"]
    assert ipaddress.ip_address(app_address) in ipaddress.ip_network(inner["subnet"])
    for fixed in (app_address, services["gate"]["networks"]["inner"]["ipv4_address"]):
        assert ipaddress.ip_address(fixed) not in ipaddress.ip_network(inner["ip_range"])  # never given out again
    assert "@sha256:" in services["db"]["image"]


# --- memory limits ----------------------------------------------------------------------------------------------------

MIB, GIB = 2**20, 2**30


def docker_bytes(value) -> int:
    """What Docker makes of a memory setting such as 1.25g or 256m (binary units, a fraction allowed)."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([bkmg]?)", str(value).strip().lower())
    assert match, f"not a memory size Docker reads: {value!r}"
    return int(float(match.group(1)) * {"": 1, "b": 1, "k": 2**10, "m": MIB, "g": GIB}[match.group(2)])


def test_docker_bytes_reads_sizes_the_way_docker_does():
    assert (docker_bytes("1.25g"), docker_bytes("256m"), docker_bytes("128m"), docker_bytes(1024)) == (
        1342177280, 268435456, 134217728, 1024)
    for odd in ("1 gb", "-1", "g", "1.2.3g"):
        with pytest.raises(AssertionError):
            docker_bytes(odd)


@pytest.mark.parametrize("name, size", [("app", 1280 * MIB), ("db", 256 * MIB), ("gate", 128 * MIB)])  # 1280 MiB = 1.25 GiB
def test_each_container_has_a_hard_memory_cap_and_no_swap(name, size):
    service = compose()["services"][name]
    assert "mem_limit" in service and "memswap_limit" in service, f"{name} needs both a memory and a memory-plus-swap limit"
    assert docker_bytes(service["mem_limit"]) == int(size)
    assert docker_bytes(service["memswap_limit"]) == docker_bytes(service["mem_limit"])  # memory plus swap = memory: no swap
    # a second, different way to set the limit would be read as a conflict or silently win
    assert "memory" not in str(service.get("deploy", {}).get("resources", {})) and "mem_reservation" not in service


def test_the_limits_together_stay_inside_what_the_demo_budgets_for_its_containers():
    limits = sum(docker_bytes(s["mem_limit"]) for s in compose()["services"].values())
    assert limits == (1280 + 256 + 128) * MIB  # 1664 MiB = 1.625 GiB, which fits the 4 GiB virtual machine proposed


def test_both_application_workers_remain_configured():
    app = compose()["services"]["app"]
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    cmd = re.search(r"^CMD (\[.*?\])\s*$", dockerfile, re.M | re.S)
    command = json.loads(re.sub(r"\\\n\s*", "", cmd.group(1)))
    assert command[command.index("--workers") + 1] == "2"
    assert re.search(r"^\s+WEB_CONCURRENCY=2 \\$", dockerfile, re.M)
    # compose must not replace the command or the workers setting
    assert not {"command", "entrypoint"} & set(app) and "WEB_CONCURRENCY" not in app["environment"]
    assert "--reload" not in command


def test_the_memory_limits_left_the_isolation_and_hardening_as_they_were():
    config = compose()
    services = config["services"]
    app, gate, db = services["app"], services["gate"], services["db"]
    # one published port, on this computer only
    assert gate["ports"] == ["127.0.0.1:8080:8080"] and "ports" not in app and "ports" not in db
    # the app and the database stay on internal networks; only the gate is on the front one
    assert {n for n, v in config["networks"].items() if (v or {}).get("internal")} == {"inner", "data"}
    assert networks_of(app) == {"inner", "data"} and networks_of(db) == {"data"} and networks_of(gate) == {"front", "inner"}
    assert app["networks"]["inner"]["ipv4_address"] == "172.30.1.3" and gate["networks"]["inner"]["ipv4_address"] == "172.30.1.2"
    # capabilities
    assert app["cap_drop"] == ["ALL"] and "cap_add" not in app and "cap_add" not in db
    assert gate["cap_drop"] == ["ALL"] and gate["cap_add"] == ["NET_ADMIN", "SETUID", "SETGID"]
    assert app.get("security_opt") == gate.get("security_opt") == ["no-new-privileges:true"]
    assert not any(s.get("privileged") for s in services.values())
    # the gate's read-only root and read-only code mount, and its process limit
    assert gate["read_only"] is True and gate["volumes"] == ["./gate:/gate:ro"] and gate["pids_limit"] == 64
    # the database keeps its named volume at the same place
    assert db["volumes"] == ["pgdata:/var/lib/postgresql"] and "pgdata" in config["volumes"]


# --- the gate's outbound firewall -------------------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def no_test_here_runs_for_ever():
    """A test that goes past two minutes prints every thread's stack and ends the run, instead of hanging it (a
    decoder below once looped for ever on bytes a changed rule made it misread)."""
    faulthandler.dump_traceback_later(120, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def attributes(data: bytes) -> list[tuple[int, bytes]]:
    """Every netlink attribute in the bytes; a length that can't be one is an error, never a loop."""
    found = []
    while data:
        if len(data) < 4:
            raise ValueError("a cut-off attribute")
        length, kind = struct.unpack_from("=HH", data)
        if not 4 <= length <= len(data):
            raise ValueError(f"not an attribute: length {length} of {len(data)} bytes")
        found.append((kind & 0x3FFF, data[4:length]))
        data = data[(length + 3) & ~3:]
    return found


def messages(data: bytes) -> list[tuple[int, int, int, bytes]]:
    """(type, flags, family, attributes) of every netlink message in the batch."""
    found = []
    while data:
        if len(data) < 20:
            raise ValueError("a cut-off message")
        length, kind, flags, _number, _port = struct.unpack_from("=IHHII", data)
        if not 20 <= length <= len(data):
            raise ValueError(f"not a message: length {length} of {len(data)} bytes")
        found.append((kind, flags, data[16], data[20:length]))
        data = data[(length + 3) & ~3:]
    return found


def test_the_decoders_refuse_bytes_that_are_not_encoded_instead_of_looping():
    for decode, junk in ((attributes, bytes(4)), (attributes, b"\x08\x00\x01\x00"), (attributes, b"\x08\x00"),
                         (messages, bytes(20)), (messages, bytes(8)), (messages, struct.pack("=IHHII", 99, 0, 0, 0, 0))):
        with pytest.raises(ValueError):
            decode(junk)


def expressions(rule: bytes) -> list[tuple[str, dict]]:
    out = []
    for _kind, element in attributes(rule):
        parts = dict(attributes(element))
        out.append((parts[1].rstrip(b"\0").decode(), dict(attributes(parts[2]))))
    return out


def meaning(rule: bytes) -> dict:
    """What one rule lets through: {"address": ..., "port": ..., "answers": True}; every rule must end by accepting."""
    steps = expressions(rule)
    assert steps[-1][0] == "immediate", steps
    found = {}
    for index, (name, data) in enumerate(steps):
        if name == "ct":
            found["answers"] = True
        if name == "payload" and steps[index + 1][0] == "cmp":
            value = dict(attributes(steps[index + 1][1][3]))[1]
            offset, base = struct.unpack(">I", data[3])[0], struct.unpack(">I", data[2])[0]
            if (base, offset) == (1, 16):  # the network header's destination address
                found["address"] = str(ipaddress.IPv4Address(value))
            if (base, offset) == (2, 2):  # the transport header's destination port
                found["port"] = struct.unpack(">H", value)[0]
        if name == "meta":
            assert steps[index + 1][0] == "cmp", steps  # the protocol is compared with something
            assert dict(attributes(steps[index + 1][1][3]))[1] == bytes([6])  # TCP
            found["tcp"] = True
    return found


def test_the_firewall_drops_everything_but_answers_ollama_the_app_and_itself():
    change, numbers = egress.batch(egress.rules(("192.168.65.254", 11434), ("172.30.1.3", 8080), "172.30.1.2"))
    sent = messages(change)
    assert [sent[0][0], sent[-1][0]] == [0x10, 0x11]  # one atomic change
    assert len(numbers) == len(sent) - 2 and all(flags & 0x4 for _k, flags, _f, _a in sent[1:-1])
    chains = [(family, dict(attributes(body))) for kind, _f, family, body in sent if kind == 10 << 8 | 3]
    assert [family for family, _chain in chains] == [2, 10]  # IPv4 and IPv6
    for _family, chain in chains:
        assert struct.unpack(">I", chain[5])[0] == 0  # the policy: drop
        assert struct.unpack(">I", dict(attributes(chain[4]))[1])[0] == 3  # on what this container sends
    rules = [(family, meaning(dict(attributes(body))[4])) for kind, _f, family, body in sent if kind == 10 << 8 | 6]
    assert [family for family, _rule in rules] == [2] * 5  # nothing at all is let out over IPv6
    assert [rule for _family, rule in rules] == [
        {"answers": True},
        {"address": "127.0.0.1"},  # not Docker's DNS server at 127.0.0.11
        {"address": "172.30.1.2"},
        {"address": "192.168.65.254", "port": 11434, "tcp": True},
        {"address": "172.30.1.3", "port": 8080, "tcp": True}]


def kernel(monkeypatch, refuse=None, answers=None):
    """Stand in for the kernel's netfilter socket: it answers each message that asks for an answer, one answer to each
    read. refuse: the number of a message it refuses (EPERM); answers: it falls silent after this many. Returns what
    was sent."""
    import types

    sent = []

    class Netlink:
        def __init__(self, *args):
            self.replies = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def settimeout(self, seconds):
            assert seconds <= 10  # it never waits long for an answer

        def sendto(self, data, address):
            sent.append(data)
            offset = 0
            while offset < len(data):
                length, _kind, flags, number, _port = struct.unpack_from("=IHHII", data, offset)
                if flags & 0x4:  # asked to be acknowledged
                    error = -1 if number == refuse else 0
                    self.replies.append(struct.pack("=IHHII", 20, 2, 0, number, 0) + struct.pack("=i", error))
                offset += (length + 3) & ~3

        def recv(self, size):
            if not self.replies or remaining[0] <= 0:
                raise TimeoutError("the kernel did not answer")
            remaining[0] -= 1
            return self.replies.pop(0)

    remaining = [answers if answers is not None else 10 ** 6]
    monkeypatch.setattr(egress, "socket", types.SimpleNamespace(AF_NETLINK=16, SOCK_RAW=3, socket=Netlink))
    return sent


def test_the_firewall_counts_as_set_only_when_the_kernel_acknowledges_every_message(monkeypatch):
    sent = kernel(monkeypatch)
    egress.restrict(("192.168.65.254", 11434), ("172.30.1.3", 8080), "172.30.1.2")  # all acknowledged: no error
    assert len(sent) == 1 and messages(sent[0])  # one atomic change was sent
    for fault, error in ((dict(refuse=2), OSError), (dict(refuse=7), OSError), (dict(answers=3), TimeoutError)):
        kernel(monkeypatch, **fault)
        with pytest.raises(error):  # a refused message, or a silent kernel, is never taken as "set"
            egress.restrict(("192.168.65.254", 11434), ("172.30.1.3", 8080), "172.30.1.2")


def confined(monkeypatch, held="0000000000000000", reachable=(), refuse=False, permitted=None, effective=None,
             uid=None) -> list:
    """Run gate._confine with the system calls recorded instead of made. held: the capabilities the process still has
    (both sets); permitted and effective set one of them alone; uid: who the process is afterwards."""
    done = []

    class Egress:
        def restrict(self, ollama, app, own):
            if refuse:
                raise PermissionError("no CAP_NET_ADMIN")
            done.append(("restrict", ollama, app, own))

        def dropped(self, target):
            done.append(("dropped?", target))
            return target not in reachable

    monkeypatch.setitem(sys.modules, "egress", Egress())
    names = {"host.docker.internal": "192.168.65.254", "app": "172.30.1.3"}
    monkeypatch.setattr(gate.socket, "gethostbyname", names.__getitem__)
    for call in ("setgroups", "setgid", "setuid"):
        monkeypatch.setattr(gate.os, call, lambda value, call=call: done.append((call, value)), raising=False)
    monkeypatch.setattr(gate.os, "getuid", lambda: gate.RUN_AS if uid is None else uid, raising=False)
    status = f"CapPrm:\t{held if permitted is None else permitted}\nCapEff:\t{held if effective is None else effective}\n"
    monkeypatch.setattr(gate, "open", lambda *a, **k: io.StringIO(status), raising=False)
    try:
        done.append(("returned", gate._confine("172.30.1.2")))
    except Exception as exc:
        done.append(("failed", type(exc).__name__))
    return done


def test_the_gate_sets_its_firewall_then_gives_up_root_then_checks(monkeypatch):
    assert confined(monkeypatch) == [
        ("restrict", ("192.168.65.254", 11434), ("172.30.1.3", 8080), "172.30.1.2"),
        ("setgroups", []), ("setgid", 10002), ("setuid", 10002),
        ("dropped?", ("192.168.65.254", 5432)), ("dropped?", ("192.0.2.1", 443)), ("dropped?", ("127.0.0.11", 53)),
        ("returned", ("192.168.65.254", 11434))]


@pytest.mark.parametrize("fault", [
    dict(refuse=True),  # the rules can't be set
    dict(held="00000000000010c0"), dict(permitted="0000000000001000"), dict(effective="0000000000001000"),  # a capability
    dict(uid=0),  # still root
    dict(reachable=[("192.168.65.254", 5432)]), dict(reachable=[("192.0.2.1", 443)]), dict(reachable=[("127.0.0.11", 53)]),
], ids=["no-rules", "both-capability-sets", "permitted-only", "effective-only", "still-root", "host-port-reachable",
        "internet-reachable", "docker-dns-reachable"])
def test_the_gate_does_not_serve_unless_all_of_that_holds(monkeypatch, fault):
    assert confined(monkeypatch, **fault)[-1][0] == "failed"


def test_nothing_listens_before_the_firewall_is_set(monkeypatch):
    def refuse(bind):
        raise RuntimeError("not confined")

    monkeypatch.setattr(gate, "_confine", refuse)
    monkeypatch.setattr(gate, "ModelServer", lambda *a, **k: pytest.fail("the model side was opened"))
    monkeypatch.setattr(gate.signal, "signal", lambda *a: None)
    monkeypatch.setenv("PA_GATE_MODEL_BIND", "172.30.1.2")
    with pytest.raises(RuntimeError, match="not confined"):
        gate.main([])


def test_the_model_tag_is_the_installed_model_with_an_8k_context():
    lines = [line for line in (DEPLOY / "Modelfile").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    assert lines == ["FROM qwen3.5:2b", "PARAMETER num_ctx 8192"]


def test_the_compose_settings_are_ones_the_app_accepts(tmp_path):
    from personal_agent.api.config import load_config

    values = {k: str(v) for k, v in compose()["services"]["app"]["environment"].items()}
    values.update({"PA_SESSION_SECRET": "x" * 40, "PA_API_PUBLIC_URL": "http://localhost:8080",
                   "PA_DATABASE_URL": "postgresql://pa:dummy@db:5432/pa", "PA_MAIN_DATABASE_HOSTS": "main.invalid",
                   "PA_DEMO_ROOT": str(tmp_path), "PA_ENVIRONMENT": "preview"})
    cfg = load_config(values)
    assert cfg.local_model and cfg.model_name == MODEL and cfg.oidc is None
    assert cfg.provider.base_url == "http://ollama:11434/v1"
    assert (cfg.guest.daily_messages, cfg.guest.daily_refunds, cfg.guest.total_daily_messages) == (15, 10, 50)
    assert cfg.guest.policy.pool.daily_tokens == 80_000  # the shared guest budget, unchanged


# --- the app and the gate together ------------------------------------------------------------------------------------

def as_a_model(handler):
    """Answer like Ollama's OpenAI endpoint: a to-do tool call when asked for one, otherwise a few words."""
    seen = json.loads(handler.server.last_body)
    tools = [t["function"]["name"] for t in seen.get("tools") or []]
    asked = " ".join(str(m.get("content") or "") for m in seen["messages"] if m["role"] == "user")
    called = any(m["role"] == "tool" for m in seen["messages"])
    delta = {"role": "assistant", "content": "A short answer."}
    if "add_todo" in tools and "buy stamps" in asked and not called:
        delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {
            "name": "add_todo", "arguments": json.dumps({"title": "buy stamps"})}}]}
    base = {"id": "x", "created": 0, "model": seen["model"]}
    usage = {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}
    finish = "tool_calls" if "tool_calls" in delta else "stop"
    if seen.get("stream"):  # the chat route streams; the agent's own calls don't
        chunks = [{**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta}]},
                  {**base, "object": "chat.completion.chunk", "usage": usage,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
        out = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
        kind = "text/event-stream"
    else:
        message = {"content": None, **delta}
        for call in message.get("tool_calls") or []:
            call.pop("index", None)
        out = json.dumps({**base, "object": "chat.completion", "usage": usage,
                          "choices": [{"index": 0, "message": message, "finish_reason": finish}]}).encode()
        kind = "application/json"
    handler.send_response(200)
    handler.send_header("Content-Type", kind)
    handler.send_header("Content-Length", str(len(out)))
    handler.end_headers()
    handler.wfile.write(out)


def test_every_request_the_app_makes_passes_the_gate(tmp_path, monkeypatch, capsys):
    """The product's own requests (real LiteLLM and CrewAI), through the real gate, to a stand-in: none is refused.
    A library that starts sending another field fails here, not in front of a visitor."""
    from test_guest_mode import environment, rows, send, start
    from test_ollama_provider import OLLAMA

    from personal_agent.api import create_app
    from personal_agent.api.config import load_config

    upstream = Upstream()

    def answer(handler):
        handler.server.last_body = upstream.seen[-1]["body"]
        as_a_model(handler)

    upstream.answer = answer
    with model_gate(upstream.address) as server:
        env = environment(tmp_path, google=False, **{
            **OLLAMA, "PA_OLLAMA_MODEL": MODEL, "PA_OLLAMA_BASE_URL": f"http://127.0.0.1:{server.server_port}",
            "PA_GUEST_DAILY_MESSAGES": "10"})
        monkeypatch.setenv("PA_DEMO_ROOT", env["PA_DEMO_ROOT"])
        cfg = load_config(env)
        app = create_app(cfg)
        try:
            guest = start(app)
            for text in ("tell me something short", "When you get a moment, put buy stamps on my to-do list please.",
                         "what makes a good day?", "plan my day", "help me think about my overdue tasks and notes",
                         "and what about the second one you mentioned?"):
                status, done = send(guest, text)
                assert status == 200 and done["kind"] != "error", (text, done)
            assert rows(cfg, "SELECT input_tokens > 0, output_tokens > 0 FROM pa_usage_totals WHERE scope = 'pool'"
                        ) == [(1, 1)]  # the usage the stream reports arrives through the gate
        finally:
            app.state.chat_hub.close()
            app.state.task_hub.close()
    upstream.close()
    log = capsys.readouterr().out
    assert len(upstream.seen) >= 5 and "model refused" not in log, log[-2000:]
    assert any(json.loads(s["body"]).get("tools") for s in upstream.seen)  # tool turns went through too


def test_the_end_to_end_check_follows_compose_and_never_removes_a_volume():
    spec = importlib.util.spec_from_file_location("demo_e2e", DEPLOY / "e2e.py")
    module = importlib.util.module_from_spec(spec)
    wrote, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = wrote
    app = compose()["services"]["app"]["environment"]
    assert (module.MESSAGES, module.PER_VISITOR, module.MODEL) == (
        int(app["PA_GUEST_DAILY_MESSAGES"]), int(app["PA_GUEST_CREATE_PER_VISITOR"]), app["PA_OLLAMA_MODEL"])
    source = (DEPLOY / "e2e.py").read_text(encoding="utf-8")
    downs = re.findall(r'compose\("down"[^)]*\)', source)
    assert downs and all(call in ('compose("down")', 'compose("down", ok=False)') for call in downs), downs
    for removes in ("--volumes", '"volume"', '"rm"', "prune"):
        assert removes not in source, removes
    # every run uses its own new projects, so it can't touch a volume that is already there
    assert 'Project(f"pa-e2e-{stamp}")' in source and 'Project(f"pa-e2e-restore-{stamp}")' in source
