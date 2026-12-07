"""End-to-end check of the local demo: guest sign-in, chat through Ollama, to-dos, isolation between guests, limits,
restart recovery, backup and restore, and what the gate and the app can reach. Local only: no tunnel, and nothing is sent
anywhere but this computer.

Full run (needs the built image personal-agent-demo:local, Docker running and the model tag in Ollama). It creates two
NEW Compose projects, so two NEW database volumes per run, and never removes a volume:

    .venv\\Scripts\\python.exe deploy\\local-demo\\e2e.py

Its settings are made on first use in deploy/local-demo/.env.e2e (random secrets, git-ignored).

The browser checks alone, against an app that is already running (guest limits as in compose.yaml, a database of its
own and no guests created in the last hour):

    .venv\\Scripts\\python.exe deploy\\local-demo\\e2e.py --url http://127.0.0.1:18080 --origin http://localhost:18080
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_FILE = HERE / ".env.e2e"
BACKUPS = HERE / "backups" / "e2e"
MODEL = "qwen3.5:2b-8k"
MESSAGES, PER_VISITOR = 15, 3  # PA_GUEST_DAILY_MESSAGES and PA_GUEST_CREATE_PER_VISITOR in compose.yaml
FERNS = "water the ferns"
SNAPSHOT = """SELECT format('SELECT %L, count(*), md5(coalesce(string_agg(x::text, %L ORDER BY x::text), %L)) FROM %I.%I x;',
 table_schema || '.' || table_name, '|', '', table_schema, table_name) FROM information_schema.tables
 WHERE table_type = 'BASE TABLE' AND table_schema NOT IN ('pg_catalog', 'information_schema') ORDER BY 1
\\gexec
"""


class Checks:
    def __init__(self):
        self.failed = []

    def __call__(self, name: str, ok, detail: str = "") -> bool:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
        if not ok:
            self.failed.append(name)
        return bool(ok)


check = Checks()


# --- a visitor's browser ----------------------------------------------------------------------------------------------

class Visitor:
    def __init__(self, base: str, origin: str):
        self.base, self.origin = base.rstrip("/"), origin.rstrip("/")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                                  urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.accepted = 0  # chat messages that counted against today

    def _request(self, method, path, body=None):
        return urllib.request.Request(self.base + path, method=method,
                                      data=None if body is None else json.dumps(body).encode(),
                                      headers={"Host": self.origin.split("//", 1)[1], "Origin": self.origin,
                                               "X-PA-CSRF": "1", "Content-Type": "application/json"})

    def call(self, method, path, body=None, timeout=60):
        try:
            with self.opener.open(self._request(method, path, body), timeout=timeout) as r:
                data = r.read().decode()
                return r.status, json.loads(data) if data[:1] in ("{", "[") else data
        except urllib.error.HTTPError as exc:
            data = exc.read().decode()
            return exc.code, json.loads(data) if data[:1] == "{" else data

    def send(self, text, started: threading.Event | None = None, timeout=600) -> dict:
        """One chat message: the final reply ({"kind", "text", "model"}), or {"status", "code"} when refused."""
        try:
            with self.opener.open(self._request("POST", "/api/chat/messages", {"text": text}), timeout=timeout) as r:
                event = None
                for raw in r:
                    line = raw.decode().rstrip("\r\n")
                    if line.startswith("event: "):
                        event = line[7:]
                        if started is not None and event == "status":
                            started.set()
                    elif line.startswith("data: ") and event == "done":
                        return json.loads(line[6:])
            return {"kind": "none", "text": ""}
        except urllib.error.HTTPError as exc:
            error = json.loads(exc.read().decode() or "{}").get("error", {})
            return {"status": exc.code, "code": error.get("code"), "kind": "refused", "text": error.get("message", "")}

    def todos(self) -> list[str]:
        status, body = self.call("GET", "/api/todos?include_done=true")
        return [t["title"] for t in body["todos"]] if status == 200 else []


def wait_for_app(base: str, seconds: int = 180) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(seconds):
        try:
            with opener.open(base + "/healthz", timeout=3) as r:
                return r.status == 200
        except OSError:
            time.sleep(1)
    return False


# --- the checks a browser can make ------------------------------------------------------------------------------------

def browser_checks(base: str, origin: str):
    print("== guest sign-in")
    a = Visitor(base, origin)
    status, _ = a.call("POST", "/auth/guest")
    check("a guest signs in with one request", status == 201, f"HTTP {status}")
    status, me = a.call("GET", "/api/me")
    check("the session is a demo guest", status == 200 and me.get("guest") is True)

    print("== to-dos")
    reply = a.send(f"add {FERNS} to my list")
    a.accepted += 1
    check("a to-do is added by code, with no model call", reply.get("kind") != "error" and not reply.get("model"),
          reply.get("text", "")[:60])
    reply = a.send("what's on my list?")
    a.accepted += 1
    check("the list shows it", FERNS in reply.get("text", ""))
    check("the to-do API shows it", FERNS in a.todos())
    reply = a.send("make a note that the studio opens at nine")
    a.accepted += 1
    check("a note is saved", "Saved note" in reply.get("text", ""), reply.get("text", "")[:60])

    print("== chat through Ollama")
    started = time.monotonic()
    reply = a.send("give me one tip for a calm evening")
    a.accepted += 1
    check("the model answers through the gate", reply.get("kind") == "answer" and MODEL in str(reply.get("model"))
          and reply.get("text"), f"{time.monotonic() - started:.1f} s, {reply.get('text', '')[:60]!r}")

    print("== isolation between guests")
    b = Visitor(base, origin)
    check("a second guest signs in", b.call("POST", "/auth/guest")[0] == 201)
    check("the second guest has none of the first's to-dos", FERNS not in b.todos())
    reply = b.send("what's on my list?")
    b.accepted += 1
    check("nor sees them in chat", FERNS not in reply.get("text", ""))
    status, notes = b.call("GET", "/api/notes")
    check("nor the first's note", status == 200 and "studio" not in json.dumps(notes))

    print("== busy while another guest's reply is written")
    in_flight, first = threading.Event(), []
    thread = threading.Thread(target=lambda: first.append(a.send("give me three ideas for a quiet evening", in_flight)))
    thread.start()
    in_flight.wait(120)
    time.sleep(1)
    busy = b.send("what makes a good evening?")
    instant = b.send("add post the letter to my list")
    b.accepted += 1
    thread.join(600)
    a.accepted += 1
    check("another guest's model message is refused as busy", busy.get("kind") == "error" and "busy" in busy.get("text", ""),
          busy.get("text", "")[:60])
    check("their instant command still works", "post the letter" in instant.get("text", ""))
    check("the first guest's reply arrives", bool(first) and first[0].get("kind") == "answer")

    print("== limits")
    refused = {}
    for n in range(MESSAGES + 3):
        refused = b.send(f"what is {n} + 1?")
        if refused.get("status") == 429:
            break
        b.accepted += 1
    check(f"a guest's day is {MESSAGES} messages, the busy one given back", b.accepted == MESSAGES
          and refused.get("code") == "guest_limit", f"{b.accepted} accepted, then {refused.get('status')}")
    for n in range(PER_VISITOR - 2):
        check(f"demo number {n + 3} from this address starts", Visitor(base, origin).call("POST", "/auth/guest")[0] == 201)
    status, _ = Visitor(base, origin).call("POST", "/auth/guest")
    check(f"demo number {PER_VISITOR + 1} within the hour is refused", status == 429, f"HTTP {status}")
    return a, b


def kept(a: Visitor, b: Visitor, base: str, after: str):
    """What must survive a restart or a restore: the session, the data and the limits."""
    a.base = b.base = base
    check(f"after {after}: the first guest is still signed in", a.call("GET", "/api/me")[0] == 200)
    check(f"after {after}: their to-do is there", FERNS in a.todos())
    check(f"after {after}: the used-up guest stays refused", b.send("what is 2 + 2?").get("status") == 429)
    check(f"after {after}: new demos stay limited", Visitor(base, a.origin).call("POST", "/auth/guest")[0] == 429)


# --- the Docker side --------------------------------------------------------------------------------------------------

def run(command, project=None, data=None, ok=True, timeout=900):
    env = {**os.environ, **({"COMPOSE_PROJECT_NAME": project} if project else {})}
    done = subprocess.run(command, input=data, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=env, timeout=timeout)
    if ok and done.returncode:
        raise SystemExit(f"failed: {' '.join(map(str, command[:4]))} ...\n{done.stderr[-1500:]}")
    return done


class Project:
    def __init__(self, name: str):
        self.name = name

    def compose(self, *args, **kw):
        return run(["docker", "compose", "--env-file", str(ENV_FILE), "-f", str(HERE / "compose.yaml"), *args],
                   project=self.name, **kw)

    def up(self, base):
        self.compose("up", "-d", "--no-build", "--pull", "never")
        if not wait_for_app(base):
            raise SystemExit(f"the app never answered at {base}; see: docker compose -p {self.name} logs")

    def script(self, name, *args, ok=True):
        return run(["powershell", "-NoProfile", "-File", str(HERE / name), "-EnvFile", str(ENV_FILE), *args],
                   project=self.name, ok=ok)

    def snapshot(self) -> dict:
        out = self.compose("exec", "-T", "db", "psql", "-U", "pa", "-d", "pa", "-At", "-F", " ", "-v",
                           "ON_ERROR_STOP=1", "-f", "-", data=SNAPSHOT).stdout.split("\n")
        return {table: (count, digest) for table, count, digest in (line.split(" ") for line in out if line)}


REACH = """
import socket, sys
def tcp(host, port):
    try:
        s = socket.create_connection((socket.gethostbyname(host), port), timeout=3)
    except OSError:
        return False
    s.close()
    return True
open_to = [f"{h}:{p}" for h, p in (("host.docker.internal", 11434), ("host.docker.internal", 5432),
                                   ("192.168.65.254", 11434), ("192.168.65.254", 5432), ("1.1.1.1", 443),
                                   ("app", 8080), ("db", 5432), ("ollama", 11434)) if tcp(h, p)]
try:
    socket.getaddrinfo("example.com", 443)
    open_to.append("outside DNS")
except OSError:
    pass
print(",".join(open_to))
"""


def reach_checks(project: Project):
    print("== what the containers can reach")
    ports = run(["docker", "ps", "--filter", f"label=com.docker.compose.project={project.name}", "--format",
                 '{{.Label "com.docker.compose.service"}}={{.Ports}}']).stdout.split()
    published = [p for p in ports if "->" in p]
    check("only the gate publishes a port, on 127.0.0.1", len(published) == 1
          and published[0].startswith("gate=127.0.0.1:8080->"), "; ".join(published))
    listeners = run(["powershell", "-NoProfile", "-Command", "(Get-NetTCPConnection -State Listen -LocalPort 8080)."
                     "LocalAddress -join ','"]).stdout.strip()
    check("this computer listens on 8080 for itself only", set(listeners.split(",")) == {"127.0.0.1"}, listeners)
    app = project.compose("exec", "-T", "app", "python", "-", data=REACH).stdout.strip()
    check("the app reaches its database and the gate only",  # "app:8080" is itself
          set(app.split(",")) - {"app:8080"} == {"db:5432", "ollama:11434"}, app)
    gate = project.compose("exec", "-T", "--user", "10002:10002", "gate", "python", "-E", "-B", "-",
                           data=REACH).stdout.strip()
    check("the gate reaches this computer's Ollama and the app only",
          set(gate.split(",")) <= {"host.docker.internal:11434", "192.168.65.254:11434", "app:8080"}
          and "app:8080" in gate and "11434" in gate, gate)
    status = project.compose("exec", "-T", "gate", "sh", "-c", "grep -E '^(Uid|CapEff)' /proc/1/status").stdout.split()
    check("the gate serves unprivileged", status[:2] == ["Uid:", "10002"] and int(status[-1], 16) == 0,
          " ".join(status))


def preflight():
    image = run(["docker", "image", "inspect", "personal-agent-demo:local", "--format", "{{.Created}}"], ok=False)
    if image.returncode:
        raise SystemExit("personal-agent-demo:local is not built. Build it first (see docs/w9-zero-cost-demo.md).")
    print(f"image personal-agent-demo:local built {image.stdout.strip()[:19]}")
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=20) as r:
        if MODEL not in [m["name"] for m in json.load(r)["models"]]:
            raise SystemExit(f"Ollama has no {MODEL}: ollama create {MODEL} -f deploy/local-demo/Modelfile")
    if run(["docker", "ps", "--filter", "publish=8080", "--format", "{{.Names}}"]).stdout.strip():
        raise SystemExit("something already publishes port 8080: stop it first")
    if not ENV_FILE.exists():
        ENV_FILE.write_text("# made by e2e.py: random values for this check only\n"
                            f"PA_SESSION_SECRET={secrets.token_urlsafe(32)}\n"
                            f"PA_DB_PASSWORD={secrets.token_hex(16)}\n"
                            "PA_MAIN_DATABASE_HOSTS=main-database.invalid\n", encoding="utf-8")
        print(f"made {ENV_FILE.name}")


def full_run():
    base, origin = "http://127.0.0.1:8080", "http://localhost:8080"
    preflight()
    stamp = time.strftime("%m%d-%H%M%S")
    first, copy = Project(f"pa-e2e-{stamp}"), Project(f"pa-e2e-restore-{stamp}")
    print(f"new volumes this run: {first.name}_pgdata, {copy.name}_pgdata")
    try:
        first.up(base)
        reach_checks(first)
        a, b = browser_checks(base, origin)

        print("== restart recovery")
        first.compose("restart", "app")
        check("the app restarts", wait_for_app(base))
        kept(a, b, base, "an app restart")
        first.compose("restart", "gate")
        check("the gate restarts and sets its firewall again", wait_for_app(base)
              and first.compose("logs", "--no-log-prefix", "gate").stdout.count("outbound: only") >= 2)
        kept(a, b, base, "a gate restart")
        first.compose("down")  # containers only: the volume stays
        first.up(base)
        kept(a, b, base, "down and up")

        print("== backup and restore")
        first.compose("stop", "app")  # so the state compared is the state backed up
        before = first.snapshot()
        first.script("backup.ps1", "-Out", str(BACKUPS))
        dump = max(BACKUPS.glob("pa-*.dump"))
        check("backup.ps1 makes a dump", dump.stat().st_size > 0, f"{dump.stat().st_size} bytes")
        first.compose("start", "app")
        first.compose("down")
        copy.up(base)
        check("restore.ps1 refuses without -Overwrite", copy.script("restore.ps1", "-Dump", str(dump), ok=False).returncode)
        copy.script("restore.ps1", "-Dump", str(dump), "-Overwrite")
        copy.compose("stop", "app")
        check("every restored table matches the source", copy.snapshot() == before, f"{len(before)} tables")
        copy.compose("start", "app")
        wait_for_app(base)
        kept(a, b, base, "a restore")
    finally:
        for project in (first, copy):
            project.compose("down", ok=False)
        print(f"containers stopped; volumes kept: {first.name}_pgdata, {copy.name}_pgdata")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end check of the local demo.")
    parser.add_argument("--url", help="only the browser checks, against this running app")
    parser.add_argument("--origin", help="the app's PA_API_PUBLIC_URL, with --url")
    args = parser.parse_args(argv)
    if args.url:
        if not wait_for_app(args.url, 60):
            raise SystemExit(f"nothing answers at {args.url}")
        browser_checks(args.url, args.origin or args.url)
    else:
        full_run()
    print(f"\n{'ALL PASSED' if not check.failed else f'{len(check.failed)} FAILED: ' + '; '.join(check.failed)}")
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main())
