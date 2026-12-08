"""The native Windows release: the Host allow-list and request body limit (api/security.py), and the setup and start
script (deploy/native/run.py). No Docker, no real database, no outside request."""

from __future__ import annotations

import http.client
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_api_w2 import env_for
from test_guest_mode import OWN, environment
from test_api_w3 import APP, SESSION_SECRET

from personal_agent.api import create_app
from personal_agent.api.config import load_config
from personal_agent.api.security import MAX_REQUEST_BYTES, host_allowed

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "deploy" / "native"


def load_run():
    spec = importlib.util.spec_from_file_location("native_run", NATIVE / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["native_run"] = module
    wrote, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = wrote
    return module


run = load_run()


@pytest.fixture()
def app(tmp_path, monkeypatch):
    env = environment(tmp_path, google=False)
    monkeypatch.setenv("PA_DEMO_ROOT", env["PA_DEMO_ROOT"])
    app = create_app(load_config(env))
    app.state.guests.ensure_schema()
    yield app
    app.state.chat_hub.close()
    app.state.task_hub.close()


def client(app, base=APP) -> TestClient:
    return TestClient(app, base_url=base, raise_server_exceptions=False)


# --- the Host allow-list ----------------------------------------------------------------------------------------------

def test_a_host_header_names_the_public_address_or_this_computer_and_nothing_else():
    public = "https://demo.example.ts.net"
    for good in ("demo.example.ts.net", "DEMO.example.ts.net", "demo.example.ts.net:443", "localhost", "localhost:8000",
                 "127.0.0.1:8000"):
        assert host_allowed(good, public), good
    for bad in ("", "evil.example", "demo.example.ts.net.evil.example", "evil.demo.example.ts.net", "localhost.evil.example",
                "127.0.0.1.nip.io", "0.0.0.0:8000", "192.168.1.5:8000", "[::1]:8000", "localhost:8000:evil"):
        assert not host_allowed(bad, public), bad


def test_a_foreign_host_gets_nothing_but_the_health_check(app):
    foreign = client(app, "http://evil.example")
    for path in ("/api/me", "/auth/options", "/anything"):
        r = foreign.get(path)
        assert r.status_code == 400 and r.json()["error"]["code"] == "bad_host", path
        assert r.headers["X-Frame-Options"] == "DENY" and r.headers["X-Request-ID"]
    r = foreign.post("/auth/guest", headers={"Origin": APP, "X-PA-CSRF": "1"})
    assert r.status_code == 400  # a correct Origin does not make up for a foreign Host
    assert foreign.get("/healthz").status_code == 200


def test_the_apps_own_address_and_this_computer_still_work(app):
    guest = client(app)
    assert guest.post("/auth/guest", headers=OWN).status_code == 201
    assert guest.get("/api/me").status_code == 200
    assert client(app, "http://localhost:8000").get("/auth/options").status_code == 200
    assert client(app, "http://127.0.0.1:8000").get("/auth/options").status_code == 200


def test_with_no_sign_in_configured_the_host_is_not_checked(tmp_path):
    app = create_app(load_config(env_for(tmp_path)))
    try:
        assert client(app, "http://anything.example").get("/healthz").status_code == 200
        assert client(app, "http://anything.example").get("/api/me").status_code == 401
    finally:
        app.state.chat_hub.close()
        app.state.task_hub.close()


# --- the body limit ---------------------------------------------------------------------------------------------------

def test_a_declared_oversized_body_is_refused_before_it_is_read(app):
    guest = client(app)
    assert guest.post("/auth/guest", headers=OWN).status_code == 201
    big = json.dumps({"text": "a" * (MAX_REQUEST_BYTES + 1)})
    r = guest.post("/api/chat/messages", content=big, headers={**OWN, "Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    # the largest message the app itself accepts is far under the limit: refused by the app's own rule, not this one
    r = guest.post("/api/chat/messages", json={"text": "a" * 20_001}, headers=OWN)
    assert r.status_code == 422


@pytest.fixture()
def server(app):
    """The app on a real uvicorn on loopback, so a chunked request arrives as it would from the network."""
    import uvicorn

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", loop="asyncio",
                                           proxy_headers=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    end = time.monotonic() + 30
    while not server.started and time.monotonic() < end:
        time.sleep(0.05)
    yield port
    server.should_exit = True
    thread.join(20)


def chunked(port: int, chunks) -> int:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {"Host": "localhost", "Content-Type": "application/json", "Origin": APP, "X-PA-CSRF": "1",
               "Transfer-Encoding": "chunked"}
    try:
        connection.request("POST", "/auth/guest", body=iter(chunks), headers=headers, encode_chunked=True)
        return connection.getresponse().status
    finally:
        connection.close()


@pytest.mark.loopback
def test_a_body_sent_in_chunks_is_counted_and_refused_past_the_limit(server):
    assert chunked(server, [b"{}"]) == 201  # a small chunked body passes through and the request works
    assert chunked(server, [b"a" * 65536] * 5) == 413  # 320 KB with no declared length


# --- setup ------------------------------------------------------------------------------------------------------------

KEY, PASSWORD = "gsk_demo_not_a_real_key_0123456789", "p@ss word/with:odd#chars%"


def answers(*values):
    left = list(values)
    return lambda prompt="": left.pop(0)


def make(tmp_path, key=KEY, password=PASSWORD, host="ep-main-123456.example.neon.tech", **kw):
    said = []
    config = tmp_path / "private" / "demo.env"
    run.setup(config, ask_secret=answers(password, key), ask=answers(host), say=said.append, **kw)
    return config, "\n".join(said)


def test_setup_writes_the_secrets_to_the_file_and_prints_none_of_them(tmp_path, capsys):
    config, said = make(tmp_path)
    values = run.read_settings(config)
    assert values["GROQ_DEMO_API_KEY"] == KEY and len(values["PA_SESSION_SECRET"]) >= 32
    assert values["PA_DATABASE_URL"] == ("postgresql://pa_demo:p%40ss%20word%2Fwith%3Aodd%23chars%25@127.0.0.1:5432/pa_demo")
    assert values["PA_MAIN_DATABASE_HOSTS"] == "ep-main-123456.example.neon.tech"
    assert not any("CHANGE_ME" in v for v in values.values())
    shown = said + capsys.readouterr().out
    for secret in (KEY, PASSWORD, values["PA_SESSION_SECRET"], "p%40ss"):
        assert secret not in shown
    from psycopg.conninfo import conninfo_to_dict

    assert conninfo_to_dict(values["PA_DATABASE_URL"])["password"] == PASSWORD  # the driver reads it back exactly


def test_setup_never_writes_inside_the_repository_or_over_a_file_unasked(tmp_path):
    for inside in (ROOT / "demo.env", NATIVE / "demo.env", ROOT / "deploy" / ".." / "x.env"):
        with pytest.raises(run.Problem, match="outside the repository"):
            run.setup(inside, ask_secret=answers(), ask=answers())
        assert not inside.resolve().exists()
    config, _ = make(tmp_path)
    before = config.read_text(encoding="utf-8")
    with pytest.raises(run.Problem, match="already exists"):
        run.setup(config, ask_secret=answers(), ask=answers())
    assert config.read_text(encoding="utf-8") == before
    make(tmp_path, force=True)
    assert config.read_text(encoding="utf-8") != before  # a new session secret


def test_setup_refuses_a_database_url_typed_as_the_host_without_repeating_it(tmp_path):
    for bad in ("postgresql://u:hunter2@db.example/x", "db.example:5432", "127.0.0.1", "user@host"):
        with pytest.raises(run.Problem) as refused:
            make(tmp_path / bad[:4].strip(":/"), host=bad)
        assert "hunter2" not in str(refused.value)
    with pytest.raises(run.Problem, match="password"):
        make(tmp_path / "a", password="")
    with pytest.raises(run.Problem, match="Groq API key"):
        make(tmp_path / "b", key="not a key")
    config, said = make(tmp_path / "c", key="", host="")
    assert run.read_settings(config)["PA_MAIN_DATABASE_HOSTS"] == "main-database.invalid" and "--provider ollama" in said


def test_the_template_holds_no_secret():
    values = run.read_settings(NATIVE / "demo.env.example")
    assert values["PA_SESSION_SECRET"] == "CHANGE_ME_SESSION_SECRET"
    assert values["GROQ_DEMO_API_KEY"] == "CHANGE_ME_GROQ_DEMO_KEY"
    assert ":CHANGE_ME_DB_PASSWORD@127.0.0.1:" in values["PA_DATABASE_URL"]
    assert values["PA_GUEST_TRUSTED_PROXIES"] == "none" and "gsk_" not in (NATIVE / "demo.env.example").read_text()
    with pytest.raises(run.Problem, match="PA_DATABASE_URL, PA_MAIN_DATABASE_HOSTS, PA_SESSION_SECRET"):
        run.build_environment({}, values, "ollama")


# --- what the server is given -----------------------------------------------------------------------------------------

def test_the_shells_own_keys_and_settings_never_reach_the_server(tmp_path):
    config, _ = make(tmp_path)
    shell = {"PATH": "x", "PATHEXT": ".EXE", "SYSTEMROOT": "C:/Windows", "GROQ_API_KEY": "owners-own-key",
             "OPENROUTER_API_KEY": "k", "CLOUDFLARE_API_TOKEN": "t", "PA_DATABASE_URL": "postgresql://main",
             "PA_API_ALLOWED_EMAILS": "me@example.com", "PGPASSWORD": "p", "DATABASE_URL": "u"}
    env = run.build_environment(shell, run.read_settings(config))
    assert env["PATH"] == "x" and env["PATHEXT"] == ".EXE" and env["SYSTEMROOT"] == "C:/Windows"
    for name in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "CLOUDFLARE_API_TOKEN", "PA_API_ALLOWED_EMAILS", "PGPASSWORD",
                 "DATABASE_URL"):
        assert name not in env, name
    assert env["PA_DATABASE_URL"].startswith("postgresql://pa_demo:") and env["GROQ_DEMO_API_KEY"] == KEY
    assert env["CREWAI_DISABLE_TRACKING"] == "true" and env["PA_WEB_DIR"].endswith("dist")
    assert Path(env["PA_DEMO_ROOT"]).parts[-2:] == ("PersonalAgent", "data")
    local = run.build_environment(shell, run.read_settings(config), "ollama")
    assert "GROQ_DEMO_API_KEY" not in local and local["PA_OLLAMA_BASE_URL"] == "http://127.0.0.1:11434"


@pytest.mark.parametrize("provider", ["groq", "ollama"])
def test_what_setup_writes_is_a_configuration_the_app_accepts(tmp_path, provider):
    config, _ = make(tmp_path)
    cfg = load_config(run.build_environment({}, run.read_settings(config), provider))
    assert cfg.guest is not None and cfg.local_model == (provider == "ollama")
    assert (cfg.guest.daily_messages, cfg.guest.total_daily_messages) == (15, 50)
    assert cfg.guest.public_url == "http://localhost:8000" and run.port_for(cfg.guest.public_url) == 8000
    assert run.port_for("https://demo.example.ts.net") == 8000 and run.port_for("http://localhost:9000") == 9000


class FakeConnection:
    def __init__(self, *row):
        self.row = row

    def execute(self, sql):
        return self

    def fetchone(self):
        return self.row


def test_only_a_restricted_role_in_its_own_database_is_accepted():
    ok = ("pa_demo", "pa_demo", False, False, False, False, "pa_demo")
    assert run.check_role(FakeConnection(*ok)) == ("pa_demo", "pa_demo")
    for position in (2, 3, 4, 5):  # superuser, create databases, create roles, replication
        row = list(ok)
        row[position] = True
        with pytest.raises(run.Problem, match="administrator rights"):
            run.check_role(FakeConnection(*row))
    with pytest.raises(run.Problem, match="not owned"):
        run.check_role(FakeConnection("pa_demo", "postgres", False, False, False, False, "postgres"))


def test_a_database_that_cannot_be_reached_is_reported_without_its_address():
    with pytest.raises(run.Problem) as refused:
        run.check_database("postgresql://pa_demo:hunter2@127.0.0.1:1/pa_demo")  # nothing listens on port 1
    assert "hunter2" not in str(refused.value) and "127.0.0.1:1" not in str(refused.value)


def test_a_missing_or_broken_settings_file_says_what_to_do(tmp_path):
    with pytest.raises(run.Problem, match="run.py database"):
        run.read_settings(tmp_path / "none.env")
    broken = tmp_path / "x.env"
    broken.write_text("PA_SESSION_SECRET=abc\nthis is not a setting hunter2\n")
    with pytest.raises(run.Problem) as refused:
        run.read_settings(broken)
    assert "Line 2" in str(refused.value) and "hunter2" not in str(refused.value)
    assert SESSION_SECRET  # (imported for the app fixtures' environment)


def test_the_server_is_started_on_this_computer_only_with_one_worker():
    source = (NATIVE / "run.py").read_text(encoding="utf-8")
    call = source[source.index("uvicorn.run("):source.index("uvicorn.run(") + 300]
    assert 'host="127.0.0.1"' in call and "proxy_headers=False" in call and "limit_concurrency=" in call
    assert "workers=" not in call and "0.0.0.0" not in source


# --- the private PostgreSQL ------------------------------------------------------------------------------------------

def test_the_private_instance_never_takes_over_a_folder_it_did_not_make(tmp_path, monkeypatch):
    cluster = run.Cluster(tmp_path)
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: pytest.fail("nothing may be run"))
    cluster.data.mkdir()
    (cluster.data / "PG_VERSION").write_text("16")  # somebody else's cluster: no marker
    (cluster.data / "keep.me").write_text("data")
    assert not cluster.exists()
    with pytest.raises(run.Problem, match="Nothing was touched"):
        cluster.create()
    assert (cluster.data / "keep.me").read_text() == "data" and not cluster.admin_secret.exists()
    with pytest.raises(run.Problem, match="has not been made"):
        cluster.start()
    cluster.stop()  # not ours: nothing is run
    (cluster.data / run.MARKER).write_text("x")
    assert cluster.exists() and cluster.create() is False  # ours and already there: left as it is


def test_only_settings_that_point_at_the_private_instance_make_the_script_manage_it(tmp_path):
    cluster = run.Cluster(tmp_path)
    url = "postgresql://pa_demo:x@127.0.0.1:5433/pa_demo"
    assert run.private_cluster(url, cluster) is None  # not made yet
    cluster.data.mkdir()
    for name in ("PG_VERSION", run.MARKER):
        (cluster.data / name).write_text("16")
    assert run.private_cluster(url, cluster) is cluster
    for other in ("postgresql://pa_demo:x@127.0.0.1:5432/pa_demo", "postgresql://pa_demo:x@db.example:5433/pa_demo",
                  "postgresql://pa_demo:x@localhost:5433/pa_demo"):
        assert run.private_cluster(other, cluster) is None, other


def test_the_groq_key_goes_into_the_settings_file_and_is_never_printed(tmp_path):
    config, _ = make(tmp_path, key="")
    before = run.read_settings(config)
    said = []
    run.set_key(config, ask_secret=lambda prompt: f"  {KEY}  ", say=said.append, models=lambda c, say: True)
    after = run.read_settings(config)
    assert after["GROQ_DEMO_API_KEY"] == KEY and {**before, "GROQ_DEMO_API_KEY": KEY} == after
    assert KEY not in " ".join(said)
    for bad in ("", "short", "two words that are long enough to pass"):
        with pytest.raises(run.Problem):
            run.set_key(config, ask_secret=lambda prompt: bad, say=said.append, models=lambda c, say: True)
    assert run.read_settings(config)["GROQ_DEMO_API_KEY"] == KEY


# --- the local model tag ----------------------------------------------------------------------------------------------

def test_the_model_tag_is_the_installed_model_with_an_8k_context():
    lines = [line for line in (NATIVE / "Modelfile").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    assert lines == ["FROM qwen3.5:2b", "PARAMETER num_ctx 8192"]
    assert run.OLLAMA["PA_OLLAMA_MODEL"] == "qwen3.5:2b-8k"


# --- CrewAI telemetry and trace uploads -------------------------------------------------------------------------------

NETGUARD = Path(__file__).resolve().parent / "w9_netguard"  # refuses and records any attempt to leave this computer
CREW = """
from crewai import Agent, BaseLLM, Crew, Task
class Fake(BaseLLM):
    def call(self, messages, *args, **kwargs):
        return "Final Answer: done"
agent = Agent(role="r", goal="g", backstory="b", llm=Fake(model="fake"))
Crew(agents=[agent], tasks=[Task(description="say done", expected_output="done", agent=agent)]).kickoff()
print("kicked off")
"""
QUIET = ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_TRACKING", "CREWAI_TRACING_ENABLED", "OTEL_SDK_DISABLED")


def clean_environment() -> dict[str, str]:
    """This computer's variables without any of the app's settings or the telemetry switches."""
    return {k: v for k, v in os.environ.items()
            if k not in QUIET and k != "CREWAI_TESTING" and not run.INHERITED.search(k)}


def run_crew(folder: Path, native: bool) -> tuple[subprocess.CompletedProcess, str]:
    """A crew run as the native server would make it (the package imported, run.py's settings and prepared folders),
    or, as a control, with none of those."""
    folder.mkdir(parents=True)
    storage, log = folder / "crewai", folder / "netguard.log"
    env = clean_environment()
    if native:
        env = run.build_environment(env, {})
        env.update({"PA_DEMO_ROOT": str(folder / "data"), "CREWAI_STORAGE_DIR": str(storage)})
        run.prepare(env)
    else:
        storage.mkdir()
        env.update({"CREWAI_STORAGE_DIR": str(storage), "LITELLM_LOCAL_MODEL_COST_MAP": "True"})
    env.update({"PYTHONPATH": str(NETGUARD), "W9_NETGUARD_LOG": str(log)})
    code = ("import personal_agent" + chr(10) if native else "") + CREW
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(folder), capture_output=True, text=True,
                          timeout=300, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
    return done, log.read_text(encoding="utf-8") if log.exists() else ""


def test_a_crew_run_under_the_native_settings_tries_to_reach_nothing(tmp_path):
    done, attempts = run_crew(tmp_path / "native", native=True)
    assert done.returncode == 0 and "kicked off" in done.stdout, done.stderr[-3000:]
    assert attempts == "", attempts
    said = (done.stdout + done.stderr).lower()
    assert "would you like to view" not in said and "trace batch" not in said
    # control: without them the same run does try, so an empty record above means something
    done, attempts = run_crew(tmp_path / "control", native=False)
    assert attempts != "", "the control run recorded nothing: this test can no longer detect telemetry"


def test_the_prepared_folder_stops_crewais_first_run_trace_collection(tmp_path):
    env = clean_environment()
    env.update({"PA_DEMO_ROOT": str(tmp_path / "data"), "CREWAI_STORAGE_DIR": str(tmp_path / "crewai")})
    run.prepare(env)
    env["PYTHONPATH"] = str(NETGUARD)
    code = ("from crewai.events.listeners.tracing import utils as t; "
            "print(t.should_auto_collect_first_time_traces(), t.has_user_declined_tracing(), t.should_enable_tracing())")
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=240)
    assert done.stdout.strip().splitlines()[-1] == "False True False", done.stdout + done.stderr[-2000:]
