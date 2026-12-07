"""W9 stage 4: the container image, checked WITHOUT Docker (nothing is built, pulled or started in a container).

- The Dockerfile: its stages, user, settings, command, entrypoint and health check, read from the file itself.
- The build context: .dockerignore is applied here with Docker's own matching rules to the real working tree, so a
  secret, a database or a private note can't reach the build, and what the build needs does.
- The image's contents, rehearsed: the package files a wheel would hold (the .py files and the declared data files) are
  copied into a folder of their own, with the React app built from the context's web files; then the Dockerfile's own
  command and health check run there, on this computer, with the Dockerfile's settings and tests/w9_netguard.
- The entrypoint's settings check (api/preflight.py).
- CrewAI: with the image's settings alone, running a crew tries to reach no address.

What this can't show, because it needs an approved image build: that the base images pull, that every package installs
on Linux, and how the container behaves under the host."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import quote

import pytest
from pgtest import fresh_schema, requires_postgres
from test_w9_production import (NETGUARD, Production, assert_clean_stop, assert_no_errors, free_port, session_headers)
from test_w8e_multiworker import BASE_ENV, DROP_ENV

from personal_agent.api import preflight
from personal_agent.api.web import PAGE_CSP

REPO = Path(__file__).resolve().parents[1]
DOCKERFILE = REPO / "Dockerfile"
DOCKERIGNORE = REPO / ".dockerignore"
PRUNE = {".git", ".venv", "node_modules"}  # too big to walk; each is asserted excluded by name below
SECRET_SETTINGS = ("GROQ_DEMO_API_KEY", "GROQ_API_KEY", "PA_SESSION_SECRET", "PA_OIDC_CLIENT_SECRET", "PA_DATABASE_URL",
                   "PA_DEMO_WEB_CONTACT", "OPENROUTER_API_KEY", "CLOUDFLARE_API_TOKEN", "NEON_API_KEY")


# --- reading the Dockerfile ---

def instructions() -> list[tuple[str, str]]:
    joined, pending = [], ""
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue  # Docker drops comment lines, also inside a continued instruction
        if line.rstrip().endswith("\\"):
            pending += line.rstrip()[:-1] + " "
            continue
        full = (pending + line).strip()
        pending = ""
        if full:
            word, _, rest = full.partition(" ")
            joined.append((word.upper(), rest.strip()))
    return joined


def stages() -> list[list[tuple[str, str]]]:
    out: list[list[tuple[str, str]]] = []
    for word, rest in instructions():
        if word == "FROM":
            out.append([])
        assert out, f"{word} before the first FROM"
        out[-1].append((word, rest))
    return out


def runtime() -> list[tuple[str, str]]:
    return stages()[-1]


def only(stage, word: str) -> str:
    found = [rest for w, rest in stage if w == word]
    assert len(found) == 1, f"exactly one {word} expected, found {len(found)}"
    return found[0]


def env_of(stage) -> dict[str, str]:
    env: dict[str, str] = {}
    for word, rest in stage:
        if word == "ENV":
            env.update(part.split("=", 1) for part in shlex.split(rest))
    return env


def command() -> list[str]:
    return json.loads(only(runtime(), "CMD"))


def entrypoint() -> list[str]:
    return json.loads(only(runtime(), "ENTRYPOINT"))


def healthcheck() -> list[str]:
    rest = only(runtime(), "HEALTHCHECK")
    return json.loads(rest[rest.index("CMD") + 3:].strip())


def option(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


# --- .dockerignore, with Docker's rules (moby patternmatcher): the last matching pattern wins; a pattern that matches a
# folder matches everything in it; `**` is any number of folders; `*`, `?` and `[...]` stay inside one name ---

def compile_pattern(pattern: str) -> re.Pattern:
    out, i = "", 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**", i):
            i += 2
            if pattern.startswith("/", i):
                out, i = out + "(?:.*/)?", i + 1
            else:
                out += ".*"
            continue
        if c == "*":
            out += "[^/]*"
        elif c == "?":
            out += "[^/]"
        elif c == "[":
            end = pattern.index("]", i)
            out, i = out + pattern[i:end + 1], end
        else:
            out += re.escape(c)
        i += 1
    return re.compile(out + r"\Z")


def ignore_rules(text: str | None = None) -> list[tuple[bool, re.Pattern]]:
    rules = []
    for line in (DOCKERIGNORE.read_text(encoding="utf-8") if text is None else text).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        keep = line.startswith("!")
        rules.append((keep, compile_pattern(line.lstrip("!").strip().strip("/"))))
    return rules


def in_context(path: str, rules=None) -> bool:
    parts = path.split("/")
    prefixes = ["/".join(parts[:n]) for n in range(1, len(parts) + 1)]
    excluded = False
    for keep, rx in rules or ignore_rules():
        if any(rx.match(p) for p in prefixes):
            excluded = not keep
    return not excluded


@pytest.fixture(scope="module")
def context() -> list[str]:
    """Every file of the working tree that Docker would send to the build."""
    rules, found = ignore_rules(), []
    for folder, names, files in os.walk(REPO):
        names[:] = [n for n in names if n not in PRUNE]
        for name in files:
            path = Path(folder, name).relative_to(REPO).as_posix()
            if in_context(path, rules):
                found.append(path)
    return sorted(found)


def test_the_matcher_follows_dockers_rules():
    rules = ignore_rules("**\n!src/**\n**/__pycache__\n**/*.py[cod]\n!web/package.json\n")
    assert in_context("src/p/a.py", rules) and in_context("src/p/q/data.json", rules)
    assert in_context("web/package.json", rules)
    for path in ("a", "docs/x.md", "web/other.json", "srcs/a.py", "src/p/__pycache__/a.cpython-312.pyc", "src/p/a.pyc",
                 "web/package.json.bak", "x/src/a.py"):
        assert not in_context(path, rules), path
    later_wins = ignore_rules("!a/b\na\n")
    assert not in_context("a/b", later_wins)


# --- the Dockerfile ---

def test_a_node_stage_builds_the_web_app_and_a_python_312_stage_runs_it():
    froms = [rest for w, rest in instructions() if w == "FROM"]
    assert re.fullmatch(r"node:22[\w.-]*@sha256:[0-9a-f]{64} AS web", froms[0]), froms
    assert re.fullmatch(r"python:3\.12[\w.-]*@sha256:[0-9a-f]{64} AS runtime", froms[-1]), froms
    assert all(":latest" not in f and "@sha256:" in f.split()[0] for f in froms), "every base image is pinned"
    assert len({f.split()[0] for f in froms if f.startswith("python:")}) == 1, "build and runtime share one base"
    web = stages()[0]
    runs = [rest for w, rest in web if w == "RUN"]
    assert runs == ["npm ci --ignore-scripts --no-audit --no-fund", "npm run build"]
    assert "--from=web /build/web/dist /app/web" in [rest for w, rest in runtime() if w == "COPY"]


def test_the_project_is_installed_with_its_api_and_postgres_extras_and_the_constraints():
    runs = " ".join(rest for stage in stages()[1:] for w, rest in stage if w == "RUN")
    assert 'pip install -c constraints.txt ".[api,postgres]"' in runs
    assert " -e " not in runs and "pip install -e" not in runs


def test_the_app_runs_as_an_unprivileged_user_that_owns_only_its_home_and_data():
    stage = runtime()
    assert only(stage, "USER") == "10001:10001"
    setup = [rest for w, rest in stage if w == "RUN"][0]
    assert "useradd" in setup and "--uid 10001" in setup and "--shell /usr/sbin/nologin" in setup
    assert "chown -R app:app /var/lib/personal-agent /home/app" in setup
    assert setup.count("chown") == 1, "the code, the web build and the packages stay root's"
    assert not any("--chown" in rest for w, rest in stage if w == "COPY")
    words = [w for w, _ in stage]
    assert words.index("USER") > max(i for i, w in enumerate(words) if w == "COPY")
    env = env_of(stage)
    assert env["PA_DEMO_ROOT"] == "/var/lib/personal-agent" and env["HOME"] == "/home/app"


def test_the_runtime_settings_are_set():
    env = env_of(runtime())
    assert env["WEB_CONCURRENCY"] == "2" and env["PA_ACCESS_LOG"] == "on"
    assert env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    assert env["PA_ENVIRONMENT"] == "preview", "the database guard is on unless the host says otherwise"
    assert env["PA_WEB_DIR"] == "/app/web"
    assert env["CREWAI_DISABLE_TELEMETRY"] == env["CREWAI_DISABLE_TRACKING"] == env["OTEL_SDK_DISABLED"] == "true"
    assert env["CREWAI_TRACING_ENABLED"] == "false" and env["CREWAI_STORAGE_DIR"].startswith("/home/app/")


def test_the_dockerfile_holds_no_secret_and_takes_none_as_a_build_argument():
    words = [w for w, _ in instructions()]
    assert "ARG" not in words and "ADD" not in words
    for stage in stages():
        assert not set(env_of(stage)) & set(SECRET_SETTINGS)
        assert not [k for k in env_of(stage) if re.search(r"KEY|SECRET|PASSWORD|TOKEN|DATABASE_URL", k)]
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert not re.search(r"gsk_|GOCSPX|postgres(ql)?://|BEGIN [A-Z ]*PRIVATE KEY", text)
    assert "git archive" not in text


def test_the_command_is_the_production_command_after_the_settings_check():
    assert entrypoint() == ["python", "-m", "personal_agent.api.preflight"]
    cmd = command()
    assert cmd[:2] == ["uvicorn", "personal_agent.api:create_app"]
    assert "--factory" in cmd and "--no-access-log" in cmd
    assert "--no-proxy-headers" in cmd  # only the app reads X-Forwarded-For, from trusted proxies (api/guests.py)
    assert option(cmd, "--workers") == "2" == env_of(runtime())["WEB_CONCURRENCY"]
    assert option(cmd, "--timeout-worker-healthcheck") == "30"
    assert option(cmd, "--timeout-graceful-shutdown") == "15"
    assert option(cmd, "--loop") == "asyncio"
    assert option(cmd, "--host") == "0.0.0.0" and option(cmd, "--port") == "8080"
    assert "--reload" not in cmd


def test_the_health_check_asks_healthz_on_the_port_that_is_served():
    check = healthcheck()
    assert check[:2] == ["python", "-c"] and "http://127.0.0.1:8080/healthz" in check[2]
    assert only(runtime(), "EXPOSE") == option(command(), "--port") == "8080"
    assert "--start-period=" in only(runtime(), "HEALTHCHECK")


def test_every_copied_source_exists_and_is_in_the_build_context(context):
    for stage in stages():
        for word, rest in stage:
            if word != "COPY" or rest.startswith("--from="):
                continue
            *sources, _target = rest.split()
            for source in sources:
                assert source not in (".", "./", "*"), "nothing is copied wholesale"
                assert (REPO / source).exists(), source
                assert any(p == source or p.startswith(source.rstrip("/") + "/") for p in context), source


# --- the build context ---

PRIVATE = [
    ".env", ".env.local", ".env.example", "src/personal_agent/.env", "web/.env", "web/.env.production",
    "web/src/.env.local", ".streamlit/secrets.toml", "src/personal_agent/secrets.toml", "config/secrets.toml",
    "src/personal_agent/key.pem", "web/src/server.key", "web/public/id.pem",
    "data/cloudflare-usage-ledger.jsonl", "src/personal_agent/ledger.jsonl", "workspace/todos.db",
    "workspace/notes/private.md", "src/personal_agent/demo/shared.db", "src/x.db-wal", "src/x.sqlite3",
    "docs/g0-foundations-plan.md", "docs/general-assistant-audit.md", "docs/h1-staging-verification.md",
    "docs/w9-staging-runbook.md", ".claude/settings.local.json", ".claude/launch.json", ".git/config", "AGENTS.md",
    "web/AGENTS.md", "web/dev/fake_api.py", "web/dist/index.html", "web/node_modules/react/index.js",
    ".venv/pyvenv.cfg", "ui-astryx/src/main.tsx", "ui-astryx/node_modules/x.js", "tests/test_w9_docker.py",
    "benchmarks/evidence/g06.json", "evals/cases.json", "scripts/staging_check.py", "demo/streamlit_app.py",
    "src/personal_agent/__pycache__/config.cpython-312.pyc", "src/personal_agent.egg-info/PKG-INFO",
    "src/server.log", "README.md", "CHANGELOG.md",
]


@pytest.mark.parametrize("path", PRIVATE)
def test_private_files_stay_out_of_the_build(path):
    assert not in_context(path), path


def test_the_working_trees_context_holds_only_the_package_the_web_sources_and_their_manifests(context):
    allowed_top = {"pyproject.toml", "constraints.txt", "LICENSE", "web/package.json", "web/package-lock.json",
                   "web/index.html", "web/vite.config.ts", "web/tsconfig.json", "web/tsconfig.app.json",
                   "web/tsconfig.node.json"}
    other = [p for p in context if p not in allowed_top and not p.startswith(("src/personal_agent/", "web/src/",
                                                                              "web/public/"))]
    assert other == [], other
    assert allowed_top <= set(context)
    for needed in ("src/personal_agent/__init__.py", "src/personal_agent/api/preflight.py",
                   "src/personal_agent/api/database_guard.py", "src/personal_agent/api/chat_runs.py",
                   "src/personal_agent/demo/seed.json", "web/src/main.tsx", "web/src/system-fonts.css",
                   "web/public/favicon.svg"):
        assert needed in context, needed


SECRET_SHAPES = {
    "a Groq key": r"gsk_[A-Za-z0-9]{40,}",
    "a Google client secret": r"GOCSPX-[A-Za-z0-9_-]{20,}",
    "a private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----\s+[A-Za-z0-9+/]{40,}",
    "a database URL with a password": r"postgres(?:ql)?://[^\s:@/'\"{}<>]+:[^\s:@/'\"{}<>*]{6,}@(?!localhost|127\.0\.0\.1)[\w-]+\.",
    "a Neon password": r"npg_[A-Za-z0-9]{10,}",
    "an AWS access key": r"AKIA[0-9A-Z]{16}",
    "a signed token": r"eyJ[A-Za-z0-9_-]{20,}\.eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}",
}


def test_nothing_shaped_like_a_real_secret_is_in_the_build_context(context):
    """Reports file names and the kind only, never the matched text."""
    found = []
    for path in context:
        text = (REPO / path).read_text(encoding="utf-8", errors="replace")
        for kind, shape in SECRET_SHAPES.items():
            for match in re.finditer(shape, text):
                if not re.search(r"test|fake|not.?a.?real|example|placeholder|x{8}|0{8}", match.group(0), re.I):
                    found.append(f"{path}: {kind}")
    assert found == [], found


# --- the package and the web manifest ---

def test_every_data_file_in_the_package_is_declared_as_package_data(context):
    """A file that isn't .py and isn't declared would be missing from the installed package (the image)."""
    declared = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    data = [p for p in context if p.startswith("src/") and not p.endswith(".py")]
    assert data, "the package has data files to check"
    for path in data:
        package = ".".join(Path(path).parent.parts[1:])
        assert any(fnmatch.fnmatch(Path(path).name, shape) for shape in declared.get(package, [])), path


def test_the_lockfile_matches_the_manifest_and_names_only_the_public_registry():
    manifest = json.loads((REPO / "web" / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((REPO / "web" / "package-lock.json").read_text(encoding="utf-8"))
    root = lock["packages"][""]
    for section in ("dependencies", "devDependencies"):
        assert root.get(section, {}) == manifest.get(section, {}), f"npm ci would refuse: {section} differ"
    hosts = {p["resolved"].split("/")[2] for p in lock["packages"].values() if p.get("resolved")}
    assert hosts == {"registry.npmjs.org"}
    assert "node_modules/@rolldown/binding-linux-x64-gnu" in lock["packages"], "the build's Linux binary is locked"


# --- the entrypoint's settings check ---

def settings(tmp_path, **extra) -> dict:
    """A complete, test-only configuration on a SQLite file with the shared limits in it."""
    env = {k: v for k, v in BASE_ENV.items() if not k.startswith("W8E_")}
    env.update({"PA_DEMO_ROOT": str(tmp_path / "root"), "PA_DATABASE_PATH": str(tmp_path / "shared.db"),
                "WEB_CONCURRENCY": "2"})
    env.update(extra)
    return {k: v for k, v in env.items() if v is not None}


def run_preflight(monkeypatch, env: dict, argv: list[str]):
    ran: list[list[str]] = []
    for name in list(os.environ):
        if name.startswith(("PA_", "GROQ", "WEB_CONCURRENCY")):
            monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(os, "execvp", lambda program, args: ran.append([program, *args]))
    return preflight.main(argv), ran


def test_good_settings_become_the_command_it_was_given(tmp_path, monkeypatch, capsys):
    code, ran = run_preflight(monkeypatch, settings(tmp_path), command())
    assert code == 0 and ran == [["uvicorn", *command()]]
    assert capsys.readouterr().err == ""


MAIN = "ep-main-endpoint-654321.c-9.us-east-2.aws.neon.tech"
BAD = {
    "preview on the main endpoint": {"PA_ENVIRONMENT": "preview", "PA_DATABASE_PATH": None,
                                     "PA_DATABASE_URL": f"postgresql://u:SECRETPASS-9@{MAIN}/db",
                                     "PA_PREVIEW_DATABASE_HOST": "ep-cool-preview-123456.c-9.us-east-2.aws.neon.tech",
                                     "PA_MAIN_DATABASE_HOSTS": MAIN},
    "the image's preview default without the guard's settings": {"PA_ENVIRONMENT": "preview"},
    "no model key": {"GROQ_DEMO_API_KEY": None},
    "a short session secret": {"PA_SESSION_SECRET": "short", "PA_OIDC_CLIENT_SECRET": "w8e-secret-value-000"},
    "files-and-memory limits": {"PA_SHARED_STATE": "local", "WEB_CONCURRENCY": "1"},
}


@pytest.mark.parametrize("name", BAD)
def test_bad_settings_exit_3_before_the_server_starts_and_show_no_value(tmp_path, monkeypatch, capsys, name):
    env = settings(tmp_path, **BAD[name])
    code, ran = run_preflight(monkeypatch, env, command())
    output = capsys.readouterr()
    assert code == 3 and ran == [], output.err
    assert output.err.startswith("The API can't start: ")
    for value in ("SECRETPASS-9", MAIN, "ep-cool-preview", env.get("PA_SESSION_SECRET") or "none",
                  env.get("GROQ_DEMO_API_KEY") or "none"):
        assert value not in output.err + output.out


def test_the_check_reads_the_worker_count_from_the_command():
    assert preflight.worker_count(command()) == 2
    assert preflight.worker_count(["uvicorn", "x", "--workers=3"]) == 3
    assert preflight.worker_count(["uvicorn", "x"]) == 1 == preflight.worker_count(["uvicorn", "--workers", "many"])


def test_run_as_a_module_a_refusal_exits_3(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV and not k.startswith("PA_")}
    env.update(settings(tmp_path, PA_ENVIRONMENT="preview"))
    done = subprocess.run([sys.executable, "-m", "personal_agent.api.preflight", "never-run"], env=env, cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 3 and "The API can't start" in done.stderr and "Traceback" not in done.stderr


# --- the image, rehearsed on this computer ---

def copy_into(paths: list[str], target: Path, strip: str) -> None:
    for path in paths:
        destination = target / path[len(strip):]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / path, destination)


def link_folder(link: Path, target: Path) -> None:
    if os.name == "nt":  # a directory junction needs no special right
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.fixture(scope="module")
def image(context, tmp_path_factory):
    """(installed package folder, built web folder), made only from files in the build context. The web app is built
    with the dependencies already in web/node_modules (the image runs `npm ci`; nothing is downloaded here)."""
    npm = shutil.which("npm")
    modules = REPO / "web" / "node_modules"
    if npm is None or not modules.is_dir():
        pytest.skip("npm and web/node_modules are needed to rehearse the web build")
    root = tmp_path_factory.mktemp("image")
    packages, web = root / "site-packages", root / "web"
    declared = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    installed = [p for p in context if p.startswith("src/") and (
        p.endswith(".py") or any(fnmatch.fnmatch(Path(p).name, s)
                                 for s in declared.get(".".join(Path(p).parent.parts[1:]), [])))]
    copy_into(installed, packages, "src/")
    copy_into([p for p in context if p.startswith("web/")], web, "web/")
    link_folder(web / "node_modules", modules)
    try:
        built = subprocess.run([npm, "run", "build"], cwd=str(web), capture_output=True, text=True, timeout=600,
                               encoding="utf-8", errors="replace")
        assert built.returncode == 0, built.stdout[-3000:] + built.stderr[-3000:]
        assert (web / "dist" / "index.html").is_file() and list((web / "dist" / "assets").glob("*.js"))
        yield packages, web / "dist"
    finally:
        # remove the link itself first, so cleaning the temporary folder can never reach into web/node_modules
        if (web / "node_modules").exists():
            os.rmdir(web / "node_modules") if os.name == "nt" else (web / "node_modules").unlink()


def container_env(image, tmp_path, **extra) -> dict:
    """The Dockerfile's own settings, with this computer's folders where the image has its own, plus the test-only
    settings a host would provide."""
    packages, dist = image
    storage = tmp_path / "crewai"
    storage.mkdir(exist_ok=True)
    (storage / ".crewai_user.json").write_text(seeded_answer(), encoding="utf-8")
    env = {k: v for k, v in env_of(runtime()).items() if k not in ("PATH", "HOME")}
    env.update({"PA_WEB_DIR": str(dist), "PA_DEMO_ROOT": str(tmp_path / "data"), "CREWAI_STORAGE_DIR": str(storage),
                "PYTHONPATH": os.pathsep.join([str(NETGUARD), str(packages)])})
    env.update(extra)
    return env


def seeded_answer() -> str:
    """The file the Dockerfile writes to answer CrewAI's first-run question in advance."""
    setup = [rest for w, rest in runtime() if w == "RUN"][0]
    return re.search(r"printf '(\{.*?\})\\n' > /home/app/\.crewai/\.crewai_user\.json", setup).group(1)


def as_here(cmd: list[str], port: str) -> list[str]:
    """The Dockerfile's command with this interpreter and a free port on this computer only."""
    cmd = list(cmd)
    cmd[cmd.index("--host") + 1] = "127.0.0.1"
    cmd[cmd.index("--port") + 1] = port
    return [sys.executable, "-m", *cmd]


@pytest.fixture()
def container(tmp_path):
    made: list[Production] = []

    def start(image, env: dict) -> Production:
        server = Production(tmp_path, env=env, command=as_here(command(), "{port}"), cwd=image[0].parent)
        made.append(server)
        # the entrypoint first, as in the container (on Windows exec can't keep the process, so it runs separately)
        checked = subprocess.run([sys.executable, "-m", "personal_agent.api.preflight"], env=server.env,
                                 cwd=str(image[0].parent), capture_output=True, text=True, timeout=120)
        assert checked.returncode == 0, checked.stderr
        return server

    yield start
    for server in made:
        server.close()


def run_healthcheck(port: int) -> subprocess.CompletedProcess:
    program, flag, code = healthcheck()
    assert program == "python"
    return subprocess.run([sys.executable, flag, code.replace(":8080/", f":{port}/")], capture_output=True, text=True,
                          timeout=60)


def serves_the_app(server: Production, image) -> None:
    server.ready()
    assert run_healthcheck(server.port).returncode == 0
    page = server.get("/")
    assert page.status_code == 200 and page.headers["content-security-policy"] == PAGE_CSP
    script = re.search(r'src="(/assets/[^"]+\.js)"', page.text).group(1)
    assert server.get(script).status_code == 200
    assert server.get("/api/me").status_code == 401
    assert server.get("/api/me", headers=session_headers()).status_code == 200
    # a person's own data on the shared database, including the seeded engine (seed.json must be in the package)
    assert server.get("/api/todos", headers=session_headers()).status_code == 200
    ids = server.request_ids("/api/me", session_headers())
    pids = server.serving_pids()
    assert len(pids) == 2 and server.pids_for(ids) == set(pids), server.text()[-3000:]


def test_the_installed_package_alone_is_what_runs(image, tmp_path):
    env = {**os.environ, **container_env(image, tmp_path)}
    found = subprocess.run([sys.executable, "-c", "import personal_agent; print(personal_agent.__file__)"], env=env,
                           cwd=str(image[0].parent), capture_output=True, text=True, timeout=120)
    assert Path(found.stdout.strip()).is_relative_to(image[0]), found.stdout + found.stderr
    seeded = subprocess.run([sys.executable, "-c",
                             "import os, tempfile; from pathlib import Path; from personal_agent.demo import sandbox; "
                             "p = sandbox.new_sandbox(sandbox.demo_root()); print((p / 'todos.db').is_file())"],
                            env=env, cwd=str(image[0].parent), capture_output=True, text=True, timeout=240)
    assert seeded.stdout.strip() == "True", seeded.stderr[-3000:]


@pytest.mark.loopback  # talks to the server it started, on 127.0.0.1 only
def test_the_containers_command_serves_the_app_and_stops_cleanly(image, container, tmp_path):
    # SQLite here, so the preview guard (PostgreSQL only) is set aside; the next test runs it as the image has it
    server = container(image, container_env(image, tmp_path, PA_ENVIRONMENT="local",
                                            PA_DATABASE_PATH=str(tmp_path / "shared.db")))
    serves_the_app(server, image)
    starts = [x for x in server.lines() if x.get("event") == "startup" and x["pid"] in server.serving_pids()]
    assert all(x["web"] is True and x["sweeper"] is True and x["shared_state"] == "database" for x in starts)
    assert server.netguard() == [], "nothing tried to reach another computer"
    assert_no_errors(server)
    assert_clean_stop(server, server.serving_pids())


@pytest.mark.loopback
@pytest.mark.postgres
@requires_postgres
def test_the_containers_command_with_the_preview_guard_on_postgresql(image, container, tmp_path):
    with fresh_schema() as (url, schema):
        options = quote(f"-c search_path={schema}", safe="")
        server = container(image, container_env(
            image, tmp_path, PA_DATABASE_URL=f"{url}?options={options}", PA_PREVIEW_DATABASE_HOST="127.0.0.1",
            PA_MAIN_DATABASE_HOSTS="main-database-that-does-not-exist", PA_API_ALLOWED_EMAILS="@example.test"))
        assert server.env["PA_ENVIRONMENT"] == "preview"  # the image's own value
        serves_the_app(server, image)
        starts = [x for x in server.lines() if x.get("event") == "startup" and x["pid"] in server.serving_pids()]
        assert all(x["database_guard"] == "passed" and x["environment"] == "preview" for x in starts)
        assert server.netguard() == []
        assert_no_errors(server)
        assert_clean_stop(server, server.serving_pids())


def test_the_health_check_fails_when_nothing_answers():
    assert run_healthcheck(free_port()).returncode != 0


# --- CrewAI telemetry and trace uploads ---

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


def run_crew(tmp_path, name: str, env_extra: dict, answered: bool) -> tuple[subprocess.CompletedProcess, str]:
    """A crew run WITHOUT importing personal_agent (which also switches telemetry off): only the given settings count.
    tests/w9_netguard refuses and records any attempt to reach another computer."""
    folder = tmp_path / name
    storage = folder / "crewai"
    storage.mkdir(parents=True)
    if answered:
        (storage / ".crewai_user.json").write_text(seeded_answer(), encoding="utf-8")
    log = folder / "netguard.log"
    env = {k: v for k, v in os.environ.items() if k not in QUIET and k not in DROP_ENV and k != "CREWAI_TESTING"}
    env.update({"PYTHONPATH": str(NETGUARD), "W9_NETGUARD_LOG": str(log), "CREWAI_STORAGE_DIR": str(storage),
                "LITELLM_LOCAL_MODEL_COST_MAP": "True", **env_extra})
    done = subprocess.run([sys.executable, "-c", CREW], env=env, cwd=str(folder), capture_output=True, text=True,
                          timeout=300, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
    return done, log.read_text(encoding="utf-8") if log.exists() else ""


def test_with_the_images_settings_a_crew_run_tries_to_reach_nothing(tmp_path):
    quiet = {k: v for k, v in env_of(runtime()).items() if k in QUIET}
    assert set(quiet) == set(QUIET)
    done, attempts = run_crew(tmp_path, "image", quiet, answered=True)
    assert done.returncode == 0 and "kicked off" in done.stdout, done.stderr[-3000:]
    assert attempts == "", attempts
    said = (done.stdout + done.stderr).lower()
    assert "would you like to view" not in said and "trace batch" not in said
    # control: without them the same run does try, so an empty record above means something
    done, attempts = run_crew(tmp_path, "control", {}, answered=False)
    assert attempts != "", "the control run recorded nothing: this test can no longer detect telemetry"


def test_the_seeded_answer_stops_crewais_first_run_trace_collection(tmp_path):
    storage = tmp_path / "crewai"
    storage.mkdir()
    (storage / ".crewai_user.json").write_text(seeded_answer(), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in QUIET and k != "CREWAI_TESTING"}
    env.update({"CREWAI_STORAGE_DIR": str(storage), "PYTHONPATH": str(NETGUARD)})
    code = ("from crewai.events.listeners.tracing import utils as t; "
            "print(t.should_auto_collect_first_time_traces(), t.has_user_declined_tracing(), t.should_enable_tracing())")
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=240)
    assert done.stdout.strip().splitlines()[-1] == "False True False", done.stdout + done.stderr[-2000:]
