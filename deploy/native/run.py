"""Run the demo directly on Windows: no Docker, no WSL. See README.md beside this file.

    .venv\\Scripts\\python.exe deploy\\native\\run.py database              once: private PostgreSQL, role, database, settings
    .venv\\Scripts\\python.exe deploy\\native\\run.py key                   add the Groq key (typed hidden), check the model
    .venv\\Scripts\\python.exe deploy\\native\\run.py db-stop               stop the demo's PostgreSQL if left running
    .venv\\Scripts\\python.exe deploy\\native\\run.py models                does Groq serve the model to the demo's key?
    .venv\\Scripts\\python.exe deploy\\native\\run.py start --check-only    check settings and database, start nothing
    .venv\\Scripts\\python.exe deploy\\native\\run.py start                 serve http://localhost:8000 (Ctrl+C stops)
    .venv\\Scripts\\python.exe deploy\\native\\run.py start --provider ollama

The settings file lives outside the repository (%USERPROFILE%\\PersonalAgent\\demo.env). Secrets are read into this
process only, never into your shell, and never printed: messages name settings, not their values. The server listens on
127.0.0.1 only, with one worker."""

from __future__ import annotations

import argparse
import getpass
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import quote, urlsplit

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEMPLATE = HERE / "demo.env.example"
# In your profile folder, not %LOCALAPPDATA%: Windows silently redirects what a packaged app (such as the Claude desktop
# app) writes under AppData into that app's own folder, where your PowerShell would not find it and removing the app
# would delete it.
DATA = Path(os.environ.get("USERPROFILE") or Path.home()) / "PersonalAgent"
DEFAULT_CONFIG = DATA / "demo.env"
# Settings the app must only ever get from the settings file: anything of these already in the shell is dropped, so the
# demo can't pick up your own keys or another deployment's settings.
INHERITED = re.compile(r"^(PA_|GROQ_|OPENROUTER_|CLOUDFLARE_|OPENAI_|ANTHROPIC_|PG)|^DATABASE_URL$", re.IGNORECASE)
OLLAMA = {"PA_MODEL_PROVIDER": "ollama", "PA_OLLAMA_BASE_URL": "http://127.0.0.1:11434",
          "PA_OLLAMA_MODEL": "qwen3.5:2b-8k", "PA_DEMO_TOKENS_PER_MINUTE": "16000", "PA_GUEST_TOKENS_PER_MINUTE": "8000"}
HOST_NAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?")


class Problem(Exception):
    """Why it can't go on, in words that name settings and never a secret."""


# --- the settings file ------------------------------------------------------------------------------------------------

def read_settings(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise Problem(f"No settings file at {path}. Run:  .venv\\Scripts\\python.exe deploy\\native\\run.py database")
    values = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name.strip()):
            raise Problem(f"Line {number} of the settings file is not NAME=value.")
        values[name.strip()] = value.strip()
    return values


def build_environment(inherited: Mapping[str, str], settings: Mapping[str, str], provider: str | None = None) -> dict[str, str]:
    """What the server runs with: this computer's ordinary variables, then the settings file, then fixed native values."""
    env = {name: value for name, value in inherited.items() if not INHERITED.search(name)}
    env.update(settings)
    if provider == "ollama":
        env.update(OLLAMA)
    elif provider == "groq":
        env["PA_MODEL_PROVIDER"] = "groq"
    if env.get("PA_MODEL_PROVIDER") == "ollama":
        env.pop("GROQ_DEMO_API_KEY", None)  # a local model needs no key, so the server never holds one
    unfilled = sorted(name for name, value in env.items() if name in settings and "CHANGE_ME" in value)
    if unfilled:
        raise Problem("Still to be filled in the settings file: " + ", ".join(unfilled) + ". Run setup again with --force.")
    env.setdefault("PA_WEB_DIR", str(REPO / "web" / "dist"))
    env.setdefault("PA_DEMO_ROOT", str(DATA / "data"))
    env.setdefault("PA_ACCESS_LOG", "on")
    env["CREWAI_STORAGE_DIR"] = str(DATA / "crewai")
    env["CREWAI_DISABLE_TRACKING"] = "true"
    return env


def port_for(public_url: str) -> int:
    """The local port: the public address's own when it is this computer, else 8000 (a tunnel points at it)."""
    parts = urlsplit(public_url)
    if parts.scheme == "http" and (parts.hostname or "") in ("localhost", "127.0.0.1"):
        return parts.port or 80
    return 8000


# --- setup ------------------------------------------------------------------------------------------------------------

def settings_path(config: Path, force: bool) -> Path:
    config = Path(config).resolve()
    if config == REPO or REPO in config.parents:
        raise Problem("Keep the settings file outside the repository: it holds secrets.")
    if config.exists() and not force:
        raise Problem(f"{config} already exists, so nothing was changed. Add --force to replace it.")
    return config


def setup(config: Path = DEFAULT_CONFIG, *, force: bool = False, ask_secret=getpass.getpass, ask=input, say=print,
          db_password: str | None = None, db_port: int = 5432) -> None:
    config = settings_path(config, force)
    say("Typing is hidden for secrets. Nothing you type here is printed or logged.")
    password = db_password or ask_secret("Password you gave the pa_demo database role: ")
    if not password:
        raise Problem("The database password can't be empty. Nothing was written.")
    key = ask_secret("Groq API key made for this demo only (Enter to skip, to use Ollama): ").strip()
    if key and (any(c.isspace() for c in key) or len(key) < 20):
        raise Problem("That doesn't look like a Groq API key. Nothing was written.")
    host = ask("Host name of your MAIN database, so the demo refuses it (Enter if you have none): ").strip()
    if host and not HOST_NAME.fullmatch(host):
        raise Problem("Give only the host name (no postgresql://, user, password, port or path). Nothing was written.")
    if host.lower() in ("localhost", "127.0.0.1"):
        raise Problem("The demo itself uses 127.0.0.1, so that can't also be the host it refuses. Press Enter instead.")
    text = TEMPLATE.read_text(encoding="utf-8")
    for placeholder, value in (("CHANGE_ME_SESSION_SECRET", secrets.token_urlsafe(48)),
                               ("CHANGE_ME_GROQ_DEMO_KEY", key),
                               ("CHANGE_ME_DB_PASSWORD", quote(password, safe="")),
                               ("CHANGE_ME_MAIN_DATABASE_HOST", host or "main-database.invalid")):
        text = text.replace(f"={placeholder}", f"={value}").replace(f":{placeholder}@", f":{value}@")
    text = text.replace("@127.0.0.1:5432/", f"@127.0.0.1:{db_port}/")
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(text, encoding="utf-8", newline="\n")
    say(f"Wrote {config}")
    say("It holds secrets: don't copy it into the repository, a chat or an email.")
    if not key:
        say("No Groq key: start with --provider ollama, or run setup again with --force.")


# --- the demo's own PostgreSQL ----------------------------------------------------------------------------------------
# A second, private instance run with the installed PostgreSQL 16 programs: its own folder, port 5433 on 127.0.0.1 only,
# password sign-in (SCRAM-SHA-256). The PostgreSQL service already on this computer is never signed into or changed.

PG_BIN = Path(os.environ.get("PROGRAMFILES") or r"C:\Program Files") / "PostgreSQL" / "16" / "bin"
PG_PORT = 5433
ROLE = DATABASE = "pa_demo"
MARKER = "personal-agent.cluster"  # written last into a folder this script made: only such a folder is ever managed
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # its own hidden console, so your Ctrl+C never reaches the server


class Cluster:
    def __init__(self, folder: Path = DATA, port: int = PG_PORT, bin_dir: Path = PG_BIN):
        self.folder, self.port, self.bin = Path(folder), port, Path(bin_dir)
        self.data, self.log = self.folder / "pgdata", self.folder / "postgres.log"
        self.admin_secret = self.folder / "postgres-admin.secret"

    def tool(self, name: str) -> str:
        path = self.bin / f"{name}.exe"
        if not path.is_file():
            raise Problem(f"PostgreSQL 16's {name} was not found in {self.bin}.")
        return str(path)

    def exists(self) -> bool:
        return (self.data / MARKER).is_file() and (self.data / "PG_VERSION").is_file()

    def create(self, say=print) -> bool:
        """A new instance, only into a folder that is empty or not there. True when it was made now."""
        if self.exists():
            return False
        if self.data.exists() and (not self.data.is_dir() or any(self.data.iterdir())):
            raise Problem(f"{self.data} already holds something this script did not finish or make. Nothing was touched.")
        password = secrets.token_urlsafe(32)
        self.folder.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=self.folder, prefix="pw-")
        try:
            with os.fdopen(handle, "w") as pwfile:
                pwfile.write(password)
            done = subprocess.run([self.tool("initdb"), "-D", str(self.data), "-U", "postgres", "--auth=scram-sha-256",
                                   f"--pwfile={name}", "-E", "UTF8", "--no-locale"], capture_output=True, text=True,
                                  timeout=300, creationflags=NO_WINDOW)
        finally:
            os.unlink(name)
        if done.returncode:
            raise Problem(f"initdb failed: {done.stderr.strip()[-300:]}")
        with (self.data / "postgresql.conf").open("a", encoding="utf-8") as conf:
            conf.write(f"\n# Personal Agent demo: this computer only\nlisten_addresses = '127.0.0.1'\nport = {self.port}\n"
                       "password_encryption = 'scram-sha-256'\nmax_connections = 40\nshared_buffers = '64MB'\n")
        self.admin_secret.write_text(password, encoding="utf-8")
        (self.data / MARKER).write_text("made by deploy/native/run.py\n", encoding="utf-8")
        say(f"made a new private PostgreSQL in {self.data}")
        return True

    def _ctl(self, *args) -> int:
        # no pipes: on Windows the server would keep them open and the call would never return
        return subprocess.run([self.tool("pg_ctl"), "-D", str(self.data), *args], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
                              creationflags=NO_WINDOW).returncode

    def running(self) -> bool:
        return self._ctl("status") == 0

    def start(self) -> bool:
        """Start it unless it already runs. True when it was started now (so the caller stops it again)."""
        if not self.exists():
            raise Problem("The demo's PostgreSQL has not been made. Run:  run.py database")
        if self.running():
            return False
        if not port_is_free(self.port):
            raise Problem(f"Port {self.port} on this computer is used by something else.")
        if self._ctl("-l", str(self.log), "-w", "-t", "60", "start") != 0 or not self.running():
            raise Problem(f"The demo's PostgreSQL did not start; see {self.log}")
        return True

    def stop(self) -> None:
        if self.exists() and self.running():
            self._ctl("-m", "fast", "-w", "-t", "60", "stop")

    def admin(self):
        import psycopg

        return psycopg.connect(host="127.0.0.1", port=self.port, user="postgres", dbname="postgres", autocommit=True,
                               password=self.admin_secret.read_text(encoding="utf-8").strip(), connect_timeout=10,
                               passfile=os.devnull)


def create_database(admin, say=print) -> str:
    """The restricted role and its database in the private instance, with a new random password (returned). A database
    already there is kept with its data."""
    from psycopg import sql

    role = admin.execute("SELECT rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication FROM pg_catalog.pg_roles "
                         "WHERE rolname = %s", (ROLE,)).fetchone()
    owner = admin.execute("SELECT pg_catalog.pg_get_userbyid(datdba) FROM pg_catalog.pg_database WHERE datname = %s",
                          (DATABASE,)).fetchone()
    if role and role[0]:
        raise Problem(f"The role {ROLE} has administrator rights. Nothing was changed.")
    if owner and owner[0] != ROLE:
        raise Problem(f"The database {DATABASE} belongs to someone else. Nothing was changed.")
    password = secrets.token_urlsafe(32)
    # hashed here, so the password itself is never in a statement the server could log
    hashed = admin.pgconn.encrypt_password(password.encode(), ROLE.encode(), b"scram-sha-256").decode()
    verb = "ALTER ROLE {} WITH PASSWORD {}" if role else (
        "CREATE ROLE {} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD {}")
    admin.execute(sql.SQL(verb).format(sql.Identifier(ROLE), sql.Literal(hashed)))
    say(f"{'gave a new password to' if role else 'created'} the restricted role {ROLE}")
    if owner:
        say(f"kept the existing database {DATABASE}")
    else:
        admin.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(sql.Identifier(DATABASE), sql.Identifier(ROLE)))
        admin.execute(sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(sql.Identifier(DATABASE)))
        say(f"created the database {DATABASE}, owned by {ROLE}")
    return password


def database(config: Path = DEFAULT_CONFIG, *, force: bool = False, say=print, cluster: Cluster | None = None) -> None:
    """Once, with nothing to type: the private instance, its role and database, and the settings file (the Groq key is
    added afterwards with `run.py key`). Every password is made here and never printed."""
    config = settings_path(config, force)  # refused before anything is made
    cluster = cluster or Cluster()
    cluster.create(say)
    started = cluster.start()
    try:
        with cluster.admin() as admin:
            password = create_database(admin, say)
        check_database(f"postgresql://{ROLE}:{quote(password, safe='')}@127.0.0.1:{cluster.port}/{DATABASE}")
        say(f"signed in as {ROLE} to {DATABASE} on 127.0.0.1:{cluster.port}: restricted role, own database")
        setup(config, force=force, ask_secret=lambda prompt: "", ask=lambda prompt: "", say=lambda message: None,
              db_password=password, db_port=cluster.port)
        say(f"wrote the settings file {config}")
        say("Next, add the Groq key:  run.py key")
    finally:
        if started:
            cluster.stop()


def set_key(config: Path = DEFAULT_CONFIG, *, ask_secret=getpass.getpass, say=print, models=None) -> bool:
    """Put the demo's Groq key into the settings file (typed hidden), then ask Groq whether it serves the model."""
    config = Path(config)
    read_settings(config)
    say("A key made for this demo, from a Groq account on the FREE plan (no payment method), so nothing can be charged.")
    key = ask_secret("Groq API key (hidden as you type or paste; then Enter): ").strip()
    if any(c.isspace() for c in key) or len(key) < 20:
        raise Problem("That doesn't look like a Groq API key. Nothing was changed.")
    lines = config.read_text(encoding="utf-8").split("\n")
    changed = [f"GROQ_DEMO_API_KEY={key}" if line.startswith("GROQ_DEMO_API_KEY=") else line for line in lines]
    if changed == lines and f"GROQ_DEMO_API_KEY={key}" not in lines:
        changed.append(f"GROQ_DEMO_API_KEY={key}")
    config.write_text("\n".join(changed), encoding="utf-8", newline="\n")
    say("Saved in the settings file.")
    return (models or check_model)(config, say=say)


def check_model(config: Path = DEFAULT_CONFIG, *, say=print, opener=None) -> bool:
    """Ask Groq which models the demo's key may use (no tokens are used). Prints names only, never the key."""
    import json
    import urllib.error
    import urllib.request

    key = read_settings(Path(config)).get("GROQ_DEMO_API_KEY")
    if not key:
        say("No Groq key in the settings: the model check is skipped.")
        return False
    from personal_agent.demo.config import DEMO_MODEL

    request = urllib.request.Request("https://api.groq.com/openai/v1/models",
                                     headers={"Authorization": f"Bearer {key}", "User-Agent": "personal-agent-setup/1.0"})
    try:
        with (opener or urllib.request.urlopen)(request, timeout=30) as response:
            names = sorted(str(m.get("id")) for m in json.load(response)["data"])
    except urllib.error.HTTPError as exc:
        say(f"Groq refused the key or the request (HTTP {exc.code}).")
        return False
    except (OSError, ValueError, KeyError) as exc:
        say(f"Could not reach Groq ({type(exc).__name__}).")
        return False
    if DEMO_MODEL in names:
        say(f"Groq serves {DEMO_MODEL} to this key.")
        return True
    say(f"Groq does NOT offer {DEMO_MODEL} to this key. Models it offers: " + ", ".join(names))
    return False


# --- start ------------------------------------------------------------------------------------------------------------

def check_role(connection) -> tuple[str, str]:
    """(role, database), refusing anything but a restricted role in a database of its own."""
    row = connection.execute(
        "SELECT current_user, current_database(), r.rolsuper, r.rolcreatedb, r.rolcreaterole, r.rolreplication, "
        "pg_catalog.pg_get_userbyid(d.datdba) FROM pg_catalog.pg_roles r, pg_catalog.pg_database d "
        "WHERE r.rolname = current_user AND d.datname = current_database()").fetchone()
    role, database, superuser, createdb, createrole, replication, owner = row
    if superuser or createdb or createrole or replication:
        raise Problem(f"The database role {role!r} has administrator rights. Use the restricted demo role (README, step 1).")
    if owner != role:
        raise Problem(f"The database {database!r} is not owned by the role {role!r}: give the demo a database of its own "
                      "(README, step 1).")
    return role, database


def check_database(url: str) -> tuple[str, str]:
    import psycopg

    try:
        with psycopg.connect(url, connect_timeout=5) as connection:
            return check_role(connection)
    except psycopg.Error as exc:  # the type only: a driver's message can repeat parts of the address
        raise Problem(f"Can't use the database ({type(exc).__name__}). Is PostgreSQL running, does the demo database exist, "
                      "and is the password the one given to setup?") from None


def port_is_free(port: int) -> bool:
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def prepare(env: Mapping[str, str]) -> None:
    """The folders the server writes to, and CrewAI's first-run question answered "no" (as the Dockerfile does)."""
    Path(env["PA_DEMO_ROOT"]).mkdir(parents=True, exist_ok=True)
    crewai = Path(env["CREWAI_STORAGE_DIR"])
    crewai.mkdir(parents=True, exist_ok=True)
    consent = crewai / ".crewai_user.json"
    if not consent.exists():
        consent.write_text('{"first_execution_done": true, "trace_consent": false}\n', encoding="utf-8")


def start(config: Path = DEFAULT_CONFIG, *, provider: str | None = None, check_only: bool = False, say=print) -> int:
    env = build_environment(os.environ, read_settings(Path(config)), provider)
    if not (Path(env["PA_WEB_DIR"]) / "index.html").is_file():
        raise Problem("The web page isn't built. Run:  cd web; npm run build")
    # this process's own environment from here on: the app reads it, and your shell never sees it
    for name in [n for n in os.environ if INHERITED.search(n)]:
        del os.environ[name]
    os.environ.update(env)
    # Authlib announces a future change of its own on import: nothing to do about it here. Its deprecate module switches
    # that warning back on when imported, so it is imported first and the filter added after.
    import authlib.deprecate  # noqa: F401

    warnings.filterwarnings("ignore", message=r".*httpx.*deprecated.*")
    from personal_agent.api.config import ApiConfigError, load_config

    try:
        cfg = load_config(dict(os.environ))
    except ApiConfigError as exc:
        raise Problem(str(exc)) from None
    if cfg.guest is None or env.get("PA_ENVIRONMENT") != "preview":
        raise Problem("This script runs the guest demo only: PA_GUEST_MODE = on and PA_ENVIRONMENT = preview.")
    cluster = private_cluster(env["PA_DATABASE_URL"])
    started = cluster.start() if cluster else False
    try:
        return _serve(env, cfg, check_only=check_only, say=say)
    finally:
        if started:
            cluster.stop()  # stopped cleanly with the app; the data stays in its folder
            say("The demo's PostgreSQL is stopped.")


def private_cluster(url: str, cluster: Cluster | None = None) -> Cluster | None:
    """The private instance, when the settings point at it (and not at a server managed some other way)."""
    cluster = cluster or Cluster()
    parts = urlsplit(url)
    return cluster if cluster.exists() and parts.hostname == "127.0.0.1" and parts.port == cluster.port else None


def _serve(env: Mapping[str, str], cfg, *, check_only: bool, say) -> int:
    role, database = check_database(env["PA_DATABASE_URL"])
    port = port_for(cfg.guest.public_url)
    if not port_is_free(port):
        raise Problem(f"Port {port} on this computer is already in use (is the demo already running?).")
    prepare(env)
    say(f"model     : {cfg.provider.model} ({'Ollama on this computer' if cfg.local_model else 'Groq, in the cloud'})")
    say(f"database  : {database} as {role} on this computer")
    say(f"address   : {cfg.guest.public_url}  (listening on 127.0.0.1:{port} only)")
    if check_only:
        say("Check only: everything is in order, nothing was started.")
        return 0
    say("Starting. Ctrl+C stops it.")
    import uvicorn

    uvicorn.run("personal_agent.api:create_app", factory=True, host="127.0.0.1", port=port, loop="asyncio",
                proxy_headers=False, access_log=False, limit_concurrency=40, timeout_graceful_shutdown=15)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Personal Agent demo directly on Windows.")
    parser.add_argument("command", choices=("database", "key", "models", "start", "db-stop", "setup"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings file (outside the repository)")
    parser.add_argument("--provider", choices=("groq", "ollama"), help="start: use this model provider this time")
    parser.add_argument("--check-only", action="store_true", help="start: check everything, start nothing")
    parser.add_argument("--force", action="store_true", help="setup: replace an existing settings file")
    args = parser.parse_args(argv)
    try:
        if args.command == "database":
            database(args.config, force=args.force)
            return 0
        if args.command == "key":
            return 0 if set_key(args.config) else 4
        if args.command == "db-stop":
            Cluster().stop()
            print("The demo's PostgreSQL is not running.")
            return 0
        if args.command == "setup":
            setup(args.config, force=args.force)
            return 0
        if args.command == "models":
            return 0 if check_model(args.config) else 4
        return start(args.config, provider=args.provider, check_only=args.check_only)
    except Problem as exc:
        print(f"Can't continue: {exc}", file=sys.stderr)
        return 3
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
