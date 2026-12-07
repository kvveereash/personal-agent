"""W9 stage 4: the preview's Fly.io settings (fly.toml), checked offline. Nothing is deployed and flyctl isn't used.

- It matches the image: the port, the stop signal and the time given to stop, the health check, one machine kept up.
- It holds no secret, host name of a database or email address, and doesn't override the image's safety settings or
  its command.
- The image's settings plus fly.toml's plus the secrets it names make a configuration the entrypoint accepts; leaving
  out any one of them is refused (the allowlist included)."""

from __future__ import annotations

import re
import tomllib

import pytest
from test_w9_docker import (QUIET, REPO, SECRET_SHAPES, command, env_of, option, only, runtime)

from personal_agent.api import preflight

FLY = REPO / "fly.toml"


@pytest.fixture(scope="module")
def fly() -> dict:
    return tomllib.loads(FLY.read_text(encoding="utf-8"))


def named_secrets() -> list[str]:
    """The names listed in the file's header comment."""
    return re.findall(r"^#   ([A-Z][A-Z0-9_]+)\s", FLY.read_text(encoding="utf-8"), re.MULTILINE)


def seconds(value: str) -> int:
    assert re.fullmatch(r"\d+s", value), value
    return int(value[:-1])


def test_it_serves_the_images_port_over_https_and_checks_healthz(fly):
    service = fly["http_service"]
    assert str(service["internal_port"]) == option(command(), "--port") == only(runtime(), "EXPOSE")
    assert service["force_https"] is True
    [check] = service["checks"]
    assert check["path"] == "/healthz" and check["method"] == "get" and check["protocol"] == "http"
    start_period = re.search(r"--start-period=(\d+)s", only(runtime(), "HEALTHCHECK")).group(1)
    assert seconds(check["grace_period"]) == int(start_period) >= 60
    assert seconds(check["timeout"]) < seconds(check["interval"])


def test_the_server_gets_sigterm_and_longer_than_its_graceful_shutdown(fly):
    assert fly["kill_signal"] == "SIGTERM"
    assert int(option(command(), "--timeout-graceful-shutdown")) + 5 <= fly["kill_timeout"] <= 300


def test_one_small_machine_stays_up_with_room_for_two_workers(fly):
    assert fly["primary_region"] == "iad"
    service = fly["http_service"]
    assert service["auto_stop_machines"] == "off" and service["auto_start_machines"] is False
    [vm] = fly["vm"]
    assert vm["size"] == "shared-cpu-1x" and vm["memory"] == "1gb"
    assert "--ha=false" in FLY.read_text(encoding="utf-8")


def test_the_images_command_and_safety_settings_are_left_alone(fly):
    assert fly["build"] == {"dockerfile": "Dockerfile"}
    assert "experimental" not in fly and "processes" not in fly
    assert "release_command" not in fly.get("deploy", {}), "no migration or command runs at deploy"
    env, image = fly["env"], env_of(runtime())
    assert env.get("PA_ENVIRONMENT", "preview") == "preview", "the database guard stays on"
    for name in (*QUIET, "WEB_CONCURRENCY", "PA_ACCESS_LOG", "PA_WEB_DIR", "PA_DEMO_ROOT", "CREWAI_STORAGE_DIR",
                 "LITELLM_LOCAL_MODEL_COST_MAP"):
        assert name not in env or env[name] == image[name], name
    assert env["PA_API_PUBLIC_URL"] == f"https://{fly['app']}.fly.dev"
    assert all(isinstance(value, str) for value in env.values()), "Fly takes text values only"


def test_no_secret_address_of_a_database_or_email_is_in_the_file(fly):
    text = FLY.read_text(encoding="utf-8")
    secrets = named_secrets()
    assert {"PA_DATABASE_URL", "PA_SESSION_SECRET", "GROQ_DEMO_API_KEY", "PA_MAIN_DATABASE_HOSTS"} <= set(secrets)
    assert not set(secrets) & set(fly["env"]), "a secret is never also a plain setting"
    assert not [k for k in fly["env"] if re.search(r"KEY|SECRET|PASSWORD|TOKEN$|DATABASE|CLIENT_ID|EMAILS", k)]
    for kind, shape in SECRET_SHAPES.items():
        assert not re.search(shape, text), kind
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text) and ".neon.tech" not in text


# --- the whole configuration, as the container's entrypoint would see it ---

PREVIEW_HOST = "ep-quiet-preview-000000.c-1.example.neon.tech"
FAKE_SECRETS = {
    "PA_DATABASE_URL": f"postgresql://user:not-a-real-password@{PREVIEW_HOST}/db?sslmode=require",
    "PA_PREVIEW_DATABASE_HOST": PREVIEW_HOST,
    "PA_MAIN_DATABASE_HOSTS": "ep-main-000000.c-1.example.neon.tech",
    "PA_SESSION_SECRET": "x" * 64,
    "PA_OIDC_CLIENT_ID": "preview-client.apps.example.test",
    "PA_OIDC_CLIENT_SECRET": "not-a-real-client-secret-000000",
    "GROQ_DEMO_API_KEY": "gsk_test_not_a_real_key_000000000000000000000000000",
    "PA_API_ALLOWED_EMAILS": "owner@example.test",
}


def preview_env(tmp_path, fly: dict) -> dict:
    """The image's settings, then fly.toml's, then the secrets (Fly's order), with this computer's folders where the
    image has its own."""
    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True, exist_ok=True)
    (web / "index.html").write_text("<!doctype html><title>x</title>", encoding="utf-8")
    env = {k: v for k, v in env_of(runtime()).items() if k not in ("PATH", "HOME", "CREWAI_STORAGE_DIR")}
    env.update(fly["env"])
    env.update(FAKE_SECRETS)
    env.update({"PA_WEB_DIR": str(web), "PA_DEMO_ROOT": str(tmp_path / "data")})
    return env


def test_the_file_names_every_secret_this_test_provides(fly):
    assert sorted(named_secrets()) == sorted(FAKE_SECRETS)


def test_the_entrypoint_accepts_the_preview_configuration(tmp_path, fly):
    assert preflight.check(command(), preview_env(tmp_path, fly)) is None


@pytest.mark.parametrize("name", list(FAKE_SECRETS))
def test_leaving_out_any_secret_is_refused(tmp_path, fly, name):
    env = preview_env(tmp_path, fly)
    del env[name]
    problem = preflight.check(command(), env)
    assert problem is not None, name
    assert all(value not in problem for value in FAKE_SECRETS.values())


def test_the_preview_is_refused_on_the_main_endpoint(tmp_path, fly):
    env = preview_env(tmp_path, fly)
    env["PA_DATABASE_URL"] = f"postgresql://user:not-a-real-password@{env['PA_MAIN_DATABASE_HOSTS']}/db"
    problem = preflight.check(command(), env)
    assert problem is not None and "main" in problem
