"""W9: the local Streamlit app of the preview (scripts/preview_streamlit.py, staging_check.py --preview), offline.

It starts only with the preview database (never a main one), shared limits, usage limits and the local sign-in callback;
it reads only the file it is given, which must be outside the project; and the shell's settings are not passed on."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import preview_streamlit  # noqa: E402
import staging_check  # noqa: E402

PREVIEW = "ep-quiet-preview-000000.c-1.example.neon.tech"
MAIN = "ep-main-000000.c-1.example.neon.tech"
PASSWORD = "not-a-real-password-77"


def secrets_text(**overrides) -> str:
    root = {
        "PA_ENVIRONMENT": "preview", "PA_STORAGE": "database",
        "PA_DATABASE_URL": f"postgresql://preview:{PASSWORD}@{PREVIEW}/neondb?sslmode=require",
        "PA_PREVIEW_DATABASE_HOST": PREVIEW, "PA_MAIN_DATABASE_HOSTS": MAIN,
        "PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": "https://accounts.google.com",
        "PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.80", "PA_USAGE_PRICE_OUTPUT_PER_M": "4.00",
        "PA_DEMO_DAILY_BUDGET": "20", "GROQ_DEMO_API_KEY": "gsk_test_not_a_real_key_000000000000000000000000000",
    }
    auth = {
        "redirect_uri": "http://localhost:8502/oauth2callback", "cookie_secret": "x" * 48,
        "client_id": "preview-client.apps.example.test", "client_secret": "not-a-real-client-secret-000",
        "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
    }
    for name, value in overrides.items():
        target = auth if name in auth else root
        if value is None:
            target.pop(name, None)
        else:
            target[name] = value
    lines = [f'{k} = "{v}"' for k, v in root.items()] + ["", "[auth]"] + [f'{k} = "{v}"' for k, v in auth.items()]
    return "\n".join(lines) + "\n"


@pytest.fixture
def secrets(tmp_path, monkeypatch):
    for name in ("PA_ENVIRONMENT", "PA_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)

    def write(**overrides) -> Path:
        path = tmp_path / "preview-streamlit-secrets.toml"
        path.write_text(secrets_text(**overrides), encoding="utf-8")
        return path

    return write


def test_a_correct_preview_file_passes_and_shows_no_value(secrets, capsys):
    assert preview_streamlit.refusals(secrets()) == []
    assert preview_streamlit.main(["--check-only", str(secrets())]) == 0
    shown = capsys.readouterr().out
    assert PASSWORD not in shown and PREVIEW not in shown


BAD = {
    "the main database": {"PA_DATABASE_URL": f"postgresql://u:{PASSWORD}@{MAIN}/neondb?sslmode=require"},
    "another database": {"PA_DATABASE_URL": f"postgresql://u:{PASSWORD}@ep-other-000000.c-1.example.neon.tech/neondb"
                                            "?sslmode=require"},
    "a pooled endpoint": {"PA_DATABASE_URL": f"postgresql://u:{PASSWORD}@ep-quiet-preview-000000-pooler.c-1.example"
                                             ".neon.tech/neondb?sslmode=require"},
    "no encryption": {"PA_DATABASE_URL": f"postgresql://u:{PASSWORD}@{PREVIEW}/neondb"},
    "no preview environment": {"PA_ENVIRONMENT": None},
    "no preview host": {"PA_PREVIEW_DATABASE_HOST": None},
    "no main hosts": {"PA_MAIN_DATABASE_HOSTS": None},
    "usage limits off": {"PA_USAGE_CONTROLS": None},
    "limits kept locally": {"PA_SHARED_STATE": "local"},
    "files instead of a database": {"PA_STORAGE": "folders"},
    "the staging callback": {"redirect_uri": "https://example.streamlit.app/oauth2callback"},
    "another local port": {"redirect_uri": "http://localhost:8501/oauth2callback"},
    "no sign-in": {"PA_AUTH_MODE": None},
    "no model key": {"GROQ_DEMO_API_KEY": None},
}


@pytest.mark.parametrize("name", BAD)
def test_the_app_is_not_started_with_a_wrong_file(secrets, capsys, name):
    started = []
    code = preview_streamlit.main([str(secrets(**BAD[name]))], run=lambda *a, **k: started.append(a) or 0)
    shown = capsys.readouterr().out
    assert code == 1 and started == [], shown
    assert PASSWORD not in shown and MAIN not in shown and PREVIEW not in shown


def test_a_file_inside_the_project_is_refused_without_reading_it():
    [problem] = preview_streamlit.refusals(ROOT / ".streamlit" / "secrets.toml")
    assert "outside the project folder" in problem


def test_it_starts_streamlit_on_8502_with_only_that_file_and_without_the_shells_settings(secrets, monkeypatch):
    monkeypatch.setenv("PA_DATABASE_URL", f"postgresql://u:p@{MAIN}/neondb")  # a leftover in the shell
    monkeypatch.setenv("GROQ_DEMO_API_KEY", "leftover")
    monkeypatch.setenv("STREAMLIT_SERVER_PORT", "8501")
    seen = {}

    def run(cmd, env, cwd):
        seen.update(cmd=cmd, env=env, cwd=cwd)
        return 0

    path = secrets()
    assert preview_streamlit.main([str(path)], run=run) == 0
    cmd = seen["cmd"]
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].endswith("streamlit_app.py")
    options = dict(zip(cmd[5::2], cmd[6::2]))
    assert options["--server.port"] == "8502" and options["--server.address"] == "localhost"
    assert options["--browser.gatherUsageStats"] == "false"
    assert cmd.count("--secrets.files") == 1 and options["--secrets.files"] == str(path.resolve())
    assert not [k for k in seen["env"] if k.startswith(("PA_", "GROQ", "STREAMLIT_"))]
    assert seen["cwd"] == str(ROOT)


def test_the_checker_offers_the_same_check(secrets, capsys):
    assert staging_check.main(["--preview", "--secrets", str(secrets())], env={}) == 0
    assert "Ready for the local preview" in capsys.readouterr().out
    assert staging_check.main(["--preview", "--secrets", str(secrets(PA_ENVIRONMENT=None))], env={}) == 1
