"""The background warm-up of the AI libraries (api/warmup.py, PA_WARMUP): off unless asked, imports only, never fatal."""

import json
import logging
import sys

import pytest
from test_api_w2 import env_for

from personal_agent.api import access_log, warmup
from personal_agent.api.config import ApiConfigError, load_config


def test_the_warm_up_is_off_unless_pa_warmup_says_on(tmp_path):
    assert load_config(env_for(tmp_path)).warmup is False
    assert load_config(env_for(tmp_path, PA_WARMUP="ON")).warmup is True
    assert load_config(env_for(tmp_path, PA_WARMUP="off")).warmup is False


@pytest.mark.parametrize("value", ["yes", "1", "true", "on now"])
def test_any_other_value_stops_the_start(tmp_path, value):
    with pytest.raises(ApiConfigError, match="PA_WARMUP"):
        load_config(env_for(tmp_path, PA_WARMUP=value))


def test_a_module_that_cannot_be_imported_is_skipped_and_logged_by_type_only(caplog):
    with caplog.at_level(logging.WARNING, logger="personal_agent.api.warmup"):
        assert warmup.load(("json", "no_such_module_for_the_warm_up", "re")) == 2
    assert "ModuleNotFoundError" in caplog.text and "no_such_module" not in caplog.text


def test_it_imports_and_nothing_else_and_logs_one_line_when_done(monkeypatch, caplog):
    imported = []
    monkeypatch.setattr(warmup.importlib, "import_module", lambda name: imported.append(name))
    monkeypatch.setattr(warmup, "memory_mb", lambda: {"rss_mb": "250", "peak_mb": "260"})
    with caplog.at_level(logging.INFO, logger=access_log.log.name):
        warmup.start(logging_on=True, modules=("a", "b")).join(5)
    assert imported == ["a", "b"]
    (line,) = [json.loads(r.getMessage()) for r in caplog.records if '"event":"warmup"' in r.getMessage()]
    assert line["rss_mb"] == "250" and line["peak_mb"] == "260" and float(line["warmup_s"]) >= 0
    assert set(line) == {"t", "pid", "worker", "event", "warmup_s", "rss_mb", "peak_mb"}


def test_it_logs_nothing_when_the_access_log_is_off(monkeypatch, caplog):
    monkeypatch.setattr(warmup.importlib, "import_module", lambda name: None)
    with caplog.at_level(logging.INFO, logger=access_log.log.name):
        warmup.start(logging_on=False, modules=("a",)).join(5)
    assert not [r for r in caplog.records if "warmup" in r.getMessage()]


def test_memory_is_read_from_proc_on_linux_and_is_empty_elsewhere(monkeypatch, tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmHWM:\t  307200 kB\nVmRSS:\t  256000 kB\n", encoding="ascii")
    real_open = open
    monkeypatch.setattr("builtins.open", lambda path, *a, **k: real_open(status if path == "/proc/self/status" else path, *a, **k))
    assert warmup.memory_mb() == {"rss_mb": "250", "peak_mb": "300"}
    monkeypatch.setattr("builtins.open", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert warmup.memory_mb() == {}


def test_the_render_settings_turn_it_on():
    from pathlib import Path

    text = (Path(__file__).parent.parent / "deploy" / "render" / "render.env.example").read_text(encoding="utf-8")
    assert "PA_WARMUP=on" in text.splitlines()


def test_warm_up_modules_exist_in_this_project():
    import importlib.util

    names = [m for m in warmup.MODULES if m.startswith("personal_agent.")]
    assert all(importlib.util.find_spec(m) is not None for m in names), names
    assert "sys" in sys.modules  # keeps the import used


def test_the_app_starts_the_warm_up_only_when_configured(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from personal_agent.api import create_app

    started = []
    monkeypatch.setattr(warmup, "start", lambda **kwargs: started.append(kwargs))
    with TestClient(create_app(load_config(env_for(tmp_path)))):
        pass
    assert started == []
    with TestClient(create_app(load_config(env_for(tmp_path, PA_WARMUP="on")))):
        pass
    assert started == [{"logging_on": True}]
