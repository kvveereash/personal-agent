"""The Render deployment's files (deploy/render): the settings are accepted by the app as written, keep the native demo's
protections and limits, hold no secret, and the start command and the temporary address probe do what the guide says.
Nothing here contacts Render, Neon or Groq."""

from __future__ import annotations

import importlib.util
import json
import re
import threading
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

from personal_agent.api.config import ApiConfigError, load_config

REPO = Path(__file__).resolve().parents[1]
RENDER = REPO / "deploy" / "render"
GUIDE = (RENDER / "README.md").read_text(encoding="utf-8")
SECRETS = ("PA_SESSION_SECRET", "GROQ_DEMO_API_KEY", "PA_DATABASE_URL", "PA_PREVIEW_DATABASE_HOST")
HOST = "ep-made-up-123456-pooler.ap-southeast-1.aws.neon.tech"
ENV_EXAMPLE = RENDER / "render.env.example"


def settings(path: Path) -> dict[str, str]:
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def as_deployed(tmp_path, **changes) -> dict[str, str]:
    """The file, plus what the guide has the dashboard and the start command add (made-up values)."""
    web = tmp_path / "dist"
    (web / "assets").mkdir(parents=True, exist_ok=True)
    (web / "index.html").write_text("<html></html>", encoding="utf-8")
    env = settings(RENDER / "render.env.example")
    env.update(PA_SESSION_SECRET="s" * 43, GROQ_DEMO_API_KEY="gsk_made_up_for_this_test_000000000000",
               PA_DATABASE_URL=f"postgresql://pa_demo:made-up@{HOST}/pa_demo?sslmode=require&channel_binding=require",
               PA_PREVIEW_DATABASE_HOST=HOST, PA_API_PUBLIC_URL="https://personal-agent-demo.onrender.com",
               PA_WEB_DIR=str(web), PA_DEMO_ROOT=str(tmp_path / "root"))
    env.update(changes)
    return env


def test_the_app_accepts_the_settings_as_written(tmp_path):
    cfg = load_config(as_deployed(tmp_path))
    assert cfg.environment == "preview" and cfg.shared_state == "database" and cfg.oidc is None
    assert cfg.guest.secure and len(cfg.guest.trusted_proxies) > 2 and cfg.sweep_s == 1800.0


def test_the_database_guard_still_refuses_another_host(tmp_path):
    with pytest.raises(ApiConfigError, match="PA_PREVIEW_DATABASE_HOST"):
        load_config(as_deployed(tmp_path, PA_PREVIEW_DATABASE_HOST="ep-other-654321.ap-southeast-1.aws.neon.tech"))


def test_limits_and_sign_in_are_the_native_demos(tmp_path):
    render, native = settings(RENDER / "render.env.example"), settings(REPO / "deploy/native/demo.env.example")
    shared = [name for name in native if re.match(r"PA_(GUEST|DEMO|USAGE|AUTH|STORAGE|SHARED|ENVIRONMENT)", name)
              and name not in ("PA_PREVIEW_DATABASE_HOST", "PA_GUEST_TRUSTED_PROXIES")]
    assert len(shared) > 20
    assert {name: render.get(name) for name in shared} == {name: native[name] for name in shared}


def test_the_file_holds_no_secret(tmp_path):
    assert not set(SECRETS) & set(settings(RENDER / "render.env.example"))
    assert all(name in GUIDE for name in SECRETS)
    for path in RENDER.iterdir():
        if path.is_file():
            assert not re.search(r"gsk_[A-Za-z0-9]{20,}|postgresql://[^…\s]+:[^…\s]+@", path.read_text(encoding="utf-8"))


def test_the_start_command_runs_one_worker_and_believes_no_forwarded_header():
    [start] = [line for line in GUIDE.splitlines() if "exec uvicorn" in line]
    for part in ("--workers 1", "--no-proxy-headers", "--no-access-log", "--port $PORT", "RENDER_EXTERNAL_URL",
                 "personal_agent.api:create_app --factory"):
        assert part in start


def load_probe():
    spec = importlib.util.spec_from_file_location("proxy_probe", RENDER / "proxy_probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.loopback  # a probe of its own on this computer; every other address stays blocked
def test_the_probe_shows_only_the_callers_addresses(monkeypatch):
    probe = load_probe()
    headers = Message()
    for name, value in (("X-Forwarded-For", "1.2.3.4"), ("X-Forwarded-For", "5.6.7.8"), ("Cookie", "pa=secret"),
                        ("Authorization", "Bearer secret")):
        headers[name] = value
    assert probe.seen("10.0.0.1", headers) == {"peer": "10.0.0.1", "x-forwarded-for": ["1.2.3.4", "5.6.7.8"]}
    monkeypatch.setenv("PA_DATABASE_URL", "not-to-be-shown")
    server = probe.ThreadingHTTPServer(("127.0.0.1", 0), probe.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with opener.open(urllib.request.Request(base + "/", headers={"Cookie": "pa=secret"}), timeout=10) as reply:
            text = reply.read().decode()
        assert json.loads(text) == {"peer": "127.0.0.1"} and "secret" not in text and "not-to-be-shown" not in text
        with opener.open(base + "/healthz", timeout=10) as reply:
            assert json.loads(reply.read()) == {"status": "ok"}
    finally:
        server.shutdown()
        server.server_close()


# --- who is the visitor behind Render (checked on the live service, 2026-12-09) ---

def _trusted():
    from personal_agent.api import guests

    line = next(x for x in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines() if x.startswith("PA_GUEST_TRUSTED_PROXIES="))
    return guests.parse_proxies(line.split("=", 1)[1])


def _scope(forwarded: str, peer: str = "127.0.0.1"):
    return {"client": (peer, 5000), "headers": [(b"x-forwarded-for", forwarded.encode())]}


def test_behind_render_the_visitor_is_the_address_cloudflare_saw_whatever_the_caller_typed():
    from personal_agent.api.guests import visitor_group

    trusted = _trusted()
    # what the probe showed: the caller's own address, then a Cloudflare address, then Render's private address
    assert visitor_group(_scope("203.0.113.7, 172.68.147.172, 10.29.62.5"), trusted) == "203.0.113.7"
    # the same caller through another Cloudflare address is still one visitor
    assert visitor_group(_scope("203.0.113.7, 104.22.66.160, 10.28.62.74"), trusted) == "203.0.113.7"
    # a caller who types addresses of their own in front: Cloudflare and Render add theirs on the right
    for typed in ("1.2.3.4", "1.2.3.4, 5.6.7.8", "10.0.0.1", "172.68.1.1, 127.0.0.1", ""):
        chain = f"{typed}, 203.0.113.7, 172.68.147.172, 10.29.62.5" if typed else "203.0.113.7, 172.68.147.172, 10.29.62.5"
        assert visitor_group(_scope(chain), trusted) == "203.0.113.7", typed
    # two different callers are two visitors, an IPv6 caller counts by its /64
    assert visitor_group(_scope("198.51.100.9, 172.68.147.172, 10.29.62.5"), trusted) == "198.51.100.9"
    assert visitor_group(_scope("2001:db8:1:2:aaaa::1, 172.68.147.172, 10.29.62.5"), trusted) == "2001:db8:1:2::/64"


def test_a_caller_who_reaches_the_app_without_render_gets_no_borrowed_address():
    from personal_agent.api.guests import visitor_group

    trusted = _trusted()
    # not from the local proxy: the header is the caller's word and is ignored
    assert visitor_group(_scope("1.2.3.4", peer="198.51.100.9"), trusted) == "198.51.100.9"
    # a chain with no address of the caller's own counts as the proxy itself: one shared bucket, never a free one
    assert visitor_group(_scope("172.68.147.172, 10.29.62.5"), trusted) == "127.0.0.1"
    assert visitor_group({"client": ("127.0.0.1", 1), "headers": []}, trusted) == "127.0.0.1"
