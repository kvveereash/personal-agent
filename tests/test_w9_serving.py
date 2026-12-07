"""W9 stage 1: the API serves the React production build from its own origin (api/web.py), offline.

A synthetic build (the same shape Vite makes: index.html, hashed files under assets/, a favicon) is served by the real
app with real sign-in configured, so the CSRF and Origin checks are live. One test also serves the real `web/dist`
when it has been built (it is git-ignored, so the test skips without it).

Checked:
- `/` and every client-side route answer with the index and the page's own policy; HEAD too; the query is ignored
  (`/?signin=failed` is how the sign-in callback comes back);
- the page policy is tight: scripts only from this origin, no 'unsafe-eval', no external host, never framed;
- assets: right types, hashed files cached for a year and immutable, others revalidated, conditional requests answer
  304, and they keep the strict default policy (only the page document has the page policy);
- not a page: unknown /api, /auth, /healthz and /assets paths, dotted paths and non-GET methods keep the JSON 404
  envelope and the strict policy; a wrong method on a real route is still 405;
- a path outside the build can't be reached (encoded dots and slashes, backslashes);
- nothing changes for the API: still 401 without a session, still no-store and `default-src 'none'`, CSRF and Origin
  still refuse a write without the header, sign-in still redirects;
- the page shell is public, and PA_WEB_DIR unset means the API alone, exactly as before; a wrong folder refuses to start;
- the real build has no inline script, no eval, and only same-origin scripts."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_api_w2 import FAKE_KEY
from test_api_w3 import APP, Provider, no_outgoing_http, oidc_env, start_login  # noqa: F401

from personal_agent.api import create_app
from personal_agent.api.config import ApiConfigError, load_config
from personal_agent.api.security import CSRF_HEADER
from personal_agent.api.web import PAGE_CSP, looks_like_a_page
from personal_agent.demo.config import DEMO_KEY_ENV

ROOT = Path(__file__).resolve().parents[1]
STRICT_CSP = "default-src 'none'; frame-ancestors 'none'"
INDEX = ('<!doctype html><html lang="en"><head><meta charset="UTF-8" /><title>Personal Agent</title>'
         '<script type="module" crossorigin src="/assets/index-AbCd1234.js"></script>'
         '<link rel="stylesheet" crossorigin href="/assets/index-AbCd1234.css"></head>'
         '<body><div id="root"></div></body></html>')
SECRET = "SECRET-OUTSIDE-THE-BUILD-0451"
CLIENT_ROUTES = ["/chat", "/tasks", "/memory", "/notes", "/todos", "/usage", "/account", "/chat/history/0",
                 "/tasks/abc123", "/a/very/deep/client/route"]


@pytest.fixture()
def dist(tmp_path):
    folder = tmp_path / "dist"
    (folder / "assets").mkdir(parents=True)
    (folder / "index.html").write_text(INDEX, encoding="utf-8")
    (folder / "assets" / "index-AbCd1234.js").write_text("console.log('app');", encoding="utf-8")
    (folder / "assets" / "index-AbCd1234.css").write_text("body{margin:0}", encoding="utf-8")
    (folder / "assets" / "vendor.js").write_text("console.log('plain');", encoding="utf-8")
    (folder / "favicon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    (folder / ".hidden").write_text("hidden", encoding="utf-8")
    (tmp_path / "secret.txt").write_text(SECRET, encoding="utf-8")  # next to the build, not in it
    return folder


def make_app(tmp_path, monkeypatch, **overrides):
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    return create_app(load_config(oidc_env(tmp_path, **overrides)))


@pytest.fixture()
def app(tmp_path, monkeypatch, dist):
    application = make_app(tmp_path, monkeypatch, PA_WEB_DIR=str(dist))
    yield application
    application.state.chat_hub.close()
    application.state.task_hub.close()


@pytest.fixture()
def client(app):
    return TestClient(app, base_url=APP, raise_server_exceptions=False)


def hardened(r):
    """Every reply, page or API, keeps these."""
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["Referrer-Policy"] == "no-referrer" and "camera=()" in r.headers["Permissions-Policy"]
    assert r.headers["Cross-Origin-Opener-Policy"] == "same-origin" and r.headers["X-Request-ID"]


def api_json(r, status):
    """The API's own reply: the JSON envelope, the strict policy, never cached."""
    assert r.status_code == status and r.headers["content-type"].startswith("application/json")
    assert r.headers["Content-Security-Policy"] == STRICT_CSP and r.headers["Cache-Control"] == "no-store"
    hardened(r)


# --- the page ---

def test_the_index_is_served_at_the_root_with_its_own_policy(client):
    r = client.get("/")
    assert r.status_code == 200 and r.text == INDEX and r.headers["content-type"].startswith("text/html")
    assert r.headers["Content-Security-Policy"] == PAGE_CSP and r.headers["Cache-Control"] == "no-cache"
    hardened(r)


def test_the_page_policy_is_tight():
    directives = {d.split()[0]: d.split()[1:] for d in PAGE_CSP.split("; ")}
    assert directives["default-src"] == ["'none'"] and directives["script-src"] == ["'self'"]
    assert directives["connect-src"] == ["'self'"] and directives["frame-ancestors"] == ["'none'"]
    assert directives["base-uri"] == ["'none'"] and directives["object-src"] == ["'none'"]
    assert directives["form-action"] == ["'self'"] and directives["font-src"] == ["'self'"]
    assert directives["img-src"] == ["'self'", "data:"] and directives["style-src"] == ["'self'", "'unsafe-inline'"]
    assert "'unsafe-eval'" not in PAGE_CSP and "*" not in PAGE_CSP and "http" not in PAGE_CSP
    assert [name for name, values in directives.items() if "'unsafe-inline'" in values] == ["style-src"]  # not scripts


@pytest.mark.parametrize("path", CLIENT_ROUTES + ["/?signin=failed", "/?signin=refused&reason=not_allowed", "/chat?x=1"])
def test_every_client_route_and_reload_gets_the_index(client, path):
    r = client.get(path)
    assert r.status_code == 200 and r.text == INDEX
    assert r.headers["Content-Security-Policy"] == PAGE_CSP and r.headers["Cache-Control"] == "no-cache"
    hardened(r)


@pytest.mark.parametrize("path", ["/", "/chat", "/tasks/abc123"])
def test_head_answers_like_get_without_a_body(client, path):
    r = client.head(path)
    assert r.status_code == 200 and r.content == b""
    assert r.headers["Content-Security-Policy"] == PAGE_CSP and r.headers["content-type"].startswith("text/html")


# --- assets ---

def test_hashed_assets_are_immutable_and_answer_conditional_requests(client):
    js = client.get("/assets/index-AbCd1234.js")
    assert js.status_code == 200 and js.text == "console.log('app');"
    assert js.headers["content-type"].split(";")[0] in ("text/javascript", "application/javascript")
    assert js.headers["Cache-Control"] == "public, max-age=31536000, immutable" and js.headers["etag"]
    css = client.get("/assets/index-AbCd1234.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert css.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    again = client.get("/assets/index-AbCd1234.js", headers={"If-None-Match": js.headers["etag"]})
    assert again.status_code == 304 and again.content == b""
    assert again.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    hardened(again)


def test_an_unhashed_asset_is_revalidated_and_assets_keep_the_strict_policy(client):
    plain = client.get("/assets/vendor.js")
    assert plain.status_code == 200 and plain.headers["Cache-Control"] == "no-cache"
    for r in (plain, client.get("/assets/index-AbCd1234.js")):
        assert r.headers["Content-Security-Policy"] == STRICT_CSP  # only the page document has the page policy
        hardened(r)


def test_the_favicon_is_served_and_nothing_hidden_is(client):
    icon = client.get("/favicon.svg")
    assert icon.status_code == 200 and icon.headers["content-type"].startswith("image/svg+xml")
    assert icon.headers["Cache-Control"] == "public, max-age=3600"
    hardened(icon)
    assert client.get("/.hidden").status_code == 404  # not a file with a safe name; and it has a dot


# --- what is not a page ---

@pytest.mark.parametrize("path", ["/api/nope", "/api/chat/nope", "/auth/nope", "/healthz/x", "/assets/missing.js",
                                  "/assets/", "/assets/missing/deeper"])
def test_unknown_paths_of_the_api_and_assets_keep_the_json_404(client, path):
    r = client.get(path)
    api_json(r, 404)
    assert r.json()["error"]["code"] == "not_found" and "<html" not in r.text


@pytest.mark.parametrize("path", ["/missing.js", "/some/file.map", "/robots.txt", "/chat.html", "/chat/x.map"])
def test_a_path_with_a_file_extension_is_a_404_not_the_page(client, path):
    api_json(client.get(path), 404)


def test_only_get_and_head_get_the_page_and_a_wrong_method_is_still_405(client):
    api_json(client.post("/chat", headers={CSRF_HEADER: "1", "Origin": APP}), 404)
    api_json(client.delete("/tasks", headers={CSRF_HEADER: "1", "Origin": APP}), 404)
    api_json(client.post("/api/me", headers={CSRF_HEADER: "1", "Origin": APP}), 405)  # a real route, wrong method
    api_json(client.get("/healthz"), 200)
    assert client.get("/healthz").json() == {"status": "ok"}


def test_looks_like_a_page_rules():
    def req(method, path):
        return type("R", (), {"method": method, "url": type("U", (), {"path": path})()})()
    for method, path in (("GET", "/chat"), ("HEAD", "/"), ("GET", "/apix"), ("GET", "/a.b/chat")):
        assert looks_like_a_page(req(method, path)), (method, path)  # "/apix" is not under /api; only the last segment's dot counts
    for method, path in (("POST", "/chat"), ("DELETE", "/"), ("GET", "/api"), ("GET", "/api/x"), ("GET", "/auth/login"),
                         ("GET", "/healthz"), ("GET", "/assets/x"), ("GET", "/a.js"), ("GET", "/chat/x.map")):
        assert not looks_like_a_page(req(method, path)), (method, path)


# --- a path outside the build ---

@pytest.mark.parametrize("path", ["/assets/%2e%2e/secret.txt", "/assets/..%2fsecret.txt", "/assets/%2e%2e%2fsecret.txt",
                                  "/assets/..%5csecret.txt", "/assets/....//secret.txt", "/assets/%2e%2e/%2e%2e/secret.txt",
                                  "/assets//secret.txt", "/assets/..%252fsecret.txt", "/assets/%00../secret.txt"])
def test_nothing_outside_the_build_is_reachable(client, path):
    r = client.get(path)
    assert SECRET not in r.text and r.status_code in (400, 404), (path, r.status_code)


# --- nothing changes for the API ---

def test_the_page_is_public_and_the_data_is_not(client):
    assert client.get("/").status_code == 200  # the shell holds no personal data (it is the login page too)
    for path in ("/api/me", "/api/todos", "/api/chat", "/api/tasks", "/api/account"):
        api_json(client.get(path), 401)


def test_csrf_and_origin_still_refuse_a_write_without_the_header(client):
    api_json(client.post("/api/chat/new"), 403)
    api_json(client.post("/api/chat/new", headers={CSRF_HEADER: "1", "Origin": "https://evil.example"}), 403)
    api_json(client.request("DELETE", "/api/account", json={"confirm": "DELETE"}), 403)


def test_sign_in_still_redirects_and_a_failed_return_lands_on_the_page(app, client):
    Provider(app)
    r = client.get("/auth/login", follow_redirects=False)
    assert r.status_code in (302, 307) and "state=" in r.headers["location"]
    params = start_login(client)
    back = client.get("/auth/callback", params={"code": "bad", "state": "forged-" + params["state"]},
                      follow_redirects=False)
    assert back.status_code == 303 and back.headers["location"] == "/?signin=failed"
    landed = client.get(back.headers["location"])
    assert landed.status_code == 200 and landed.text == INDEX and landed.headers["Content-Security-Policy"] == PAGE_CSP


# --- the setting ---

def test_without_pa_web_dir_the_api_serves_the_api_alone_as_before(tmp_path, monkeypatch):
    application = make_app(tmp_path, monkeypatch)
    try:
        assert application.state.config.web_dir is None
        c = TestClient(application, base_url=APP, raise_server_exceptions=False)
        for path in ("/", "/chat", "/assets/index-AbCd1234.js", "/favicon.svg"):
            api_json(c.get(path), 404)
        api_json(c.get("/healthz"), 200)
    finally:
        application.state.chat_hub.close()
        application.state.task_hub.close()


@pytest.mark.parametrize("make", ["missing", "no_index", "no_assets", "a_file"])
def test_a_wrong_build_folder_refuses_to_start_and_names_only_the_setting(tmp_path, monkeypatch, dist, make):
    wrong = tmp_path / "wrong"
    if make == "missing":
        target = wrong
    elif make == "no_index":
        (wrong / "assets").mkdir(parents=True)
        target = wrong
    elif make == "no_assets":
        wrong.mkdir()
        (wrong / "index.html").write_text(INDEX, encoding="utf-8")
        target = wrong
    else:
        target = tmp_path / "index.html"
        target.write_text(INDEX, encoding="utf-8")
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    with pytest.raises(ApiConfigError) as caught:
        load_config(oidc_env(tmp_path, PA_WEB_DIR=str(target)))
    assert "PA_WEB_DIR" in str(caught.value) and str(target) not in str(caught.value)


def test_a_relative_folder_is_resolved(tmp_path, monkeypatch, dist):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(DEMO_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "root"))
    cfg = load_config(oidc_env(tmp_path, PA_WEB_DIR="dist"))
    assert cfg.web_dir == dist.resolve() and cfg.web_dir.is_absolute()


# --- the real build ---

REAL = ROOT / "web" / "dist"


@pytest.mark.skipif(not (REAL / "index.html").is_file(), reason="web/dist is not built (cd web && npm run build)")
def test_the_real_build_is_served_with_no_inline_script_no_eval_and_same_origin_scripts(tmp_path, monkeypatch):
    application = make_app(tmp_path, monkeypatch, PA_WEB_DIR=str(REAL))
    try:
        c = TestClient(application, base_url=APP, raise_server_exceptions=False)
        page = c.get("/")
        assert page.status_code == 200 and page.headers["Content-Security-Policy"] == PAGE_CSP
        html = page.text
        assert not re.findall(r"<script(?![^>]*\bsrc=)[^>]*>", html), "an inline <script> would be blocked"
        assert not re.search(r"\son[a-z]+=[\"']", html), "an inline event handler would be blocked"
        refs = re.findall(r"""(?:src|href)=["']([^"']+)["']""", html)
        assert refs
        for ref in refs:
            assert ref.startswith("/") and not ref.startswith("//"), f"not same-origin: {ref}"
            asset = c.get(ref)
            assert asset.status_code == 200, ref
        scripts = re.findall(r"""<script[^>]*\bsrc=["']([^"']+)["']""", html)
        assert scripts and all(s.startswith("/assets/") for s in scripts)
        for js in (REAL / "assets").glob("*.js"):
            code = js.read_text(encoding="utf-8")
            assert not re.search(r"[^A-Za-z_.]eval\(|new Function\(", code), f"{js.name} uses eval"
            served = c.get(f"/assets/{js.name}")
            assert served.status_code == 200 and served.headers["content-type"].split(";")[0] in (
                "text/javascript", "application/javascript")
    finally:
        application.state.chat_hub.close()
        application.state.task_hub.close()


# --- W9 stage 2: nothing is fetched from another origin, and no external font ---

# Strings inside the bundles that are not fetched: XML namespaces (SVG), a documentation link in React's error messages,
# and a placeholder host that is not a real address.
NOT_FETCHED = {"www.w3.org", "react.dev", "astryx.invalid"}
BUILT = (REAL / "index.html").is_file()


def code_of(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def test_the_themes_google_fonts_import_is_replaced_by_the_system_font_file():
    """The generated astryx-themes.ts imports the theme's fonts.css, one @import of Google Fonts. vite.config.ts aliases that
    import to src/system-fonts.css. If the theme file is regenerated with another fonts import, this fails: it would
    load a font from another origin, which the page policy blocks and which tells that host every visitor's address."""
    themes = (ROOT / "web" / "src" / "astryx-themes.ts").read_text(encoding="utf-8")
    vite = (ROOT / "web" / "vite.config.ts").read_text(encoding="utf-8")
    imports = re.findall(r"""import\s+["']([^"']*fonts\.css)["']""", themes)
    for spec in imports:
        assert f"find: '{spec}'" in vite, f"{spec} is not replaced: it would load a font from another origin"
    own = code_of((ROOT / "web" / "src" / "system-fonts.css").read_text(encoding="utf-8"))
    assert "@import" not in own and "url(" not in own and "http" not in own
    assert "system-ui" in own and "--font-family-body" in own and "--font-family-heading" in own


@pytest.mark.skipif(not BUILT, reason="web/dist is not built (cd web && npm run build)")
def test_the_real_build_loads_nothing_from_another_origin_and_no_external_font():
    files = [p for p in REAL.rglob("*") if p.is_file() and p.suffix in (".html", ".css", ".js", ".svg")]
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for host in ("fonts.googleapis.com", "fonts.gstatic.com", "cdn.jsdelivr.net", "unpkg.com", "cdnjs.cloudflare.com",
                     "use.typekit.net", "googletagmanager.com", "google-analytics.com"):
            assert host not in text, f"{path.name} refers to {host}"
        hosts = set(re.findall(r"https?://([A-Za-z0-9.-]+)", text))
        assert hosts <= NOT_FETCHED, f"{path.name} refers to {sorted(hosts - NOT_FETCHED)}"
    html = (REAL / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"https?://|//[a-z]", html), "index.html must refer to nothing but its own files"
    for css_file in REAL.rglob("*.css"):
        css = code_of(css_file.read_text(encoding="utf-8"))
        assert "@import" not in css, f"{css_file.name} imports another stylesheet"
        for target in re.findall(r"""url\(\s*['"]?([^'")\s]+)""", css):
            assert target.startswith(("/", "data:", "#")), f"{css_file.name}: url({target}) is not a same-origin file"
        for host in set(re.findall(r"https?://([A-Za-z0-9.-]+)", css)):
            assert host == "www.w3.org", f"{css_file.name}: {host}"  # only inside an SVG data: image (a namespace)
        assert "system-ui" in css and re.search(r"\[data-astryx-theme\]\s*\{[^}]*--font-family-body:system-ui", css), (
            "the system font override is missing")
