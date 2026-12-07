"""W9: serve the React production build (web/dist) from the API's own origin, so the browser talks to ONE origin: the
page, its scripts and styles, and /api, /auth. Off unless PA_WEB_DIR names the built folder (api/config.py).

What is served, and how:
- `/` and every client-side route (/chat, /tasks, /memory, /account, /chat/history/0 ...): the app's index.html. A
  deep link or a reload works because any unknown GET or HEAD path that looks like a page (no file extension, and not
  under /api, /auth, /healthz or /assets) answers with the index, instead of a 404. This is a 404 handler, not a
  catch-all route, so a wrong method on a real route still answers 405, and nothing under the API changes.
- `/assets/...`: the build's files, through Starlette's StaticFiles (no directory listing, no symlinks, a path outside
  the folder is a 404; conditional requests answer 304). Vite names them `name-<hash>.ext`, so a hashed file is
  cached for a year (immutable) and anything else is revalidated every time.
- top-level files of the build (the favicon).

Headers. Every reply from this API gets `default-src 'none'; frame-ancestors 'none'` and `no-store` (security.py): right
for JSON, wrong for a page, which would not run a single script. The index answers with its own policy (PAGE_CSP) and
`no-cache` instead; security.py leaves a policy a handler already set alone. Everything else keeps the strict defaults.
The page's shell holds no personal data: it is public, like /healthz, and every data route still needs the session.

PAGE_CSP, and why each part:
- script-src 'self': the build has no inline script and no eval, so no 'unsafe-inline' and no 'unsafe-eval' for code;
- style-src 'self' 'unsafe-inline': the components set inline style attributes; styles can't run code. Nothing else
  (no Google Fonts: the build uses the system font stack, W9 stage 2);
- connect-src 'self': fetch and the streamed reply go to this origin only;
- img-src 'self' data:, font-src 'self': own files and inline images only;
- base-uri 'none', form-action 'self', object-src 'none', frame-ancestors 'none': no <base>, no form to elsewhere, no
  plug-ins, never framed."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.routing import Route
from starlette.staticfiles import StaticFiles

from personal_agent.api.access_log import PAGE as PAGE_LOG
from personal_agent.api.errors import envelope

PAGE_CSP = "; ".join((
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data:",
    "font-src 'self'",
    "connect-src 'self'",
    "base-uri 'none'",
    "form-action 'self'",
    "object-src 'none'",
    "frame-ancestors 'none'",
))
PAGE_HEADERS = {"Content-Security-Policy": PAGE_CSP, "Cache-Control": "no-cache"}
IMMUTABLE = "public, max-age=31536000, immutable"
REVALIDATE = "no-cache"
ROOT_FILE_CACHE = "public, max-age=3600"
# Paths that belong to the API, never to the page: an unknown one is the JSON 404, not the index
RESERVED = ("/api", "/auth", "/healthz", "/assets")
HASHED = re.compile(r"-[A-Za-z0-9_-]{8,}\.[A-Za-z0-9]+$")  # Vite's name-<hash>.ext
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class Assets(StaticFiles):
    """The build's /assets folder, with cache headers by file name."""

    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = IMMUTABLE if HASHED.search(Path(full_path).name) else REVALIDATE
        return response


def looks_like_a_page(request: Request) -> bool:
    """A GET or HEAD for a client-side route: not the API's, and not a file (no extension on the last segment)."""
    if request.method not in ("GET", "HEAD"):
        return False
    path = request.url.path
    if any(path == prefix or path.startswith(prefix + "/") for prefix in RESERVED):
        return False
    return "." not in path.rsplit("/", 1)[-1]


def install(app: FastAPI, web_dir: Path) -> None:
    """Serve the build in `web_dir` (it has index.html and assets/: config.load_web_dir checked)."""
    web_dir = Path(web_dir)
    index = web_dir / "index.html"

    def page() -> Response:
        return FileResponse(index, headers=PAGE_HEADERS, media_type="text/html")

    async def index_route(request: Request) -> Response:
        return page()

    app.add_route("/", index_route, methods=["GET", "HEAD"], include_in_schema=False)
    app.mount("/assets", Assets(directory=web_dir / "assets"), name="assets")
    for entry in sorted(web_dir.iterdir()):  # the favicon and the like, by name: never a pattern from the request
        if entry.is_file() and entry.name != "index.html" and SAFE_NAME.match(entry.name):
            def serve(request: Request, path: Path = entry) -> Response:
                request.scope["pa_log_path"] = f"/{path.name}"  # the build's own name: a plain route records no match
                return FileResponse(path, headers={"Cache-Control": ROOT_FILE_CACHE})
            app.add_route(f"/{entry.name}", serve, methods=["GET", "HEAD"], include_in_schema=False)

    async def not_found(request: Request, exc) -> Response:
        if looks_like_a_page(request):
            request.scope["pa_log_path"] = PAGE_LOG  # a client-side route can hold a note's name: log the constant
            return page()
        return envelope(404, "not_found", "Not found.", request)

    # A status handler runs before the class handler for HTTPException (errors.py), so only a 404 changes here
    app.add_exception_handler(404, not_found)


__all__ = ["Assets", "PAGE_CSP", "PAGE_HEADERS", "RESERVED", "install", "looks_like_a_page"]
