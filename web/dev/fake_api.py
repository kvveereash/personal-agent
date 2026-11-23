"""DEV ONLY: the real FastAPI backend (W2-W6) for previewing the web client on this computer, with nothing real behind
it. Never deploy this, never point it at a real database, never give it a real key.

    .venv/Scripts/python.exe web/dev/fake_api.py      then, in web/:  npm run dev   ->  http://localhost:5173

What is real: the whole API (create_app), its sign-in routes, the encrypted session cookie, the CSRF and Origin check,
the chat engine (DemoChatSession) with every limit, the task engine and the account routes.
What is fake:
- Google: /dev-google/authorize stands in for Google's sign-in page and lets you pick a synthetic person (Alice or
  Bob); the code exchange returns an ID token signed by a key made at start-up (as tests/test_api_w3.py does). Authlib
  still checks the state, the nonce, PKCE, the signature, the issuer, the audience and the expiry.
- The model: litellm.completion is replaced by a local function that streams a short canned reply. Nothing reaches
  Groq.
- The data: a new SQLite database in a temporary folder, seeded with synthetic to-dos, notes, facts and a chat.
Every outgoing HTTP request from this process is refused.
"""

from __future__ import annotations

import os
import secrets
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlencode

HOST, PORT = "127.0.0.1", 8000  # loopback only
PUBLIC = "http://localhost:5173"  # the Vite dev server, which forwards /api and /auth here
GOOGLE = "https://accounts.google.com"
CLIENT_ID = "dev-preview-client.apps.example.test"
PEOPLE = {"alice": ("dev-alice-0001", "Alice Preview", "alice@example.test"),
          "bob": ("dev-bob-0002", "Bob Preview", "bob@example.test")}


def refuse_network() -> None:
    import httpx

    def refuse(self, request, *a, **kw):
        raise RuntimeError(f"dev harness: outgoing request to {request.url.host} refused")

    async def refuse_async(self, request, *a, **kw):
        raise RuntimeError(f"dev harness: outgoing request to {request.url.host} refused")

    httpx.Client.send = refuse
    httpx.AsyncClient.send = refuse_async


def fake_model() -> None:
    """Streams a canned reply in a few chunks, with token usage, like Groq's stream does."""
    import litellm

    class Stream:
        def __init__(self, chunks):
            self._chunks, self._hidden_params = chunks, {}

        def __iter__(self):
            for chunk in self._chunks:
                time.sleep(0.25)
                yield chunk

    def reply_for(messages) -> str:
        last = str(messages[-1].get("content", "")) if messages else ""
        if "plan" in last.lower() and "task" in last.lower():
            return "1. Email Sam first thing.\n2. Buy milk on the way home.\n\nBoth fit easily in your day."
        return ("This is the **offline preview model**: no real model is connected, so this reply is canned. "
                "Everything around it is real: the limits, the history, the streaming and the usage record.")

    def completion(**kwargs):
        text = reply_for(kwargs.get("messages") or [])
        if kwargs.get("stream"):
            words = text.split(" ")
            parts = [" ".join(words[i:i + 6]) + " " for i in range(0, len(words), 6)]
            chunks = [litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": p}}]) for p in parts]
            last = litellm.ModelResponseStream(choices=[])
            last.usage = litellm.Usage(prompt_tokens=120, completion_tokens=40, total_tokens=160)
            return Stream(chunks + [last])
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": text}}],
                                     usage={"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160})

    litellm.completion = completion


def main() -> None:
    if HOST not in ("127.0.0.1", "localhost"):
        sys.exit("The dev harness only listens on this computer.")
    folder = Path(tempfile.mkdtemp(prefix="pa-web-preview-"))
    env = {"PA_AUTH_MODE": "oidc", "PA_AUTH_ISSUERS": GOOGLE, "PA_STORAGE": "database",
           "PA_DATABASE_PATH": str(folder / "preview.db"), "PA_DEMO_ROOT": str(folder / "root"),
           "PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3", "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6",
           "PA_API_PUBLIC_URL": PUBLIC, "PA_OIDC_CLIENT_ID": CLIENT_ID,
           "PA_OIDC_CLIENT_SECRET": "dev-preview-not-a-secret-" + secrets.token_hex(8),
           "PA_OIDC_METADATA_URL": GOOGLE + "/.well-known/openid-configuration",
           "PA_SESSION_SECRET": secrets.token_hex(32),  # new each run: old preview cookies stop working
           "GROQ_DEMO_API_KEY": "dev-preview-fake-key-not-real"}
    for name in ("GROQ_API_KEY", "PA_DEMO_WEB_CONTACT", "PA_DATABASE_URL"):
        os.environ.pop(name, None)
    os.environ.update({"GROQ_DEMO_API_KEY": env["GROQ_DEMO_API_KEY"], "PA_DEMO_ROOT": env["PA_DEMO_ROOT"],
                       "LITELLM_LOCAL_MODEL_COST_MAP": "True"})  # LiteLLM's bundled price list, not a download
    refuse_network()
    fake_model()

    import uvicorn
    from fastapi.responses import HTMLResponse, RedirectResponse
    from joserfc import jwt
    from joserfc.jwk import RSAKey

    from personal_agent.api import create_app
    from personal_agent.api.config import load_config
    from personal_agent.sql_store import SqlStore, sqlite_connector
    from personal_agent.tenancy import Tenant

    cfg = load_config(env)
    for who, (sub, _name, _email) in PEOPLE.items():
        store = SqlStore(sqlite_connector(cfg.storage.path), Tenant.from_claims(GOOGLE, sub))
        store.add_todo("water the plants")
        store.add_todo("call the plumber")
        store.complete_todo(2)
        store.create_note(f"{who}-trip", "# Trip\n\n- passport\n- tickets\n- charger")
        store.add_fact("likes green tea", "preference")
        store.add_exchange("preview-1", "what can you do?", "I can chat, keep to-dos and notes, remember facts, and "
                                                            "run small multi-step tasks after you approve them.")

    app = create_app(cfg)
    key = RSAKey.generate_key(2048, parameters={"kid": "dev-preview-key"})
    codes: dict[str, dict] = {}
    client = app.state.oauth.create_client("oidc")
    client.server_metadata = {"issuer": GOOGLE, "authorization_endpoint": PUBLIC + "/dev-google/authorize",
                              "token_endpoint": "https://oauth2.example.test/token",
                              "jwks": {"keys": [key.as_dict(private=False)]},
                              "id_token_signing_alg_values_supported": ["RS256"], "_loaded_at": time.time()}

    async def exchange(**params):
        claims = codes.pop(str(params.get("code")), None) or {}
        token = jwt.encode({"alg": "RS256", "kid": "dev-preview-key"}, claims, key)
        return {"access_token": "dev", "token_type": "Bearer", "expires_in": 3600, "id_token": token}

    client.fetch_access_token = exchange

    @app.get("/dev-google/authorize")
    def authorize(state: str = "", nonce: str = "", who: str | None = None):
        if who not in PEOPLE:  # the stand-in for Google's account picker
            links = "".join(f'<li><a href="/dev-google/authorize?{urlencode({"state": state, "nonce": nonce, "who": p})}">'
                            f"{PEOPLE[p][1]} ({PEOPLE[p][2]})</a></li>" for p in PEOPLE)
            return HTMLResponse(f"<!doctype html><title>Preview sign-in</title><h1>Preview sign-in (not Google)</h1>"
                                f"<p>Pick a synthetic person:</p><ul>{links}</ul>")
        sub, name, email = PEOPLE[who]
        now = int(time.time())
        code = secrets.token_hex(8)
        codes[code] = {"iss": GOOGLE, "aud": CLIENT_ID, "sub": sub, "iat": now, "exp": now + 3600, "nonce": nonce,
                       "email": email, "email_verified": True, "name": name}
        return RedirectResponse(f"{PUBLIC}/auth/callback?{urlencode({'code': code, 'state': state})}",
                                status_code=303)

    print(f"DEV PREVIEW API on http://{HOST}:{PORT} (data in {folder}); open {PUBLIC}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
