"""W8e: ONE worker of the multi-worker tests (test_w8e_multiworker.py): the real FastAPI app, in its own process, on
127.0.0.1, on the shared test database. TEST ONLY: never deploy it, never point it at a real database or key.

Real: the whole API (create_app) in database mode, its sign-in, cookies, CSRF check, the hosted chat engine, the task
engine and every shared limit. Fake, inside this process only:
- the model: litellm.completion returns a short streamed reply; a message containing "slowly" streams slowly (so a
  test can stop the process mid-reply), and one containing "trigger429" is refused as Groq's 429 would be;
- Google: /fake-google/authorize signs a person in by name; the code it hands back carries the name and the nonce, so
  whichever worker receives the callback can finish the sign-in (as with a load balancer in front);
- the timings: leases, renewals and the sweep are seconds, not minutes, so a stopped worker is noticed quickly.
Every outgoing HTTP request is refused. The settings come from the environment (W8E_* and the app's own PA_*)."""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from urllib.parse import urlencode

GOOGLE = "https://accounts.google.com"
CLIENT_ID = "w8e-test-client.apps.example.test"


def main() -> None:
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    skew = float(os.environ.get("W8E_CLOCK_SKEW_S") or 0)
    if skew:  # this process's own clock is off by `skew` seconds (the database's clock is not)
        real_time = time.time
        time.time = lambda: real_time() + skew

    import httpx

    def refuse(self, request, *a, **kw):
        raise RuntimeError(f"w8e worker: outgoing request to {request.url.host} refused")

    async def refuse_async(self, request, *a, **kw):
        raise RuntimeError(f"w8e worker: outgoing request to {request.url.host} refused")

    httpx.Client.send, httpx.AsyncClient.send = refuse, refuse_async

    import litellm

    class Stream:
        def __init__(self, chunks, pause_s):
            self._chunks, self._hidden_params, self.pause_s = chunks, {}, pause_s

        def __iter__(self):
            for chunk in self._chunks:
                time.sleep(self.pause_s)
                yield chunk

    calls_file = os.environ.get("W8E_CALLS_FILE")
    slow_s = float(os.environ.get("W8E_SLOW_S") or 3.0)

    def log_call(what: str) -> None:  # every model call this worker makes, with the time (for the tests to count)
        if calls_file:
            with open(calls_file, "a", encoding="utf-8") as f:
                f.write(f"{what} {time.time() - skew:.3f}\n")

    def completion(**kwargs):
        text = " ".join(str(m.get("content", "")) for m in kwargs.get("messages") or [])
        log_call("start")
        try:
            if "trigger429" in text:
                raise litellm.RateLimitError("Rate limit reached for tokens per minute. Please try again in 30s.",
                                             llm_provider="groq", model=kwargs.get("model", ""))
            slow = "slowly" in text
            reply = ("1. Paint slowly.\n2. Buy milk." if "Plan" in text or "plan" in text else
                     "A short canned answer from the w8e test model.")
            if kwargs.get("stream"):
                words = reply.split(" ")
                chunks = [litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": w + " "}}])
                          for w in words]
                last = litellm.ModelResponseStream(choices=[])
                last.usage = litellm.Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120)
                return Stream(chunks + [last], slow_s / len(chunks) if slow else 0.0)
            if slow:
                time.sleep(slow_s)
            return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                                   "message": {"role": "assistant", "content": reply}}],
                                         usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})
        finally:
            log_call("end")

    litellm.completion = completion

    hang = os.environ.get("W8E_HANG_ADD")  # "after", "before" or "twice": the first to-do add, then hang until killed
    if hang:
        from personal_agent import tenant_storage

        original = tenant_storage.TenantTodos.add

        def add(self, title):
            if hang != "before":
                original(self, title)
                if hang == "twice":
                    original(self, title)
            with open(os.environ["W8E_HANG_FLAG"], "w", encoding="utf-8") as f:
                f.write("hanging")
            while True:  # this worker is now "mid-step"; the test kills the process
                time.sleep(1)

        tenant_storage.TenantTodos.add = add

    from dataclasses import replace

    import uvicorn
    from fastapi.responses import RedirectResponse
    from joserfc import jwt
    from joserfc.jwk import RSAKey

    from personal_agent.api import chat as api_chat
    from personal_agent.api import create_app
    from personal_agent.api import tasks as api_tasks
    from personal_agent.api.chat_runs import ChatRuns
    from personal_agent.api.config import load_config
    from personal_agent.demo.config import StorageConfig
    from personal_agent.task_store import TaskStore

    from personal_agent import shared_state, usage_controls

    lease = float(os.environ.get("W8E_LEASE_S") or 2.0)
    TaskStore.LEASE_S, TaskStore.RENEW_S = lease, lease / 4
    ChatRuns.LEASE_S, api_chat.RENEW_S = lease, lease / 4
    usage_controls.STALE_SLOT_S, usage_controls.SLOT_RENEW_S = lease, lease / 4  # G3.4's running-request slots
    shared_state.SharedConcurrency.__init__.__kwdefaults__.update(lease_s=lease, renew_s=lease / 4)  # app-wide slots
    api_tasks.TaskHub.SWEEP_S = float(os.environ.get("W8E_SWEEP_S") or 1.0)

    cfg = load_config(dict(os.environ))
    if os.environ.get("W8E_DB_URL"):
        cfg = replace(cfg, storage=StorageConfig("database", url=os.environ["W8E_DB_URL"]),
                      db_schema=os.environ["W8E_DB_SCHEMA"], shared_state="database")
    app = create_app(cfg)

    key = RSAKey.generate_key(2048, parameters={"kid": "w8e-key"})
    client = app.state.oauth.create_client("oidc")
    public = cfg.oidc.public_url
    client.server_metadata = {"issuer": GOOGLE, "authorization_endpoint": public + "/fake-google/authorize",
                              "token_endpoint": "https://oauth2.example.test/token",
                              "jwks": {"keys": [key.as_dict(private=False)]},
                              "id_token_signing_alg_values_supported": ["RS256"], "_loaded_at": time.time()}

    async def exchange(**params):
        who = json.loads(base64.urlsafe_b64decode(str(params.get("code")).encode()))
        now = int(time.time())
        claims = {"iss": GOOGLE, "aud": CLIENT_ID, "sub": f"w8e-{who['who']}", "iat": now, "exp": now + 3600,
                  "nonce": who["nonce"], "email": f"{who['who']}@example.test", "email_verified": True,
                  "name": who["who"].title()}
        return {"access_token": "w8e", "token_type": "Bearer", "expires_in": 3600,
                "id_token": jwt.encode({"alg": "RS256", "kid": "w8e-key"}, claims, key)}

    client.fetch_access_token = exchange

    @app.get("/fake-google/authorize")
    def authorize(state: str = "", nonce: str = "", who: str = "alice"):
        code = base64.urlsafe_b64encode(json.dumps({"who": who, "nonce": nonce}).encode()).decode()
        return RedirectResponse(f"{public}/auth/callback?{urlencode({'code': code, 'state': state})}",
                                status_code=303)

    port = int(os.environ["W8E_PORT"])
    print(f"W8E READY {port} {os.getpid()}", flush=True)  # the real interpreter's pid (on Windows a venv's python.exe is a launcher)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", proxy_headers=False)  # as the image runs


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
