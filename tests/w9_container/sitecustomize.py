"""W9 stage 4: fakes for a LOCAL smoke test of the built container. TEST ONLY: .dockerignore keeps tests/ out of the
image; never use this near a real key or database.

Mounted read-only at /smoke and found through PYTHONPATH, so the image's own ENTRYPOINT and CMD run unchanged. Only with
PA_SMOKE_FAKES=1:
- every Python process: tests/w9_netguard (mounted at /netguard) refuses and records any connection or name lookup beyond
  the container, except the database host named in PA_SMOKE_ALLOW;
- uvicorn's worker processes only: the model (litellm.completion) and Google (/fake-google/authorize and the token
  exchange) are fakes, as in tests/w8e_server.py. The entrypoint and the supervisor are left as they are.
PA_SMOKE_SLOW_S=N makes every fake model call take about N seconds longer, to rehearse the runbook's checks that stop
the app while a task or a reply is in progress."""

import os
import sys


def _netguard() -> None:
    path = "/netguard/sitecustomize.py"
    if os.path.exists(path):
        import importlib.util

        spec = importlib.util.spec_from_file_location("pa_netguard", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for host in filter(None, os.environ.get("PA_SMOKE_ALLOW", "").split(",")):
            module._LOOPBACK.add(host.strip().lower())


def _fakes() -> None:
    import base64
    import json
    import time
    from urllib.parse import urlencode

    import litellm

    reply = "A short canned answer from the container smoke test model."
    slow = float(os.environ.get("PA_SMOKE_SLOW_S") or 0)

    def completion(**kwargs):
        if kwargs.get("stream"):
            chunks = [litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": word + " "}}])
                      for word in reply.split(" ")]
            last = litellm.ModelResponseStream(choices=[])
            last.usage = litellm.Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120)

            class Stream:
                _hidden_params: dict = {}

                def __iter__(self):
                    for chunk in chunks + [last]:
                        time.sleep(0.2 + slow / len(chunks))
                        yield chunk

            return Stream()
        time.sleep(slow)
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": reply}}],
                                     usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})

    litellm.completion = completion

    from fastapi.responses import RedirectResponse
    from joserfc import jwt
    from joserfc.jwk import RSAKey

    import personal_agent.api
    from personal_agent.api import app as app_module

    original = app_module.create_app

    def create_app(*args, **kwargs):
        app = original(*args, **kwargs)
        google, client_id = "https://accounts.google.com", os.environ["PA_OIDC_CLIENT_ID"]
        key = RSAKey.generate_key(2048, parameters={"kid": "smoke-key"})
        client = app.state.oauth.create_client("oidc")
        public = app.state.config.oidc.public_url
        client.server_metadata = {"issuer": google, "authorization_endpoint": public + "/fake-google/authorize",
                                  "token_endpoint": "https://oauth2.example.test/token",
                                  "jwks": {"keys": [key.as_dict(private=False)]},
                                  "id_token_signing_alg_values_supported": ["RS256"], "_loaded_at": time.time()}

        async def exchange(**params):
            who = json.loads(base64.urlsafe_b64decode(str(params.get("code")).encode()))
            now = int(time.time())
            claims = {"iss": google, "aud": client_id, "sub": f"smoke-{who['who']}", "iat": now, "exp": now + 3600,
                      "nonce": who["nonce"], "email": f"{who['who']}@example.test", "email_verified": True,
                      "name": who["who"].title()}
            return {"access_token": "smoke", "token_type": "Bearer", "expires_in": 3600,
                    "id_token": jwt.encode({"alg": "RS256", "kid": "smoke-key"}, claims, key)}

        client.fetch_access_token = exchange

        @app.get("/fake-google/authorize")
        def authorize(state: str = "", nonce: str = "", who: str = "alice"):
            code = base64.urlsafe_b64encode(json.dumps({"who": who, "nonce": nonce}).encode()).decode()
            return RedirectResponse(f"{public}/auth/callback?{urlencode({'code': code, 'state': state})}",
                                    status_code=303)

        print(f"SMOKE fakes installed in worker {os.getpid()}", flush=True)
        return app

    app_module.create_app = create_app
    personal_agent.api.create_app = create_app


if os.environ.get("PA_SMOKE_FAKES") == "1":
    _netguard()
    if "--multiprocessing-fork" in sys.orig_argv:  # a uvicorn worker (spawned child)
        _fakes()
