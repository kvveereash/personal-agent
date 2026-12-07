"""W9 stage 4: the client of the container smoke test (test only, local only; see sitecustomize.py beside it).

    python smoke.py BASE_URL PUBLIC_ORIGIN [--refused NAME]

BASE_URL is where to send requests, PUBLIC_ORIGIN the origin the app believes it has (PA_API_PUBLIC_URL). --refused NAME:
an account (NAME@example.test) that PA_API_ALLOWED_EMAILS does not admit, which must be refused at sign-in. Every account
and message is synthetic. Prints one line per check and a JSON summary last; exits 1 if a check failed."""

import json
import re
import sys
import time
from urllib.parse import parse_qs, urlsplit

import httpx

BASE, PUBLIC = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
RESULTS: dict = {"failed": [], "request_ids": [], "passed": 0}


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""), flush=True)
    if ok:
        RESULTS["passed"] += 1
    else:
        RESULTS["failed"].append(name)


def call(method: str, path: str, **kw) -> httpx.Response:
    headers = {"Connection": "close", **kw.pop("headers", {})}  # a new connection each time: either worker may answer
    r = httpx.request(method, BASE + path, headers=headers, timeout=60, **kw)
    if "x-request-id" in r.headers:
        RESULTS["request_ids"].append(r.headers["x-request-id"])
    return r


def callback(who: str) -> httpx.Response:
    """The whole sign-in against the fake Google inside the container, up to the app's answer to the callback."""
    r = call("GET", "/auth/login")
    assert r.status_code == 302 and r.headers["location"].startswith(PUBLIC + "/fake-google/authorize"), r.status_code
    handshake = r.cookies.get("pa_oauth")
    q = parse_qs(urlsplit(r.headers["location"]).query)
    r = call("GET", "/fake-google/authorize", params={"state": q["state"][0], "nonce": q["nonce"][0], "who": who})
    q = parse_qs(urlsplit(r.headers["location"]).query)
    return call("GET", "/auth/callback", params={"code": q["code"][0], "state": q["state"][0]},
                headers={"Cookie": f"pa_oauth={handshake}"})


def sign_in(who: str) -> dict:
    """A sign-in that must succeed: returns the session's headers."""
    r = callback(who)
    assert r.status_code == 303 and r.headers["location"] == "/", (r.status_code, r.headers.get("location"))
    return {"Cookie": f"pa_session={r.cookies['pa_session']}"}


def write_headers(session: dict) -> dict:
    return {**session, "Origin": PUBLIC, "X-PA-CSRF": "1"}


def say(session: dict, text: str) -> tuple[int, list[tuple[str, dict]], dict | None]:
    events, event = [], None
    with httpx.stream("POST", BASE + "/api/chat/messages", json={"text": text}, headers=write_headers(session),
                      timeout=90) as r:
        if "x-request-id" in r.headers:
            RESULTS["request_ids"].append(r.headers["x-request-id"])
        if r.status_code != 200:
            r.read()
            return r.status_code, [], None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event:
                events.append((event, json.loads(line[6:])))
    return 200, events, next((d for e, d in events if e == "done"), None)


def main() -> int:
    for _ in range(240):
        try:
            if call("GET", "/healthz").status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    r = call("GET", "/healthz")
    check("GET /healthz answers ok", r.status_code == 200 and r.json() == {"status": "ok"})

    page = call("GET", "/")
    csp = page.headers.get("content-security-policy", "")
    check("the React page loads with its Content-Security-Policy",
          page.status_code == 200 and '<div id="root">' in page.text and "script-src 'self'" in csp)
    assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', page.text)
    kinds = {}
    for path in assets:
        a = call("GET", path)
        kinds[path.rsplit(".", 1)[-1]] = (a.status_code, a.headers.get("content-type", "").split(";")[0], len(a.content))
    check("its script and stylesheet load with the right types",
          kinds.get("js", (0, ""))[0] == 200 and "javascript" in kinds["js"][1] and kinds.get("css", (0, ""))[0] == 200
          and kinds["css"][1] == "text/css", str(kinds))
    icon = call("GET", "/favicon.svg")
    check("a deep link answers with the page", call("GET", "/chat").status_code == 200)
    check("the favicon loads", icon.status_code == 200, str(icon.status_code))
    check("signed out: /api/me is 401", call("GET", "/api/me").status_code == 401)

    alice, bob = sign_in("alice"), sign_in("bob")
    me = [call("GET", "/api/me", headers=s).json() for s in (alice, bob)]
    check("fake Google sign-in: each person is themselves",
          [m.get("display_name") for m in me] == ["Alice", "Bob"] and me[0]["email"] == "alice@example.test", str(me))
    if "--refused" in sys.argv:
        r = callback(sys.argv[sys.argv.index("--refused") + 1])
        check("an account not on the allowlist is refused at sign-in, with no session",
              r.status_code == 303 and r.headers["location"] == "/?signin=refused&reason=not_allowed"
              and not r.cookies.get("pa_session"), f"{r.status_code} {r.headers.get('location')}")
    r = call("POST", "/api/chat/messages", json={"text": "hi"}, headers=alice)
    check("a write without the CSRF header is refused", r.status_code == 403, str(r.status_code))

    status, events, done = say(alice, "tell me a short joke")  # the chat route: the model's words stream as they come
    names = [e for e, _ in events]
    streamed = "".join(d.get("text", "") for e, d in events if e == "delta")
    check("chat streams: start, status, deltas, done",
          status == 200 and names[:1] == ["start"] and "status" in names and names.count("delta") >= 2
          and names[-1] == "done", f"{status} {names}")
    check("the streamed reply is the fake model's", done is not None and done.get("kind") == "answer"
          and done.get("route") == "chat" and "container smoke test model" in done.get("text", "")
          and "canned" in streamed, json.dumps(done)[:200] if done else "no done")
    status, events, done = say(alice, "tell me a short fact about tea PRIVATE-SMOKE-TEXT-7731")  # the agent route
    check("an agent reply (CrewAI) comes back whole from the fake model",
          status == 200 and done is not None and done.get("kind") == "answer" and done.get("route") == "agent"
          and "container smoke test model" in done.get("text", ""), json.dumps(done)[:200] if done else "no done")
    status, _, done = say(alice, "add buy milk to my to-do list")
    todos = call("GET", "/api/todos", headers=alice).json()["todos"]
    check("a to-do added by chat is saved", any("milk" in t["title"].lower() for t in todos),
          f"{status} {done.get('kind') if done else None}")
    check("another person doesn't see it", call("GET", "/api/todos", headers=bob).json()["todos"] == [])

    for _ in range(40):
        call("GET", "/api/me", headers=alice)
    r = call("POST", "/auth/logout", headers=write_headers(bob))
    check("sign out", r.status_code == 204, str(r.status_code))
    check("the signed-out cookie is refused on every worker",
          all(call("GET", "/api/me", headers=bob).status_code == 401 for _ in range(12)))
    RESULTS["secrets_sent"] = [alice["Cookie"].split("=", 1)[1], bob["Cookie"].split("=", 1)[1]]
    summary = {"passed": RESULTS["passed"], "failed": RESULTS["failed"], "request_ids": RESULTS["request_ids"],
               "cookies": RESULTS["secrets_sent"]}
    print("SUMMARY " + json.dumps(summary), flush=True)
    return 1 if RESULTS["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
