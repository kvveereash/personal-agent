"""W7: the web client's API contract, checked against the real backend, offline.

The React client (web/) declares, in web/src/api/types.ts, every field it reads from the API. This test runs the real
FastAPI app (W2-W6, with only the model fake, as test_api_w4 does) through a whole session (chat, a task planned,
approved, run and finished, the account) and checks that each response carries every field the client declares for
it. The field lists are read from types.ts itself, so a field renamed or dropped on either side fails here. It also
checks the client never sends a tenant id and only uses routes that exist."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from test_api_w2 import FAKE_KEY  # noqa: F401
from test_api_w4 import as_, groq_stream, model, send, world  # noqa: F401
from test_api_w2 import all_routes

WEB = Path(__file__).resolve().parents[1] / "web" / "src"


def interfaces() -> dict[str, set[str]]:
    """Each `export interface Name {...}` in types.ts, with its own fields (and those of the interface it extends)."""
    text = (WEB / "api" / "types.ts").read_text(encoding="utf-8")
    out: dict[str, set[str]] = {}
    for match in re.finditer(r"export interface (\w+)(?: extends (\w+))? \{(.*?)\n\}", text, re.S):
        name, parent, body = match.groups()
        depth, fields = 0, set()
        for line in body.splitlines():
            if depth == 0:
                field = re.match(r"\s+(\w+)\??:", line)
                if field:
                    fields.add(field.group(1))
            depth += line.count("{") - line.count("}")
        out[name] = fields | out.get(parent or "", set())
    return out


def has(payload: dict, interface: str, types: dict[str, set[str]]) -> None:
    missing = types[interface] - set(payload)
    assert not missing, f"{interface}: the API's response has no {sorted(missing)}"


def test_types_ts_is_read():
    types = interfaces()
    assert {"Me", "Todo", "Fact", "Usage", "Account", "Sessions", "Reply", "ChatState", "TaskSummary", "TaskStep",
            "TaskDetail", "Preview", "PreviewStep", "TaskStatusView", "TaskResults"} <= set(types)
    assert "storage" in types["Account"] and "display_name" in types["Account"]  # extends Me


def test_every_field_the_client_reads_is_in_the_real_responses(world):
    import time

    from personal_agent.sql_store import SqlStore, sqlite_connector
    from test_api_w2 import seed, tenant

    cfg, _identity, client, model = world
    seed(SqlStore(sqlite_connector(cfg.storage.path), tenant("alice")), "alice")
    types = interfaces()
    client = as_(world, "alice")

    has(client.get("/api/me").json(), "Me", types)
    has(client.get("/api/todos?include_done=true").json()["todos"][0], "Todo", types)
    has(client.get("/api/memory").json()["facts"][0], "Fact", types)
    usage = client.get("/api/usage").json()
    has(usage, "Usage", types)

    model.script.append(groq_stream(["A short ", "answer."]))
    done = send(client, "tell me something short")[-1][1]
    has(done, "Reply", types)
    has(client.get("/api/chat").json(), "ChatState", types)
    has(client.get("/api/usage").json()["today"], "UsageToday", types)
    history = client.get("/api/chat/history").json()["chats"]
    assert history and set(history[0][0]) >= {"role", "text"}

    r = client.post("/api/tasks", json={"request": "plan my day: read for 1 hour", "client_token": "contract01"})
    detail = r.json()
    has(detail, "TaskDetail", types)
    has(detail["task"], "TaskSummary", types)
    task_id = detail["task"]["id"]
    preview = client.get(f"/api/tasks/{task_id}/preview").json()
    has(preview, "Preview", types)
    has(preview["steps"][0], "PreviewStep", types)
    approved = client.post(f"/api/tasks/{task_id}/approve", json={"fingerprint": preview["fingerprint"]}).json()
    has(approved["steps"][0], "TaskStep", types)
    assert set(approved["actions"]) <= {"approve", "reject", "execute", "cancel", "delete"}  # the TaskAction union
    has(client.post(f"/api/tasks/{task_id}/execute").json(), "TaskStatusView", types)
    end = time.monotonic() + 30
    while client.get(f"/api/tasks/{task_id}/status").json()["running"] and time.monotonic() < end:
        time.sleep(0.05)
    has(client.get(f"/api/tasks/{task_id}/results").json(), "TaskResults", types)

    has(client.get("/api/account").json(), "Account", types)
    has(client.get("/api/account").json()["storage"], "Storage", types)
    has(client.get("/api/account/sessions").json(), "Sessions", types)


def test_the_client_only_calls_routes_that_exist_and_never_sends_a_tenant_id(tmp_path):
    """Every API path written in the client's source is served by the app (with sign-in on, as deployed), and no
    source file sends an identity or keeps one in the browser."""
    from test_api_w3 import build as build_signed_in

    served = {path for path, _ in all_routes(build_signed_in(tmp_path)[2].app.routes)}
    source = "\n".join(p.read_text(encoding="utf-8") for p in WEB.rglob("*.ts*") if ".test." not in p.name
                       and "test" not in p.parts)
    called = set(re.findall(r"['`](/(?:api|auth)/[^'`?$]*)", source))
    assert called, "no API paths found in the client"
    patterns = [re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", path) + "$") for path in served]
    for path in sorted(called):
        concrete = re.sub(r"\$\{[^}]+\}", "x", path).rstrip("/")
        assert any(p.match(concrete) for p in patterns), f"the client calls {path}, which the API doesn't serve"
    for leak in ("tenant_id", "tenant:", "X-Tenant", "owner:", "user_id"):
        assert leak not in source, f"the client source mentions {leak}"
    for store in ("localStorage", "sessionStorage", "document.cookie"):  # the session is the backend's HttpOnly cookie
        assert store not in source, f"the client source uses {store}"
