"""G2.14 pre-flight script (scripts/cloudflare_trackb_preflight.py), offline: a MockTransport plays Cloudflare (tool
calls, text, a server-sent-event stream, and a timeout when the client's read timeout is tiny). Checked: every check
passes against a well-behaved provider; the usage gate stops it before anything is sent; nothing is ever executed;
no secret reaches the report; the agent route is closed afterwards."""
import importlib.util
import json

import httpx
import litellm
import pytest
from test_benchmark import clean_state  # noqa: F401  (autouse: no probe, budget, recorder or route left on)

import personal_agent.chat as chat
from personal_agent import llm
from personal_agent.config import PROJECT_ROOT

TOKEN = "cf_FAKE_PREFLIGHT_TOKEN_0123456789ab"
ACCOUNT = "00112233445566778899aabbccddeeff"


def preflight():
    spec = importlib.util.spec_from_file_location("cf_preflight", PROJECT_ROOT / "scripts" /
                                                  "cloudflare_trackb_preflight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sse(model):
    def chunk(delta, finish=None, usage=None, choices=True):
        body = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else []}
        if usage:
            body["usage"] = usage
        return f"data: {json.dumps(body)}\n\n"
    text = (chunk({"role": "assistant", "content": "A hash table "}) + chunk({"content": "maps keys to values."}) +
            chunk({}, "stop") + chunk(None, usage={"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29},
                                      choices=False) + "data: [DONE]\n\n")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=text.encode())


@pytest.fixture
def cloudflare(monkeypatch):
    for name, value in {"CLOUDFLARE_API_TOKEN": TOKEN, "CLOUDFLARE_ACCOUNT_ID": ACCOUNT}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("CLOUDFLARE_MODEL", raising=False)
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [])
    monkeypatch.setattr(litellm, "suppress_debug_info", litellm.suppress_debug_info)
    sent = []

    def handler(request: httpx.Request):
        timeout = (request.extensions.get("timeout") or {}).get("read")
        if timeout is not None and timeout < 0.01:
            raise httpx.ReadTimeout("read timed out", request=request)
        body = json.loads(request.content)
        sent.append(body)
        if body.get("stream"):
            return _sse(body["model"])
        if body.get("tools"):
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                       "function": {"name": "count_items", "arguments": "{\"list_name\": \"groceries\"}"}}]}
            finish = "tool_calls"
        else:
            message, finish = {"role": "assistant", "content": "A hash table maps keys to values."}, "stop"
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
                                         "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                                         "usage": {"prompt_tokens": 120, "completion_tokens": 12,
                                                   "total_tokens": 132}})

    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(litellm, "client_session", httpx.Client(transport=httpx.MockTransport(handler)))
    yield sent
    litellm.in_memory_llm_clients_cache.flush_cache()


def run(monkeypatch, capsys, argv, usage):
    module = preflight()
    monkeypatch.setattr(module, "ROOT", PROJECT_ROOT / "tests")  # no real .env is loaded
    code = module.main(argv, usage_check=usage)
    return code, json.loads(capsys.readouterr().out)


def usage(tmp_path, analytics=None, error=None):
    """(ledger, fetch) for the script's usage gate: a temporary ledger and fake analytics."""
    from personal_agent import cloudflare_ledger as cfl

    def fetch(day):
        if error:
            raise cfl.UsageUnavailable(error)
        return analytics or {}
    return cfl.Ledger(tmp_path / "ledger.jsonl"), fetch


def test_every_check_passes_against_a_well_behaved_provider(monkeypatch, capsys, cloudflare, tmp_path):
    ledger, fetch = usage(tmp_path)
    code, report = run(monkeypatch, capsys, ["--model", "both"], (ledger, fetch))
    assert code == 0 and report["all_ok"]
    for result in report["results"]:
        checks = result["checks"]
        assert checks["tool_call"]["client"] == "LiteLLMWithoutCacheMarker" and checks["tool_call"]["is_litellm"]
        assert checks["tool_call"]["name"] == "count_items" and checks["tool_call"]["arguments"] == {
            "list_name": "groceries"} and checks["tool_call"]["executed"] is False
        assert checks["tool_call"]["requests_seen_by_probe"] == 1  # the probe saw it
        assert checks["text"]["reasoning_leak_markers"] == [] and checks["text"]["prompt_tokens"] == 120
        assert checks["stream"]["usage_reported"] and checks["stream"]["chunks"] > 1
        assert checks["audit"]["held_back"] and checks["model_lock"]["refused"]
        assert checks["timeout"]["kind"] == "timeout"
    assert len(cloudflare) == 6  # 3 per model; the audit, lock and timeout checks sent nothing that was answered
    assert {b["model"] for b in cloudflare} == {"@cf/qwen/qwen3.8-27b", "@cf/openai/gpt-oss-120b"}
    assert all(b.get("reasoning_effort") == "low" for b in cloudflare)
    assert not any("someone.real@gmail.com" in json.dumps(b) for b in cloudflare)
    text = json.dumps(report)
    assert TOKEN not in text and ACCOUNT not in text
    assert llm._agent_route is None and not llm.probe_active()
    # G2.14.1: every request that ran is in the ledger with its reported tokens; the 1 ms timeouts at their worst case
    entries = [e for e in ledger.entries() if e["kind"] == "request"]
    measured = [e for e in entries if not e["estimated"]]
    assert len(measured) == 6 and all(e["input_tokens"] for e in measured)
    assert sum(e["estimated"] for e in entries) == 2  # the two timeouts
    assert [e["kind"] for e in ledger.entries()].count("release") == 2
    assert not any("someone.real" in json.dumps(e) or "hash table" in json.dumps(e) for e in ledger.entries())


@pytest.mark.parametrize("case", ["cannot_check", "over_ceiling"])
def test_the_usage_gate_stops_it_before_anything_is_sent(monkeypatch, capsys, cloudflare, tmp_path, case):
    if case == "cannot_check":
        gate = usage(tmp_path, error="analytics: not authorized for that account")
    else:
        gate = usage(tmp_path, analytics={("2026-11-11T08:00:00Z", "@cf/qwen/qwen3.8-27b"): 7_900.0})
        gate[0].clock = lambda: __import__("datetime").datetime(2026, 11, 11, 9, 0, tzinfo=__import__(
            "datetime").timezone.utc)
    code, report = run(monkeypatch, capsys, ["--model", "qwen"], gate)
    assert code == 3 and report["status"].startswith("not run") and not cloudflare
    assert not [e for e in gate[0].entries() if e["kind"] in ("request", "reserve")]


def test_the_dry_run_sends_nothing(monkeypatch, capsys, cloudflare):
    code, report = run(monkeypatch, capsys, ["--dry-run"], lambda e: pytest.fail("no usage check on a dry run"))
    assert code == 0 and report["plan"]["billable_requests"] == 6 and not cloudflare
