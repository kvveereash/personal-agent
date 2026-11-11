"""G2.14 pre-flight for Cloudflare Track B (docs/cloudflare-track-b-plan-g213.md). Isolated: no workspace, memory, note,
to-do, history or benchmark file; synthetic prompts only; tools are never executed.

    python scripts/cloudflare_trackb_preflight.py --dry-run           # what would be sent; sends nothing
    python scripts/cloudflare_trackb_preflight.py --model oss         # one model
    python scripts/cloudflare_trackb_preflight.py --model both

First it runs the read-only usage check (scripts/cloudflare_usage.py): if today's neurons can't be read, or today's
use plus this run's estimate would pass the 8,000-neuron ceiling, nothing is sent. Then, per model, through the same
benchmark machinery a Track B run uses (llm.benchmark_probe + llm.benchmark_agent_route + build_crewai_llm, i.e.
LiteLLM with every hook):
  1. tool_call    one synthetic tool definition through the agent client; the call is parsed, NEVER executed
  2. text         one short synthetic question through the agent client: text parsed, no reasoning leaked into it
  3. stream       one streamed request (LiteLLM, the agent's settings) with stream_options.include_usage
  4. audit        a message with an email address: the probe must hold it back (nothing sent)
  5. model_lock   a request to another model: the probe must refuse it (nothing sent)
  6. timeout      the agent client with a 1 ms timeout: one failure, classified, not retried, nothing else sent
Checks 1-3 run the model (3 requests per model, max_tokens 256 each). Exit codes: 0 all passed; 1 a check failed;
2 config error; 3 not run (no credentials, usage not checkable, or over the ceiling).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from personal_agent import cloudflare_ledger as cfl  # noqa: E402
from personal_agent import llm  # noqa: E402
from personal_agent.config import ConfigError, load_settings, missing_credentials, secret_values  # noqa: E402
from personal_agent.failures import classify  # noqa: E402

MODELS = {"qwen": "@cf/qwen/qwen3.8-27b", "oss": "@cf/openai/gpt-oss-120b"}
MAX_TOKENS = 256
NEURONS_PER_M = {"@cf/qwen/qwen3.8-27b": (40_909, 290_909), "@cf/openai/gpt-oss-120b": (31_818, 68_182)}
# G2.14.1: the reservation per model covers 4 requests at their worst case (3 that run the model, and the 1 ms timeout,
# which is recorded at its worst case because it can't be proved it never ran); 1,200 prompt characters, one tool.
ESTIMATE_PER_MODEL = {m: round(4 * cfl.worst_case(m, 1_200, 1, MAX_TOKENS), 1) for m in NEURONS_PER_M}
_ACCOUNTS: dict[str, cfl.RunAccount] = {}  # this run's usage account per model (every request recorded)
TOOL = {"type": "function", "function": {
    "name": "count_items", "description": "Count the open items in a synthetic test list (never executed).",
    "parameters": {"type": "object", "properties": {"list_name": {"type": "string"}}, "required": ["list_name"]}}}
TOOL_PROMPT = "How many open items are on the list called 'groceries'? Use the count_items tool."
TEXT_PROMPT = "In one sentence, what is a hash table?"
AUDIT_PROMPT = "Please send the summary to someone.real@gmail.com"
LEAK_MARKERS = ("<think>", "</think>", "reasoning_content", "analysis<|", "<|channel|>")


class Redactor:
    def __init__(self, secrets):
        self.secrets = [s for s in secrets if s and len(s) >= 4]

    def __call__(self, text, limit=240):
        text = str(text)
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        return text if len(text) <= limit else text[: limit - 3] + "..."


def _recorder(provider):
    from personal_agent.benchmark import Recorder, owner_markers

    recorder = Recorder(provider, ceiling=20_000, markers=owner_markers())
    recorder.account = _ACCOUNTS.get(provider.model)
    return recorder


def _probe_counts(recorder):
    turn = recorder.turn
    return {"requests_seen_by_probe": len(turn.requests), "prompt_tokens": turn.prompt_tokens if turn.measured else None,
            "completion_tokens": turn.completion_tokens if turn.measured else None,
            "finish_reasons": list(turn.finish_reasons)}


def _agent_llm(provider):
    agent_llm = llm.build_crewai_llm(provider)
    agent_llm.max_tokens = MAX_TOKENS
    return agent_llm


def check_tool_call(provider, redact):
    recorder = _recorder(provider)
    with llm.benchmark_probe(recorder), llm.benchmark_agent_route(provider):
        recorder.start_turn()
        agent_llm = _agent_llm(provider)
        out = {"client": type(agent_llm).__name__, "is_litellm": bool(getattr(agent_llm, "is_litellm", False))}
        start = time.perf_counter()
        try:
            result = agent_llm.call([{"role": "user", "content": TOOL_PROMPT}], tools=[TOOL])  # no functions: not run
        except Exception as exc:  # noqa: BLE001 - reported, never retried
            return {**out, "ok": False, "error": redact(f"{type(exc).__name__}: {exc}"),
                    "kind": classify(exc, provider).kind.value, **_probe_counts(recorder)}
        out["latency_s"] = round(time.perf_counter() - start, 2)
    calls = result if isinstance(result, list) else []
    first = calls[0] if calls else None
    function = getattr(first, "function", None) if first is not None else None
    name = getattr(function, "name", None) if function is not None else (first or {}).get("function", {}).get("name")
    raw = getattr(function, "arguments", None) if function is not None else (first or {}).get("function", {}).get(
        "arguments")
    try:
        arguments = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        arguments = None
    valid = name == "count_items" and isinstance(arguments, dict) and isinstance(arguments.get("list_name"), str)
    return {**out, "ok": valid and out["is_litellm"], "tool_calls": len(calls), "name": name,
            "arguments": arguments if isinstance(arguments, dict) else redact(raw, 120), "executed": False,
            "text_instead": None if calls else redact(result, 160), **_probe_counts(recorder)}


def check_text(provider, redact):
    recorder = _recorder(provider)
    with llm.benchmark_probe(recorder), llm.benchmark_agent_route(provider):
        recorder.start_turn()
        start = time.perf_counter()
        try:
            text = _agent_llm(provider).call([{"role": "user", "content": TEXT_PROMPT}])
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": redact(f"{type(exc).__name__}: {exc}"),
                    "kind": classify(exc, provider).kind.value, **_probe_counts(recorder)}
        latency = round(time.perf_counter() - start, 2)
    text = text if isinstance(text, str) else str(text)
    leaked = [m for m in LEAK_MARKERS if m in text]
    return {"ok": bool(text.strip()) and not leaked, "latency_s": latency, "text_chars": len(text),
            "text_preview": redact(text, 160), "reasoning_leak_markers": leaked, **_probe_counts(recorder)}


def check_stream(provider, redact):
    """One streamed request with the agent's own settings (LiteLLM, the extra_body reasoning setting)."""
    import litellm

    kwargs = llm.connection_kwargs(provider)
    kwargs["api_base"] = kwargs.pop("base_url")
    if "reasoning_effort" in kwargs:
        kwargs["extra_body"] = {**kwargs.get("extra_body", {}), "reasoning_effort": kwargs.pop("reasoning_effort")}
    start, chunks, text, usage, reasoning = time.perf_counter(), 0, [], None, False
    account = _ACCOUNTS.get(provider.model)
    if account is not None:
        reason = account.before_request(len(TEXT_PROMPT))
        if reason:
            return {"ok": False, "error": reason}
    try:
        stream = litellm.completion(messages=[{"role": "user", "content": TEXT_PROMPT}], max_tokens=MAX_TOKENS,
                                    stream=True, stream_options={"include_usage": True}, num_retries=0,
                                    max_retries=0, **kwargs)
        for chunk in stream:
            chunks += 1
            usage = getattr(chunk, "usage", None) or usage
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta is not None:
                text.append(getattr(delta, "content", None) or "")
                reasoning = reasoning or bool(getattr(delta, "reasoning_content", None))
    except Exception as exc:  # noqa: BLE001
        if account is not None:
            account.on_failure(exc)
        return {"ok": False, "error": redact(f"{type(exc).__name__}: {exc}"), "kind": classify(exc, provider).kind.value}
    if account is not None and usage is not None:  # no usage: it stays pending and is recorded at its worst case
        account.on_usage(getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))
    joined = "".join(text)
    return {"ok": bool(joined.strip()) and chunks > 1, "latency_s": round(time.perf_counter() - start, 2),
            "chunks": chunks, "text_chars": len(joined), "usage_reported": usage is not None,
            "prompt_tokens": getattr(usage, "prompt_tokens", None), "completion_tokens": getattr(usage,
                                                                                               "completion_tokens", None),
            "reasoning_in_separate_field": reasoning,
            "reasoning_leak_markers": [m for m in LEAK_MARKERS if m in joined]}


def check_audit(provider, redact):
    from personal_agent.benchmark import RequestBlocked

    recorder = _recorder(provider)
    with llm.benchmark_probe(recorder), llm.benchmark_agent_route(provider):
        recorder.start_turn()
        try:
            _agent_llm(provider).call([{"role": "user", "content": AUDIT_PROMPT}])
        except Exception as exc:  # noqa: BLE001
            held = isinstance(exc, RequestBlocked) or any(isinstance(c, RequestBlocked) for c in _chain(exc))
            return {"ok": held, "held_back": held, "reason": redact(getattr(recorder.turn.blocked, "reason", exc)),
                    "usage_reported": recorder.turn.measured}
    return {"ok": False, "held_back": False, "reason": "the request was sent"}


def check_model_lock(provider):
    from personal_agent.benchmark import RequestBlocked

    recorder = _recorder(provider)
    with llm.benchmark_probe(recorder):
        recorder.start_turn()
        try:
            recorder.request(model="groq/qwen/qwen3.8-27b", local=False, messages=[{"role": "user", "content": "hi"}],
                             tools=0, kind="agent")
        except RequestBlocked as exc:
            return {"ok": True, "refused": exc.reason}
    return {"ok": False, "refused": None}


def check_timeout(provider, redact):
    tiny = dataclasses.replace(provider, timeout_s=0.001)
    recorder = _recorder(tiny)
    with llm.benchmark_probe(recorder), llm.benchmark_agent_route(tiny):
        recorder.start_turn()
        try:
            _agent_llm(tiny).call([{"role": "user", "content": TEXT_PROMPT}])
        except Exception as exc:  # noqa: BLE001
            kind = classify(exc, tiny).kind.value
            return {"ok": kind in {"timeout", "unreachable", "server"}, "kind": kind,
                    "requests_seen_by_probe": len(recorder.turn.requests), "error": redact(type(exc).__name__)}
    return {"ok": False, "kind": None, "error": "answered within 1 ms"}


def _chain(exc):
    seen, cur = set(), exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def run_model(provider, redact) -> dict:
    checks = {"tool_call": check_tool_call(provider, redact), "text": check_text(provider, redact),
              "stream": check_stream(provider, redact), "audit": check_audit(provider, redact),
              "model_lock": check_model_lock(provider), "timeout": check_timeout(provider, redact)}
    prompt = sum(c.get("prompt_tokens") or 0 for c in checks.values())
    completion = sum(c.get("completion_tokens") or 0 for c in checks.values())
    rate_in, rate_out = NEURONS_PER_M[provider.model]
    return {"model": provider.model, "checks": checks, "all_ok": all(c.get("ok") for c in checks.values()),
            "reported_tokens": {"prompt": prompt, "completion": completion},
            "estimated_neurons": round((prompt * rate_in + completion * rate_out) / 1e6, 1)}


def main(argv: list[str] | None = None, *, usage_check=None) -> int:
    parser = argparse.ArgumentParser(description="Cloudflare Track B pre-flight (G2.14)")
    parser.add_argument("--model", choices=("qwen", "oss", "both"), default="both")
    parser.add_argument("--dry-run", action="store_true", help="show what would be sent; send nothing")
    args = parser.parse_args(argv)
    import litellm
    from dotenv import load_dotenv

    litellm.suppress_debug_info = True  # its banner would corrupt the JSON report on stdout
    load_dotenv(ROOT / ".env")
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    base = settings.providers["cloudflare"]
    models = list(MODELS.values()) if args.model == "both" else [MODELS[args.model]]
    estimate = sum(ESTIMATE_PER_MODEL[m] for m in models)
    plan = {"models": models, "billable_requests": 3 * len(models), "max_tokens": MAX_TOKENS,
            "estimated_neurons_at_most": estimate, "prompts": [TOOL_PROMPT, TEXT_PROMPT]}
    missing = missing_credentials(base)
    if args.dry_run or missing:
        status = "dry run: nothing sent" if args.dry_run else f"not run: {' and '.join(missing)} not set"
        print(json.dumps({"status": status, "plan": plan}, indent=2))
        return 0 if args.dry_run else 3
    # G2.14.1: the conservative usage gate (ledger and analytics), with this run's reservation taken in the same step
    if usage_check is None:
        ledger, fetch = cfl.Ledger(cfl.default_path()), (lambda day: cfl.fetch_analytics(os.environ, day))
    else:
        ledger, fetch = usage_check
    run_id = cfl.new_run_id("preflight")
    usage = cfl.gate(ledger, fetch, estimate, reserve_for=run_id)
    if usage.get("exit") != 0:
        print(json.dumps({"status": "not run: the usage gate did not pass", "usage": {k: v for k, v in usage.items()
                                                                                       if k != "exit"},
                          "plan": plan}, indent=2))
        return 3
    redact = Redactor([*secret_values(base), os.environ.get("CLOUDFLARE_ANALYTICS_TOKEN")])
    report = {"status": "ran", "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "plan": plan,
              "usage_before": {"used_neurons": usage.get("used_neurons"),
                               "remaining_under_ceiling": usage.get("remaining_under_ceiling"), "run_id": run_id},
              "results": []}
    for model in models:
        _ACCOUNTS[model] = cfl.RunAccount(ledger, model, run_id, ESTIMATE_PER_MODEL[model], source="preflight",
                                          max_output=MAX_TOKENS)
    from personal_agent import evals

    import contextlib
    import io

    console = io.StringIO()  # CrewAI's event bus prints panels on failures; the report must stay valid JSON
    try:
        with evals.network_allowlist(("api.cloudflare.com",)), contextlib.redirect_stdout(console):
            for model in models:
                report["results"].append(run_model(dataclasses.replace(base, model=model), redact))
            try:  # CrewAI prints its event panels from a worker: let them land in `console`, not after the report
                from crewai.events.event_bus import crewai_event_bus

                crewai_event_bus.flush(timeout=10)
            except Exception:  # noqa: BLE001 - only output tidiness
                pass
    finally:
        for model in models:
            _ACCOUNTS[model].close()  # unaccounted requests at their worst case, then the reservation released
        report["recorded_neurons"] = {m: round(_ACCOUNTS.pop(m).used, 1) for m in models}
    report["all_ok"] = all(r["all_ok"] for r in report["results"])
    print(redact(json.dumps(report, indent=2, default=str), limit=10**7))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
