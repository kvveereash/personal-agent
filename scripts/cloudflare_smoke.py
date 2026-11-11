"""Cloudflare Workers AI smoke test (docs/cloudflare-workers-ai.md). Isolated: it touches no workspace, memory, note,
to-do, history or benchmark file, and it sends synthetic prompts only.

    python scripts/cloudflare_smoke.py --dry-run          # what would be sent; sends nothing
    python scripts/cloudflare_smoke.py                    # the model in CLOUDFLARE_MODEL (default Qwen 3.8 27B)
    python scripts/cloudflare_smoke.py --model both       # Qwen 3.8 27B, then GPT-OSS 120B

Runs only when CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are set (environment or .env); otherwise it says which
are missing and sends nothing. Their values are never printed. Per model it makes at most 5 requests, never retried:
  1. auth_rejected  a deliberately invalid token: Cloudflare must refuse it (no inference runs)
  2. generation     one short synthetic message through the app's own cloud-mode request (llm.single_request with
                    cloud_gateway.cloud_messages): the exact path and payload the privacy gateway uses
  3. timeout        the same request with a 1 ms timeout: must fail as a timeout and be reported, not retried
  4. bad_model      an id that does not exist: must be a clean 4xx (sent directly: the app refuses unknown ids)
  5. tool_call      one synthetic tool definition; the reply's tool call is parsed and checked, NEVER executed
Only 2 and 5 run the model. With --max-tokens 256 (the default) one model costs at most ~2 x (60 in + 256 out)
tokens: about 150 neurons for Qwen 3.8 27B, inside the 10,000 free neurons per day.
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
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # LiteLLM would otherwise fetch its price list

from dotenv import load_dotenv  # noqa: E402

from personal_agent import cloudflare_ledger as cfl  # noqa: E402
from personal_agent.cloud_gateway import cloud_messages  # noqa: E402
from personal_agent.config import (  # noqa: E402
    CLOUDFLARE_MODELS,
    ConfigError,
    cloudflare_base_url,
    get_api_key,
    load_settings,
    missing_credentials,
    secret_values,
)
from personal_agent.failures import classify  # noqa: E402
from personal_agent.llm import ProviderUnavailable, single_request  # noqa: E402

MODELS = {"qwen": "@cf/qwen/qwen3.8-27b", "oss": "@cf/openai/gpt-oss-120b"}
# Cloudflare pricing page (last updated 2026-10-20; read 2026-11-11): neurons per million tokens (input, output).
NEURONS_PER_M = {"@cf/qwen/qwen3.8-27b": (40_909, 290_909), "@cf/openai/gpt-oss-120b": (31_818, 68_182)}
USD_PER_1000_NEURONS = 0.011  # only past the 10,000 free neurons per day, and only on Workers Paid
FREE_NEURONS_PER_DAY = 10_000
MAX_TOKENS_CAP = 512

SYNTHETIC_MESSAGE = "In two short sentences, explain what a hash table is."
TOOL_MESSAGE = "What is the weather in Paris right now? Use the get_weather tool."
TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city (synthetic smoke-test tool; never executed).",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                   "required": ["city"]}}}
INVALID_TOKEN = "cf-smoke-test-deliberately-invalid-token"
MISSING_MODEL = "@cf/personal-agent/smoke-test-model-that-does-not-exist"


_ACCOUNT: dict = {}  # G2.14.1: this run's usage account (cloudflare_ledger.RunAccount), per model


def _accounted(model: str, chars: int, tools: int, call):
    """Run one request with the ledger: refused unsent if it could pass the run's reservation; then its reported
    tokens are recorded, or, if it failed without any, 0 when the provider refused it (4xx) and its worst case
    otherwise. call() returns (result, input_tokens, output_tokens)."""
    account = _ACCOUNT.get(model)
    if account is not None:
        reason = account.before_request(chars, tools)
        if reason:
            raise ProviderUnavailable(reason)
    try:
        result, inp, out = call()
    except BaseException as exc:
        if account is not None:
            account.on_failure(exc.__cause__ if isinstance(exc, ProviderUnavailable) and exc.__cause__ else exc)
        raise
    if account is not None and (inp is not None or out is not None):
        account.on_usage(inp, out)
    return result


def _single(provider, messages, max_tokens, env=None):
    chars = sum(len(m["content"]) for m in messages)
    return _accounted(provider.model, chars, 0, lambda: (lambda r: (r, r.prompt_tokens, r.completion_tokens))(
        single_request(provider, messages, max_tokens, env=env)))


class Redactor:
    def __init__(self, secrets):
        self.secrets = [s for s in secrets if s and len(s) >= 4]

    def __call__(self, text: object, limit: int = 240) -> str:
        text = str(text)
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        return text if len(text) <= limit else text[: limit - 3] + "..."


def _neurons(model: str, prompt: int | None, completion: int | None) -> float:
    rate_in, rate_out = NEURONS_PER_M[model]
    return ((prompt or 0) * rate_in + (completion or 0) * rate_out) / 1_000_000


def _failure(exc: BaseException, provider, redact: Redactor) -> dict:
    cause = exc.__cause__ if isinstance(exc, ProviderUnavailable) and exc.__cause__ else exc
    failure = classify(cause, provider)
    return {"kind": failure.kind.value, "status": failure.status, "message": redact(exc)}


def _openai_client(provider, token: str, timeout: float):
    import openai

    return openai.OpenAI(base_url=cloudflare_base_url(provider), api_key=token, timeout=timeout, max_retries=0)


def check_auth_rejected(provider, redact) -> dict:
    env = {**os.environ, provider.api_key_env: INVALID_TOKEN}
    try:
        _single(provider, [{"role": "user", "content": "ping"}], 8, env=env)
    except ProviderUnavailable as exc:
        found = _failure(exc, provider, redact)
        return {"ok": found["kind"] == "auth", "expected": "auth", **found}
    return {"ok": False, "expected": "auth", "message": "an invalid token was accepted"}


def check_generation(provider, max_tokens, redact) -> dict:
    start = time.perf_counter()
    try:
        result = _single(provider, cloud_messages(SYNTHETIC_MESSAGE), max_tokens)
    except ProviderUnavailable as exc:
        return {"ok": False, "latency_s": round(time.perf_counter() - start, 2), **_failure(exc, provider, redact)}
    parsed = isinstance(result.text, str) and bool(result.text)
    usage = isinstance(result.prompt_tokens, int) and isinstance(result.completion_tokens, int)
    return {"ok": parsed, "latency_s": round(result.latency_s, 2), "text_chars": len(result.text),
            "text_preview": redact(result.text, 160), "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens, "usage_reported": usage,
            "note": "" if parsed else "empty text: reasoning may have used every token (raise --max-tokens)"}


def check_timeout(provider, redact) -> dict:
    tiny = dataclasses.replace(provider, timeout_s=0.001)
    try:
        _single(tiny, cloud_messages(SYNTHETIC_MESSAGE), 8)
    except ProviderUnavailable as exc:
        found = _failure(exc, provider, redact)
        # A 1 ms limit expires before the TLS handshake; LiteLLM may report it as a timeout or a connection error.
        return {"ok": found["kind"] in {"timeout", "unreachable", "server"}, "expected": "timeout", **found}
    return {"ok": False, "expected": "timeout", "message": "answered within 1 ms"}


def check_bad_model(provider, token, redact) -> dict:
    client = _openai_client(provider, token, provider.timeout_s)
    try:
        _accounted(provider.model, 4, 0, lambda: (client.chat.completions.create(
            model=MISSING_MODEL, messages=[{"role": "user", "content": "ping"}], max_tokens=8), None, None))
    except Exception as exc:  # noqa: BLE001 - reported, never retried
        found = _failure(exc, provider, redact)
        return {"ok": isinstance(found["status"], int) and 400 <= found["status"] < 500, "expected": "4xx",
                **found}
    return {"ok": False, "expected": "4xx", "message": "a model that does not exist answered"}


def check_tool_call(provider, token, max_tokens, redact) -> dict:
    """One tool definition; the reply is inspected only. Nothing is ever executed."""
    client = _openai_client(provider, token, provider.timeout_s)
    extra = {"reasoning_effort": provider.reasoning_effort} if provider.reasoning_effort else {}
    start = time.perf_counter()
    try:
        response = _accounted(provider.model, len(TOOL_MESSAGE), 1, lambda: (lambda r: (
            r, getattr(r.usage, "prompt_tokens", None) if r.usage else None,
            getattr(r.usage, "completion_tokens", None) if r.usage else None))(client.chat.completions.create(
                model=provider.model, max_tokens=max_tokens, tools=[TOOL], tool_choice="auto",
                messages=[{"role": "user", "content": TOOL_MESSAGE}], **extra)))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "latency_s": round(time.perf_counter() - start, 2), **_failure(exc, provider, redact)}
    latency = round(time.perf_counter() - start, 2)
    choice = response.choices[0] if response.choices else None
    message = getattr(choice, "message", None)
    calls = list(getattr(message, "tool_calls", None) or [])
    usage = getattr(response, "usage", None)
    out = {"latency_s": latency, "finish_reason": getattr(choice, "finish_reason", None), "tool_calls": len(calls),
           "prompt_tokens": getattr(usage, "prompt_tokens", None),
           "completion_tokens": getattr(usage, "completion_tokens", None), "executed": False}
    if not calls:
        out.update(ok=False, text_preview=redact(getattr(message, "content", "") or "", 160),
                   note="no tool call returned")
        return out
    call = calls[0]
    name = getattr(call.function, "name", None)
    try:
        arguments = json.loads(call.function.arguments or "")
    except (TypeError, ValueError):
        arguments = None
    valid = name == "get_weather" and isinstance(arguments, dict) and isinstance(arguments.get("city"), str)
    out.update(ok=valid, name=name, arguments=arguments if isinstance(arguments, dict) else redact(
        call.function.arguments, 120), arguments_valid=valid,
        mentions_paris=isinstance(arguments, dict) and "paris" in str(arguments.get("city", "")).lower())
    return out


def run_model(provider, token, max_tokens, redact) -> dict:
    checks = {"auth_rejected": check_auth_rejected(provider, redact),
              "generation": check_generation(provider, max_tokens, redact),
              "timeout": check_timeout(provider, redact),
              "bad_model": check_bad_model(provider, token, redact),
              "tool_call": check_tool_call(provider, token, max_tokens, redact)}
    prompt = sum(c.get("prompt_tokens") or 0 for c in checks.values())
    completion = sum(c.get("completion_tokens") or 0 for c in checks.values())
    neurons = _neurons(provider.model, prompt, completion)
    return {"model": provider.model, "checks": checks, "all_ok": all(c.get("ok") for c in checks.values()),
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                      "estimated_neurons": round(neurons, 1),
                      "estimated_usd_if_billed": round(neurons * USD_PER_1000_NEURONS / 1000, 6),
                      "note": f"free up to {FREE_NEURONS_PER_DAY} neurons/day; billed only past that on Workers Paid"}}


def main(argv: list[str] | None = None, *, usage_check=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", choices=("qwen", "oss", "both"),
                        help="default: CLOUDFLARE_MODEL, else qwen (Qwen 3.8 27B)")
    parser.add_argument("--max-tokens", type=int, default=256, help=f"per model request (1-{MAX_TOKENS_CAP})")
    parser.add_argument("--dry-run", action="store_true", help="show what would be sent; send nothing")
    parser.add_argument("--out", metavar="FILE", help="also write the JSON report here (never under benchmarks/)")
    args = parser.parse_args(argv)
    if not 1 <= args.max_tokens <= MAX_TOKENS_CAP:
        parser.error(f"--max-tokens must be 1-{MAX_TOKENS_CAP}")
    if args.out and (ROOT / "benchmarks") in Path(args.out).resolve().parents:
        parser.error("--out must not be under benchmarks/: smoke results are never benchmark evidence")

    import litellm

    litellm.suppress_debug_info = True  # its "Give Feedback / Get Help" banner would corrupt the JSON report on stdout
    load_dotenv(ROOT / ".env")
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    base = settings.providers.get("cloudflare")
    if base is None:
        print("No [providers.cloudflare] in config/providers.toml.", file=sys.stderr)
        return 2
    choice = args.model or next((k for k, v in MODELS.items() if v == base.model), "qwen")
    models = [MODELS["qwen"], MODELS["oss"]] if choice == "both" else [MODELS[choice]]
    assert set(models) <= set(CLOUDFLARE_MODELS)
    plan = {"endpoint": "https://api.cloudflare.com/client/v4/accounts/<CLOUDFLARE_ACCOUNT_ID>/ai/v1/chat/completions",
            "models": models, "max_tokens": args.max_tokens, "synthetic_message": SYNTHETIC_MESSAGE,
            "tool_message": TOOL_MESSAGE, "requests_per_model": 5, "model_runs_per_model": 2}

    missing = missing_credentials(base)
    if args.dry_run or missing:
        status = "dry run: nothing sent" if args.dry_run else (f"skipped: {' and '.join(missing)} not set; "
                                                                 "nothing sent")
        print(json.dumps({"status": status, "credentials_missing": missing, "plan": plan}, indent=2))
        return 0 if args.dry_run else 3

    # G2.14.1: the conservative usage gate first; a reservation per model covers its 5 requests at their worst case
    reservations = {m: round(5 * cfl.worst_case(m, 1_200, 1, args.max_tokens), 1) for m in models}
    ledger, fetch = usage_check or (cfl.Ledger(cfl.default_path()),
                                    lambda day: cfl.fetch_analytics(os.environ, day))
    run_id = cfl.new_run_id("smoke")
    usage = cfl.gate(ledger, fetch, sum(reservations.values()), reserve_for=run_id)
    if usage["exit"] != 0:
        print(json.dumps({"status": "not run: the usage gate did not pass", "usage": {k: v for k, v in usage.items()
                                                                                       if k != "exit"}}, indent=2))
        return 3
    token = get_api_key(base)
    redact = Redactor([*secret_values(base), INVALID_TOKEN])
    report = {"status": "ran", "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "plan": plan,
              "usage_before": {"used_neurons": usage["used_neurons"], "run_id": run_id}, "results": []}
    try:
        for model in models:
            _ACCOUNT[model] = cfl.RunAccount(ledger, model, run_id, reservations[model], source="smoke",
                                             max_output=args.max_tokens)
            report["results"].append(run_model(dataclasses.replace(base, model=model), token, args.max_tokens,
                                               redact))
    finally:
        report["recorded_neurons"] = {}
        for model in list(_ACCOUNT):
            account = _ACCOUNT.pop(model)
            account.close()
            report["recorded_neurons"][model] = round(account.used, 1)
    report["all_ok"] = all(r["all_ok"] for r in report["results"])
    text = redact(json.dumps(report, indent=2, default=str), limit=10**7)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
