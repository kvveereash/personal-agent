"""Command line entry point: `python -m personal_agent [command]` (default: chat)."""

from __future__ import annotations

import argparse
import logging
import sys

from dotenv import load_dotenv

from personal_agent.config import (CLOUD_PROVIDER_ENV, PROJECT_ROOT, ConfigError, ProviderConfig, Settings,
                                   load_settings)
from personal_agent.doctor import diagnose
from personal_agent.llm import ProviderUnavailable, connection_kwargs, ping


def _pick_provider(settings: Settings, name: str | None) -> ProviderConfig | None:
    if not name:
        return settings.active
    return settings.providers.get(name)


def _ping(settings: Settings, provider: ProviderConfig) -> int:
    try:
        connection_kwargs(provider)  # fail on a missing key before announcing anything
        if not provider.is_local:
            quota = "free daily allocation (Workers AI)" if provider.gateway_only else "free quota"
            print(f"Note: this uses 1 request of {provider.name}'s {quota}.")
        print(f"Pinging {provider.label()} ...", flush=True)
        result = ping(provider)
    except (ConfigError, ProviderUnavailable) as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        fallback = settings.fallback
        if fallback and not provider.is_local:
            print(f"Local fallback available: python -m personal_agent ping --provider {fallback.name}", file=sys.stderr)
        return 1

    if not result.text:
        print("Warning: the model returned no text. A reasoning model may have used every token thinking;"
              " try reasoning_effort = \"none\" for this provider.", file=sys.stderr)
    tokens = f"{result.prompt_tokens} in / {result.completion_tokens} out" if result.prompt_tokens is not None else "not reported"
    print(f"Reply:   {result.text}")
    print(f"Latency: {result.latency_s:.2f}s")
    print(f"Tokens:  {tokens}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="personal_agent")
    sub = parser.add_subparsers(dest="command")
    chat_cmd = sub.add_parser("chat", help="interactive chat with the agent (default)")
    sub.add_parser("doctor", help="check setup without calling any remote model")
    ping_cmd = sub.add_parser("ping", help="send one tiny request to a model")
    ui_cmd = sub.add_parser("ui", help="open the local web UI at http://127.0.0.1:8501 (needs the ui extra)")
    eval_cmd = sub.add_parser("eval", help="opt-in live evaluation on the local model (evals/cases.json)")
    bench_cmd = sub.add_parser("benchmark", help="model benchmark on synthetic cases (benchmarks/cases.json); "
                                                 "a dry run unless --live")
    for cmd in (chat_cmd, ping_cmd, eval_cmd):
        cmd.add_argument("--provider", help="provider name from config/providers.toml (default: active)")
    eval_cmd.add_argument("--max-cases", type=int, default=5, metavar="N", help="run at most N cases (default 5)")
    eval_cmd.add_argument("--case", action="append", metavar="ID", help="run only this case (repeatable)")
    eval_cmd.add_argument("--category", help="run only this category")
    eval_cmd.add_argument("--timeout", type=float, metavar="SECONDS", help="per-turn limit (default: timeout_s + 30)")
    eval_cmd.add_argument("--cases", metavar="PATH", help="case file (default: evals/cases.json)")
    eval_cmd.add_argument("--out", metavar="DIR", help="results folder (default: evals/results/<time>)")
    eval_cmd.add_argument("--dry-run", action="store_true", help="list the cases that would run; send nothing")
    bench_cmd.add_argument("--track", choices=("A", "B", "G"), help="A text, B the app with tools, G gates")
    bench_cmd.add_argument("--provider", dest="bench_provider",
                           choices=("ollama-local", "groq", "groq-backup", "cloudflare"),
                           help="the one model of a live run (cloudflare: Track A only, model from CLOUDFLARE_MODEL)")
    bench_cmd.add_argument("--case", action="append", metavar="ID", help="only this case (repeatable)")
    bench_cmd.add_argument("--repeats", type=int, metavar="N", help="trials per case (default: the plan's)")
    bench_cmd.add_argument("--live", action="store_true", help="send the cases to the model (default: dry run)")
    bench_cmd.add_argument("--cloud", metavar="NAME", help="required, with --provider NAME, for a Groq model")
    bench_cmd.add_argument("--token-ceiling", type=int, metavar="N", help="stop a cloud run at N reported tokens")
    bench_cmd.add_argument("--reserve-neurons", type=float, metavar="N",
                           help="Cloudflare: the neurons this run reserves and may not pass (default: an estimate)")
    bench_cmd.add_argument("--timeout", type=float, metavar="SECONDS", help="per-turn limit (default: timeout_s + 30)")
    bench_cmd.add_argument("--cases", metavar="PATH", help="case file (default: benchmarks/cases.json; "
                                                           "benchmarks/cases_b2.json is the G1c.3 Track B set)")
    bench_cmd.add_argument("--out", metavar="DIR", help="results folder (default: benchmarks/results/<time>)")
    bench_cmd.add_argument("--compare", metavar="DIR", help="write DIR/comparison.md from the runs in DIR; send nothing")
    bench_cmd.add_argument("--rescore", metavar="DIR", help="score the saved answers in DIR again (originals kept); "
                                                            "send nothing")
    bench_cmd.add_argument("--rescore-version", metavar="DIR",
                           help="score the saved answers in DIR with the case file's current criteria into "
                                "<run>/rescored-v<N>/ (originals untouched); send nothing")
    ui_cmd.add_argument("--port", type=int, default=8501, choices=range(1024, 65536), metavar="PORT",
                        help="port on 127.0.0.1 (default: 8501)")
    args = parser.parse_args(argv)
    command = args.command or "chat"

    load_dotenv(PROJECT_ROOT / ".env")
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    if command == "doctor":  # exit code 0: ready; 1: a required local component is missing; 2: config error
        diagnosis = diagnose(settings)
        print(diagnosis.text)
        return diagnosis.exit_code

    if command == "ui":  # the page loads the settings and starts the chat itself
        from personal_agent.ui.launch import run_ui

        return run_ui(args.port)

    if command == "benchmark":  # dry run unless --live; one provider per run, never a fallback (benchmark.py)
        from pathlib import Path

        from personal_agent import benchmark

        logging.disable(logging.ERROR)
        return benchmark.main(settings, cases_path=Path(args.cases) if args.cases else benchmark.CASES_PATH,
                              track=args.track, provider=args.bench_provider, ids=args.case,
                              repeats=args.repeats, live=args.live, cloud=args.cloud, token_ceiling=args.token_ceiling,
                              reserve_neurons=args.reserve_neurons,
                              turn_timeout_s=args.timeout, out_dir=Path(args.out) if args.out else None,
                              compare=Path(args.compare) if args.compare else None,
                              rescore=Path(args.rescore) if args.rescore else None,
                              rescore_version=Path(args.rescore_version) if args.rescore_version else None)

    provider = _pick_provider(settings, getattr(args, "provider", None))
    if provider is None:
        print(f"Unknown provider '{args.provider}'. Choose one of {sorted(settings.providers)}.", file=sys.stderr)
        return 2

    if command == "ping":  # one fixed synthetic prompt ("Reply with exactly: pong"): allowed for every provider
        return _ping(settings, provider)

    if provider.gateway_only:  # Cloudflare: only one approved message at a time, through cloud mode
        print(f"Provider '{provider.name}' is used only through cloud mode, never as the chat or eval model. Select "
              f"it with {CLOUD_PROVIDER_ENV}={provider.name}, then send a message with /cloud (you approve each one).",
              file=sys.stderr)
        return 2

    if command == "eval":  # bounded, local only; each case in a temporary workspace (see evals.py)
        from pathlib import Path

        from personal_agent import evals

        logging.disable(logging.ERROR)
        return evals.main(settings, provider, cases_path=Path(args.cases) if args.cases else evals.CASES_PATH,
                          ids=args.case, category=args.category, max_cases=args.max_cases,
                          turn_timeout_s=args.timeout, out_dir=Path(args.out) if args.out else None,
                          dry_run=args.dry_run)

    from personal_agent.chat import run_chat

    # CrewAI logs raw tracebacks at ERROR level; the chat prints its own short error line.
    logging.disable(logging.ERROR)
    return run_chat(settings, provider)


if __name__ == "__main__":
    sys.exit(main())
