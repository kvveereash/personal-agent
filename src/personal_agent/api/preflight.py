"""Run once before the server starts (W9 stage 4: the container's entrypoint).

    python -m personal_agent.api.preflight uvicorn personal_agent.api:create_app --factory --workers 2 ...

It checks the same settings every worker checks when it starts (api/config.py, the preview database guard included) and,
if they pass, becomes the command it was given (on Linux: the same process, so the server keeps process id 1 and gets the
host's stop signal). If they don't, it exits 3 with one line naming the setting, never a value.

Why: with several workers, uvicorn's supervisor exits with status 0 when its workers refuse the configuration, so a host
could read a refused start as a clean one. This check fails with a status that says so. It only reads settings: no
database connection, no network. The workers still check for themselves; this replaces nothing."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence

from personal_agent.api.app import STARTUP_FAILURE
from personal_agent.api.config import ApiConfigError, load_config


def worker_count(command: Sequence[str]) -> int:
    """The number given to --workers in the server's command (1 when absent or unreadable: uvicorn decides then)."""
    for i, part in enumerate(command):
        if part == "--workers" and i + 1 < len(command) and command[i + 1].isdigit():
            return int(command[i + 1])
        if part.startswith("--workers=") and part.partition("=")[2].isdigit():
            return int(part.partition("=")[2])
    return 1


def check(command: Sequence[str], env: Mapping[str, str] | None = None) -> str | None:
    """None when the server can start, else why it can't (names settings only)."""
    try:
        config = load_config(env)
    except ApiConfigError as exc:
        return str(exc)
    if config.guest is not None and any("uvicorn" in part for part in command) and "--no-proxy-headers" not in command:
        # otherwise uvicorn rewrites callers' addresses from X-Forwarded-For itself, past PA_GUEST_TRUSTED_PROXIES
        return "PA_GUEST_MODE = on needs the server run with --no-proxy-headers."
    if config.shared_state == "local" and worker_count(command) > 1:
        return ("Limits kept in files and memory (PA_SHARED_STATE = local) can't be shared by several worker "
                "processes: use the shared PostgreSQL database with PA_SHARED_STATE = database.")
    return None


def main(argv: Sequence[str] | None = None) -> int:
    command = list(sys.argv[1:] if argv is None else argv)
    problem = check(command)
    if problem is not None:
        print(f"The API can't start: {problem}", file=sys.stderr, flush=True)
        return STARTUP_FAILURE
    if command:
        sys.stdout.flush()
        os.execvp(command[0], command)  # does not return: this process becomes the server
    return 0


if __name__ == "__main__":
    sys.exit(main())
