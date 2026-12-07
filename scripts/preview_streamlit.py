"""Start the Streamlit app on THIS computer against the W9 preview database (docs/w9-staging-runbook.md §1.5).

    python scripts/preview_streamlit.py C:\\path\\outside\\the\\project\\preview-streamlit-secrets.toml
    python scripts/preview_streamlit.py --check-only <that file>

The hosted preview is the API; the Streamlit app runs here, on http://localhost:8502, on the same preview database, so
the checks across both apps can be done without a second host app. This runs the app's configuration check first
(staging_check.py --preview: the preview database and no other, shared limits, usage limits, sign-in with the local
callback; it prints names, never values) and starts nothing if it fails.

Two things keep the wrong settings out, both easy to get wrong by hand:
- the file you name is the ONLY secrets file Streamlit reads, so the project's own .streamlit/secrets.toml (another
  database) is not used. The file must be outside the project folder;
- PA_*, GROQ*, WEB_CONCURRENCY and STREAMLIT_* variables of your shell are not passed on: the app would let them
  override the file."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import staging_check  # noqa: E402  (also puts src/ on the path)

NOT_PASSED_ON = ("PA_", "GROQ", "STREAMLIT_", "WEB_CONCURRENCY")


def child_env(env: Mapping[str, str]) -> dict[str, str]:
    return {k: v for k, v in env.items() if not k.upper().startswith(NOT_PASSED_ON)}


def command(secrets: Path, python: str = sys.executable) -> list[str]:
    return [python, "-m", "streamlit", "run", str(ROOT / "demo" / "streamlit_app.py"),
            "--server.port", str(staging_check.PREVIEW_PORT), "--server.address", "localhost",
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
            "--secrets.files", str(secrets)]


def refusals(secrets_file: Path) -> list[str]:
    """Why the preview app must not start with this file; empty when it may."""
    path = secrets_file.resolve()
    if path == ROOT or ROOT in path.parents:
        return ["Keep the preview's secrets file outside the project folder (never in the repository)."]
    try:
        secrets = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return [f"The secrets file can't be read ({type(exc).__name__})."]
    # the file alone, as the child will see it: this shell's variables are not passed on
    return [f"{c.area}: {c.text}" for c in staging_check.check(secrets, {}, preview=True) if c.level == "fail"]


def main(argv: list[str] | None = None, run=subprocess.call, out=print) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    check_only = "--check-only" in args
    args = [a for a in args if a != "--check-only"]
    if len(args) != 1:
        out("usage: python scripts/preview_streamlit.py [--check-only] <preview secrets .toml>")
        return 2
    path = Path(args[0]).resolve()
    problems = refusals(path)
    if problems:
        out("The preview app was not started:")
        for problem in problems:
            out(f"  - {problem}")
        return 1
    out("Checks passed: the preview database only, shared limits, usage limits on.")
    if check_only:
        return 0
    out(f"Starting on http://localhost:{staging_check.PREVIEW_PORT} (Ctrl+C stops it).")
    return run(command(path), env=child_env(os.environ), cwd=str(ROOT))


if __name__ == "__main__":
    sys.exit(main())
