"""`python -m personal_agent ui`: start the Streamlit app, reachable from this computer only."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from personal_agent.ui import theme

APP = Path(__file__).with_name("app.py")
HOST = "127.0.0.1"
DEFAULT_PORT = 8501
INSTALL_HINT = ('The web UI needs Streamlit. Install it with:\n'
                '  python -m pip install -c constraints.txt -e ".[dev,ui]"')


def streamlit_command(port: int = DEFAULT_PORT) -> list[str]:
    return [
        sys.executable, "-m", "streamlit", "run", str(APP),
        "--server.address", HOST,  # never the LAN or the internet
        "--server.port", str(port),
        "--server.headless", "true",  # no first-run e-mail prompt, no automatic browser launch
        "--browser.gatherUsageStats", "false",  # Streamlit sends usage statistics unless told not to
        "--server.fileWatcherType", "none",  # no reloading while a request runs
        *theme.flags(),
    ]


def _say(text: str) -> None:
    print(text, flush=True)  # before Streamlit starts writing to the same terminal


def run_ui(port: int = DEFAULT_PORT, call=subprocess.call, out=_say) -> int:
    if importlib.util.find_spec("streamlit") is None:
        out(INSTALL_HINT)
        return 1
    out(f"Personal Agent UI: http://{HOST}:{port}  (this computer only)\n"
        "Open that address in your browser. To stop the UI, press Ctrl+C here.")
    env = {**os.environ, "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    try:
        return call(streamlit_command(port), env=env)
    except KeyboardInterrupt:
        return 0
