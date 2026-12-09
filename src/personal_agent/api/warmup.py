"""Load the AI libraries in the background, once, right after the server starts (PA_WARMUP = on).

CrewAI and LiteLLM are about four thousand Python modules. On a small free instance the first request that needs them
waits for all of that (about 30 s for the chat history and another 48 s for the first message, measured on Render Free).
Importing them on a background thread while the page is already being served moves that wait out of the first visitor's
way. It makes no model call, opens no connection and sends nothing anywhere; it is only `import`. A request that needs a
module before the thread has reached it waits for Python's own import lock, as it would have without this.

Off by default: tests and local runs import nothing extra."""

from __future__ import annotations

import importlib
import logging
import re
import threading
import time

from personal_agent.api import access_log

log = logging.getLogger("personal_agent.api.warmup")

# In the order a visitor needs them: the chat history, then the to-do commands, then the model.
MODULES = ("personal_agent.demo.session", "personal_agent.tools", "personal_agent.everyday_commands",
           "personal_agent.chat", "personal_agent.llm", "litellm")


def memory_mb() -> dict[str, str]:
    """This process's current and peak resident memory in MB, from Linux's /proc. Empty elsewhere (Windows, macOS):
    Render's free plan shows no memory graph, so the log is where it is read."""
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            text = status.read()
    except OSError:
        return {}
    found = {}
    for key, name in (("VmRSS", "rss_mb"), ("VmHWM", "peak_mb")):
        match = re.search(rf"^{key}:\s+(\d+) kB", text, re.MULTILINE)
        if match:
            found[name] = str(round(int(match.group(1)) / 1024))
    return found


def load(modules=MODULES) -> int:
    """Import each module; one that can't be imported is logged by type and skipped. Returns how many were loaded."""
    loaded = 0
    for name in modules:
        try:
            importlib.import_module(name)
            loaded += 1
        except Exception as exc:  # never takes the server down
            log.warning("warm-up could not load one module: %s", type(exc).__name__)
    return loaded


def start(*, logging_on: bool, modules=MODULES) -> threading.Thread:
    """Run load() on a daemon thread and write one lifecycle line when it is done: how long it took and how much memory
    the process holds then."""

    def run() -> None:
        began = time.monotonic()
        load(modules)
        if logging_on:
            access_log.lifecycle("warmup", warmup_s=str(round(time.monotonic() - began, 1)), **memory_mb())

    thread = threading.Thread(target=run, daemon=True, name="pa-warmup")
    thread.start()
    return thread
