"""Streamlit Community Cloud entrypoint for the hosted app: set "Main file path" to demo/streamlit_app.py. It runs
only the hosted page (src/personal_agent/demo/app.py): each visitor's own temporary folder, Groq through the
GROQ_DEMO_API_KEY secret, and no access to the private app's workspace, .env or settings.
Local check: PA_DEMO_ROOT=<a temp folder> GROQ_DEMO_API_KEY=<demo key> streamlit run demo/streamlit_app.py"""

import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGE = SRC / "personal_agent"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def source_stamp(package: Path = PACKAGE) -> tuple:
    """The package's Python files as (path, size, modification time): it changes when new code is pulled."""
    return tuple(sorted((p.relative_to(package).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                        for p in package.rglob("*.py")))


def drop_stale_modules(stamp: tuple, modules: dict = sys.modules) -> list[str]:
    """Forget every personal_agent module loaded from older files, so the page and what it imports come from the
    same commit.

    Community Cloud pulls a new commit into the running server, and Streamlit reruns this file, but its file watcher
    only reloads modules inside demo/ or on PYTHONPATH, never src/. The page module itself is run afresh below, so
    without this it would import the previous commit's modules still in memory: after the H1 push, the new page asked
    the old demo.config for DEMO_MODEL_NAME and failed with ImportError. A package loaded without a stamp (by an
    older entrypoint) counts as stale too."""
    loaded = modules.get("personal_agent")
    if loaded is None or getattr(loaded, "_source_stamp", None) == stamp:
        return []
    names = [name for name in modules if name == "personal_agent" or name.startswith("personal_agent.")]
    for name in names:
        del modules[name]
    return names


if __name__ == "__main__":  # Streamlit runs the main script as __main__; tests import the helpers above
    stamp = source_stamp()
    drop_stale_modules(stamp)
    import personal_agent

    personal_agent._source_stamp = stamp
    runpy.run_module("personal_agent.demo.app", run_name="__main__")  # every rerun runs the page script again
