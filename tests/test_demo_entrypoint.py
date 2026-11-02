"""The hosted app's entry point (demo/streamlit_app.py) and the imports between the app's modules. Offline.

The H1 push failed on Streamlit Community Cloud with "ImportError: cannot import name 'DEMO_MODEL_NAME' from
'personal_agent.demo.config'" although the commit had that name: the running server pulled the new code, Streamlit
reran the entry point, the page module ran afresh, but its imports came from the previous commit's modules still in
memory (Streamlit only reloads modules inside demo/ or on PYTHONPATH, not src/). These tests cover both halves:
every internal import names something that exists, and the entry point never mixes modules from two commits.
"""
import ast
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ENTRY = ROOT / "demo" / "streamlit_app.py"


def entry_module():
    """The entry point's helpers, imported without running the page (it runs only as __main__)."""
    spec = importlib.util.spec_from_file_location("pa_demo_entry", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def internal_imports():
    """Every `from personal_agent... import name` in the app and its entry point, as (file, module, name)."""
    files = sorted((SRC / "personal_agent").rglob("*.py")) + [ENTRY]
    found = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").startswith("personal_agent"):
                found += [(path.relative_to(ROOT).as_posix(), node.module, alias.name) for alias in node.names]
    return found


def test_every_internal_import_names_something_that_exists():
    imports = internal_imports()
    assert any(module == "personal_agent.demo.config" and name == "DEMO_MODEL_NAME" for _f, module, name in imports)
    missing = []
    for path, module, name in imports:
        target = importlib.import_module(module)
        if not hasattr(target, name) and importlib.util.find_spec(f"{module}.{name}") is None:
            missing.append(f"{path}: from {module} import {name}")
    assert missing == []


def test_the_hosted_model_name_comes_only_from_demo_config():
    """The page, the help, the chat prompt and "who are you?" all take the name from demo/config.py."""
    from personal_agent.demo import config, session

    assert config.DEMO_MODEL_NAME == "Qwen 3.8 27B" and config.DEMO_MODEL == "qwen/qwen3.8-27b"
    assert session.MODEL_LABEL == f"{config.DEMO_MODEL_NAME} on Groq"
    assert session.HOSTED_HELP.startswith(f"This is the hosted Personal Agent: {config.DEMO_MODEL_NAME} in the cloud")
    assert f"({session.MODEL_LABEL})" in session.HOSTED_CHAT_PROMPT
    text = (SRC / "personal_agent" / "demo" / "app.py").read_text(encoding="utf-8")
    assert "MODEL_NAME = DEMO_MODEL_NAME" in text
    for name in ("app.py", "session.py"):  # no second hard-coded copy of the name in code
        code = ast.parse((SRC / "personal_agent" / "demo" / name).read_text(encoding="utf-8"))
        strings = [n.value for n in ast.walk(code) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        first = code.body[0]
        docstring = first.value.value if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) else None
        assert not [s for s in strings if "Qwen 3.8" in s and s != docstring], name


# --- the entry point never mixes modules from two commits ---

def test_a_fresh_server_drops_nothing():
    entry = entry_module()
    assert entry.drop_stale_modules(("stamp",), {"streamlit": object()}) == []


def test_modules_from_the_same_code_are_kept():
    entry = entry_module()
    package = types.ModuleType("personal_agent")
    package._source_stamp = ("same",)
    modules = {"personal_agent": package, "personal_agent.demo.config": object()}
    assert entry.drop_stale_modules(("same",), modules) == [] and len(modules) == 2


@pytest.mark.parametrize("old_stamp", [("older",), None])  # None: loaded by an entry point that set no stamp
def test_modules_from_older_code_are_all_dropped_and_nothing_else(old_stamp):
    entry = entry_module()
    package = types.ModuleType("personal_agent")
    if old_stamp is not None:
        package._source_stamp = old_stamp
    modules = {"personal_agent": package, "personal_agent.demo": object(), "personal_agent.demo.config": object(),
               "personal_agent_tools": object(), "streamlit": object()}
    dropped = entry.drop_stale_modules(("new",), modules)
    assert sorted(dropped) == ["personal_agent", "personal_agent.demo", "personal_agent.demo.config"]
    assert sorted(modules) == ["personal_agent_tools", "streamlit"]


def test_the_stamp_changes_when_a_source_file_changes(tmp_path):
    entry = entry_module()
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.py").write_text("A = 1\n", encoding="utf-8")
    (tmp_path / "sub" / "b.py").write_text("B = 1\n", encoding="utf-8")
    before = entry.source_stamp(tmp_path)
    assert [path for path, _size, _mtime in before] == ["a.py", "sub/b.py"]
    (tmp_path / "sub" / "b.py").write_text("B = 1\nDEMO_MODEL_NAME = 'x'\n", encoding="utf-8")
    assert entry.source_stamp(tmp_path) != before


def test_the_page_runs_only_as_the_main_script():
    entry = entry_module()  # importing it must not run the page (no Streamlit runtime here)
    assert entry.SRC == SRC and callable(entry.drop_stale_modules)


STALE_SERVER = r"""
import json, runpy, sys, types
src, app, stale_config = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, src)
result = {}
import personal_agent, personal_agent.demo  # the previous commit's package, already in the server's memory
old = types.ModuleType("personal_agent.demo.config")
sys.modules["personal_agent.demo.config"] = old  # registered first, as an import would (dataclasses look it up)
exec(compile(open(stale_config, encoding="utf-8").read(), stale_config, "exec"), old.__dict__)
try:  # the old entry point's way: run the new page against the modules in memory
    runpy.run_module("personal_agent.demo.app", run_name="not_main")
    result["old_way"] = "ran"
except ImportError as exc:
    result["old_way"] = str(exc)
sys.modules["personal_agent.demo.config"] = old  # run_module may have imported more; keep the stale config
from streamlit import config
from streamlit.testing.v1 import AppTest
config.set_option("server.address", "127.0.0.1")
at = AppTest.from_file(app, default_timeout=60)
at.run()
result["exception"] = [str(e.value) for e in at.exception]
result["errors"] = [e.value for e in at.error]
print("RESULT" + json.dumps(result))
"""


def test_the_page_starts_after_new_code_is_pulled_into_a_running_server(tmp_path):
    """A server process that still holds the previous commit's demo.config (no DEMO_MODEL_NAME) runs the entry
    point: the old way failed with the deployment's ImportError; the entry point now starts the page."""
    pytest.importorskip("streamlit", reason="the hosted app needs streamlit")
    current = (SRC / "personal_agent" / "demo" / "config.py").read_text(encoding="utf-8")
    stale = "\n".join(line for line in current.splitlines() if not line.startswith("DEMO_MODEL_NAME"))
    assert "DEMO_MODEL_NAME" not in stale
    (tmp_path / "stale_config.py").write_text(stale, encoding="utf-8")
    (tmp_path / "server.py").write_text(STALE_SERVER, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("GROQ_DEMO_API_KEY", "GROQ_API_KEY", "PYTHONPATH")}
    env.update(PA_DEMO_ROOT=str(tmp_path / "demo-root"), LITELLM_LOCAL_MODEL_COST_MAP="True",
               CREWAI_DISABLE_TELEMETRY="true", OTEL_SDK_DISABLED="true")
    run = subprocess.run([sys.executable, str(tmp_path / "server.py"), str(SRC), str(ENTRY),
                          str(tmp_path / "stale_config.py")], capture_output=True, text=True, timeout=240, env=env,
                         cwd=tmp_path)
    lines = [line for line in run.stdout.splitlines() if line.startswith("RESULT")]
    assert len(lines) == 1, run.stderr[-3000:]
    [line] = lines
    result = json.loads(line.removeprefix("RESULT"))
    assert "cannot import name 'DEMO_MODEL_NAME'" in result["old_way"]  # the deployment's failure, reproduced
    assert result["exception"] == []  # the entry point dropped the stale modules and the page started
    assert any("GROQ_DEMO_API_KEY secret is missing" in e for e in result["errors"])  # no key in this test: it stops
