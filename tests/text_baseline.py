"""The capability-text baseline (G1b.3): the exact help texts and "who are you?" / "what can you do?" answers, recorded
before the registry builds them, and compared after (test_capability_text.py). The answers depend on what the chat
has (memory, its search, research, planning, a local or a remote model), so they are recorded for every combination
the code distinguishes.

Record it again only on purpose: PA_RECORD_TEXT_BASELINE=1 python -m pytest tests/test_capability_text.py
"""
from __future__ import annotations

import json
from pathlib import Path

from personal_agent.about import Status, about_reply

TEXT_BASELINE_PATH = Path(__file__).parent / "baselines" / "capability_text_baseline.json"

STATUSES = {
    "local-full": Status("qwen3.5:2b", True, "ollama-local", True, True, False, True, "wikipedia", False),
    "local-keyword-search-off": Status("qwen3.5:2b", True, "ollama-local", True, True, True, True, "wikipedia", True),
    "local-no-memory-no-web": Status("qwen3.5:2b", True, "ollama-local", False, False, False, False, "wikipedia",
                                     False),
    "local-marginalia": Status("qwen3.5:2b", True, "ollama-local", True, True, False, True, "marginalia", False),
    "remote-not-shared": Status("qwen/qwen3.8-27b", False, "groq", True, False, False, True, "wikipedia", False),
    "remote-label-planning": Status("qwen/qwen3.8-27b", False, "groq-demo", True, True, True, True, "wikipedia",
                                    True, label="Qwen 3.8 27B on Groq", planning=True,
                                    search_setting="this server's PA_DEMO_WEB_CONTACT setting"),
    "remote-label-search-on": Status("qwen/qwen3.8-27b", False, "groq-demo", True, True, True, True, "wikipedia",
                                     False, label="Qwen 3.8 27B on Groq", planning=True),
}


def texts() -> dict[str, str]:
    from personal_agent.chat import HELP
    from personal_agent.demo.session import HOSTED_HELP, RESEARCH_OFF_HELP
    out = {"help:private": HELP, "help:hosted": HOSTED_HELP, "help:hosted-research-off-note": RESEARCH_OFF_HELP}
    for name, status in STATUSES.items():
        for kind in ("identity", "capabilities"):
            out[f"about:{kind}:{name}"] = about_reply(kind, status)
    return out


def record() -> None:
    TEXT_BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEXT_BASELINE_PATH.write_text(json.dumps(texts(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load() -> dict[str, str]:
    return json.loads(TEXT_BASELINE_PATH.read_text(encoding="utf-8"))
