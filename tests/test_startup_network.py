"""Importing the app never makes LiteLLM download its model price list from GitHub. No network.

LiteLLM fetches model_prices_and_context_window.json from raw.githubusercontent.com when it is
first imported, unless LITELLM_LOCAL_MODEL_COST_MAP is true. The app loads LiteLLM for the hosted
providers and for `ping`. Each check runs in a fresh Python process without the variable (this
suite's conftest.py sets it for itself), where every name lookup and connection is refused and
recorded, so nothing leaves the machine.
"""

import json
import os
import subprocess
import sys

CHILD = r"""
import json, os, socket

attempts = []
real_pair = socket.socketpair
inside_pair = [False]
real_lookup, real_connect = socket.getaddrinfo, socket.socket.connect

def lookup(host, port, *args, **kwargs):
    if inside_pair[0]:
        return real_lookup(host, port, *args, **kwargs)
    attempts.append(str(host))
    raise socket.gaierror(f"blocked by test: {host}")

def connect(self, address):
    if inside_pair[0]:
        return real_connect(self, address)
    attempts.append(str(address))
    raise ConnectionRefusedError(f"blocked by test: {address}")

def pair(*args, **kwargs):  # asyncio's in-process wake-up pipe on Windows
    inside_pair[0] = True
    try:
        return real_pair(*args, **kwargs)
    finally:
        inside_pair[0] = False

socket.getaddrinfo, socket.socket.connect, socket.socket.connect_ex, socket.socketpair = lookup, connect, connect, pair

STEPS
print(json.dumps({"attempts": attempts, "setting": os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP"),
                  "models_priced": len(__import__("litellm").model_cost)}))
"""


def run_child(steps: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "LITELLM_LOCAL_MODEL_COST_MAP"}
    done = subprocess.run([sys.executable, "-I", "-c", CHILD.replace("STEPS", steps)],
                          env=env, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def assert_no_price_list_download(result: dict):
    assert not [a for a in result["attempts"] if "githubusercontent" in a], result["attempts"]
    assert result["setting"] == "True"
    assert result["models_priced"] > 100  # LiteLLM's bundled price list was loaded instead


def test_importing_litellm_after_the_app_uses_the_bundled_price_list():
    # ping() imports litellm directly, for every provider.
    result = run_child("import personal_agent\nimport litellm")
    assert_no_price_list_download(result)
    assert result["attempts"] == []


def test_a_hosted_provider_client_does_not_download_the_price_list():
    # Groq runs on CrewAI's LiteLLM client, the first place the app loads LiteLLM.
    result = run_child(
        "from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings\n"
        "from personal_agent.llm import build_crewai_llm\n"
        "env = {'GROQ_API_KEY': 'gsk_FAKE_TEST_KEY_1234567890'}\n"
        "build_crewai_llm(load_settings(DEFAULT_CONFIG_PATH, env=env).providers['groq'], env=env)"
    )
    assert_no_price_list_download(result)
    assert result["attempts"] == []
