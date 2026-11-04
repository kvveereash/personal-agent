"""G1b: today's routing, recorded before the capability registry changed anything
(tests/baselines/routing_baseline.json), must stay exactly the same: route, reply kind, model use, the cloud gateway's
local-only decision and confirmations, for every request of the corpus in every configuration (routing_baseline.py).
Offline."""
import os

import pytest
import routing_baseline as baseline

import personal_agent.chat as chat


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", baseline.FAKE_KEY)
    monkeypatch.setenv("GROQ_DEMO_API_KEY", baseline.DEMO_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "demo"))
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["qwen3.5:2b"])


def test_record_the_baseline_only_on_purpose():
    if os.environ.get("PA_RECORD_ROUTING_BASELINE") != "1":
        pytest.skip("the baseline is recorded only with PA_RECORD_ROUTING_BASELINE=1")
    baseline.record()


@pytest.mark.parametrize("config", baseline.CONFIGS)
def test_routing_matches_the_recorded_baseline(config):
    recorded = baseline.load()
    for setup, request in baseline.CORPUS:
        k = baseline.key(config, setup, request)
        assert k in recorded, f"not in the baseline: {k}"
        assert baseline.observe(config, setup, request) == recorded[k], k


def test_the_baseline_covers_the_whole_corpus_and_nothing_else():
    expected = {baseline.key(c, s, r) for c in baseline.CONFIGS for s, r in baseline.CORPUS}
    assert set(baseline.load()) == expected
