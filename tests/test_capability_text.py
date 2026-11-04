"""G1b.3: the help texts and the "who are you?" / "what can you do?" answers are built from the capability registry,
word for word as they were before (tests/baselines/capability_text_baseline.json, text_baseline.py). Each line and each
help entry belongs to a capability that exists in that app."""
import os

import pytest
import text_baseline

from personal_agent import capabilities as caps
from personal_agent.capabilities import BY_ID, HOSTED, PRIVATE


def test_record_the_text_baseline_only_on_purpose():
    if os.environ.get("PA_RECORD_TEXT_BASELINE") != "1":
        pytest.skip("the text baseline is recorded only with PA_RECORD_TEXT_BASELINE=1")
    text_baseline.record()


def test_every_text_is_word_for_word_what_it_was():
    recorded, now = text_baseline.load(), text_baseline.texts()
    assert set(now) == set(recorded)
    for name in recorded:
        assert now[name] == recorded[name], name


@pytest.mark.parametrize("app", [PRIVATE, HOSTED])
def test_every_help_entry_belongs_to_a_capability_of_that_app(app):
    for row in caps.HELP_EXAMPLES[app]:
        for cap_id, entry, _width in row:
            assert cap_id in BY_ID and app in BY_ID[cap_id].apps, (app, entry)
    for cap_id, name, _description in caps.HELP_COMMANDS[app]:
        assert cap_id in BY_ID and app in BY_ID[cap_id].apps, (app, name)
        assert BY_ID[cap_id].key == name.split()[0] or name.startswith(BY_ID[cap_id].key), (cap_id, name)


def test_every_about_line_belongs_to_a_capability_and_its_builder_exists():
    import personal_agent.about as about
    for line in caps.ABOUT_LINES:
        assert line.capability in BY_ID
        assert (line.text is None) != (line.builder is None)
        if line.builder:
            assert callable(getattr(about, line.builder))
    assert about.CALCULATOR == caps.CALCULATOR_ABOUT


def test_help_entries_that_are_requests_reach_their_capability():
    import routing_baseline as baseline
    recorded = baseline.load()
    checked = 0
    for app, config in ((PRIVATE, "private-web"), (HOSTED, "hosted")):
        entries = [(c, e) for row in caps.HELP_EXAMPLES[app] for c, e, _w in row]
        entries += [(c, n) for c, n, _d in caps.HELP_COMMANDS[app]]
        for cap_id, entry in entries:
            key = baseline.key(config, (), entry)
            if key in recorded and "cli" not in BY_ID[cap_id].conditions:  # exit: the command line's own loop
                assert recorded[key]["route"] == BY_ID[cap_id].route, (config, entry)
                checked += 1
    assert checked >= 10
