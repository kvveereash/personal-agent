"""G1b.6a: decision records (decisions.py). One validated record per message, holding how it was handled and nothing
of what was said; recording never changes or breaks a reply; the file is bounded. Offline: stand-in models, a fake
litellm for the cloud, the network blocked."""
import dataclasses
import json
import os
import re
import tempfile
import time
from pathlib import Path

import litellm
import pytest
import routing_baseline as baseline
from test_cloud_gateway import GENERIC, KEY, PRIVATE, cloud, groq_reply  # noqa: F401  (cloud is a fixture)

import personal_agent.chat as chat
import personal_agent.decisions as decisions
from personal_agent import evals
from personal_agent.capabilities import REGISTRY
from personal_agent.decisions import (
    CAPABILITIES,
    DECISIONS_FILE,
    FIELDS,
    REASONS,
    DecisionLog,
    Recorder,
    to_line,
    validate,
)

CANARY = "QZXCANARY"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", baseline.FAKE_KEY)
    monkeypatch.setenv("GROQ_DEMO_API_KEY", baseline.DEMO_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "demo"))
    monkeypatch.delenv(decisions.SWITCH_ENV, raising=False)
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["qwen3.5:2b"])


def records(session) -> list[dict]:
    path = session.decisions.path
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def all_bytes(folder: Path) -> str:
    return "".join(p.read_text(encoding="utf-8") for p in folder.rglob("decisions*.jsonl"))


def session(config, root: Path, asked=None):
    workspace = Path(tempfile.mkdtemp(dir=root))
    return baseline._session(config, workspace, [] if asked is None else asked)


# --- the schema and the validator ---

def good_record() -> dict:
    r = Recorder("0" * 32, "private", "chat")
    r.step("calculator")
    return r.finish("calc", "answer")


def test_a_record_has_every_field_in_order_and_survives_its_own_validation():
    record = good_record()
    assert tuple(record) == FIELDS
    assert validate(record) == record
    assert record["capability"] == "calc.arithmetic" and record["capability_name"] == "Calculator"
    assert record["step"] == "calculator" and record["route"] == "calc" and record["execution"] == "code"
    assert record["reason"] == "step_matched" and record["outcome"] == "success"
    assert record["model"] == {"status": "not_applicable"} and record["tokens"] == {"status": "not_applicable"}
    line = to_line(record)
    assert "\n" not in line and line.isascii() and len(line) < 1000


@pytest.mark.parametrize("field,value", [
    ("capability", "not.a.capability"), ("reason", f"the user said {CANARY}"), ("id", "abc"),
    ("session", CANARY), ("at", f"yesterday {CANARY}"), ("app", CANARY), ("entry", CANARY), ("step", CANARY),
    ("route", CANARY), ("execution", CANARY), ("outcome", CANARY),
])
def test_the_validator_blanks_any_value_that_is_not_on_its_list(field, value):
    record = dict(good_record(), **{field: value})
    checked = validate(record)
    assert checked[field] is None and CANARY not in to_line(checked)


def test_the_validator_takes_the_capability_name_from_the_registry_and_drops_unknown_fields():
    record = dict(good_record(), capability_name=CANARY, request=CANARY, answer=CANARY)
    checked = validate(record)
    assert checked["capability_name"] == "Calculator" and CANARY not in to_line(checked)
    assert tuple(checked) == FIELDS


def test_the_validator_keeps_only_safe_failure_latency_and_group_values():
    record = dict(good_record(), failure={"kind": CANARY, "exception": f"{CANARY} with spaces", "message": CANARY},
                  latency_ms={"total": 5, "model": 3, CANARY: 1, "Bad Stage": 2, "other": -1},
                  model={"status": "measured", "provider": f"{CANARY} said", "model": f"the {CANARY}", "x": CANARY},
                  tools={"status": CANARY})
    checked = validate(record)
    assert checked["failure"] == {"kind": "unknown", "exception": None}
    assert checked["latency_ms"] == {"total": 5, "model": 3}
    assert checked["model"] == {"status": "measured", "provider": None, "model": None, "local": None}
    assert checked["tools"] is None
    assert CANARY not in to_line(checked)


def test_reason_codes_are_fixed_words():
    assert all(re.fullmatch(r"[a-z_]+", code) for code in REASONS)


def test_recorder_methods_never_raise():
    r = Recorder("0" * 32, "private", "chat")
    for call in (lambda: r.step(None), lambda: r.capability(None), lambda: r.reason(None), lambda: r.command(None),
                 lambda: r.timings(None), lambda: r.failure(None, None), lambda: r.partial(object()),
                 lambda: r.failure_kind(None)):
        call()
    assert r.finish(object(), object()) is not None  # still a record, with the bad values blanked


# --- the file: switch, rotation, retention, failures ---

def test_the_switch_turns_recording_off(tmp_path, monkeypatch):
    monkeypatch.setenv(decisions.SWITCH_ENV, "off")
    log = DecisionLog(tmp_path / DECISIONS_FILE)
    assert not log.enabled and log.write(good_record()) is False and log.files() == []


def test_rotation_keeps_at_most_three_files(tmp_path):
    log = DecisionLog(tmp_path / DECISIONS_FILE, is_enabled=True, max_bytes=2_000)
    for _ in range(200):
        assert log.write(good_record())
    files = log.files()
    assert len(files) == 3 and all(p.stat().st_size <= 2_000 + 1_000 for p in files)
    assert not log.rotated(3).exists()


def test_a_write_that_fails_loses_the_record_and_raises_nothing(tmp_path):
    (tmp_path / "logs" / "decisions.jsonl").mkdir(parents=True)  # the file's path is a folder
    log = DecisionLog(tmp_path / DECISIONS_FILE, is_enabled=True)
    assert log.write(good_record()) is False
    assert log.write(None) is False


def test_old_files_are_pruned_and_a_corrupt_line_is_left_alone(tmp_path):
    now = time.time()
    log = DecisionLog(tmp_path / DECISIONS_FILE, is_enabled=True, clock=lambda: now)
    log.write(good_record())
    log._rotate()
    log.write(good_record())
    old = now - 40 * 86400
    os.utime(log.rotated(1), (old, old))
    assert log.prune() == 1 and not log.rotated(1).exists() and log.path.exists()
    # a live file whose first record is 40 days old (still written to today) is rotated, not deleted
    record = dict(good_record(), at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(old)))
    log.path.write_text(to_line(record) + "\n", encoding="utf-8")
    log.prune()
    assert log.rotated(1).exists() and not log.path.exists()
    # a corrupt first line: pruning leaves it, writing carries on
    log.path.write_text("not json\n", encoding="utf-8")
    log.prune()
    assert log.write(good_record()) and log.path.read_text(encoding="utf-8").startswith("not json")


# --- one record per message, consistent with the routing baseline ---

@pytest.mark.parametrize("config", ["private-web", "private-noweb"])
def test_every_message_gets_one_record_that_agrees_with_the_routing_baseline(config, tmp_path):
    expected = baseline.load()
    with evals.local_network_only():
        for setup, request in baseline.CORPUS:
            s = session(config, tmp_path)
            try:
                for message in setup:
                    s.reply(message)
                s.reply(request)
                seen = records(s)
                assert len(seen) == len(setup) + 1, request
                last = seen[-1]
                assert validate(last) == last
                assert last["route"] == expected[baseline.key(config, setup, request)]["route"], request
                assert last["reason"] is not None and last["outcome"] is not None, request
                if last["step"] is not None:
                    assert CAPABILITIES[last["capability"]].route_step == last["step"], request
                elif last["entry"] == "chat":  # not a route step: help, a command, the length limit
                    assert last["reason"] in ("command_matched", "refused_too_long"), request
                else:  # "/cloud" and "/backup": the gateway, never a route step
                    assert last["capability"] in ("cloud.send", "backup.send"), request
                    assert last["reason"] in decisions.REASONS and last["route"] == "cloud", request
                assert len({r["id"] for r in seen}) == len(seen) and {r["session"] for r in seen} == {s.session_id}
            finally:
                s.close()


def test_the_steps_with_several_capabilities_name_the_right_one(tmp_path):
    cases = {"who are you?": "about.identity", "what can you do?": "about.capabilities",
             'add "buy milk" to my to-dos': "todos.add", "show my to-dos": "todos.list",
             "save a note called ideas: try the new cafe": "notes.save", "list my notes": "notes.list",
             "help": "command.help", "memory status": "memory.status"}
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            for request, capability in cases.items():
                s.reply(request)
                assert records(s)[-1]["capability"] == capability, request
        finally:
            s.close()


def test_fixed_replies_give_their_reason(tmp_path):
    with evals.local_network_only():
        s = session("private-noweb", tmp_path)
        try:
            s.reply("verify why the sky is blue")
            assert records(s)[-1]["reason"] == "verify_off" and records(s)[-1]["route"] == "code"
        finally:
            s.close()


# --- outcomes ---

def agent_session(tmp_path, ask):
    s = session("private-web", tmp_path)
    s.assistant.ask = ask
    return s


def test_ctrl_c_is_recorded_as_cancelled(tmp_path):
    def interrupted(*_a, **_k):
        raise KeyboardInterrupt
    with evals.local_network_only():
        s = agent_session(tmp_path, interrupted)
        try:
            assert s.reply("organise my week around the gym").text.startswith("Cancelled.")
            last = records(s)[-1]
            assert last["outcome"] == "cancelled" and last["route"] == "agent" and last["failure"] is None
        finally:
            s.close()


def test_a_failure_records_its_kind_and_class_never_its_message(tmp_path):
    def broken(*_a, **_k):
        raise RuntimeError(f"{CANARY} {baseline.FAKE_KEY} C:\\Users\\someone\\secret.txt")
    with evals.local_network_only():
        s = agent_session(tmp_path, broken)
        try:
            assert s.reply("organise my week around the gym").kind == "error"
            last = records(s)[-1]
            assert last["outcome"] == "failure" and last["failure"]["exception"] == "RuntimeError"
            assert last["failure"]["kind"] in decisions.FAILURE_KINDS
            text = all_bytes(s.decisions.path.parent)
            assert CANARY not in text and baseline.FAKE_KEY not in text and "someone" not in text
        finally:
            s.close()


def test_an_error_after_a_change_is_partial(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)

        def half_done(*_a, **_k):
            s.todos.add("half-done task")
            raise RuntimeError("after the change")
        s.assistant.ask = half_done
        try:
            s.reply("organise my week around the gym")
            assert records(s)[-1]["outcome"] == "partial"
        finally:
            s.close()


def test_a_message_over_the_limit_is_refused_before_any_capability(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            s.reply("x" * (chat.MAX_REQUEST_CHARS + 1) + CANARY)
            last = records(s)[-1]
            assert (last["outcome"], last["reason"], last["route"], last["capability"], last["execution"]) == \
                ("refused", "refused_too_long", "none", None, "none")
            assert last["tools"] == last["confirmation"] == {"status": "not_applicable"}
            assert CANARY not in to_line(last)
        finally:
            s.close()


# --- the cloud gateway's branches ---

def cloud_record(s) -> dict:
    path = s.workspace / DECISIONS_FILE
    return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])


def test_a_cloud_message_sent_and_answered(cloud):  # noqa: F811
    cloud.answers[:] = ["yes"]
    assert cloud.reply(GENERIC, cloud=True).kind == "answer"
    last = cloud_record(cloud)
    assert (last["entry"], last["capability"], last["route"], last["execution"], last["reason"], last["outcome"]) == \
        ("cloud", "cloud.send", "cloud", "cloud", "cloud_sent", "success")
    assert last["model"] == {"status": "measured", "provider": "groq", "model": cloud.cloud.model, "local": False}
    assert last["tools"] == {"status": "not_applicable"}  # the cloud model has no tools
    assert last["confirmation"]["by_subject"] == {"cloud.send": {"approved": 1, "declined": 0, "timed_out": 0,
                                                                 "interrupted": 0}}
    assert last["checks"]["status"] == "measured"
    assert last["tokens"] == {"status": "measured", "prompt": 40, "completion": 20, "calls": 1}  # the fake's usage


def test_a_cloud_message_kept_local_not_approved_and_failed(cloud, monkeypatch):  # noqa: F811
    cloud.reply(f"/cloud what about {PRIVATE['todo']}")
    kept = cloud_record(cloud)
    assert (kept["reason"], kept["outcome"], kept["model"]["status"]) == ("cloud_kept_local", "refused",
                                                                         "not_applicable")
    cloud.answers[:] = ["no"]
    cloud.reply(GENERIC, cloud=True)
    assert (cloud_record(cloud)["reason"], cloud_record(cloud)["outcome"]) == ("cloud_not_approved", "cancelled")
    cloud.answers[:] = ["yes"]
    cloud.replies[:] = [RuntimeError(f"{CANARY} upstream said no")]
    assert cloud.reply(GENERIC, cloud=True).kind == "error"
    failed = cloud_record(cloud)
    # llm.py wraps a provider's error in ProviderUnavailable: the class is recorded, never the message
    assert failed["outcome"] == "failure" and failed["failure"]["exception"] in ("ProviderUnavailable", "RuntimeError")
    cloud.answers[:] = ["yes"]
    cloud.replies[:] = [groq_reply("")]
    cloud.reply(GENERIC, cloud=True)
    assert cloud_record(cloud)["failure"] == {"kind": "empty", "exception": None}
    text = all_bytes(cloud.workspace)
    assert CANARY not in text and KEY not in text
    assert not any(word in text for word in ("Mehra", "biopsy", "Vector", "embeddings"))


def test_backup_messages_are_recorded_as_backup(cloud):  # noqa: F811
    cloud.answers[:] = ["yes"]
    cloud.reply(GENERIC, backup=True)
    last = cloud_record(cloud)
    assert (last["entry"], last["capability"], last["reason"]) == ("backup", "backup.send", "backup_sent")
    cloud.backup = None
    cloud.reply(GENERIC, backup=True)
    assert (cloud_record(cloud)["reason"], cloud_record(cloud)["outcome"]) == ("backup_off", "refused")


def test_a_missing_key_and_cloud_off_are_refusals(cloud, monkeypatch):  # noqa: F811
    monkeypatch.delenv("GROQ_API_KEY")
    cloud.reply(GENERIC, cloud=True)
    assert (cloud_record(cloud)["reason"], cloud_record(cloud)["outcome"]) == ("cloud_key_missing", "refused")
    cloud.cloud = None
    cloud.reply(GENERIC, cloud=True)
    assert cloud_record(cloud)["reason"] == "cloud_off"


# --- no private text, ever ---

# High-entropy synthetic canaries, one per kind of private data. Each holds Q, Z and X, which are never hex digits,
# so no record id (lowercase hex), timing or count can contain one by chance. The calculator's answer is checked as
# the calculator writes it and without grouping: 12 digits no record field can produce by coincidence.
CANARIES = {
    "request": "QZXREQ7K2M9TQZ",
    "fact": "QZXFACT4V8N1QZ",
    "todo": "QZXTODO6J3P5QZ",
    "note_name": "QZXNOTEN2R7WQZ",
    "note_body": "QZXNOTEB9L4CQZ",
    "chat": "QZXCHAT1H6YDQZ",
    "research": "QZXRSRCH5G8UQZ",
    "verify": "QZXVRFY3F7KEQZ",
    "agent": "QZXAGNT8D2SBQZ",
    "cloud": "QZXCLOUD4T9MQZ",
    "long": "QZXLONG7W1VAQZ",
}
CALC_QUESTION, CALC_ANSWERS = "what is 104729 * 1299709?", ("136117223861", "136,117,223,861")
SECRETS = (baseline.FAKE_KEY, baseline.DEMO_KEY)


def leaked(lines: list[str], words) -> list[tuple[str, str]]:
    """(word, where) for every canary found: in any key or string value of the parsed records, every field included,
    and in the raw line as written (so nothing hides in an escape)."""
    found = []
    for line in lines:
        strings = []

        def walk(value, path):
            if isinstance(value, dict):
                for key, item in value.items():
                    strings.append((str(key), f"{path}.{key} (key)"))
                    walk(item, f"{path}.{key}")
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    walk(item, f"{path}[{i}]")
            elif value is not None:
                strings.append((str(value), path))
        walk(json.loads(line), "record")
        strings.append((line, "raw line"))
        found += [(word, where) for word in words for text, where in strings if word in text]
    return found


def test_the_canary_check_ignores_random_ids_and_metrics_and_catches_a_leak():
    """The old check looked for "391" (17 * 23) in the raw bytes and failed whenever a random session id held it."""
    clean = {"v": 1, "id": "45dc339195754edca0a47d42cec0391a", "session": "391391391391391391391391391391ab",
             "latency_ms": {"total": 391, "model": 136117}, "tokens": {"status": "measured", "prompt": 391}}
    words = list(CANARIES.values()) + list(CALC_ANSWERS) + list(SECRETS)
    assert leaked([json.dumps(clean)], words) == []
    for where in ("id", "reason"):
        dirty = dict(clean, **{where: f"x{CANARIES['fact']}x"})
        assert leaked([json.dumps(dirty)], words) == [(CANARIES["fact"], f"record.{where}"),
                                                      (CANARIES["fact"], "raw line")]
    nested = dict(clean, checks={"codes": [CALC_ANSWERS[1]]})
    assert (CALC_ANSWERS[1], "record.checks.codes[0]") in leaked([json.dumps(nested)], words)
    escaped = json.dumps({"reason": f"café {CANARIES['todo']}"})  # json escapes the é in the raw line
    assert (CANARIES["todo"], "record.reason") in leaked([escaped], words)


def test_no_request_data_answer_or_key_reaches_the_records(tmp_path):
    c = CANARIES
    messages = [
        f"remember that {c['fact']} Zebulon lives in Quixville",
        f'add "{c["todo"]} buy zircon" to my to-dos',
        f"save a note called {c['note_name']}: {c['note_body']} text",
        f"read note {c['note_name']}",
        CALC_QUESTION,
        f"tell me about {c['chat']}",
        f"research the history of {c['research']}",
        f"verify {c['verify']} is true",
        f"{c['agent']} please organise my week",
        "delete #1",
        f"/cloud {c['cloud']} question",
        "x" * (chat.MAX_REQUEST_CHARS + 1) + c["long"],
        "memory status",
    ]
    replies = []
    with evals.local_network_only():
        for config in ("private-web", "private-noweb"):
            s = session(config, tmp_path)
            try:
                for message in messages:
                    replies.append(s.reply(message).text)
                written = records(s)
                assert len(written) == len(messages)
                for record in written:  # the schema's own fields, nothing else, already validated
                    assert tuple(record) == decisions.FIELDS and validate(record) == record
            finally:
                s.close()
    assert any(answer in reply for reply in replies for answer in CALC_ANSWERS)  # the calculator did answer
    lines = [line for p in tmp_path.rglob("decisions*.jsonl") for line in p.read_text(encoding="utf-8").splitlines()]
    assert lines
    replies_seen = [r for r in replies if len(r) >= 12 and not r.startswith(("Personal Agent", "Memory"))]
    words = (list(c.values()) + list(CALC_ANSWERS) + list(SECRETS)
             + ["Zebulon", "Quixville", "zircon", "stand-in agent answer", "stand-in chat answer"])
    assert leaked(lines, words) == []
    assert leaked(lines, replies_seen) == []  # no reply as shown, whole


# --- recording never gets in the way ---

def replies(tmp_path, messages) -> list[tuple[str, str, str]]:
    out = []
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            for message in messages:
                r = s.reply(message)
                out.append((r.kind, r.text, s._route))
        finally:
            s.close()
    return out


MESSAGES = ["help", "what is 2 + 2?", 'add "buy milk" to my to-dos', "delete #1", "who are you?",
            "tell me about the history of tea", "organise my week", "x" * (chat.MAX_REQUEST_CHARS + 1),
            "/cloud explain tides"]


@pytest.mark.parametrize("fault", ["finish", "write", "init", "step", "off"])
def test_replies_are_the_same_whatever_happens_to_recording(fault, tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("recording broke")
    (tmp_path / "a").mkdir()
    expected = replies(tmp_path / "a", MESSAGES)  # recording on and working
    if fault == "finish":
        monkeypatch.setattr(Recorder, "finish", boom)
    elif fault == "write":
        monkeypatch.setattr(DecisionLog, "write", boom)
    elif fault == "init":
        monkeypatch.setattr(Recorder, "__init__", boom)
    elif fault == "step":  # a recorder method that raises (they are guarded; this one bypasses the guard)
        monkeypatch.setattr(Recorder, "step", boom)
    else:
        monkeypatch.setenv(decisions.SWITCH_ENV, "off")
    (tmp_path / "b").mkdir()
    assert replies(tmp_path / "b", MESSAGES) == expected


# --- the command line, the hosted app, the correlation id ---

def test_the_command_line_records_each_message(tmp_path):
    lines = iter(["help", "what is 2 + 2?", "/cloud explain tides", "exit"])
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            chat.chat_loop(s.ask, s.provider, read=lambda _p: next(lines), write=lambda _t: None,
                           secrets=s.secrets, commands=s.commands, cloud=s.cloud_reply, record=s.recorded,
                           note=s.note_decision)
            seen = records(s)
            assert [(r["capability"], r["reason"]) for r in seen] == [
                ("command.help", "command_matched"), ("calc.arithmetic", "step_matched"),
                ("cloud.send", "cloud_not_approved")]
        finally:
            s.close()


def test_the_hosted_app_records_in_the_visitor_folder(tmp_path):
    with evals.local_network_only():
        s = session("hosted", tmp_path)
        try:
            s.reply("what is 2 + 2?")
            assert s.decisions.path.is_relative_to(s.sandbox)
            last = records(s)[-1]
            assert last["app"] == "hosted" and last["capability"] == "calc.arithmetic"
        finally:
            s.close()


def test_the_timings_line_and_the_record_share_the_id(tmp_path):
    with evals.local_network_only():
        s = session("private-web", tmp_path)
        try:
            s.reply("what is 2 + 2?")
            timing = json.loads(s.timings_path.read_text(encoding="utf-8").splitlines()[-1])
            assert timing["id"] == records(s)[-1]["id"]
            assert set(timing) - {"id"} >= {"at", "route", "model", "ok", "total_s"}  # otherwise unchanged
        finally:
            s.close()


def test_every_capability_in_a_record_comes_from_the_registry():
    assert set(CAPABILITIES) == {c.id for c in REGISTRY}
    assert set(decisions.COMMAND_CAPABILITIES.values()) <= set(CAPABILITIES)
    assert dataclasses.is_dataclass(REGISTRY[0])
