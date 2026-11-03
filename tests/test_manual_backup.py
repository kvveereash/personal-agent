"""G0.4b: the backup cloud model (GPT-OSS 120B on Groq) only when the person chooses it for one message. The same
privacy gateway as cloud mode: checks first, then the exact text and the model shown for approval, then one request
with the generic instruction and that text only. Never a silent switch, never automatic, never on the hosted app.
Offline: fake Groq (test_cloud_gateway.py's seeded private workspace), Streamlit's AppTest for the page
(docs/g0.4-backup-model-plan.md)."""
import dataclasses
import json
import re

import litellm
import pytest
from test_cloud_gateway import (  # noqa: F401  (cloud is a fixture)
    ALLOWED_KEYS,
    GENERIC,
    KEY,
    PRIVATE,
    SECRET_WORDS,
    LocalModel,
    cloud,
    groq_reply,
    payload_text,
)
from test_demo import env, make  # noqa: F401  (env is a fixture)
from test_ui import FakeAssistant, _mode, fake_groq, fresh_fakes, page, streamlit_test, wait  # noqa: F401  (fixtures)

from personal_agent.cloud_gateway import BACKUP_OFF_REPLY, CLOUD_SYSTEM_PROMPT, NOT_APPROVED_REPLY, cloud_messages
from personal_agent.demo.session import NO_BACKUP_MODEL

BACKUP = "groq/openai/gpt-oss-120b"
QWEN = "groq/qwen/qwen3.8-27b"


def models(s):
    return [k["model"] for k in s.sent]


def limited():
    return litellm.RateLimitError("Rate limit reached", llm_provider="groq", model="x")


# --- the defaults stay as they were ---

def test_local_is_still_the_default_and_qwen_the_cloud_model(cloud):
    cloud.reply(GENERIC)  # a plain message
    assert cloud.sent == [] and LocalModel.calls  # answered on this computer, nothing sent
    cloud.answers[:] = ["yes"]
    cloud.reply("Explain how rainbows form in two sentences.", cloud=True)  # (the first is in history now)
    assert models(cloud) == [QWEN]  # cloud mode still uses Qwen, never the backup


# --- approval: the exact text and the model, before anything is sent ---

def test_the_backup_is_sent_only_after_approval_naming_the_model_and_the_text(cloud):
    cloud.answers[:] = ["yes"]
    result = cloud.reply(f"/backup {GENERIC}")
    [question] = cloud.asked
    assert ("Send this message to the backup model GPT-OSS 120B (groq-backup, openai/gpt-oss-120b) in the cloud, "
            "instead of the usual cloud model?") in question
    assert f'\n"{GENERIC}"' in question  # the exact text that is sent
    assert result.kind == "answer" and models(cloud) == [BACKUP]
    assert result.text.endswith("(Answered in the cloud by the backup model GPT-OSS 120B (groq-backup, "
                                "openai/gpt-oss-120b); only this message was sent.)")


def test_the_web_ui_choice_is_the_same_as_the_command(cloud):
    cloud.answers[:] = ["yes"]
    assert cloud.reply(GENERIC, backup=True).kind == "answer" and models(cloud) == [BACKUP]


@pytest.mark.parametrize("answer", ["no", "", "nope"])
def test_a_declined_backup_message_sends_nothing(cloud, answer):
    cloud.answers[:] = [answer]
    result = cloud.reply(f"/backup {GENERIC}")
    assert result.text == NOT_APPROVED_REPLY and cloud.sent == [] and not LocalModel.calls


# --- privacy: the same gateway as cloud mode ---

def test_the_backup_gets_only_the_generic_instruction_and_the_approved_text(cloud):
    cloud.answers[:] = ["yes"]
    cloud.reply(f"/backup {GENERIC}")
    [request] = cloud.sent
    assert request["messages"] == cloud_messages(GENERIC)
    assert request["messages"][0]["content"] == CLOUD_SYSTEM_PROMPT and len(request["messages"]) == 2
    assert "tools" not in request
    assert set(request) <= ALLOWED_KEYS | {"reasoning_effort"}
    assert request["reasoning_effort"] == "low" and "extra_body" not in request  # GPT-OSS settings (G0.4a)
    sent = payload_text(request).lower()
    for word in SECRET_WORDS:  # nothing from the seeded to-dos, note, memories or earlier turns
        assert word.lower() not in sent, word


def test_a_personal_message_stays_local_and_nobody_is_asked(cloud):
    result = cloud.reply(f"/backup {PRIVATE['turn']}")
    assert result.text.startswith("Kept on this computer: nothing was sent to the cloud")
    assert cloud.sent == [] and cloud.asked == [] and not LocalModel.calls


def test_the_key_never_reaches_the_question_or_the_reply(cloud):
    cloud.answers[:] = ["yes"]
    cloud.replies[:] = [limited()]
    result = cloud.reply(f"/backup {GENERIC}")
    assert KEY not in result.text and KEY not in " ".join(cloud.asked)


# --- text only ---

def test_image_data_is_refused_before_any_check_or_approval(cloud):
    result = cloud.reply("/backup What is in this picture? data:image/png;base64,iVBORw0KGgo=")
    assert result.text == ("Not sent: GPT-OSS 120B reads text only, and this message contains image data. Nothing left "
                           "this computer.")
    assert cloud.sent == [] and cloud.asked == []


def test_text_about_an_image_is_still_text(cloud):
    cloud.answers[:] = ["yes"]
    assert cloud.reply("/backup What file formats are used for photos, like PNG?").kind == "answer"


# --- provider failure: reported, never switched ---

def test_a_failed_backup_request_is_reported_and_nothing_else_answers(cloud):
    cloud.answers[:] = ["yes"]
    cloud.replies[:] = [limited()]
    result = cloud.reply(f"/backup {GENERIC}")
    assert result.kind == "error"
    assert result.text.startswith("The backup model request failed: groq-backup: rate limit reached, not retried.")
    assert "not the usual cloud model, not this computer" in result.text
    assert models(cloud) == [BACKUP] and not LocalModel.calls  # one try; Qwen and the local model untouched


def test_an_empty_backup_answer_is_reported(cloud):
    cloud.answers[:] = ["yes"]
    cloud.replies[:] = [groq_reply("")]
    result = cloud.reply(f"/backup {GENERIC}")
    assert result.kind == "error" and "the model returned an empty answer" in result.text


@pytest.mark.parametrize("error,offered", [
    (limited(), True),
    (litellm.Timeout("timed out", model="x", llm_provider="groq"), True),
    (litellm.AuthenticationError("bad key", model="x", llm_provider="groq"), False),  # same key: would fail too
])
def test_a_failed_cloud_message_may_offer_the_backup_but_never_switches(cloud, error, offered):
    cloud.answers[:] = ["yes"]
    cloud.replies[:] = [error]
    result = cloud.reply(GENERIC, cloud=True)
    assert result.kind == "error" and models(cloud) == [QWEN]  # nothing was sent to the backup
    assert ('send it again with "/backup "' in result.text) is offered
    assert len(cloud.asked) == 1  # no second approval was asked for on the person's behalf


# --- model attribution ---

def test_the_answer_names_the_model_that_wrote_it(cloud):
    cloud.answers[:] = ["yes", "yes"]
    cloud.reply(f"/backup {GENERIC}")
    assert cloud.answered_by() == "GPT-OSS 120B"
    cloud.reply(GENERIC, cloud=True)
    assert cloud.answered_by() == "Qwen 3.8 27B"  # the next cloud message is Qwen again


def test_the_timings_log_names_the_backup_model(cloud):
    cloud.answers[:] = ["yes"]
    cloud.reply(f"/backup {GENERIC}")
    lines = [json.loads(line) for line in (cloud.workspace / "logs" / "timings.jsonl").read_text("utf-8").splitlines()]
    assert lines[-1]["route"] == "cloud" and lines[-1]["model"] == "openai/gpt-oss-120b"


# --- off, and the hosted app ---

def test_with_backup_mode_off_nothing_can_reach_the_backup(cloud):
    cloud.backup = None  # what backup_mode = "off" gives the session
    result = cloud.reply(f"/backup {GENERIC}")
    assert result.text == BACKUP_OFF_REPLY and cloud.sent == [] and cloud.asked == []


def test_the_hosted_app_has_no_backup_to_choose(env):
    s = make(env)
    assert s.backup is None
    result = s.reply("/backup Tell me a fun fact about octopuses")
    assert result.text == NO_BACKUP_MODEL and env["sent"] == []
    assert "providers.toml" not in result.text and "backup_mode" not in result.text
    s.close()


# --- the web UI ---

def test_the_page_offers_backup_for_one_message_and_names_the_model(page, fake_groq):
    at = page()
    assert _mode(at).options == ["Local (private)", "Cloud", "Backup"]
    _mode(at).set_value("Backup").run()
    assert any("only this message goes to the backup model GPT-OSS 120B (groq-backup, openai/gpt-oss-120b)"
               in c.value for c in at.caption)
    at.chat_input[0].set_value("Explain vector databases in three sentences.").run()
    worker = at.session_state["worker"]
    assert wait(lambda: worker.pending_confirmation() is not None)
    at.run()
    question = worker.pending_confirmation()
    assert "the backup model GPT-OSS 120B" in question and '"Explain vector databases in three sentences."' in question
    assert not fake_groq  # nothing sent before the person's "yes"
    worker.answer_confirmation(True)
    assert wait(lambda: not worker.busy)
    at.run()
    assert [m["model"] for m in fake_groq] == [BACKUP]
    chips = [m.value for m in at.markdown if 'class="pa-chips"' in m.value]
    assert re.search(r'pa-chip-model">.*?</span>GPT-OSS 120B</span>', chips[-1])
    assert _mode(at).value == "Local (private)"  # the next message is local again
    assert FakeAssistant.asked == []


def test_a_declined_backup_message_on_the_page_sends_nothing(page, fake_groq):
    at = page()
    _mode(at).set_value("Backup").run()
    at.chat_input[0].set_value("Write a haiku about autumn.").run()
    worker = at.session_state["worker"]
    assert wait(lambda: worker.pending_confirmation() is not None)
    worker.answer_confirmation(False)
    assert wait(lambda: not worker.busy)
    at.run()
    assert not fake_groq and FakeAssistant.asked == []


def test_without_manual_mode_the_page_has_no_backup_choice(page, fake_groq, monkeypatch):
    from personal_agent.ui import app as private_app

    from personal_agent import config

    original = config.load_settings
    off = lambda *a, **k: dataclasses.replace(original(*a, **k), backup_mode="off")  # noqa: E731
    monkeypatch.setattr(config, "load_settings", off)  # the page script imports it afresh
    monkeypatch.setattr(private_app, "load_settings", off)
    at = page()
    assert _mode(at).options == ["Local (private)", "Cloud"]
