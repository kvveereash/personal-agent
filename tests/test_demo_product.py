"""What a visitor to the demo meets: no offer of web research, no wording about settings, help that names only what exists,
and the To-dos page's own add, mark done and delete."""

from __future__ import annotations

import re

import pytest
from test_api_w4 import model  # noqa: F401  (a fixture `make` needs)
from test_guest_mode import OWN, make, send, start, visitor  # noqa: F401

from personal_agent.api.routes import MAX_GUEST_TODOS
from personal_agent.demo.session import GUEST_HELP, GUEST_NO_WEB

# nothing a visitor reads may speak of this server's own settings or files
DEVELOPER = re.compile(r"providers\.toml|config/|\[web\]|PA_[A-Z]|\.env|enabled\s*=|condition_unmet|secrets?\.toml|API[_ ]KEY", re.I)


@pytest.fixture()
def demo(make):  # noqa: F811
    cfg, app, fake = make(google=False, PA_GUEST_DAILY_MESSAGES="20", PA_GUEST_TOTAL_DAILY_MESSAGES="20")
    return app, fake


def say(client, text) -> str:
    status, done = send(client, text)
    assert status == 200, (text, done)
    return done["text"]


@pytest.mark.parametrize("text", ["verify that the Moon has no air", "research the history of tea",
                                  "research green tea and save it in my notes", "find sources about green tea and cite them"])
def test_a_guest_asking_for_the_web_gets_one_plain_sentence_and_no_model_call(demo, text):
    app, fake = demo
    guest = start(app)
    reply = say(guest, text)
    assert reply == GUEST_NO_WEB and not DEVELOPER.search(reply)
    assert fake.sent == []  # nothing reached the model


def test_help_and_what_can_you_do_name_only_what_the_demo_has(demo):
    app, _ = demo
    guest = start(app)
    for text in ("help", "what can you do?", "who are you?"):
        reply = say(guest, text)
        assert not DEVELOPER.search(reply), (text, reply)
        for absent in ("Download my data", "Reset", "Settings", "memory backup", "memory restore", "reindex",
                       "web search is off", "terminal"):
            assert absent not in reply, (text, absent)
    help_text = say(guest, "help")
    assert "Web research is not part of this demo" in help_text and "To-dos page" in help_text
    assert say(guest, "what can you do?") == help_text


def test_a_guest_is_told_their_data_is_in_the_demo_account_not_a_hosted_storage(demo):
    app, _ = demo
    guest = start(app)
    replies = [say(guest, "remember that I like window seats"), say(guest, "memory status")]
    assert "Saved in your demo account." in replies[0] and "until the demo is removed" in replies[1]
    replies += [t["text"] for chat in guest.get("/api/chat/history").json()["chats"] for t in chat
                if t["role"] == "assistant"]
    assert len(replies) > 2
    for reply in replies:
        assert "hosted storage" not in reply and "Download my data" not in reply, reply


def test_every_example_in_the_help_is_carried_out(demo):
    app, _ = demo
    guest = start(app)
    examples = [line[2:] for line in GUEST_HELP.splitlines() if line.startswith("- ")]
    assert len(examples) >= 9
    wanted = {"add water the plants to my list": "Added", "what's on my list?": "water the plants",
              "make a note that the spare key is under the blue pot": "Saved note", "list my notes": "spare-key",
              "remember that I like window seats": "Remembered", "what do you remember about me?": "window seats",
              "what is 18% of 240?": "43.2"}
    for text, expected in wanted.items():
        assert text in examples
        assert expected.lower() in say(guest, text).lower(), text
    assert "completed #2" in say(guest, "mark #2 as done").lower()


def test_a_research_task_is_refused_in_plain_words(demo):
    app, _ = demo
    guest = start(app)
    r = guest.post("/api/tasks", json={"request": "research green tea and save it in my notes", "client_token": "abcdefgh1"},
                   headers=OWN)
    assert r.status_code >= 400
    message = r.json()["error"]["message"]
    assert "Web research isn't available" in message and not DEVELOPER.search(message)
    r = guest.post("/api/tasks", json={"request": "paint the fence", "client_token": "abcdefgh2"}, headers=OWN)
    assert r.status_code == 422 and "research" not in r.json()["error"]["message"]


# --- the To-dos page's actions ----------------------------------------------------------------------------------------

def titles(client) -> list[str]:
    return [t["title"] for t in client.get("/api/todos?include_done=true").json()["todos"]]


def test_a_guest_adds_marks_done_and_deletes_their_own_to_dos(demo):
    app, _ = demo
    guest = start(app)
    r = guest.post("/api/todos", json={"title": "  buy stamps "}, headers=OWN)
    assert r.status_code == 201 and r.json()["title"] == "buy stamps" and r.json()["done"] is False
    number = r.json()["id"]
    assert "buy stamps" in say(guest, "what's on my list?")  # the chat sees what the page added
    r = guest.post(f"/api/todos/{number}/complete", headers=OWN)
    assert r.status_code == 200 and r.json()["done"] is True and r.json()["completed_at"]
    assert guest.delete(f"/api/todos/{number}", headers=OWN).status_code == 204
    assert "buy stamps" not in titles(guest)
    assert guest.delete(f"/api/todos/{number}", headers=OWN).status_code == 404
    assert guest.post("/api/todos/999999/complete", headers=OWN).status_code == 404


def test_one_guest_cannot_touch_anothers_to_dos(demo):
    app, _ = demo
    first, second = start(app), start(app)
    number = first.post("/api/todos", json={"title": "first guest only"}, headers=OWN).json()["id"]
    assert "first guest only" not in titles(second)
    assert second.post(f"/api/todos/{number}/complete", headers=OWN).status_code == 404
    assert second.delete(f"/api/todos/{number}", headers=OWN).status_code == 404
    mine = {t["id"]: t for t in first.get("/api/todos?include_done=true").json()["todos"]}
    assert mine[number]["title"] == "first guest only" and mine[number]["done"] is False


def test_the_actions_need_a_session_the_apps_own_page_and_a_sensible_title(demo):
    app, _ = demo
    guest = start(app)
    stranger = visitor(app)
    assert stranger.post("/api/todos", json={"title": "x"}, headers=OWN).status_code == 401
    assert stranger.delete("/api/todos/1", headers=OWN).status_code == 401
    assert guest.post("/api/todos", json={"title": "x"}).status_code == 403  # no CSRF header
    assert guest.delete("/api/todos/1", headers={"Origin": "https://evil.example", "X-PA-CSRF": "1"}).status_code == 403
    for body in ({"title": ""}, {"title": "   "}, {"title": "a" * 201}, {"title": "x", "tenant_id": "other"}, {}):
        assert guest.post("/api/todos", json=body, headers=OWN).status_code == 422, body


def test_a_demo_account_can_keep_only_so_many(demo):
    app, _ = demo
    guest = start(app)
    for n in range(MAX_GUEST_TODOS - len(titles(guest))):
        assert guest.post("/api/todos", json={"title": f"item {n}"}, headers=OWN).status_code == 201
    r = guest.post("/api/todos", json={"title": "one too many"}, headers=OWN)
    assert r.status_code == 429 and r.json()["error"]["code"] == "guest_limit" and len(titles(guest)) == MAX_GUEST_TODOS
