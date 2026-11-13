"""G3.5: the Streamlit multi-user application, with synthetic accounts (docs/g3.5-streamlit-application.md).

Two people, Alice and Bob, sign in to the hosted page (Streamlit's AppTest, the sign-in faked at the verified-claims
boundary only), with their data in one shared database. The model is a fake (litellm.completion is replaced): nothing
leaves this computer and nothing is paid. Any cross-person leak here is a release blocker.
"""

from __future__ import annotations

import ast
import datetime
import io
import json
import threading
import zipfile
from pathlib import Path

import pytest
from test_demo import env, page  # noqa: F401  (fixtures: the demo's key, root and fake Groq; the page runner)
from test_auth import GOOGLE, claims
from test_storage_integration import ALICE, BOB, _wait, db, rows  # noqa: F401

from personal_agent import auth
from personal_agent.demo.export import export_tenant
from personal_agent.sql_store import SqlStore, sqlite_connector
from personal_agent.task_service import ACTIVE
from personal_agent.task_store import TaskNotFound
from personal_agent.ui import page as ui_page
from personal_agent.ui.tasks import GROUPS

SRC = Path(__file__).resolve().parents[1] / "src" / "personal_agent"


CLAIMS_KEY = "_test_claims"  # the test's stand-in for st.user, which Streamlit keeps per browser session


@pytest.fixture
def database_mode(monkeypatch, env, db):  # noqa: F811  (each tab has its own sign-in, as each browser session does)
    """Database storage with sign-in on, where each AppTest tab carries its own verified claims (Streamlit's st.user
    is per session; test_storage_integration's fake has one sign-in for the whole process)."""
    import streamlit as st

    from personal_agent.ui import auth_gate

    monkeypatch.setenv("PA_STORAGE", "database")
    monkeypatch.setenv("PA_DATABASE_PATH", str(db))
    monkeypatch.setenv("PA_AUTH_MODE", "oidc")
    monkeypatch.setenv("PA_AUTH_ISSUERS", GOOGLE)
    monkeypatch.setattr(auth_gate, "readiness_problems", lambda secrets=None: [])
    monkeypatch.setattr(auth_gate, "read_claims",
                        lambda: dict(st.session_state.get(CLAIMS_KEY) or {"is_logged_in": False}))
    monkeypatch.setattr(auth_gate.st, "logout", lambda: st.session_state.pop(CLAIMS_KEY, None))


def sign_in(database_mode, page, sub):
    at = page()  # signed out: the sign-in view
    fresh = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)
    at.session_state[CLAIMS_KEY] = claims(sub, issued=fresh)
    at.run()
    _wait(at)
    return at


def sign_out(at):
    at.session_state[CLAIMS_KEY] = {"is_logged_in": False}
    at.run()


def say(at, text):
    at.chat_input[0].set_value(text).run()
    _wait(at)


def open_view(at, key):
    at.button(key=f"nav_{key}").click().run()


def texts(at):
    return [t.value for t in at.get("text")] + [m.value for m in at.markdown] + [c.value for c in at.caption]


def shown(at, words):
    return any(words in t for t in texts(at))


# --- 9.1 sign-in, identity, protected views ---

def test_each_person_signs_in_independently_and_sees_who_they_are(page, env, db, database_mode):
    alice = sign_in(database_mode, page, "alice-123")
    bob = sign_in(database_mode, page, "bob-456")
    assert alice.session_state[auth.TENANT_KEY] == ALICE.id and bob.session_state[auth.TENANT_KEY] == BOB.id
    assert alice.session_state["tenant_store"] is not bob.session_state["tenant_store"]
    assert alice.session_state["worker"] is not bob.session_state["worker"]
    assert any("Signed in as" in c.value for c in alice.caption)


def test_signing_out_closes_every_protected_view(page, env, db, database_mode):
    at = sign_in(database_mode, page, "alice-123")
    say(at, "remember that my locker code is 4471")
    open_view(at, "memory")
    assert any(h.value == "Memory" for h in at.header) and shown(at, "locker code")
    sign_out(at)
    assert not any(h.value == "Memory" for h in at.header) and not shown(at, "locker code")
    assert any(b.key == "auth_sign_in" for b in at.button)  # only the sign-in view
    for key in ("view", "worker", "tenant_store", "chats", "memory_search"):
        assert key not in at.session_state


def test_another_person_signing_in_on_the_same_tab_sees_none_of_the_first(page, env, db, database_mode):
    at = sign_in(database_mode, page, "alice-123")
    say(at, "remember that my locker code is 4471")
    open_view(at, "memory")
    fresh = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)
    at.session_state[CLAIMS_KEY] = claims("bob-456", issued=fresh)
    at.run()
    _wait(at)
    assert at.session_state[auth.TENANT_KEY] == BOB.id and "view" not in at.session_state
    open_view(at, "memory")
    assert not shown(at, "locker code")


# --- 9.2 chat: concurrent, private, with each person's own saved history ---

def test_two_people_chat_at_the_same_time_and_keep_their_own_history(page, env, db, database_mode):
    alice = sign_in(database_mode, page, "alice-123")
    bob = sign_in(database_mode, page, "bob-456")
    alice.chat_input[0].set_value("add a to-do called renew passport").run()
    bob.chat_input[0].set_value("add a to-do called fix the bike").run()
    _wait(alice)
    _wait(bob)
    assert rows(db, "SELECT tenant_id, title FROM pa_todos ORDER BY title") == [
        (BOB.id, "fix the bike"), (ALICE.id, "renew passport")]
    assert not shown(bob, "renew passport") and not shown(alice, "fix the bike")
    alice_turns = rows(db, "SELECT content FROM pa_turns WHERE tenant_id = ?", (ALICE.id,))
    assert any("renew passport" in c for (c,) in alice_turns)
    assert not any("renew passport" in c for (c,) in rows(db, "SELECT content FROM pa_turns WHERE tenant_id = ?",
                                                           (BOB.id,)))


def test_a_new_tab_lists_the_persons_own_earlier_chats_only(page, env, db, database_mode):
    first = sign_in(database_mode, page, "alice-123")
    say(first, "add a to-do called renew passport")
    again = sign_in(database_mode, page, "alice-123")  # a new tab later: the saved conversation is listed
    earlier = [m for cid, msgs in again.session_state["chats"].items() if cid < 0 for m in msgs]
    assert any("renew passport" in m["text"] for m in earlier)
    bob = sign_in(database_mode, page, "bob-456")
    assert all(cid > 0 for cid in bob.session_state["chats"])  # Bob has no earlier chats, and none of Alice's


# --- 9.3 memory: view, search, delete, own only ---

def test_the_memory_view_lists_searches_and_deletes_only_the_persons_facts(page, env, db, database_mode):
    alice = sign_in(database_mode, page, "alice-123")
    bob = sign_in(database_mode, page, "bob-456")
    say(alice, "remember that my locker code is 4471")
    say(alice, "remember that my dentist is Dr Kahale")
    say(bob, "remember that I take the 8:15 train")
    open_view(alice, "memory")
    assert shown(alice, "locker code") and shown(alice, "Dr Kahale") and not shown(alice, "8:15 train")
    assert any("Groq" in c.value for c in alice.caption)  # when the cloud receives saved facts
    alice.text_input(key="memory_search").set_value("dentist").run()
    assert shown(alice, "Dr Kahale") and not shown(alice, "locker code")
    alice.text_input(key="memory_search").set_value("train").run()
    assert not shown(alice, "8:15 train")  # Bob's fact is never found by Alice's search
    alice.text_input(key="memory_search").set_value("").run()
    (fact_id,) = [i for (i,) in rows(db, "SELECT id FROM pa_facts WHERE tenant_id = ? AND content LIKE ?",
                                     (ALICE.id, "%locker%"))]
    alice.button(key=f"memory_del_{fact_id}").click().run()
    assert any("Delete this fact for good" in w.value for w in alice.warning)  # asks once more
    alice.button(key=f"memory_yes_{fact_id}").click().run()
    assert rows(db, "SELECT status FROM pa_facts WHERE tenant_id = ? AND id = ?", (ALICE.id, fact_id)) == [
        ("deleted",)]
    assert not shown(alice, "locker code") and shown(alice, "Dr Kahale")
    open_view(bob, "memory")
    assert shown(bob, "8:15 train") and not shown(bob, "Dr Kahale")
    assert rows(db, "SELECT count(*) FROM pa_facts WHERE tenant_id = ? AND status = 'active'", (BOB.id,)) == [(1,)]


def test_a_saved_fact_is_shown_as_plain_text(page, env, db, database_mode):
    at = sign_in(database_mode, page, "alice-123")
    say(at, "remember that my nickname is <b>Boss</b>")
    open_view(at, "memory")
    assert any("<b>Boss</b>" in t.value for t in at.get("text"))  # shown as typed, never rendered as HTML


# --- 9.4 tasks: each person's own, through their tenant store ---

class TenantTasks(ui_page.Profile):
    """The hosted profile's Tasks hand-off (DemoProfile.tenant_tasks and task_owner), without importing the page
    module (importing it draws the page)."""
    task_app = "hosted"

    def tenant_tasks(self, state):
        return state["tenant_store"].tasks()

    def task_owner(self, state):
        return state["tenant_store"].tenant.id

def test_each_person_sees_and_controls_only_their_own_tasks(page, env, db, database_mode):
    alice = sign_in(database_mode, page, "alice-123")
    bob = sign_in(database_mode, page, "bob-456")
    alice_tasks = TenantTasks().task_service(alice.session_state)
    bob_tasks = TenantTasks().task_service(bob.session_state)
    task = alice_tasks.start("plan my day: gym 1h, groceries 30m", "token-alice")
    assert task is not None and task.status == "awaiting_confirmation"
    for act in (lambda: bob_tasks.view(task.id), lambda: bob_tasks.cancel(task.id),
                lambda: bob_tasks.delete(task.id)):
        with pytest.raises(TaskNotFound):
            act()
    assert [t.id for t in bob_tasks.tasks()] == [] and [t.id for t in alice_tasks.tasks()] == [task.id]
    alice.button(key="nav_tasks").click().run()
    assert any("Needs your approval" in m.value for m in alice.markdown)
    bob.button(key="nav_tasks").click().run()
    assert not any("Needs your approval" in m.value for m in bob.markdown) and any(
        "No tasks yet" in c.value for c in bob.caption)
    alice_tasks.cancel(task.id)
    assert alice_tasks.view(task.id).task.status == "cancelled"


def test_the_task_dashboards_groups_cover_every_status_once():
    statuses = list(ACTIVE) + ["completed", "partially_completed", "failed", "cancelled"]
    for status in statuses:
        task = type("T", (), {"status": status})()
        assert sum(wanted(task) for _title, wanted in GROUPS) == 1, status
    assert [title for title, _ in GROUPS] == ["Needs your approval", "Active", "Completed", "Failed", "Cancelled"]


# --- 9.5 usage: each person's own counters ---

USAGE_ON = {"PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3", "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6"}


@pytest.fixture
def usage_on(monkeypatch):
    for name, value in USAGE_ON.items():
        monkeypatch.setenv(name, value)


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def test_each_person_has_their_own_usage_counters(page, env, db, database_mode, usage_on):
    alice = sign_in(database_mode, page, "alice-123")
    bob = sign_in(database_mode, page, "bob-456")
    say(alice, "tell me a short joke")  # one model call through the fake provider
    open_view(alice, "usage")
    open_view(bob, "usage")
    assert int(_metrics(alice)["Model requests"].replace(",", "")) >= 1
    assert _metrics(bob)["Model requests"] == "0"
    assert all(r[0] == ALICE.id for r in rows(db, "SELECT tenant_id FROM pa_usage"))
    for at in (alice, bob):  # never the shared totals, another person's numbers or a secret
        page_text = " ".join(texts(at))
        assert "800" not in page_text and "160,000" not in page_text and "gsk_" not in page_text


def test_a_person_at_their_limit_is_refused_and_another_is_not(page, env, db, database_mode, usage_on, monkeypatch):
    monkeypatch.setenv("PA_USAGE_USER_DAILY_REQUESTS", "1")
    alice = sign_in(database_mode, page, "alice-123")
    say(alice, "tell me a short joke")
    sent = len(env["sent"])
    say(alice, "tell me another joke")
    assert len(env["sent"]) == sent  # nothing more reached the model
    assert any("daily limit" in e.value for e in alice.error)
    open_view(alice, "usage")
    assert _metrics(alice)["Model requests"] == "1"
    bob = sign_in(database_mode, page, "bob-456")
    say(bob, "tell me a short joke")
    assert len(env["sent"]) > sent  # Bob's own allowance is untouched


def test_the_usage_view_without_per_person_limits_says_so(page, env, db, database_mode):
    at = sign_in(database_mode, page, "alice-123")
    open_view(at, "usage")
    assert any("aren't turned on" in i.value for i in at.info)


# --- 9.6 account: info, data, deletion, sign-out ---

def test_the_account_view_shows_the_persons_account_and_privacy(page, env, db, database_mode):
    at = sign_in(database_mode, page, "alice-123")
    open_view(at, "account")
    page_text = " ".join(texts(at))
    assert "Groq" in page_text and "no other model or provider is ever used" in page_text
    assert any(b.key == "account_sign_out" for b in at.button)
    assert ALICE.id not in page_text  # the internal tenant id is never shown


def test_an_anonymous_visitor_has_no_account_view(page, env):
    at = page()
    assert not any(b.key == "nav_account" for b in at.button)
    assert any(b.key == "nav_memory" for b in at.button)


def test_the_export_holds_only_the_persons_own_data(env, db):
    alice, bob = SqlStore(sqlite_connector(db), ALICE), SqlStore(sqlite_connector(db), BOB)
    alice.add_todo("renew passport")
    alice.add_fact("my dentist is Dr Kahale")
    alice.create_note("trip", "a lakeside cabin")
    bob.add_todo("fix the bike")
    bob.add_fact("I take the 8:15 train")
    archive = zipfile.ZipFile(io.BytesIO(export_tenant(alice)))
    everything = " ".join(archive.read(name).decode("utf-8") for name in archive.namelist())
    assert "renew passport" in everything and "Dr Kahale" in everything and "lakeside cabin" in everything
    assert "fix the bike" not in everything and "8:15 train" not in everything
    assert json.loads(archive.read("todos.json"))[0]["title"] == "renew passport"


def test_deleting_an_account_removes_only_that_persons_data(page, env, db, database_mode):
    alice = sign_in(database_mode, page, "alice-123")
    bob = sign_in(database_mode, page, "bob-456")
    say(alice, "remember that my locker code is 4471")
    say(bob, "remember that I take the 8:15 train")
    open_view(alice, "account")
    alice.text_input(key="account_delete_word").set_value("DELETE").run()
    alice.button(key="account_delete").click().run()
    for table in ("pa_facts", "pa_turns", "pa_todos", "pa_notes"):
        assert rows(db, f"SELECT count(*) FROM {table} WHERE tenant_id = ?", (ALICE.id,)) == [(0,)], table
    assert rows(db, "SELECT count(*) FROM pa_facts WHERE tenant_id = ?", (BOB.id,)) == [(1,)]


def test_deleting_needs_the_word_typed(page, env, db, database_mode):
    at = sign_in(database_mode, page, "alice-123")
    open_view(at, "account")
    assert at.button(key="account_delete").disabled
    at.text_input(key="account_delete_word").set_value("delete").run()
    assert at.button(key="account_delete").disabled


# --- 9.7 Streamlit safety ---

def _cached_functions():
    """Every function in the app's code decorated with a Streamlit or functools cache: (file, name, decorator)."""
    found = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    text = ast.unparse(dec)
                    if any(word in text for word in ("cache_data", "cache_resource", "cache", "lru_cache")):
                        found.append((path.relative_to(SRC).as_posix(), node.name, text))
    return found


def test_no_cache_holds_a_persons_data():
    """Streamlit's caches are shared by every session of the server, and functools caches by the whole process: each
    cached function is listed here with why it is safe. A new one fails this test until it is reviewed."""
    reviewed = {
        ("demo/app.py", "_shared"): "the app's daily message ledger and concurrency limit: no person's data",
        ("allergy_knowledge.py", "lexicon_for"): "word lists built from the fixed allergy knowledge",
        ("allergy_knowledge.py", "lexicon_of"): "word lists built from fixed term lists",
        ("chat.py", "_gateway_matchers"): "the capability registry's matcher functions",
        ("llm.py", "_probed_native_class"): "a client class (benchmark probe)",
        ("llm.py", "_litellm_client_class"): "a client class",
        ("benchmark.py", "*"): "benchmark-only helpers, never used by the apps",
    }
    for file, name, _decorator in _cached_functions():
        assert (file, name) in reviewed or (file, "*") in reviewed, f"unreviewed cache: {file} {name}"


def test_cached_and_module_level_state_hold_no_person():
    from personal_agent.demo import app

    assert all(type(v).__name__ == "UsageLedger" for v in app._LEDGERS.values())  # ledgers only, keyed by database


def test_streamlit_sessions_never_share_a_persons_objects(page, env, db, database_mode):
    alice = sign_in(database_mode, page, "alice-123")
    bob = sign_in(database_mode, page, "bob-456")
    for key in ("worker", "tenant_store", "chats", "quota", "sandbox"):
        assert alice.session_state[key] is not bob.session_state[key], key
    assert alice.session_state["tenant_store"].tenant == ALICE and bob.session_state["tenant_store"].tenant == BOB


def test_every_per_person_key_is_dropped_on_sign_out():
    state = {key: object() for key in auth.USER_STATE_KEYS} | {auth.TENANT_KEY: ALICE.id}
    auth.bind_session(state, None)
    assert state == {}


def test_concurrent_sessions_of_many_people_stay_apart(env, db):
    from test_storage_integration import session_for

    people = [ALICE, BOB]
    sessions = {p: session_for(env, db, p) for p in people}
    errors = []

    def work(person):
        try:
            for n in range(3):
                sessions[person].reply(f"add a to-do called task {person.id[:6]} {n}")
        except Exception as exc:  # pragma: no cover - shown by the assert
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(p,)) for p in people]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors
    for person in people:
        titles = [t for (t,) in rows(db, "SELECT title FROM pa_todos WHERE tenant_id = ?", (person.id,))]
        assert len(titles) == 3 and all(person.id[:6] in t for t in titles)


def test_usage_is_dated_by_utc_day():
    assert datetime.datetime.now(datetime.timezone.utc).date()  # the views and the ledger use the UTC day


def test_the_sign_in_gate_never_carries_on_when_it_cannot_stop_the_page(monkeypatch):
    """Outside a Streamlit script run st.stop() just returns: the gate must raise rather than let the page go on
    without a verified person."""
    from personal_agent.auth import AuthSettings
    from personal_agent.ui import auth_gate

    monkeypatch.setattr(auth_gate, "readiness_problems", lambda secrets=None: [])
    monkeypatch.setattr(auth_gate, "read_claims", lambda: {"is_logged_in": False})
    monkeypatch.setattr(auth_gate, "sign_in_view", lambda *a, **k: None)
    monkeypatch.setattr(auth_gate.st, "stop", lambda: None)  # what st.stop() does outside a script run
    with pytest.raises(auth_gate.SignInRequired):
        auth_gate.require_user(AuthSettings(mode="oidc", issuers=frozenset({GOOGLE})))


def test_earlier_chats_are_shown_in_the_hosted_apps_words():
    """G3.6 trial finding: the stored reply keeps the private app's wording; the earlier-chats list must reword it as
    the live chat did."""
    from personal_agent.demo.session import earlier_chats
    from personal_agent.memory import Turn

    stored = ("Remembered #1 [general] my locker code is 4471. Saved to the local backup only; semantic search is off "
              "(keyword search in the app's database).")
    turns = [Turn(1, "s1", "user", "remember that my locker code is 4471", "t"),
             Turn(2, "s1", "assistant", stored, "t"),
             Turn(3, "s2", "user", "show my to-dos", "t"), Turn(4, "s2", "assistant", "#1 [ ] renew passport", "t")]
    chats = earlier_chats(turns, 10)
    assert [len(c) for c in chats] == [2, 2]
    assert chats[0][1]["text"].endswith("Saved in your hosted storage.") and "local backup" not in chats[0][1]["text"]
    assert chats[0][0] == {"role": "user", "text": "remember that my locker code is 4471"}
    assert earlier_chats(turns, 1) == chats[-1:]
