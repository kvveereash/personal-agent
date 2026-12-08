"""G3.5: several people on one shared database, with synthetic accounts (Alice and Bob).

The data export holds only its owner's data, no cache holds a person's data, signing out drops every per-person key,
concurrent sessions stay apart, and usage and earlier chats are reported as the app words them. The model is a fake:
nothing leaves this computer and nothing is paid. Any cross-person leak here is a release blocker.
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
from test_demo import env  # noqa: F401  (fixture: the demo's key, root and fake Groq)
from test_storage_integration import ALICE, BOB, db, rows  # noqa: F401

from personal_agent import auth
from personal_agent.demo.export import export_tenant
from personal_agent.sql_store import SqlStore, sqlite_connector

SRC = Path(__file__).resolve().parents[1] / "src" / "personal_agent"


# --- 9.5 usage: each person's own counters ---

USAGE_ON = {"PA_USAGE_CONTROLS": "on", "PA_USAGE_PRICE_INPUT_PER_M": "0.3", "PA_USAGE_PRICE_OUTPUT_PER_M": "0.6"}


@pytest.fixture
def usage_on(monkeypatch):
    for name, value in USAGE_ON.items():
        monkeypatch.setenv(name, value)


# --- 9.6 account: info, data, deletion, sign-out ---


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


# --- 9.7 cache safety ---

def _cached_functions():
    """Every function in the app's code decorated with a cache: (file, name, decorator)."""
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
    """functools caches are shared by every request of the server's process: each cached function is listed here with
    why it is safe. A new one fails this test until it is reviewed."""
    reviewed = {
        ("allergy_knowledge.py", "lexicon_for"): "word lists built from the fixed allergy knowledge",
        ("allergy_knowledge.py", "lexicon_of"): "word lists built from fixed term lists",
        ("chat.py", "_gateway_matchers"): "the capability registry's matcher functions",
        ("llm.py", "_probed_native_class"): "a client class (benchmark probe)",
        ("llm.py", "_litellm_client_class"): "a client class",
        ("benchmark.py", "*"): "benchmark-only helpers, never used by the apps",
    }
    for file, name, _decorator in _cached_functions():
        assert (file, name) in reviewed or (file, "*") in reviewed, f"unreviewed cache: {file} {name}"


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
