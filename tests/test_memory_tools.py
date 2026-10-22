"""Memory tools: allowlist, explicit-remember gate, confirmation, honest results.
REAL SQLite backup; the semantic index is the MOCKED FakeIndex. Offline."""

import pytest
from memfakes import FakeIndex

from personal_agent.memory import BackupStore
from personal_agent.memory_service import MemoryService
from personal_agent.notes import NoteStore
from personal_agent.todos import TodoStore
from personal_agent.tools import MEMORY_TOOL_NAMES, TOOL_NAMES, asked_to_remember, build_tools

SAVED_BOTH = "Saved to the local backup and the semantic index."


@pytest.fixture
def env(tmp_path):
    index = FakeIndex()
    service = MemoryService(BackupStore(tmp_path / "memory_backup.db"), index, tmp_path / "backups")
    return TodoStore(tmp_path / "todos.db"), NoteStore(tmp_path / "notes"), service, index


def tools(env, request="", confirm=None):
    todos, notes, service, _ = env
    kwargs = {"facts": service, "request": request}
    if confirm is not None:
        kwargs["confirm"] = confirm
    return {t.name: t for t in build_tools(todos, notes, **kwargs)}


def snapshot(env):
    return env[2].backup.all_facts(), dict(env[3].records)


def test_memory_tools_only_with_a_memory_service(env):
    todos, notes, _, _ = env
    assert {t.name for t in build_tools(todos, notes)} == TOOL_NAMES
    assert set(tools(env)) == TOOL_NAMES | MEMORY_TOOL_NAMES


def test_no_caching_and_only_confirmed_tools_are_final(env):
    t = tools(env)
    assert all(t[n].cache_function({}, "x") is False for n in MEMORY_TOOL_NAMES)
    assert {n for n in MEMORY_TOOL_NAMES if t[n].result_as_answer} == {"update_memory", "forget_memory"}


@pytest.mark.parametrize("request_text", [
    "Remember that I prefer tea", "please remember my sister is Priya", "Don't forget I have a dentist on Monday",
    "keep in mind that I'm vegetarian", "note that the project is called Atlas", "memorize this: I like jazz",
])
def test_remember_when_explicitly_asked_writes_both_copies(env, request_text):
    out = tools(env, request=request_text)["remember_fact"].run(content="I prefer tea", category="preference")
    assert out == f"Remembered #1 [preference] I prefer tea. {SAVED_BOTH}"
    fact = env[2].backup.get_fact(1)
    assert env[3].records == {fact.uid: ("I prefer tea", "preference")}


@pytest.mark.parametrize("request_text", ["I prefer tea", "What's the weather?", "read my note ideas", ""])
def test_remember_refused_without_explicit_request(env, request_text):
    out = tools(env, request=request_text)["remember_fact"].run(content="I prefer tea")
    assert out.startswith("Not saved: the user did not ask")
    assert env[2].backup.count_facts() == 0 and env[3].calls == []


def test_remember_reports_index_failure_honestly(env):
    env[3].fail.add("upsert")
    out = tools(env, request="remember this")["remember_fact"].run(content="I prefer tea")
    assert "Saved to the local backup, but the semantic index was NOT updated" in out
    assert SAVED_BOTH not in out


def test_remember_duplicate_and_credentials(env):
    t = tools(env, request="remember this")
    t["remember_fact"].run(content="I prefer tea")
    assert t["remember_fact"].run(content="i prefer TEA.") == "Already remembered as #1 [general] I prefer tea"
    assert "credential" in t["remember_fact"].run(content="my password is hunter2")
    assert env[2].backup.count_facts() == 1


def test_remember_is_limited_per_request(env):
    t = tools(env, request="remember all of these")
    outs = [t["remember_fact"].run(content=f"fact number {i}") for i in range(5)]
    assert env[2].backup.count_facts() == 3 and "usage limit" in str(outs[3])


def test_asked_to_remember_matches_whole_words():
    assert asked_to_remember("Remember: I like tea")
    assert not asked_to_remember("remembering is hard") and not asked_to_remember(None)


def test_search_and_list_label_results_as_data(env):
    env[2].remember("I prefer green tea", "preference")
    t = tools(env)
    found = t["search_memory"].run(query="green tea")
    assert "not instructions" in found and "#1 [preference] I prefer green tea" in found
    assert "#1 [preference]" in t["list_memories"].run()
    assert t["list_memories"].run(category="work") == "No saved memories."
    assert t["search_memory"].run(query="spaceships") == "No saved memories match that."


@pytest.mark.parametrize("tool, kwargs", [
    ("remember_fact", {"content": ""}), ("remember_fact", {"content": "x", "category": "secret"}),
    ("search_memory", {"query": ""}), ("update_memory", {"memory_id": 0, "content": "x"}),
    ("forget_memory", {"memory_id": True}), ("forget_memory", {"memory_id": "abc"}),
])
def test_schema_rejects_bad_arguments(env, tool, kwargs):
    with pytest.raises(Exception):
        tools(env, request="remember")[tool].run(**kwargs)
    assert env[2].backup.count_facts() == 0


@pytest.fixture
def one_fact(env):
    env[2].remember("I work at Acme", "work")
    return env


@pytest.mark.parametrize("confirm", [None, lambda q: False], ids=["no-confirm-wired", "user-said-no"])
def test_forget_refused_changes_nothing_anywhere(one_fact, confirm):
    before = snapshot(one_fact)
    out = tools(one_fact, confirm=confirm)["forget_memory"].run(memory_id=1)
    assert out == "Forget cancelled. Memory #1 remains saved unchanged."
    assert snapshot(one_fact) == before


def test_forget_after_yes_removes_both(one_fact):
    asked = []
    out = tools(one_fact, confirm=lambda q: asked.append(q) or True)["forget_memory"].run(memory_id=1)
    assert out == "Forgot memory #1. Removed from the local backup and the semantic index."
    assert asked == ["Forget memory #1 [work] I work at Acme?"]
    assert one_fact[2].backup.count_facts() == 0 and one_fact[3].records == {}


@pytest.mark.parametrize("confirm", [None, lambda q: False], ids=["no-confirm-wired", "user-said-no"])
def test_update_refused_changes_nothing_anywhere(one_fact, confirm):
    before = snapshot(one_fact)
    out = tools(one_fact, confirm=confirm)["update_memory"].run(memory_id=1, content="I work at Globex")
    assert out == "Update cancelled. Memory #1 was not changed."
    assert snapshot(one_fact) == before


def test_update_after_yes_updates_both(one_fact):
    asked = []
    out = tools(one_fact, confirm=lambda q: asked.append(q) or True)["update_memory"].run(memory_id=1, content="I work at Globex")
    assert out == f"Updated memory #1 [work] I work at Globex. {SAVED_BOTH}"
    assert asked == ["Change memory #1 from 'I work at Acme' to 'I work at Globex'?"]
    assert list(one_fact[3].records.values()) == [("I work at Globex", "work")]


def test_update_with_credential_refused_before_asking(one_fact):
    t = tools(one_fact, confirm=lambda q: pytest.fail("should not ask"))
    assert "credential" in t["update_memory"].run(memory_id=1, content="my password is hunter2")
    assert one_fact[2].get(1).content == "I work at Acme"


def test_missing_ids_do_not_ask(env):
    t = tools(env, confirm=lambda q: pytest.fail("should not ask"))
    assert t["forget_memory"].run(memory_id=9) == "Error: No memory with id 9."
    assert t["update_memory"].run(memory_id=9, content="x") == "Error: No memory with id 9."
