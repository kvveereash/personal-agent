"""G3.2a: tenant identity and tenant-scoped storage (personal_agent/tenancy.py), offline. Two synthetic users, Alice
and Bob, each with their own tenant; every test tries to reach the other's data and must fail. A leak here is a
release blocker (docs/g3-architecture.md §9). No real data: pytest's tmp only; the real workspace/ is never opened."""
import ast
import datetime
import hashlib
import threading
from pathlib import Path

import pytest

from personal_agent.config import PROJECT_ROOT, WORKSPACE_DIR
from personal_agent.memory import MemoryStoreError
from personal_agent.notes import NoteError
from personal_agent.task_store import StepSpec, TaskNotFound
from pgtest import fresh_schema, requires_postgres

from personal_agent.sql_store import SqlStore, postgres_connector, sqlite_connector
from personal_agent.tenancy import MARKER, LocalStore, Tenant, TenantError, TenantStore
from personal_agent.todos import TodoError

ISS = "https://accounts.example.test"
ALICE, BOB = Tenant.from_claims(ISS, "alice-0001"), Tenant.from_claims(ISS, "bob-0002")


@pytest.fixture
def root(tmp_path):
    return tmp_path / "store"


@pytest.fixture(params=["local", "sql", pytest.param("postgres", marks=requires_postgres)])
def make(request, root, tmp_path):
    """A store for a tenant, on each backend: LocalStore (one folder per tenant), SqlStore on SQLite (G3.2b: ONE shared
    database for every tenant, separated only by tenant_id), and SqlStore on PostgreSQL (G3.2c: only with
    PA_TEST_DATABASE_URL, in a fresh schema). Every isolation test runs on each."""
    if request.param == "local":
        return lambda tenant: LocalStore(root, tenant)
    if request.param == "postgres":
        schema = fresh_schema()
        url, name = schema.__enter__()
        request.addfinalizer(lambda: schema.__exit__(None, None, None))
        connect = postgres_connector(url, schema=name)
        return lambda tenant: SqlStore(connect, tenant)
    connect = sqlite_connector(tmp_path / "shared.db")
    return lambda tenant: SqlStore(connect, tenant)  # G3.3: tasks in the same shared database


@pytest.fixture
def alice(make):
    return make(ALICE)


@pytest.fixture
def bob(make):
    return make(BOB)


def _task(store, title="Plan Saturday"):
    tasks = store.tasks()
    return tasks.create_task(title, [StepSpec("add a to-do", "tool.add_todo", {"title": "buy stamps"})])


# --- tenant identity: derived on the server only ---

def test_a_tenant_id_comes_from_verified_claims_and_is_stable():
    assert ALICE == Tenant.from_claims(ISS, "alice-0001") and ALICE != BOB
    assert ALICE.id == hashlib.sha256(f"{ISS}|alice-0001".encode()).hexdigest() and len(ALICE.id) == 64
    assert Tenant.from_claims("https://other-issuer.test", "alice-0001") != ALICE  # same subject, other issuer
    assert Tenant.local().is_local and not ALICE.is_local


@pytest.mark.parametrize("raw", ["", "alice", "../../etc", "LOCAL", "A" * 64, "0" * 63, "0" * 65, None, 42,
                                 "0" * 64 + "/x", "local/../x"])
def test_a_tenant_id_from_anywhere_else_is_refused(raw):
    with pytest.raises(TenantError):
        Tenant(raw)


@pytest.mark.parametrize("issuer,subject", [("", "x"), (ISS, ""), (ISS, None), (ISS, "a\nb"), (ISS, "x" * 600)])
def test_missing_or_bad_claims_are_refused(issuer, subject):
    with pytest.raises(TenantError):
        Tenant.from_claims(issuer, subject)


def test_a_store_needs_a_tenant_never_a_raw_id(root):
    with pytest.raises(TenantError):
        LocalStore(root, ALICE.id)


# --- isolation: Alice can never reach Bob's data ---

def test_chat_history_is_private(alice, bob):
    alice.add_exchange("s1", "My dentist is Dr Kahale", "Noted.")
    assert bob.recent_turns(50) == [] and [t.content for t in alice.recent_turns(50)][0] == "My dentist is Dr Kahale"


def test_memory_and_search_are_private(alice, bob):
    fact, _ = alice.add_fact("Alice is allergic to shellfish", "personal")
    assert bob.list_facts() == [] and bob.search_facts("shellfish") == []
    with pytest.raises(MemoryStoreError):
        bob.get_fact(fact.id)  # a guessed id is just "not found"
    with pytest.raises(MemoryStoreError):
        bob.forget_fact(fact.id)
    assert [f.content for f in alice.search_facts("shellfish")] == ["Alice is allergic to shellfish"]


def test_todos_are_private_and_a_guessed_id_reaches_nothing(alice, bob):
    todo = alice.add_todo("renew passport")
    assert bob.list_todos(include_done=True) == []
    for action in (bob.get_todo, bob.complete_todo, bob.delete_todo):
        with pytest.raises(TodoError):
            action(todo.id)
    assert alice.get_todo(todo.id).title == "renew passport" and not alice.get_todo(todo.id).done


def test_notes_are_private(alice, bob):
    alice.create_note("bank details", "account ends 0042")
    assert bob.list_notes() == []
    with pytest.raises(NoteError):
        bob.read_note("bank details")


def test_tasks_are_private_and_cannot_be_resumed_by_another_tenant(alice, bob):
    task = _task(alice)
    assert bob.tasks().list_tasks() == []
    for action in (bob.tasks().get_task, bob.tasks().cancel, bob.tasks().submit, bob.tasks().start):
        with pytest.raises(TaskNotFound):
            action(task.id)
    assert bob.tasks().running_steps() == [] and bob.tasks().recover_interrupted() == []
    assert alice.tasks().get_task(task.id).id == task.id and alice.tasks().owner == ALICE.id


def test_settings_are_private_and_validated(alice, bob):
    alice.update_settings(display_name="Alice", model_preference="qwen/qwen3.8-27b")
    assert bob.get_settings() == {} and alice.get_settings()["display_name"] == "Alice"
    with pytest.raises(TenantError, match="unknown setting"):
        alice.update_settings(is_admin=True)
    with pytest.raises(TenantError):
        alice.update_settings(display_name="x" * 81)
    with pytest.raises(TenantError):
        alice.update_settings(display_name="line\nbreak")


def test_usage_is_private_and_holds_numbers_only(alice, bob):
    today = datetime.datetime.now(datetime.timezone.utc).date()
    alice.record_usage("groq", "qwen/qwen3.8-27b", 120, 40, 0.0, "ok")
    assert bob.usage(today) == [] and len(alice.usage(today)) == 1
    record = alice.usage(today)[0]
    assert set(record.__dataclass_fields__) == {"ts", "provider", "model", "input_tokens", "output_tokens",
                                                "cost_usd", "outcome"}  # no prompt, no answer
    for bad in ({"outcome": "maybe"}, {"input_tokens": -1}, {"cost_usd": -0.1}, {"model": ""}):
        with pytest.raises(TenantError):
            alice.record_usage(**{"provider": "groq", "model": "m", "input_tokens": 1, "output_tokens": 1,
                                  "cost_usd": 0.0, "outcome": "ok", **bad})


def test_account_deletion_removes_only_that_tenant(alice, bob, make):
    alice.add_todo("alice item")
    alice.add_fact("Alice likes tea")
    alice.create_note("alice note", "text")
    alice.update_settings(display_name="Alice")
    _task(alice)
    bob.add_todo("bob item")
    bob_task = _task(bob)
    alice.delete_account()
    if isinstance(alice, LocalStore):
        assert not alice.workspace.exists()
    assert [t.title for t in bob.list_todos()] == ["bob item"] and bob.tasks().get_task(bob_task.id)
    again = make(ALICE)  # a fresh, empty space if she returns
    assert again.list_todos(include_done=True) == [] and again.list_facts() == [] and again.list_notes() == []
    assert again.get_settings() == {} and again.tasks().list_tasks() == []


def test_the_local_workspace_is_never_deleted_through_the_store(tmp_path):
    local = LocalStore(tmp_path / "workspace", Tenant.local())
    local.add_todo("keep me")
    with pytest.raises(TenantError, match="never deleted"):
        local.delete_account()
    assert [t.title for t in local.list_todos()] == ["keep me"]


def test_a_directory_holding_another_tenant_is_refused(root):
    alice = LocalStore(root, ALICE)
    (alice.workspace / MARKER).write_text(BOB.id + "\n", encoding="utf-8")  # a mix-up, simulated
    with pytest.raises(TenantError, match="another tenant"):
        LocalStore(root, ALICE)


def test_each_tenant_has_its_own_directory_under_the_root(root):
    alice, bob = LocalStore(root, ALICE), LocalStore(root, BOB)
    assert alice.workspace.parent == bob.workspace.parent == (root / "tenants").resolve()
    assert alice.workspace.name == ALICE.id and bob.workspace.name == BOB.id
    assert (alice.workspace / MARKER).read_text(encoding="utf-8").strip() == ALICE.id


# --- concurrency: simultaneous requests never mix tenants ---

def test_concurrent_writes_for_two_tenants_never_leak(make):
    tenants = [Tenant.from_claims(ISS, f"user-{i}") for i in range(4)]
    errors, start = [], threading.Barrier(len(tenants), timeout=30)  # a failing thread never hangs the others

    def work(tenant):
        try:
            store = make(tenant)
            start.wait()
            for n in range(15):
                store.add_todo(f"{tenant.id[:8]} item {n}")
                store.add_fact(f"{tenant.id[:8]} fact {n}")
                store.add_exchange("s", f"{tenant.id[:8]} said {n}", "ok")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(t,)) for t in tenants]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads), "a writer thread hung"
    assert not errors, errors
    for tenant in tenants:
        store, prefix = make(tenant), tenant.id[:8]
        titles = [t.title for t in store.list_todos()]
        assert len(titles) == 15 and all(t.startswith(prefix) for t in titles)
        assert all(f.content.startswith(prefix) for f in store.list_facts())
        assert all(t.content.startswith(prefix) or t.content == "ok" for t in store.recent_turns(100))


# --- backward compatibility: the local tenant is today's workspace, unchanged ---

def test_the_local_tenant_uses_todays_workspace_layout(tmp_path):
    workspace = tmp_path / "workspace"
    local = LocalStore(workspace, Tenant.local())
    local.add_todo("existing behaviour")
    local.create_note("plan", "text")
    _task(local)
    assert (workspace / "todos.db").exists() and (workspace / "notes").is_dir() and (workspace / "tasks.db").exists()
    assert not (workspace / "tenants").exists() and not (workspace / MARKER).exists()
    assert local.tasks().owner == "local" and len(local.tasks().list_tasks()) == 1  # the existing owner value


def test_lasting_data_never_uses_the_real_workspace():
    assert WORKSPACE_DIR.resolve() not in Path(__file__).resolve().parents  # sanity: tests live elsewhere


def test_every_backend_implements_the_whole_interface():
    abstract = {name for name, value in vars(TenantStore).items() if getattr(value, "__isabstractmethod__", False)}
    assert len(abstract) >= 20
    for backend in (LocalStore, SqlStore):
        assert abstract <= set(vars(backend)), backend.__name__


# --- the cache rule (G3.1 groundwork): no user data in Streamlit's shared caches ---

ALLOWED_SHARED_CACHES = {("src/personal_agent/demo/app.py", "_shared")}  # one ledger and limiter per process: no user data


def test_no_streamlit_cache_holds_user_data_without_review():
    """st.cache_data and st.cache_resource are shared by every user of the app by default. Each cached function must
    be reviewed and listed here: a new one fails this test until it is (or until it takes the tenant as an argument
    or uses scope="session")."""
    found = set()
    for path in list((PROJECT_ROOT / "src").rglob("*.py")) + list((PROJECT_ROOT / "demo").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    target = dec.func if isinstance(dec, ast.Call) else dec
                    name = ast.unparse(target)
                    if name.endswith(("cache_data", "cache_resource")):
                        found.add((path.relative_to(PROJECT_ROOT).as_posix(), node.name))
    assert found == ALLOWED_SHARED_CACHES
