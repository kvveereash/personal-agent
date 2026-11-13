"""Measure database connections per chat message with the connection pool off and on (docs/g3-database.md §7).

Runs the real hosted chat session (DemoChatSession) for one signed-in person on a fresh schema of a LOCAL test
PostgreSQL (PA_TEST_DATABASE_URL; anything not on this computer, or not named *test*, is refused), with per-person
usage limits on and a fake model (litellm.completion replaced): nothing leaves this computer and nothing is paid. The
same messages as the G3.6 trial: four handled by code, one by the (fake) model.

    PA_TEST_DATABASE_URL=postgresql://pa_test@127.0.0.1:55439/pa_test python scripts/pool_benchmark.py

Prints, per mode and per message: new server connections, connections lent, time; then the pool's waits, a
concurrent run (8 sessions on a pool of 3) and what an exhausted pool does. Local timings only: a remote database
adds its round-trip time to every connection opened and every statement.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

MESSAGES = ("add a to-do called benchmark item", "remember that my benchmark locker code is 4471",
            "save a note called benchmark: a lakeside cabin", "show my to-dos", "tell me a short joke")


def _fake_model():
    import litellm

    def completion(**kwargs):
        if kwargs.get("stream"):
            last = litellm.ModelResponseStream(choices=[])
            last.usage = litellm.Usage(prompt_tokens=40, completion_tokens=12, total_tokens=52)

            class Stream:
                _hidden_params: dict = {}

                def __iter__(self):
                    return iter([litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": "Ha."}}]),
                                 last])
            return Stream()
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": "Done."}}],
                                     usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    litellm.completion = completion


def _session(url, schema, tenant, root):
    from personal_agent import db
    from personal_agent.demo.config import DemoLimits
    from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
    from personal_agent.demo.session import DemoChatSession
    from personal_agent.sql_store import SqlStore, postgres_connector
    from personal_agent.tenant_storage import storage_for
    from personal_agent.usage_controls import (Price, ProviderLimits, UsageLedger, UsagePolicy, UsageScope,
                                               UserLimits)

    store = SqlStore(postgres_connector(url, schema=schema), tenant)
    policy = UsagePolicy(UserLimits(), {"groq": ProviderLimits(800, 400_000, 4)},
                         {("groq", "qwen/qwen3.8-27b"): Price(0.8, 4.0)}, 1.0)
    scope = UsageScope(tenant.id, "groq", UsageLedger(db.Database.postgres(url, schema=schema)), policy,
                       store.record_usage)
    logs = Path(root) / "tenant-logs" / tenant.id
    logs.mkdir(parents=True, exist_ok=True)
    limits = DemoLimits()
    session = DemoChatSession(logs, lambda q: False, lambda _t: None, limits, SessionQuota(100),
                              DailyLedger(Path(root) / "usage.json", 1000), Concurrency(8),
                              storage=storage_for(store), usage=scope)
    session.keep_warm = lambda provider: False
    return session


def run_mode(url, schema, mode: str, root: str) -> list[dict]:
    from personal_agent import pg_pool
    from personal_agent.tenancy import Tenant

    os.environ["PA_DB_POOL"] = mode
    pg_pool.close_all()
    pg_pool.reset_counters()
    tenant = Tenant.from_claims("https://accounts.google.com", f"bench-{mode}-{uuid.uuid4().hex[:6]}")
    session = _session(url, schema, tenant, root)
    rows = [{"message": "(session start)", **pg_pool.COUNTERS.snapshot()}]
    for text in MESSAGES:
        before = pg_pool.COUNTERS.snapshot()
        started = time.perf_counter()
        reply = session.reply(text)
        took = time.perf_counter() - started
        after = pg_pool.COUNTERS.snapshot()
        rows.append({"message": text, "kind": reply.kind,
                     "connections_opened": after["connections_opened"] - before["connections_opened"],
                     "leases": after["leases"] - before["leases"], "seconds": round(took, 3)})
    rows.append({"message": "(totals)", **pg_pool.COUNTERS.snapshot()})
    return rows


def concurrent(url, schema, root, sessions=8, pool_max=3) -> dict:
    from personal_agent import pg_pool
    from personal_agent.tenancy import Tenant

    os.environ.update(PA_DB_POOL="on", PA_DB_POOL_MAX_SIZE=str(pool_max))
    pg_pool.close_all()
    pg_pool.reset_counters()
    people = [_session(url, schema, Tenant.from_claims("https://accounts.google.com", f"bench-c{n}-{uuid.uuid4().hex[:4]}"),
                       root) for n in range(sessions)]
    errors, barrier = [], threading.Barrier(sessions)

    def chat(s):
        try:
            barrier.wait(30)
            for text in MESSAGES[:4]:
                s.reply(text)
        except Exception as exc:
            errors.append(repr(exc))

    started = time.perf_counter()
    threads = [threading.Thread(target=chat, args=(s,)) for s in people]
    for t in threads:
        t.start()
    for t in threads:
        t.join(300)
    counts = pg_pool.COUNTERS.snapshot()
    os.environ.pop("PA_DB_POOL_MAX_SIZE", None)
    return {"sessions": sessions, "pool_max": pool_max, "messages": sessions * 4, "errors": errors,
            "seconds": round(time.perf_counter() - started, 2), **counts,
            "wait_s_avg": round(counts["wait_s_total"] / max(1, counts["leases"]), 6)}


def exhaustion(url, schema) -> dict:
    from personal_agent import db, pg_pool

    os.environ.update(PA_DB_POOL="on", PA_DB_POOL_MAX_SIZE="2", PA_DB_POOL_TIMEOUT_S="1")
    pg_pool.close_all()
    database = db.Database.postgres(url, schema=schema)
    held = [database.raw_connection(), database.raw_connection()]
    started = time.perf_counter()
    try:
        database.raw_connection()
        outcome = "lent (unexpected)"
    except db.DatabaseError as exc:
        outcome = f"refused: {exc}"
    waited = round(time.perf_counter() - started, 3)
    for lease in held:
        lease.release()
    for name in ("PA_DB_POOL_MAX_SIZE", "PA_DB_POOL_TIMEOUT_S"):
        os.environ.pop(name, None)
    return {"held": 2, "third_request": outcome, "waited_s": waited}


def main() -> int:
    import psycopg
    from pgtest import test_url

    url = test_url()  # loopback and a *test* database only
    schema = f"pa_bench_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    os.environ.setdefault("GROQ_DEMO_API_KEY", "benchmark-fake-key")  # the fake model never uses it
    root = tempfile.mkdtemp(prefix="pa-bench-")
    os.environ["PA_DEMO_ROOT"] = root
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    _fake_model()
    try:
        for mode in ("off", "on"):
            print(f"\n=== pool {mode} ===")
            for row in run_mode(url, schema, mode, root):
                print(row)
        print("\n=== concurrent ===")
        print(concurrent(url, schema, root))
        print("\n=== exhaustion ===")
        print(exhaustion(url, schema))
    finally:
        from personal_agent import pg_pool
        pg_pool.close_all()
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
