"""W8: how long a message's admission waits on the shared locks when many arrive at once (plan risk R1).

Runs against a fresh schema of a LOCAL test PostgreSQL (PA_TEST_DATABASE_URL; anything not on this computer, or not
named *test*, is refused, as by tests/pgtest.py): nothing leaves this computer, no model is called, no real data is
touched, and the schema is dropped afterwards.

    PA_TEST_DATABASE_URL=postgresql://pa_test@127.0.0.1:55439/pa_test python scripts/w8_contention_benchmark.py [threads]

Each thread is one message being admitted, as the hosted chat does it, all started together:
- the app-wide concurrency slot (pa_slots) and the day's message budget (pa_usage_totals, row-level);
- G3.4: the person's running-request slot, the "already used up?" check, the call's admission and its settling
  (all under the one usage lock, personal_agent:usage);
- G0.3: the per-minute token window's reservation and settling (under the model's window lock).
Prints p50, p95 and the slowest, per step and for the whole admission. Local timings: a remote database adds its
round trip to every statement, and a pooler its own queueing.
"""

from __future__ import annotations

import os
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

STEPS = ("app_slot", "daily_budget", "usage_slot", "usage_check", "usage_admit", "window_reserve", "window_settle",
         "usage_settle", "release", "total")


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    k = (len(ordered) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def measure(database, threads: int = 50) -> dict:
    """{step: {"p50": ms, "p95": ms, "max": ms, "n": count}} plus "errors" and "refused", for `threads` admissions
    started together on `database` (a db.Database). Every limit is set high enough that nothing is refused for being
    full: this measures waiting, not refusing."""
    from personal_agent.shared_state import DbTokenBudget, SharedConcurrency, SharedDailyLedger
    from personal_agent.usage_controls import (Estimate, Price, ProviderLimits, UsageLedger, UsagePolicy,
                                               UsageRefused, UserLimits)

    policy = UsagePolicy(user=UserLimits(daily_requests=50, daily_input_tokens=200_000, daily_output_tokens=50_000,
                                         daily_cost_usd=1.0, max_concurrent=1, max_output_tokens=600),
                         # the shared cap (at most 16 in production) set to `threads`, so every admission runs to
                         # the end and is timed: this measures waiting on the locks, not refusing
                         providers={"groq": ProviderLimits(daily_requests=1_000, daily_tokens=1_000_000,
                                                           max_concurrent=max(threads, 2))},
                         prices={("groq", "qwen/qwen3.8-27b"): Price(1.0, 2.0)}, daily_cost_usd=50.0, user_share=0.25)
    ledger = UsageLedger(database)
    daily = SharedDailyLedger(database, 5_000)
    slots = SharedConcurrency(database, threads)
    window = DbTokenBudget(database, 7_500 * threads, primary_model="groq/qwen/qwen3.8-27b")
    ledger.check_open("warm-up", "groq", policy)  # the tables exist before the clock starts
    daily.remaining()
    times: dict[str, list[float]] = {s: [] for s in STEPS}
    errors: list[str] = []
    refused: list[str] = []
    lock = threading.Lock()
    start = threading.Barrier(threads)
    est = Estimate(800, 200, 0.0012, 0.0)

    def one(i: int) -> None:
        user = f"bench-user-{i}"
        took: dict[str, float] = {}

        def step(name, fn):
            t0 = time.perf_counter()
            out = fn()
            took[name] = (time.perf_counter() - t0) * 1000
            return out

        try:
            start.wait(60)
            t_all = time.perf_counter()
            if not step("app_slot", slots.acquire):
                refused.append("app_slot")
                return
            try:
                step("daily_budget", daily.reserve)
                slot = step("usage_slot", lambda: ledger.acquire(user, "groq", policy))
                try:
                    step("usage_check", lambda: ledger.check_open(user, "groq", policy))
                    ticket = step("usage_admit", lambda: ledger.admit(user, "groq", policy, est))
                    reservation = step("window_reserve", lambda: window.reserve(1_000))
                    step("window_settle", lambda: window.settle(reservation, 950))
                    step("usage_settle", lambda: ledger.settle(ticket, Estimate(780, 170, 0.00112, 0.0)))
                finally:
                    step("release", lambda: ledger.release_slot(slot))
            finally:
                slots.release()
            took["total"] = (time.perf_counter() - t_all) * 1000
            with lock:
                for name, ms in took.items():
                    times[name].append(ms)
        except UsageRefused as exc:
            refused.append(str(exc))
        except Exception as exc:  # reported, never hidden
            errors.append(type(exc).__name__)

    workers = [threading.Thread(target=one, args=(i,)) for i in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(300)
    slots.close()
    out = {name: {"p50": round(percentile(v, 0.50), 1), "p95": round(percentile(v, 0.95), 1),
                  "max": round(max(v), 1) if v else 0.0, "n": len(v)} for name, v in times.items()}
    return {"steps": out, "errors": errors, "refused": refused, "threads": threads,
            "median_total_ms": round(statistics.median(times["total"]), 1) if times["total"] else None}


def main() -> None:
    from pgtest import fresh_schema

    from personal_agent import db

    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    if not os.environ.get("PA_TEST_DATABASE_URL"):
        sys.exit("Set PA_TEST_DATABASE_URL to a local test PostgreSQL database.")
    with fresh_schema() as (url, schema):
        result = measure(db.Database.postgres(url, schema=schema), threads)
    print(f"{threads} admissions started together on a local PostgreSQL (ms):")
    print(f"{'step':<16}{'p50':>8}{'p95':>8}{'max':>8}{'n':>5}")
    for name in STEPS:
        r = result["steps"][name]
        print(f"{name:<16}{r['p50']:>8}{r['p95']:>8}{r['max']:>8}{r['n']:>5}")
    print(f"errors: {len(result['errors'])}  refused: {len(result['refused'])}")


if __name__ == "__main__":
    main()
