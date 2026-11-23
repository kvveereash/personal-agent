"""W8a: what one separate worker process does in the multi-process tests (test_w8a_shared_state.py). Spawned, not
forked, so each process has nothing of the parent's memory: only the database is shared, as between real workers.
Synthetic counters only; no network beyond the local test database."""

from __future__ import annotations


def _database(spec: dict):
    from personal_agent import db

    if spec["kind"] == "postgres":
        return db.Database.postgres(spec["url"], schema=spec["schema"])
    from pathlib import Path
    return db.Database.sqlite(Path(spec["path"]))


def reserve_messages(spec: dict, budget: int, attempts: int, start) -> int:
    """Tries `attempts` daily-budget reservations; returns how many were accepted."""
    from personal_agent.shared_state import SharedDailyLedger

    ledger = SharedDailyLedger(_database(spec), budget)
    start.wait(30)
    return sum(1 for _ in range(attempts) if ledger.reserve())


def reserve_tokens(spec: dict, limit: int, size: int, attempts: int, start) -> int:
    """Tries `attempts` token-window reservations of `size`; returns how many were accepted."""
    from personal_agent.budget import BudgetExhausted
    from personal_agent.shared_state import DbTokenBudget

    window = DbTokenBudget(_database(spec), limit, primary_model="groq/test-model")
    start.wait(30)
    accepted = 0
    for _ in range(attempts):
        try:
            window.reserve(size)
            accepted += 1
        except BudgetExhausted:
            pass
    return accepted


def hold_slots(spec: dict, limit: int, attempts: int, start, release) -> int:
    """Takes as many app-wide slots as it can (out of `attempts`) and holds them until `release` is set."""
    import threading

    from personal_agent.shared_state import SharedConcurrency

    slots = SharedConcurrency(_database(spec), limit)
    start.wait(30)
    held = []

    def one():
        if slots.acquire():
            held.append(1)
            release.wait(60)
            slots.release()

    threads = [threading.Thread(target=one) for _ in range(attempts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(90)
    return len(held)
