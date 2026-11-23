"""The demo's usage limits: per session, at the same time, and per day. They refuse rather than guess: a daily
budget that cannot be read or written stops all requests (fail closed).

Durability: the daily budget is a JSON file guarded by a file lock on the server's disk. It holds across visitors
and page reloads in one running app, and across processes on the same disk. It is NOT durable across a reboot,
redeploy or sleep on a host whose disk is not kept, and it is NOT shared between several instances: on Streamlit
Community Cloud neither is documented, so treat it as a staging limit, not abuse control. The concurrency limit
is held in memory and covers one process only.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock


class LimitUnavailable(Exception):
    """A limit could not be checked; the request is refused."""


class DailyLedger:
    """User messages per UTC day for this server. reserve() counts one message, or refuses."""

    def __init__(self, path: Path, budget: int, now=lambda: datetime.now(timezone.utc)):
        self.path, self.budget, self._now = Path(path), budget, now
        self._lock = FileLock(str(self.path) + ".lock", timeout=5)

    def _day(self) -> str:
        return self._now().strftime("%Y-%m-%d")

    def _read(self) -> dict:
        if not self.path.exists():
            return {"day": self._day(), "count": 0}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("day"), str) or not isinstance(data.get("count"), int):
            raise ValueError("unexpected ledger contents")
        return data

    def reserve(self) -> bool:
        """Count one message if today's budget allows it. Raises LimitUnavailable if the ledger cannot be used."""
        try:
            with self._lock:
                data = self._read()
                if data["day"] != self._day():
                    data = {"day": self._day(), "count": 0}
                if data["count"] >= self.budget:
                    return False
                data["count"] += 1
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                os.replace(tmp, self.path)
                return True
        except Exception as exc:  # unreadable, corrupt, locked too long, disk full: refuse
            raise LimitUnavailable(type(exc).__name__) from exc

    def remaining(self) -> int | None:
        """Messages left today, or None if the ledger cannot be read."""
        try:
            with self._lock:
                data = self._read()
            return self.budget - (data["count"] if data["day"] == self._day() else 0)
        except Exception:
            return None


class Concurrency:
    """Requests answered at the same time across all sessions of this process. Never waits: a full app says so."""

    def __init__(self, limit: int):
        self._semaphore = threading.BoundedSemaphore(limit)

    def acquire(self) -> bool:
        return self._semaphore.acquire(blocking=False)

    def release(self) -> None:
        self._semaphore.release()


@dataclass
class SessionQuota:
    """Messages one browser session may send; a reset of the demo data keeps the count."""
    limit: int
    used: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def take(self) -> bool:
        with self.lock:
            if self.used >= self.limit:
                return False
            self.used += 1
            return True

    @property
    def left(self) -> int:
        return max(0, self.limit - self.used)


@dataclass
class UnlimitedQuota:
    """W8d (decision D1): no per-session message count. With the limits shared through the database, each signed-in
    person's own G3.4 daily limits (requests, tokens, cost) take its place; `limit` is None so nothing shows a count."""
    limit: None = None
    used: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def take(self) -> bool:
        with self.lock:
            self.used += 1
            return True

    @property
    def left(self) -> int:
        return 1_000_000_000  # never the reason a message is refused
