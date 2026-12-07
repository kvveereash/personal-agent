"""W8d: a person's chat run, shared by every API worker through the database (pa_chat_runs;
docs/w8-shared-infrastructure-plan.md §3.7, decision D4).

The reply itself is still written by one worker's own engine (W4: a ChatWorker running the hosted DemoChatSession),
and its SSE stream still reads that worker's memory. What other workers need goes into one row per person:

- who is answering (holder = shared_state.WORKER_ID) under a lease the answering worker renews; a worker that dies
  stops renewing, and the run shows as interrupted once the lease lapses;
- one message at a time per person, across workers: claim() takes the row only when no live run holds it (one
  INSERT ... ON CONFLICT DO UPDATE ... WHERE ... RETURNING: the row lock decides);
- its stage and the reply so far (already in the hosted app's words, secrets removed), the question it asks, and the
  answer given on any worker, which the answering worker picks up;
- the finished reply, for a client that disconnected and asks another worker.

The text is the person's own and kept briefly: the next run clears it, rows older than STALE_S lose it, deleting the
chat history clears it, and deleting the account deletes the row. Any database error refuses (fail closed)."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass

from personal_agent.shared_state import WORKER_ID, database_now, ensure_schema, transaction

LIVE = ("running", "asking")


class RunsUnavailable(Exception):
    """The chat-run row couldn't be read or written."""


@dataclass(frozen=True)
class RunView:
    run_id: str
    chat_id: str | None
    holder: str
    live: bool  # a worker is answering now (its lease is current)
    interrupted: bool  # the run's worker stopped before it finished
    stage: str | None
    partial: str | None
    question: str | None
    reply: dict | None


class ChatRuns:
    LEASE_S = 60.0
    STALE_S = 3600.0  # a finished run's text is kept this long for a client that disconnected

    def __init__(self, database, holder: str = WORKER_ID, clock: Callable[[], float] | None = None):
        self.database, self.holder, self._clock = database, holder, clock

    def _now(self, conn) -> float:
        return self._clock() if self._clock else database_now(conn)

    def _tx(self):
        return transaction(self.database)

    @staticmethod
    def _clear_stale(conn, now: float, stale_s: float) -> None:
        conn.execute("UPDATE pa_chat_runs SET partial = NULL, question = NULL, reply = NULL "
                     "WHERE updated_at < ? AND status NOT IN ('running', 'asking')", (now - stale_s,))

    # --- the answering worker ---

    def claim(self, tenant_id: str, run_id: str, chat_id: str | None) -> bool:
        """Take the person's row for a new run; False while another run (on any worker) is live."""
        try:
            with self._tx() as conn:
                now = self._now(conn)
                self._clear_stale(conn, now, self.STALE_S)
                row = conn.execute(
                    "INSERT INTO pa_chat_runs (tenant_id, run_id, chat_id, holder, lease_expires_at, status, stage, "
                    "partial, question, answer, reply, updated_at) VALUES (?, ?, ?, ?, ?, 'running', NULL, NULL, NULL, "
                    "NULL, NULL, ?) ON CONFLICT (tenant_id) DO UPDATE SET run_id = excluded.run_id, "
                    "chat_id = excluded.chat_id, holder = excluded.holder, "
                    "lease_expires_at = excluded.lease_expires_at, status = 'running', stage = NULL, partial = NULL, "
                    "question = NULL, answer = NULL, reply = NULL, updated_at = excluded.updated_at "
                    "WHERE pa_chat_runs.status NOT IN ('running', 'asking') OR pa_chat_runs.lease_expires_at < ? "
                    "RETURNING run_id",
                    (tenant_id, run_id, chat_id, self.holder, now + self.LEASE_S, now, now)).fetchone()
                return row is not None and row[0] == run_id
        except Exception as exc:
            raise RunsUnavailable(type(exc).__name__) from exc

    def publish(self, tenant_id: str, run_id: str, *, stage: str | None, partial: str | None,
                question: str | None) -> bool:
        """The run's progress (and its lease renewed); False when this run no longer holds the row, or has finished. A
        write decided before the run finished (the publisher and the stream run side by side) can arrive after it: it
        must change nothing, or the person's next message would be refused as busy and a deleted reply written back."""
        with self._tx() as conn:
            now = self._now(conn)
            cur = conn.execute(
                "UPDATE pa_chat_runs SET stage = ?, partial = ?, question = ?, status = ?, lease_expires_at = ?, "
                "updated_at = ? WHERE tenant_id = ? AND run_id = ? AND holder = ? AND status IN ('running', 'asking')",
                (stage, partial, question, "asking" if question else "running", now + self.LEASE_S, now, tenant_id,
                 run_id, self.holder))
            return cur.rowcount == 1

    def take_answer(self, tenant_id: str, run_id: str) -> bool | None:
        """An answer given on any worker to this run's question (and cleared), or None."""
        with self._tx() as conn:
            row = conn.execute("SELECT answer FROM pa_chat_runs WHERE tenant_id = ? AND run_id = ? AND holder = ? "
                               "AND answer IS NOT NULL", (tenant_id, run_id, self.holder)).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE pa_chat_runs SET answer = NULL, question = NULL WHERE tenant_id = ? AND run_id = ?",
                         (tenant_id, run_id))
            return bool(row[0])

    def finish(self, tenant_id: str, run_id: str, reply: dict | None, status: str = "done") -> None:
        """The run ended. Only once: a run already finished (by the stream or the publisher, whichever came first)
        is never written again, so a reply cleared since (the person deleted their chat history) stays cleared."""
        with self._tx() as conn:
            now = self._now(conn)
            conn.execute("UPDATE pa_chat_runs SET status = ?, reply = ?, partial = NULL, question = NULL, "
                         "answer = NULL, stage = NULL, lease_expires_at = ?, updated_at = ? "
                         "WHERE tenant_id = ? AND run_id = ? AND holder = ? AND status IN ('running', 'asking')",
                         (status, json.dumps(reply) if reply is not None else None, now, now, tenant_id, run_id,
                          self.holder))

    # --- any worker ---

    def read(self, tenant_id: str) -> RunView | None:
        try:
            ensure_schema(self.database)
            with closing(self.database.connect()) as conn:
                now = self._now(conn)
                row = conn.execute("SELECT run_id, chat_id, holder, lease_expires_at, status, stage, partial, "
                                   "question, reply, updated_at FROM pa_chat_runs WHERE tenant_id = ?",
                                   (tenant_id,)).fetchone()
        except Exception as exc:
            raise RunsUnavailable(type(exc).__name__) from exc
        if row is None:
            return None
        live = row["status"] in LIVE and row["lease_expires_at"] >= now
        interrupted = row["status"] == "interrupted" or (row["status"] in LIVE and not live)
        fresh = now - row["updated_at"] < self.STALE_S
        reply = json.loads(row["reply"]) if row["reply"] and row["status"] == "done" and fresh else None
        return RunView(row["run_id"], row["chat_id"], row["holder"], live, interrupted,
                       row["stage"] if live else None, row["partial"] if live else None,
                       row["question"] if live else None, reply)

    def answer(self, tenant_id: str, yes: bool) -> bool:
        """The person's answer to the question a run on any worker is asking; False when none is."""
        try:
            with self._tx() as conn:
                now = self._now(conn)
                cur = conn.execute("UPDATE pa_chat_runs SET answer = ? WHERE tenant_id = ? AND status = 'asking' AND "
                                   "question IS NOT NULL AND lease_expires_at >= ?", (1 if yes else 0, tenant_id, now))
                return cur.rowcount == 1
        except Exception as exc:
            raise RunsUnavailable(type(exc).__name__) from exc

    def live(self, tenant_id: str) -> bool:
        view = self.read(tenant_id)
        return view is not None and view.live

    def forget(self, tenant_id: str) -> None:
        """Deleting the chat history: the finished reply kept here goes too."""
        with self._tx() as conn:
            conn.execute("UPDATE pa_chat_runs SET reply = NULL, partial = NULL WHERE tenant_id = ? AND status NOT IN "
                         "('running', 'asking')", (tenant_id,))

    def delete(self, tenant_id: str) -> None:
        """Deleting the account: the person's row goes."""
        with self._tx() as conn:
            conn.execute("DELETE FROM pa_chat_runs WHERE tenant_id = ?", (tenant_id,))
