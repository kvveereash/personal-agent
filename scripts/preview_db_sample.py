"""W9 runbook check 10: sample the preview database's connections and lock waits while load runs.

    .venv\\Scripts\\python.exe scripts\\preview_db_sample.py C:\\outside\\the\\project\\pa-preview-secrets.toml --seconds 150

Reads PA_DATABASE_URL from that file (the local Streamlit app's secrets file) or from the environment variable of the
same name. Every second: this database's connections by application and state, ungranted advisory locks (the app's own
locks), and sessions waiting on any lock. Prints the highest of each at the end. Reads statistics views only; it never
prints the URL, a query or a row of data."""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time
import tomllib
from pathlib import Path

SAMPLE_SQL = """
SELECT application_name, coalesce(state, 'none') AS state, wait_event_type = 'Lock' AS lock_wait, count(*)
  FROM pg_stat_activity
 WHERE datname = current_database() AND pid <> pg_backend_pid()
 GROUP BY 1, 2, 3
"""
ADVISORY_SQL = "SELECT count(*) FILTER (WHERE NOT granted), count(*) FILTER (WHERE granted) FROM pg_locks " \
               "WHERE locktype = 'advisory'"


def database_url(path: str | None) -> str:
    if path:
        return str(tomllib.loads(Path(path).read_text(encoding="utf-8-sig")).get("PA_DATABASE_URL") or "")
    return os.environ.get("PA_DATABASE_URL", "")


def summarise(samples: list[tuple[list[tuple], tuple]]) -> dict:
    """The highest of each measure over the samples: [(activity rows, (advisory waiting, held)), ...]."""
    top = collections.Counter()
    for rows, (waiting, held) in samples:
        per_app = collections.Counter()
        for app, state, _lock_wait, count in rows:
            per_app[app or "(no name)"] += count
        top["connections"] = max(top["connections"], sum(per_app.values()))
        top["active"] = max(top["active"], sum(c for _, state, _, c in rows if state == "active"))
        top["idle_in_transaction"] = max(top["idle_in_transaction"],
                                         sum(c for _, state, _, c in rows if state.startswith("idle in transaction")))
        top["sessions_waiting_on_a_lock"] = max(top["sessions_waiting_on_a_lock"],
                                                sum(c for _, _, lock_wait, c in rows if lock_wait))
        top["advisory_locks_waiting"] = max(top["advisory_locks_waiting"], waiting)
        top["advisory_locks_held"] = max(top["advisory_locks_held"], held)
        for app, count in per_app.items():
            top[f"connections[{app}]"] = max(top[f"connections[{app}]"], count)
    return dict(top)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("secrets", nargs="?", help="the local app's secrets file, outside the project")
    parser.add_argument("--seconds", type=int, default=150)
    parser.add_argument("--every", type=float, default=1.0)
    args = parser.parse_args(argv)
    url = database_url(args.secrets)
    if not url:
        print("No PA_DATABASE_URL: give the secrets file, or set the variable.")
        return 1
    import psycopg

    samples = []
    try:
        with psycopg.connect(url, autocommit=True, connect_timeout=15, application_name="pa-sampler") as conn:
            end = time.monotonic() + args.seconds
            while time.monotonic() < end:
                started = time.monotonic()
                samples.append((conn.execute(SAMPLE_SQL).fetchall(), conn.execute(ADVISORY_SQL).fetchone()))
                waiting = samples[-1][1][0]
                if waiting:
                    print(f"{time.strftime('%H:%M:%S')} advisory locks waiting: {waiting}", flush=True)
                time.sleep(max(0.0, args.every - (time.monotonic() - started)))
    except Exception as exc:  # the type only: a database error's text can hold the connection's details
        print(f"Could not sample the database: {type(exc).__name__} after {len(samples)} samples")
        return 1
    print(f"samples: {len(samples)}; highest seen:")
    for name, value in sorted(summarise(samples).items()):
        print(f"  {name:42} {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
