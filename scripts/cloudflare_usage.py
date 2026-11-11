"""Read-only Cloudflare Workers AI usage check (G2.14 gate; accounting in personal_agent/cloudflare_ledger.py).
Sends no inference request and costs nothing.

    python scripts/cloudflare_usage.py                    # today's (UTC) conservative usage against the ceiling
    python scripts/cloudflare_usage.py --next 3000        # ... and whether a batch of about 3,000 neurons fits
    python scripts/cloudflare_usage.py --release RUN_ID   # release a reservation a crashed run left open (explicit)

Today's usage is, per UTC hour and model, the larger of the local ledger (every request our scripts made) and the
highest Cloudflare analytics reading ever seen; open reservations are added. Analytics come from
CLOUDFLARE_ANALYTICS_TOKEN (read-only: "Account Analytics: Read"), else CLOUDFLARE_API_TOKEN. No value is printed.
Exit codes: 0 fits under the ceiling; 1 would pass it; 2 bad option; 3 usage can't be established (stop).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from personal_agent import cloudflare_ledger as cfl  # noqa: E402


def main(argv: list[str] | None = None, *, fetch=None, ledger: cfl.Ledger | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Workers AI usage check; sends no inference request.")
    parser.add_argument("--next", type=float, default=0.0, metavar="NEURONS", help="estimate for the next batch")
    parser.add_argument("--ceiling", type=int, default=cfl.SAFETY_CEILING,
                        help=f"daily ceiling (default {cfl.SAFETY_CEILING}; at most {cfl.FREE_NEURONS_PER_DAY})")
    parser.add_argument("--release", metavar="RUN_ID", help="release this open reservation (a crashed run's)")
    args = parser.parse_args(argv)
    if not 0 < args.ceiling <= cfl.FREE_NEURONS_PER_DAY:
        parser.error(f"--ceiling must be 1-{cfl.FREE_NEURONS_PER_DAY}: never above the free allocation")
    if args.next < 0:
        parser.error("--next must not be negative")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    ledger = ledger or cfl.Ledger(cfl.default_path())
    if args.release:
        try:
            state = cfl.account(ledger.entries(), ledger.clock().date())
        except cfl.UsageUnavailable as exc:
            print(json.dumps({"status": "cannot_check", "reason": str(exc)}, indent=2))
            return 3
        if args.release not in state["open_reservations"]:
            print(json.dumps({"status": "not released", "reason": f"no open reservation {args.release!r}",
                              "open_reservations": state["open_reservations"]}, indent=2))
            return 2
        ledger.append({"kind": "release", "run_id": args.release, "manual": True})
    report = cfl.gate(ledger, fetch or (lambda day: cfl.fetch_analytics(os.environ, day)), args.next,
                      ceiling=args.ceiling)
    code = report.pop("exit")
    print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
