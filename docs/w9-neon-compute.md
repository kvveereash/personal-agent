# W9: the task sweeper and Neon's compute (analysis, 2026-11-26)

**Nothing about the sweep was changed.** This records what it costs and the ways to lower that, for a decision.

## What runs while the app is idle (measured)
Two server processes on a local PostgreSQL that logs every statement, with the real 60 s sweep and 60 s lease: one person
signed in, chatted and ran a task, then nothing happened for 450 s.

- **42 statements in 7 groups, one group every 60 s.** Per process each time: the pool's connection check (an empty
  query), `SELECT EXTRACT(EPOCH FROM clock_timestamp())`, and the search for running tasks without a live lease.
- **The longest quiet stretch was 60 s.** No other periodic query was seen.
- Connections: each process keeps one (pool minimum 1); the extra ones closed after 120 s idle; none were opened.
- Not database load: Fly's `/healthz` check (no query), and an open browser tab (it polls only while a reply or a task
  is running).

**So yes: it prevents Neon's 5-minute suspend.** A query every 60 s keeps the compute awake for as long as the app's
machine runs. (This is inferred from the measured query pattern and Neon's documented idle rule; it has not been
observed on Neon.)

## Cost basis
Smallest compute, 0.25 CU. Rate **$0.106 per CU-hour** (recorded in `docs/g3-release-readiness.md` §4; confirm on
Neon's page). A month is about 730 hours. A Free plan has a monthly compute allowance per project (we believe about
100 CU-hours: unverified), which an always-awake compute would pass.

## What must not change (W8c)
- One holder per running task: a lease of 60 s, renewed every 15 s, with a fence.
- Only a task whose lease lapsed is recovered, and a write is never repeated: a finished one is recognised, an uncertain
  one waits for the person.
- A restarted process sweeps at once; "execute" on an abandoned task recovers it immediately.

The sweep's timing decides only **when** recovery happens, never whether it is safe: that is the lease and the fence.

## Designs
Recovery time is from the crash. Today: the lease lapses 45–60 s after (it was last renewed up to 15 s before), then the
next sweep, at most 60 s later.

| # | Design | Compute awake per month | CU-h / month | ≈ $ / month | Recovery after a crash | Catches |
|---|---|---|---|---|---|---|
| A | **Today:** every process sweeps every 60 s | all 730 h | 183 | 19 | 45–120 s | the cost |
| B1 | Fixed sweep every 10 min | about half, up to all if the processes drift apart | 91–183 | 10–19 | 45 s – 11 min | changes the recovery interval; little saving |
| B2 | Fixed sweep every 30 min | about a sixth to a third | 30–61 | 3–6 | 45 s – 31 min | changes the recovery interval |
| C | **Idle-aware:** sweep at start; keep the 60 s sweep while any task is running (or the last sweep failed); stop when none; start again when this process starts or resumes a task | only around use (1 h a day plus the 5 min tail ≈ 33 h) | 8 | 1 | 45–120 s, as today | a task run by **another host** on the same database (the local Streamlit app) that dies waits until someone resumes it or the app restarts |
| C+ | C, and one sweep every hour regardless | C plus 5 min an hour | 23 | 2.5 | 45–120 s; another host's task ≤ about 1 h | two rules to test |
| D | Fly stops the idle machine (`auto_stop_machines`) | only around use | 8 | 1 (and a cheaper machine) | not until the next visit | Fly judges idleness by requests, so it can stop a machine in the middle of a task. **Not recommended** |
| E | **No code:** stop the machine between test sessions (`fly machine stop`) | only while it runs: 24 h of testing ≈ 6 CU-h | 6 for 24 h | 0.6 | at the next start | the app is off while stopped |

An addition to C or C+: when a sweep finds live leases, wake just after the earliest lapses (never later than 60 s),
which brings recovery to about 45–61 s at no extra idle cost.

Not useful: `LISTEN/NOTIFY` (a listening connection neither survives nor wakes a suspended compute), and an outside
timer calling a recovery URL (it wakes the compute just the same).

**What C needs to keep the guarantees:** the same recovery code; a second, cheap question in each sweep ("is any task
running?"); stay awake when a sweep fails; tests for a killed process, a killed machine, an unreachable database and a
task of another host.

## Recommendation
- **Preview (the ten checks):** change no code. Stop the machine between sessions and tear the preview down afterwards
  (design E). Put the preview in its **own Neon project**, so its compute can't use up the staging project's allowance.
- **Before a permanent deployment (W10):** design C+ with the lease-aligned wake. It changes when recovery runs only for
  a dead *other* host, and needs approval and its own tests.
