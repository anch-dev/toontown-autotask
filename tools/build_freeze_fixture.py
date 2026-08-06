"""Harvest frozen-world episodes out of ``recordings/`` into a test fixture.

Client lag cannot be reproduced on demand, so the only honest test for
:mod:`ttbot.recovery.world_freeze` is a replay of the real thing.  The
recordings hold it -- and they are local-only and enormous, so this pulls the
episodes out into something small enough to commit and re-runs on demand:

    python -m tools.build_freeze_fixture            # -> tests/test_fixtures/
    python -m tools.build_freeze_fixture --report   # just print the census

An episode is a maximal run of bit-identical ``(x, y, heading,
mission_state)``, which is exactly the quantity the watch anchors on.  A run
that reaches the END of its recording having held for
``--fatal-seconds`` is a POSITIVE -- nothing inside the process ever got out of
it, which is what "the bot died here" looks like on disk.  Everything else
that held long enough to be interesting is a NEGATIVE: it cleared on its own,
so firing on it would have restarted a client that was fine.

Two things keep the fixture small without softening the test.  It is RUN-LENGTH
ENCODED -- a three-minute stretch of one pose is one row, and the test expands
it back at 1 Hz, which changes nothing the rule reads (it only ever compares a
sample with the anchor and subtracts timestamps).  And ticks with no pose are
encoded as runs too, nulls and all, because "the panel went unreadable for six
seconds in the middle of a freeze" is a case the rule has an opinion about and
the fixture must be able to state it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttbot.paths import REPO_ROOT              # noqa: E402
from ttbot.recovery.world_freeze import PARKED_STATES   # noqa: E402

RECORDINGS = REPO_ROOT / "recordings"
FIXTURE = REPO_ROOT / "tests" / "test_fixtures" / "freeze_episodes.json"

# A run is worth keeping as a negative only if it is long enough to be a near
# miss; the thousands of two-second ones prove nothing.
KEEP_SECONDS = 30.0
# Held this long AND still holding when the recording stopped: nothing got out.
FATAL_SECONDS = 120.0
# Context either side, so the fixture exercises entering and leaving a freeze.
PAD_SECONDS = 30.0
# No episode needs to be longer than this to settle the question, and the worst
# one on disk is 3.98 HOURS.
MAX_WINDOW_SECONDS = 420.0
# The longest negatives PER STATE, not overall: sorted flat, the list is all
# IDLE and DONE (a parked bot holds one pose for ten minutes and that is fine),
# and the episodes that actually stress the threshold -- a slow but healthy
# RESET at 111.5 s, a 35 s DRIVING hitch -- would never make the cut.
PER_STATE_NEGATIVES = 6
MAX_NEGATIVES = 45
# A moving toon makes one RLE run per TICK, so the padding either side of an
# episode is ~900 rows of "it was driving" -- 1.9 MB of fixture for a fact that
# ten rows state.  Long runs are kept verbatim; only BURSTS of short ones are
# thinned, and the first and last of every burst are always kept, so a blip of
# movement that clears a freeze can never be thinned away into a freeze.
LONG_RUN_SECONDS = 1.0
THIN_EVERY_SECONDS = 2.0
BURST_KEEP_WHOLE = 4


def _rows(path: Path):
    """(t_seconds, x, y, heading, state) for every telemetry tick."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            t = record.get("t_ms")
            if t is None:
                continue
            position = record.get("position")
            heading = record.get("heading")
            if position is None or heading is None:
                yield float(t) / 1000.0, None, None, None, \
                    record.get("mission_state")
            else:
                yield (float(t) / 1000.0, float(position[0]),
                       float(position[1]), float(heading),
                       record.get("mission_state"))


def encode(rows) -> list[list]:
    """Run-length encode ``(x, y, heading, state)``: [t0, t1, n, x, y, h, s]."""
    out: list[list] = []
    for t, x, y, heading, state in rows:
        key = (x, y, heading, state)
        if out and tuple(out[-1][3:7]) == key:
            out[-1][1] = t
            out[-1][2] += 1
        else:
            out.append([t, t, 1, x, y, heading, state])
    return out


def thin(runs: list[list]) -> list[list]:
    """Drop rows out of long bursts of tick-length runs.  See BURST_KEEP_WHOLE."""
    out: list[list] = []
    burst: list[list] = []

    def _flush() -> None:
        if len(burst) <= BURST_KEEP_WHOLE:
            out.extend(burst)
        else:
            kept = [burst[0]]
            for row in burst[1:-1]:
                if row[0] - kept[-1][0] >= THIN_EVERY_SECONDS:
                    kept.append(row)
            kept.append(burst[-1])
            out.extend(kept)
        burst.clear()

    for row in runs:
        if row[1] - row[0] >= LONG_RUN_SECONDS:
            _flush()
            out.append(row)
        else:
            burst.append(row)
    _flush()
    return out


def episodes(directory: Path):
    """Every keepable constant-pose episode in one recording."""
    runs = encode(_rows(directory / "telemetry.jsonl"))
    if not runs:
        return []
    end_of_run = runs[-1][1]
    found = []
    for index, (t0, t1, n, x, y, heading, state) in enumerate(runs):
        duration = t1 - t0
        if x is None or duration < KEEP_SECONDS:
            continue
        tail = index == len(runs) - 1
        # A recording that ENDS on a parked bot is a run the user stopped, or
        # a stand-down -- not a frozen world.  Only a state the bot was trying
        # to move in can carry a positive.
        fatal = (tail and duration >= FATAL_SECONDS
                 and state not in PARKED_STATES)
        window_start = t0 - PAD_SECONDS
        window_end = min(t1 + PAD_SECONDS, t0 + MAX_WINDOW_SECONDS)
        window = thin([
            [round(max(r[0], window_start) - window_start, 3),
             round(min(r[1], window_end) - window_start, 3),
             r[2], r[3], r[4], r[5], r[6]]
            for r in runs
            if r[1] >= window_start and r[0] <= window_end
        ])
        found.append({
            "recording": directory.name,
            "at": round(t0, 1),
            "state": state,
            "pose": [x, y, heading],
            "seconds": round(duration, 1),
            "ticks": n,
            "reached_end_of_recording": tail,
            "recording_seconds": round(end_of_run, 1),
            "label": "fatal" if fatal else "recovered",
            "runs": window,
        })
    return found


def _stratify(negatives: list[dict], limit: int) -> list[dict]:
    """The longest few per state, round-robin until ``limit`` is reached."""
    by_state: dict[str, list[dict]] = {}
    for episode in negatives:
        by_state.setdefault(episode["state"], []).append(episode)
    for rows in by_state.values():
        rows.sort(key=lambda e: -e["seconds"])
    kept: list[dict] = []
    for rank in range(PER_STATE_NEGATIVES):
        for state in sorted(by_state):
            if len(kept) >= limit:
                break
            if rank < len(by_state[state]):
                kept.append(by_state[state][rank])
    kept.sort(key=lambda e: -e["seconds"])
    return kept


def build(limit_negatives: int = MAX_NEGATIVES) -> dict:
    if not RECORDINGS.is_dir():
        raise SystemExit(f"no recordings at {RECORDINGS}")
    directories = sorted(
        d for d in RECORDINGS.iterdir()
        if d.is_dir() and (d / "telemetry.jsonl").exists()
    )
    positives, negatives = [], []
    for directory in directories:
        for episode in episodes(directory):
            (positives if episode["label"] == "fatal"
             else negatives).append(episode)
    positives.sort(key=lambda e: -e["seconds"])
    kept = _stratify(negatives, limit_negatives)
    return {
        "_comment": (
            "Built by tools/build_freeze_fixture.py from recordings/ "
            "(local-only). 'fatal' episodes never recovered -- the watch MUST "
            "fire on every one; 'recovered' ones cleared on their own -- it "
            "must fire on none. Runs are RLE: [t0, t1, ticks, x, y, heading, "
            "state], t relative to the window start, nulls where the tick "
            "carried no pose."
        ),
        "recordings_scanned": len(directories),
        "keep_seconds": KEEP_SECONDS,
        "fatal_seconds": FATAL_SECONDS,
        "negatives_found": len(negatives),
        "negatives_kept": len(kept),
        "episodes": positives + kept,
    }


def report(fixture: dict) -> None:
    episodes_ = fixture["episodes"]
    print(f"scanned {fixture['recordings_scanned']} recordings; "
          f"{len(episodes_)} episodes kept "
          f"({fixture['negatives_kept']} of {fixture['negatives_found']} "
          "negatives)")
    for label in ("fatal", "recovered"):
        rows = [e for e in episodes_ if e["label"] == label]
        if not rows:
            continue
        print(f"\n{label.upper()} ({len(rows)}):")
        for e in rows[:20]:
            print(f"  {e['seconds']:9.1f}s  {e['state']:22s} "
                  f"{e['recording']:24s} @{e['at']}  "
                  f"({e['pose'][0]:.3f}, {e['pose'][1]:.3f})")
        if len(rows) > 20:
            print(f"  ... and {len(rows) - 20} more")
    worst_negative = max((e["seconds"] for e in episodes_
                          if e["label"] == "recovered"), default=0.0)
    best_positive = min((e["seconds"] for e in episodes_
                         if e["label"] == "fatal"), default=0.0)
    print(f"\nlongest episode that RECOVERED: {worst_negative:.1f}s")
    print(f"shortest episode that did NOT:   {best_positive:.1f}s")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", action="store_true",
                        help="print the census without writing the fixture")
    parser.add_argument("--negatives", type=int, default=MAX_NEGATIVES,
                        help="how many self-clearing episodes to keep")
    args = parser.parse_args(argv)
    fixture = build(args.negatives)
    report(fixture)
    if args.report:
        return 0
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(fixture, indent=1), encoding="utf-8")
    print(f"\nwrote {FIXTURE} ({FIXTURE.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
