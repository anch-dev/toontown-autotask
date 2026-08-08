"""What a live run says about where the reader was looking.

    python -m tools.live_panel_report recordings/<dir> [recordings/<dir> ...]

Reads the run's own ``telemetry.jsonl`` -- nothing is re-detected, so these are
the numbers the run actually drove on -- and answers the three questions a
panel-tracking session is held for.

**Acquisition**, measured two ways because the obvious marker is late.  The
run's own ``current_area`` moves only once the caller has ADOPTED the new zone,
which for an indoor visit is after `indoor_visit` has already identified the
room -- so counting from it cannot see the wait it is supposed to measure.  The
BLIND STREAK can: consecutive ticks delivering no pose, in a state the bot is
trying to drive in.  That is the quantity `indoor_visit.LOCATING` is really
watching -- it parks the toon with the controls off and, if no pose has EVER
been read after ``locate_wiggle_after_s`` (2.0 s, ~60 ticks), starts turning
the toon to shake the F1 bubble loose.  A run whose streaks stay under that
cannot wiggle; a run with 130-tick streaks will, and the panel was never the
thing that was stuck.

**Churn.** How often does the ROI change between consecutive ticks, and how
often does it flip between the calibrated rectangle and a located box?  A
window that changes SHAPE every few ticks is the jumpiness you see in the
dashboard's coordinate crop, and it is not free -- the crop's edges decide
which ink counts as border and what scale the reader measures.

**Blindness**, the same three ratios every coordinate change in this repo has
been judged on (docs/COORDINATE_DETECTOR.md): on DRIVING ticks, how often x or
y was blank while the panel was found, how often the smoother said COORDINATES
LOST with the panel on screen, and what share of ticks rode the dead-reckoning
bridge.

Offline and read-only: it takes no lock.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def rows(directory: Path):
    telemetry = directory / "telemetry.jsonl"
    if not telemetry.is_file():
        return []
    out = []
    with telemetry.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def report(directory: Path, calibrated: tuple | None) -> None:
    ticks = rows(directory)
    if not ticks:
        print(f"{directory.name}: no telemetry")
        return
    tally = Counter()
    acquisitions: list[tuple[str, int | None]] = []
    previous_zone = None
    since_change: int | None = None
    previous_roi = None
    # A tick the bot is TRYING to drive in.  Standing still is what IDLE, DONE
    # and a battle are for, so a blind streak there says nothing.
    driving_states = {"DRIVING", "ACQUIRING", "TRANSITION", "ENTERING TUNNEL"}
    streaks: list[int] = []
    streak = 0

    for tick in ticks:
        coords = tick.get("coords") or {}
        fix = tick.get("fix") or {}
        roi = tuple(coords.get("roi") or ())
        parsed = set(coords.get("parsed") or [])
        found = (coords.get("rows_found") or 0) >= 3
        pose = {"x", "y"} <= parsed
        state = tick.get("mission_state")
        zone = (tick.get("current_area") or {}).get("graph")

        # -- acquisition
        if zone != previous_zone:
            if since_change is not None:
                acquisitions.append((f"{previous_zone}", None))
            previous_zone, since_change = zone, 0
        elif since_change is not None:
            since_change += 1
            if pose:
                acquisitions.append((f"{zone}", since_change))
                since_change = None

        # -- blind streaks
        if state in driving_states:
            if pose:
                if streak:
                    streaks.append(streak)
                streak = 0
            else:
                streak += 1
        elif streak:
            streaks.append(streak)
            streak = 0

        # -- churn
        if previous_roi is not None and roi:
            tally["pairs"] += 1
            if roi != previous_roi:
                tally["roi changed"] += 1
            if calibrated is not None and (
                (previous_roi == calibrated) != (roi == calibrated)
            ):
                tally["calibrated<->located"] += 1
        if roi:
            previous_roi = roi

        # -- blindness, on driving ticks only
        if state == "DRIVING":
            tally["driving"] += 1
            if found and not pose:
                tally["blank x or y with the panel found"] += 1
            if found and fix.get("lost"):
                tally["LOST with the panel on screen"] += 1
            if fix.get("dead_reckoned"):
                tally["on the bridge"] += 1
        if tick.get("loop_ms"):
            tally["loop_ms_total"] += tick["loop_ms"]
            tally["loop_ticks"] += 1

    if streak:
        streaks.append(streak)
    print(f"\n{directory.name}  ({len(ticks)} ticks)")
    if streaks:
        streaks.sort(reverse=True)
        over = sum(1 for s in streaks if s >= 60)
        print(f"  blind streaks while driving: {len(streaks)}, "
              f"longest {streaks[:6]}, median {streaks[len(streaks) // 2]}")
        print(f"      {over} of them reach 60 ticks (~2 s), which is what arms "
              f"indoor_visit's WIGGLE")
    if acquisitions:
        got = [n for _, n in acquisitions if n is not None]
        print(f"  acquisition after a zone change: {len(got)}/{len(acquisitions)} "
              f"zones locked" + (
                  f", median {sorted(got)[len(got) // 2]} ticks, worst {max(got)}"
                  if got else ""))
        for zone, n in acquisitions:
            print(f"      {zone or '?':12s} {'never' if n is None else str(n) + ' ticks'}")
    pairs = max(tally["pairs"], 1)
    print(f"  roi changed on {tally['roi changed']}/{tally['pairs']} tick pairs "
          f"({100 * tally['roi changed'] / pairs:.1f}%), "
          f"calibrated<->located flips {tally['calibrated<->located']} "
          f"({100 * tally['calibrated<->located'] / pairs:.1f}%)")
    driving = max(tally["driving"], 1)
    print(f"  driving ticks {tally['driving']}")
    for key in ("blank x or y with the panel found",
                "LOST with the panel on screen",
                "on the bridge"):
        print(f"      {key:34s} {tally[key]:5d}  {100 * tally[key] / driving:5.1f}%")
    if tally["loop_ticks"]:
        print(f"  loop {tally['loop_ms_total'] / tally['loop_ticks']:.1f} ms/tick mean")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+")
    parser.add_argument(
        "--calibrated",
        default="411,78,537,175",
        help="the calibrated ROI, for the flip count",
    )
    args = parser.parse_args()
    calibrated = tuple(int(v) for v in args.calibrated.split(",")) if args.calibrated else None
    for name in args.recordings:
        report(Path(name), calibrated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
