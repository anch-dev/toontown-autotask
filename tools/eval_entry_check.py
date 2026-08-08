"""Score the entry check against every zone crossing in ``recordings/``.

    python -m tools.eval_entry_check [-v] [--margin 6] [--max-gap 20]

WHAT THE GROUND TRUTH IS.  A leg is described "``<zone> -> <target>``", and for
a drive-through leg that target is a building or a tunnel destination -- i.e.
the run wrote down what it was aiming at on every tick.  So for each moment the
runner left a zone (DRIVING/ENTERING TUNNEL -> TRANSITION/DONE) we take the
last pose the F1 panel READ in the old zone, look the leg's target up in that
zone's extracted door+tunnel table, and run
:func:`ttbot.mission.entry_check.classify_crossing`.

Everything should come out EXPECTED except the crossings that really were
mistakes, and the run prints each WRONG so a human can check it against the
frames.  As of 2026-08-08, over 354 crossings with an identifiable target:

    expected 339    unknown 10    wrong 5

and all five WRONG are real -- the Pet Shop on the way to the Loopy Lane
tunnel, an unnamed Loopy Lane door twice instead of Seltzer Bottles and Cans,
Toon HQ instead of Cast Iron Kites, and the Gag Shop on the way to a tunnel.
The ten UNKNOWN are poses too stale to name a crossing from (up to 20 s of
unreadable panel), where the check abstains and the runner behaves exactly as
it did before it existed.

This is a MEASUREMENT, not a test: the answers move when ``data/world`` is
re-extracted or a recording is added.  ``tests/test_entry_check.py`` pins the
individual cases that matter.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from ttbot.mission import entry_check
from ttbot.paths import REPO_ROOT
from ttbot.tasks import task_resolver

RECORDINGS = REPO_ROOT / "recordings"
LEG = re.compile(r"^(?P<zone>\S+) -> (?P<target>.+?)(?: \(drive through\))?$")


def target_identity(zone: str, name: str) -> str | None:
    """The identity of the entrance a leg description names, if it is one."""
    low = (name or "").strip().lower()
    for entrance in task_resolver.world_entrances(zone):
        if entrance.identity == low:
            return entrance.identity
        if (entrance.name or "").strip().lower() == low:
            return entrance.identity
        if (entrance.dest_key or "").strip().lower() == low:
            return entrance.identity
    return None


def target_point(zone: str, identity: str) -> tuple[float, float] | None:
    for entrance in task_resolver.world_entrances(zone):
        if entrance.identity == identity:
            return entrance.point
    return None


def crossings(recording: Path):
    """Every ``(t, from, to, zone, pose, leg, staleness)`` the run left a zone."""
    out = []
    last = None
    previous = None
    for line in (recording / "telemetry.jsonl").open(encoding="utf-8"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        now = row["t_ms"] / 1000.0
        fix = row.get("fix") or {}
        if (fix.get("ready") and not fix.get("dead_reckoned")
                and row.get("position")):
            last = (row.get("graph_name"), tuple(row["position"][:2]),
                    row.get("leg"), now)
        state = row.get("mission_state")
        if (previous in ("DRIVING", "ENTERING TUNNEL")
                and state in ("TRANSITION", "DONE") and last is not None):
            zone, pose, leg, seen = last
            out.append((now, previous, state, zone, pose, leg, now - seen))
        previous = state
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="print the abstentions too")
    parser.add_argument("--margin", type=float, default=entry_check.MARGIN)
    parser.add_argument("--max-gap", type=float, default=entry_check.MAX_GAP)
    args = parser.parse_args(argv)

    if not RECORDINGS.is_dir():
        print(f"no {RECORDINGS} on this machine")
        return 1
    tally: Counter[str] = Counter()
    for recording in sorted(RECORDINGS.iterdir()):
        if not (recording / "telemetry.jsonl").exists():
            continue
        for now, was, is_, zone, pose, leg, stale in crossings(recording):
            match = LEG.match(leg or "")
            if not match or match.group("zone") != zone:
                tally["leg not parsed"] += 1
                continue
            identity = target_identity(zone, match.group("target"))
            if identity is None:
                tally["target not an entrance"] += 1
                continue
            table = task_resolver.world_entrances(zone)
            crossing = entry_check.classify_crossing(
                pose, table, target_point=target_point(zone, identity),
                margin=args.margin, max_gap=args.max_gap,
            )
            tally[crossing.verdict] += 1
            if crossing.verdict == entry_check.WRONG or (
                    args.verbose and crossing.verdict == entry_check.UNKNOWN):
                gap = (math.dist(pose, crossing.entrance.point)
                       if crossing.entrance else float("nan"))
                print(f"{crossing.verdict.upper():8} {recording.name} {now:.1f} "
                      f"{was}->{is_} {zone} "
                      f"pose=({pose[0]:.1f}, {pose[1]:.1f}) leg={leg!r} "
                      f"crossed={crossing.entrance} gap={gap:.1f} "
                      f"stale={stale:.2f}s")
    print()
    for verdict, count in tally.most_common():
        print(f"{verdict:24} {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
