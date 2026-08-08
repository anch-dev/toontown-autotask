"""Where does a toon land when it comes out of a tunnel, and does a 180 aim
it back in?

    python -m tools.eval_tunnel_retreat [-v]

``DoorRecoveryHandler``'s answer to a wrong tunnel out of the hood is to turn
180 from the heading it reads on landing and hold forward until the screen goes
black again (FM-86, second half).  Two of the three things that has to be true
are measurable off ``recordings/`` right now, and neither needs a WRONG
crossing to have been recorded -- a legitimate tunnel crossing lands a toon at
a mouth exactly the same way:

**How far from the mouth does the toon emerge?**  The first pose the F1 panel
READS in the new zone, against that zone's extracted approach for the tunnel
back to the zone the toon just left.  The walk-out has ``walk_timeout_s`` (7 s)
at the measured 20.5 units/s to cover it, twice.

**Does 180 from the landing heading point at the mouth?**  The handler turns
relative to the toon's OWN heading, never toward a bearing it computes -- it
has no coordinate frame it trusts on the far side of a cross-hood tunnel.  So
the question is the angle between ``landing_heading + 180`` and the bearing
from the landing pose to the mouth.  ``turn_tolerance_deg`` is 20, but the
walk that follows only has to clip the mouth, not hit its centre, so read this
as "is the toon roughly facing out of the tunnel when it lands".

**READ THE DISTANCE AS AN IN-HOOD NUMBER, AND DO NOT SIZE THE WALK BUDGET ON
IT.**  Every landing this can measure is a tunnel between two zones the run
has graphs for, because a cross-hood tunnel's ``dest_key`` (``dd_1100``) is a
game zone id that no ``data/world`` file is keyed on -- so the reverse mouth
cannot be looked up and the crossing is skipped.  The first live retreat
(2026-08-08, Punchline Place -> Barnacle Boulevard) walked **43 units in
2.6 s**, seven times the in-hood median below, and a ``retreat_walk_timeout_s``
sized on that median missed the crossing by one tick.  What the median is
still good for is the SHAPE of the landing -- the toon is put down at a mouth
facing away from it -- not its scale.

**What is NOT measurable here at all** is the third thing, and it is the one
that matters most: whether walking back INTO the mouth actually crosses.  It
does -- live 2026-08-08, ``recordings/20260808-183921-flight`` at t=167.9 --
but no recording made before that contains it, because nothing in the bot had
ever tried.

A MEASUREMENT, not a test.  Read-only over ``recordings/`` and ``data/world``;
takes no live lock.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from ttbot.mission import entry_check
from ttbot.navigation.navigation import game_heading_to_math, signed_angle_error
from ttbot.paths import REPO_ROOT
from ttbot.tasks import task_resolver

RECORDINGS = REPO_ROOT / "recordings"

#: How long after the black screen a landing pose may be read and still count
#: as "where the toon emerged".  The toon is standing still through the load,
#: and the runner does not drive again until ACQUIRING has a lock -- but a
#: pose seconds later is one the bot has already walked away from.
LANDING_WINDOW_S = 6.0


def mouth_back_to(zone: str, previous_zone: str):
    """The approach for ``zone``'s tunnel back to ``previous_zone``.

    Matched on ``dest_key`` -- the tunnel's identity is where it GOES, so the
    way back from Loopy Lane to Toontown Central is Loopy Lane's tunnel whose
    dest_key is ``ttc``.  A cross-hood tunnel's key is the game's zone id
    (``dd_1100``), which no graph knows, so this can only ever measure the
    in-hood pairs -- which is the point: the geometry is the game's own tunnel
    prop and there is no reason to think it differs by hood.
    """
    for entrance in task_resolver.world_entrances(zone) or ():
        if entrance.is_tunnel and (entrance.dest_key or "") == previous_zone:
            return entrance
    return None


def landings(recording: Path):
    """``(zone_left, zone_entered, pose, heading, delay)`` per zone crossing.

    A crossing is the runner leaving DRIVING/ENTERING TUNNEL for
    TRANSITION/DONE (``eval_entry_check``'s definition), and the landing is the
    first REAL pose -- never the dead-reckoning bridge, which on a zone change
    is reporting the old zone's frame, which is the whole of FM-86's second
    half.
    """
    out = []
    previous_state = None
    zone_before = None
    pending = None                    # (t_black, zone_left)
    for line in (recording / "telemetry.jsonl").open(encoding="utf-8"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        now = row["t_ms"] / 1000.0
        state = row.get("mission_state")
        zone = row.get("graph_name")
        fix = row.get("fix") or {}
        real = (fix.get("ready") and not fix.get("dead_reckoned")
                and row.get("position") and row.get("heading") is not None)
        if pending is not None:
            began, left = pending
            if now - began > LANDING_WINDOW_S:
                pending = None
            elif real and zone and zone != left:
                out.append((left, zone, tuple(row["position"][:2]),
                            float(row["heading"]), now - began))
                pending = None
        if (previous_state in ("DRIVING", "ENTERING TUNNEL")
                and state in ("TRANSITION", "DONE")):
            pending = (now, zone_before)
        if zone:
            zone_before = zone
        previous_state = state
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    if not RECORDINGS.is_dir():
        print(f"no {RECORDINGS} on this machine")
        return 1
    gaps: list[float] = []
    aims: list[float] = []
    skipped = 0
    for recording in sorted(RECORDINGS.iterdir()):
        if not (recording / "telemetry.jsonl").exists():
            continue
        for left, entered, pose, heading, delay in landings(recording):
            mouth = mouth_back_to(entered, left)
            if mouth is None:
                skipped += 1
                continue
            gap = math.dist(pose, mouth.point)
            bearing = math.degrees(math.atan2(mouth.point[1] - pose[1],
                                              mouth.point[0] - pose[0])) % 360.0
            # The handler turns to (landing heading + 180) and walks. Compare
            # that heading's own direction against the bearing to the mouth,
            # both in math degrees, so the number reads as "how far off the
            # blind 180 leaves the toon".
            after_turn = game_heading_to_math((heading + 180.0) % 360.0)
            aim = abs(signed_angle_error(bearing, after_turn))
            gaps.append(gap)
            aims.append(aim)
            if args.verbose:
                print(f"{recording.name} {left}->{entered} "
                      f"pose=({pose[0]:.1f}, {pose[1]:.1f}) h={heading:.1f} "
                      f"mouth={mouth.point} gap={gap:.1f} aim_err={aim:.0f} "
                      f"landed_after={delay:.1f}s")
    print()
    if not gaps:
        print(f"no measurable tunnel landings (skipped {skipped})")
        return 1

    def quantile(values, q):
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]

    print(f"{len(gaps)} tunnel landings "
          f"({skipped} crossings had no reverse tunnel in the table -- "
          "doors, interiors, and hops to an unextracted zone)")
    print(f"  distance to the mouth   median {statistics.median(gaps):6.1f}  "
          f"p90 {quantile(gaps, 0.9):6.1f}  max {max(gaps):6.1f} units")
    print(f"  a blind 180 misses by   median {statistics.median(aims):6.0f}  "
          f"p90 {quantile(aims, 0.9):6.0f}  max {max(aims):6.0f} deg")
    print(f"  landings facing within 45 deg of the mouth after the 180: "
          f"{sum(1 for a in aims if a <= 45)}/{len(aims)}")
    print()
    print("The walk-out has 7 s at ~20.5 units/s (twice, with a re-aim "
          "between), so read the distance against ~143 units.")
    print("WHAT THIS CANNOT SAY: whether walking back into the mouth "
          "crosses. Nothing on disk has ever tried it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
