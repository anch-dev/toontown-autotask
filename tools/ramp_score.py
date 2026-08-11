"""Classify each ramp-repeat traverse from its own z-profile.

    python runs/scratch/ramp_score.py <recording> [<recording> ...]

A traverse is judged on what the PANEL read, not on whether the task acked: a
leg can fail for a cog, a coordinate loss or a server drop and say nothing
about height.  The four verdicts:

* ``climbed``  -- z crossed the 2..8 band and reached the far deck (0 -> 10 or
  10 -> 0) at least once.
* ``ramp-stall`` -- the toon sat in the transition band (2 <= z <= 8) for
  STALL_S with under 3 units of travel: it is ON the ramp and not getting up.
* ``maze``     -- stalled at deck level inside the hedge box, which run 8
  pinned at (68.7, 95.2) with the region claiming 16.39 units of clearance.
* ``other``    -- everything else, named by where it stopped.
"""
import json
import os
import sys

BAND = (2.0, 8.0)
DECK_HI = 8.0
DECK_LO = 2.0
MAZE_BOX = (-80.0, 80.0, 60.0, 150.0)
STALL_S = 12.0
STALL_UNITS = 3.0


def rows(rec):
    path = os.path.join("recordings", rec, "telemetry.jsonl")
    out = []
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("graph_name") != "daisygardens":
            continue
        pos = r.get("position")
        fix = r.get("fix") or {}
        raw = (fix.get("raw") or {}) if isinstance(fix, dict) else {}
        z = raw.get("z")
        if pos is None or z is None:
            continue
        out.append((r["t_ms"] / 1000.0, pos[0], pos[1], z, r.get("mission_state")))
    return out


def classify(rec):
    rs = rows(rec)
    if not rs:
        return "no-dg-ticks", {}
    zs = [r[3] for r in rs]
    lo = sum(1 for z in zs if z < DECK_LO)
    hi = sum(1 for z in zs if z > DECK_HI)
    band = sum(1 for z in zs if DECK_LO <= z <= DECK_HI)
    # a crossing: some window where z goes from one deck to the other
    crossed = 0
    state = "hi" if zs[0] > DECK_HI else ("lo" if zs[0] < DECK_LO else None)
    for z in zs:
        cur = "hi" if z > DECK_HI else ("lo" if z < DECK_LO else None)
        if cur and state and cur != state:
            crossed += 1
            state = cur
        elif cur:
            state = cur
    # longest stall, and where
    worst = (0.0, None)
    i = 0
    while i < len(rs):
        j = i
        while (j + 1 < len(rs)
               and abs(rs[j + 1][1] - rs[i][1]) + abs(rs[j + 1][2] - rs[i][2])
               < STALL_UNITS):
            j += 1
        dur = rs[j][0] - rs[i][0]
        if dur > worst[0]:
            worst = (dur, rs[i])
        i = j + 1
    stats = {"ticks": len(rs), "lo": lo, "band": band, "hi": hi,
             "crossings": crossed,
             "longest_stall_s": round(worst[0], 1),
             "stall_at": None if worst[1] is None else
             (round(worst[1][1], 1), round(worst[1][2], 1),
              round(worst[1][3], 2), worst[1][4])}
    if worst[0] >= STALL_S and worst[1] is not None:
        x, y, z = worst[1][1], worst[1][2], worst[1][3]
        if DECK_LO <= z <= DECK_HI:
            return "ramp-stall", stats
        if (MAZE_BOX[0] <= x <= MAZE_BOX[1]
                and MAZE_BOX[2] <= y <= MAZE_BOX[3]):
            return "maze", stats
    if crossed:
        return "climbed", stats
    return "other", stats


def main():
    for rec in sys.argv[1:]:
        verdict, stats = classify(rec)
        print("%-28s %-11s %s" % (rec, verdict, stats))


if __name__ == "__main__":
    main()
