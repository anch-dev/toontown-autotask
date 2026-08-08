"""Sweep ``FieldFollowerConfig`` over every drivable pair, PAIRED.

    python -m tools.sweep_field_follower [--zone ttc] [--knob stop_to_turn_angle]

Offline, no game.  Same simulation `evaluate_field_nav` uses
(``navigation.advance_simulation``), same pairs, but it answers a different
question: not *can you drive it* but *how well*.

**Paired is the whole point.** An unpaired total is dominated by which pairs
happened to arrive: a config that fails one long drive looks faster than one
that completes it, and a config that completes one more looks slower. So every
number below is computed over the pairs that the BASELINE and the candidate
both arrived at, and the headline is the median per-pair difference.

Three measures, because "better" is three things here and they trade:

* **ticks** — wall clock. ``advance_simulation`` either moves 2 units or turns
  8 degrees per call and never both (4.0 deg/unit against the measured client's
  91 deg/s over 20.5 units/s, 4.44), so a tick is a tick and stopping to turn
  costs exactly what it costs live.
* **clearance** — the smallest gap to a wall along the whole drive. This is the
  cog-exposure proxy the offline harness can honestly offer: the flow field's
  cost is already clearance-shaped, so its preferred line runs down the middle
  of the road, and a follower that tracks it loosely is a follower that spends
  its time in the shopfronts where the wedges and the doors are. A change that
  cuts clearance is a change that has to be argued for live.
* **arrivals** — the floor. Nothing that loses one is worth any of the above.
* **cog-cell ticks** — ticks spent standing in a **battle cell**. The DNA names
  the 20x20 patches a street battle happens on and ``extract_world`` already
  writes them to ``data/world/<zone>.json``, so "where the cogs are" is real
  world-space data and not a guess. It is the closest thing to a cog rate that
  exists offline: the follower cannot move the route (the field is unchanged),
  so the only way a steering constant can change cog exposure is by changing
  how long the toon spends, and where, and this counts exactly that.

It is a proxy and not the thing. A battle cell is where a fight is HELD, which
is correlated with where cogs walk but is not a cog; the model has no cogs in
it, no avoidance running, and no other toons. A change that raises this number
should be assumed to raise the cog rate; a change that does not raise it still
wants the live check, which is an injected cog hunt scored with
``tools/ab_nav_report.py``.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttbot.navigation.field_follower import FieldFollower, FieldFollowerConfig  # noqa: E402
from ttbot.navigation.field_planner import FieldUnreachable, FlowField  # noqa: E402
from ttbot.navigation.navigation import advance_simulation  # noqa: E402
from ttbot.navigation.world_region import available_zones, load_region  # noqa: E402

MAX_STEPS = 3000
# Deliberately the simulator's own radius, not a leg's: what is being compared
# is the drive, and a tight radius turns the comparison into a test of the
# arrival rule.
ARRIVAL = 8.0
DEFAULT_ZONES = ("ttc", "sillystreet", "loopylane", "punchlineplace")


def battle_cells(region):
    """(x, y, half-width, half-height) for every battle cell in the zone."""
    return [(float(c["x"]), float(c["y"]),
             float(c.get("w", 20.0)) / 2.0, float(c.get("h", 20.0)) / 2.0)
            for c in getattr(region, "battle_cells", ()) or ()]


def in_a_cog_cell(cells, point):
    return any(abs(point[0] - x) <= hw and abs(point[1] - y) <= hh
               for x, y, hw, hh in cells)


def drive(region, field, start, goal, config, cells=()):
    """One simulated drive. Returns None if it never arrived."""
    follower = FieldFollower(region, goal, field=field, config=config)
    position, heading = tuple(start), 0.0
    clearance = float("inf")
    turning = outside = stuck = cog = 0
    for step in range(MAX_STEPS):
        command = follower.update(position, heading)
        if command.arrived:
            return {"ticks": step, "clearance": clearance,
                    "turning": turning, "outside": outside, "cog": cog}
        if not command.forward and (command.left or command.right):
            turning += 1
        nxt, heading = advance_simulation(position, heading, command)
        if math.dist(nxt, position) < 1e-6:
            stuck += 1
            if stuck > 120:
                return None
        else:
            stuck = 0
        position = nxt
        if cells and in_a_cog_cell(cells, position):
            cog += 1
        if region.contains(position):
            clearance = min(clearance, region.boundary_margin(position))
        else:
            outside += 1
    return None


def pairs_for(region):
    goals = [t.approach for t in region.tunnels]
    starts = ([d.approach for d in region.doors]
              + [t.approach for t in region.tunnels])
    for goal in goals:
        try:
            field = FlowField(region, goal)
        except FieldUnreachable:
            continue
        for start in starts:
            if tuple(start) == tuple(goal) or not field.reachable(start):
                continue
            yield field, tuple(start), tuple(goal)


def run(zones, configs, labels):
    """{label: [result-or-None per pair]}, in one fixed pair order."""
    out = {label: [] for label in labels}
    for key in zones:
        region = load_region(key)
        cells = battle_cells(region)
        for field, start, goal in pairs_for(region):
            for label, config in zip(labels, configs):
                out[label].append(
                    (key, drive(region, field, start, goal,
                                replace(config, arrival_radius=ARRIVAL),
                                cells=cells)))
    return out


def report(out, baseline, zones):
    base = out[baseline]
    total = len(base)
    print(f"{total} pairs over {', '.join(zones)}; "
          f"paired against `{baseline}`\n")
    head = (f"  {'config':<34} {'arrived':>9}  {'ticks':>16}  "
            f"{'clearance':>15}  {'cog-cell ticks':>22}")
    print(head)
    print("  " + "-" * (len(head) - 2))
    for label, rows in out.items():
        arrived = sum(1 for _k, r in rows if r)
        shared = [(a, b) for (_k, a), (_k2, b) in zip(rows, base) if a and b]
        if not shared:
            print(f"  {label:<34} {arrived:>4}/{total:<4}   (no shared pairs)")
            continue
        d_ticks = [a["ticks"] - b["ticks"] for a, b in shared]
        d_clear = [a["clearance"] - b["clearance"] for a, b in shared]
        ticks = statistics.median(a["ticks"] for a, _b in shared)
        clear = statistics.median(a["clearance"] for a, _b in shared)
        cog = sum(a["cog"] for a, _b in shared)
        cog_base = sum(b["cog"] for _a, b in shared)
        worse = sum(1 for d in d_clear if d < -0.05)
        print(f"  {label:<34} {arrived:>4}/{total:<4}  "
              f"{ticks:7.0f} ({statistics.median(d_ticks):+5.1f})  "
              f"{clear:6.2f} ({statistics.median(d_clear):+5.2f})  "
              f"{cog:8d} ({cog - cog_base:+6d}, {(cog - cog_base) / max(1, cog_base):+.1%})"
              f"   n={len(shared)} closer-to-a-wall={worse}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", action="append")
    ap.add_argument("--knob", default="stop_to_turn_angle",
                    help="FieldFollowerConfig field to sweep")
    ap.add_argument("--values", type=float, nargs="*",
                    default=[35.0, 45.0, 50.0, 55.0, 60.0, 75.0, 90.0])
    args = ap.parse_args(argv)

    zones = args.zone or [z for z in DEFAULT_ZONES if z in set(available_zones())]
    shipped = FieldFollowerConfig()
    if not hasattr(shipped, args.knob):
        ap.error(f"FieldFollowerConfig has no field {args.knob!r}")
    current = getattr(shipped, args.knob)

    labels, configs = [f"{args.knob}={current:g} (shipped)"], [shipped]
    for value in args.values:
        if value == current:
            continue
        labels.append(f"{args.knob}={value:g}")
        configs.append(replace(shipped, **{args.knob: value}))
    report(run(zones, configs, labels), labels[0], zones)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
