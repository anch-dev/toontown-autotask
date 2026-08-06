"""Replay recorded poses through BOTH navigators and compare them.

    python -m tools.replay_nav_compare [--zone sillystreet] [--limit 5000]

Offline, no game, no GPU: it reads ``recordings/*/telemetry.jsonl`` and asks,
at every pose the toon really occupied, what each navigator would have been
able to do with it.  Three questions, and only the third is a pass/fail:

* **Could it plan at all?**  ``GraphPlanner`` refuses a start more than 45
  units from its polyline, and live that refusal is a ``PLAN_FAILED`` and a
  trip through RECOVER_LOCALIZATION.  The field is defined on every walkable
  cell.
* **How much room does each think it has?**  The gap planner's wall histogram
  is built from whatever ``walkable`` set the follower hands it, so this
  counts the bearing bins each set leaves open.  More open bins is the whole
  point: a gap over the far sidewalk is a gap the cog avoider can use.
* **REGRESSION: is the chosen bearing still inside a free gap?**  That is the
  gap planner's structural invariant and ``replay_recording`` has always
  required it to be violated zero times.  Widening the walkable set must not
  break it.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttbot.mission.street_runtime import build_steering_context  # noqa: E402
from ttbot.navigation.field_follower import FieldFollower  # noqa: E402
from ttbot.navigation.field_planner import FieldUnreachable, FlowField  # noqa: E402
from ttbot.navigation.gap_planner import GapPlanner  # noqa: E402
from ttbot.navigation.graph_io import load_graph  # noqa: E402
from ttbot.navigation.navigation import GraphPlanner  # noqa: E402
from ttbot.navigation.world_region import available_zones, load_region  # noqa: E402
from ttbot.paths import GRAPHS_JSON, RECORDINGS  # noqa: E402


class _Threat:
    """The BearingThreat protocol, rebuilt from a recorded detection."""

    def __init__(self, bearing, distance, half_width):
        self.bearing = bearing
        self.distance = distance
        self.half_width = half_width


def recorded_ticks(graph_name, limit=None):
    out = []
    for d in sorted(glob.glob(os.path.join(str(RECORDINGS), "*"))):
        tp = os.path.join(d, "telemetry.jsonl")
        if not os.path.exists(tp):
            continue
        with open(tp, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("graph_name") != graph_name:
                    continue
                if row.get("mission_state") != "DRIVING":
                    continue
                if not row.get("position") or row.get("heading") is None:
                    continue
                if (row.get("fix") or {}).get("dead_reckoned"):
                    continue
                out.append(row)
                if limit and len(out) >= limit:
                    return out
    return out


def _threats_of(row):
    av = row.get("avoidance") or {}
    threats = []
    for t in av.get("threats") or ():
        try:
            threats.append(_Threat(float(t["bearing"]), float(t["distance"]),
                                   float(t.get("half_width", 8.0))))
        except (KeyError, TypeError, ValueError):
            continue
    return threats


def compare(key, limit=None, verbose=True):
    region = load_region(key)
    if region is None:
        return None
    graph = load_graph(GRAPHS_JSON, key)
    planner = GraphPlanner(graph)
    rows = recorded_ticks(key, limit)
    if not rows:
        return None

    # One field per zone, aimed at the playground tunnel: the exact goal does
    # not matter for these questions -- what is being measured is whether a
    # pose is plannable and how much room the walkable set admits, neither of
    # which depends on where the leg happens to end.
    goal = (region.tunnels[0].approach if region.tunnels
            else region.doors[0].approach)
    try:
        field = FlowField(region, goal)
    except FieldUnreachable:
        return None
    follower = FieldFollower(region, goal, field=field)
    gap = GapPlanner()

    off_graph = 0
    off_field = 0
    open_bins_region = []
    violations = 0
    context_ticks = 0

    for row in rows:
        position = (float(row["position"][0]), float(row["position"][1]))
        heading = float(row["heading"])
        try:
            planner.plan(position, target_id=None)
        except ValueError as error:
            if type(error).__name__ == "OffGraphError":
                off_graph += 1
        except Exception:
            pass
        if not field.reachable(position):
            off_field += 1
            continue

        command = follower.update(position, heading)
        context = build_steering_context(follower, command, position, heading, None)
        blocks = gap._wall_blocks(context)
        if blocks is not None:
            open_bins_region.append(sum(1 for b in blocks if not b) / len(blocks))
        state = gap.plan(_threats_of(row), context)
        context_ticks += 1
        gaps = getattr(state, "gaps", None) or ()
        if getattr(state, "hold_turn", False):
            continue
        bias = getattr(state, "heading_bias", 0.0)
        if bias != 0.0 and gaps:
            target = context.route_heading_error + bias
            if not any(low <= target <= high for low, high in gaps):
                violations += 1

    if verbose:
        n = len(rows)
        print(f"=== {key} ===")
        print(f"  recorded DRIVING ticks replayed: {n:,}")
        print(f"  GRAPH planner refused the pose as off-graph: {off_graph:,} "
              f"({100.0 * off_graph / n:.2f}%)")
        print(f"  FIELD had no route from the pose:            {off_field:,} "
              f"({100.0 * off_field / n:.2f}%)")
        if open_bins_region:
            mean = sum(open_bins_region) / len(open_bins_region)
            print(f"  bearing bins the region leaves open: mean {100.0 * mean:.1f}% "
                  f"of the window")
        print(f"  gap-planner ticks with context: {context_ticks:,}")
        print(f"  target-outside-gap violations: {violations}  (must be 0)")
    return {"key": key, "ticks": len(rows), "off_graph": off_graph,
            "off_field": off_field, "violations": violations}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", action="append")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap ticks per zone (default: all)")
    args = ap.parse_args(argv)
    reports = []
    for key in (args.zone or available_zones()):
        report = compare(key, args.limit)
        if report:
            reports.append(report)
        print()
    if reports:
        total = sum(r["ticks"] for r in reports)
        print(f"TOTAL {total:,} ticks | "
              f"graph off-graph {sum(r['off_graph'] for r in reports):,} | "
              f"field unroutable {sum(r['off_field'] for r in reports):,} | "
              f"gap violations {sum(r['violations'] for r in reports)}")
    return reports


if __name__ == "__main__":
    main()
