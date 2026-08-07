"""Drive every door-to-tunnel pair in simulation and score the result.

    python -m tools.evaluate_field_nav [--zone sillystreet] [--pairs 400]

Offline, no game.  Uses ``navigation.advance_simulation`` -- the same motion
model the existing follower is tested against -- so a failure here is the
planner's, not the world's.

It also asks the question the field exists to answer: can the OLD planner
even start?  ``GraphPlanner`` refuses a position more than
``maximum_start_distance`` (45 units) from its graph, and every such refusal
live is a ``PLAN_FAILED`` and a trip through RECOVER_LOCALIZATION.  The field
is defined on every walkable cell, so the comparison is not "which route is
shorter" but "how often is there a route at all".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttbot.navigation.field_follower import FieldFollower, FieldFollowerConfig  # noqa: E402
from ttbot.navigation.field_planner import FieldUnreachable, FlowField  # noqa: E402
from ttbot.navigation.navigation import advance_simulation  # noqa: E402
from ttbot.navigation.world_region import available_zones, load_region  # noqa: E402
from ttbot.paths import DATA  # noqa: E402

MAX_STEPS = 3000
ARRIVAL = 8.0


def simulate(region, field, start, goal, max_steps=MAX_STEPS):
    follower = FieldFollower(region, goal, field=field,
                             config=FieldFollowerConfig(arrival_radius=ARRIVAL))
    position, heading = tuple(start), 0.0
    travelled = 0.0
    min_clearance = float("inf")
    left_region = 0
    stuck = 0
    for step in range(max_steps):
        command = follower.update(position, heading)
        if command.arrived:
            return {"ok": True, "steps": step, "travelled": travelled,
                    "min_clearance": min_clearance, "left_region": left_region}
        nxt, heading = advance_simulation(position, heading, command)
        moved = math.dist(nxt, position)
        travelled += moved
        if moved < 1e-6:
            stuck += 1
            if stuck > 120:
                return {"ok": False, "why": "stopped moving", "steps": step,
                        "travelled": travelled, "min_clearance": min_clearance,
                        "left_region": left_region, "at": nxt}
        else:
            stuck = 0
        position = nxt
        if not region.contains(position):
            left_region += 1
        else:
            min_clearance = min(min_clearance, region.boundary_margin(position))
    return {"ok": False, "why": "ran out of steps", "steps": max_steps,
            "travelled": travelled, "min_clearance": min_clearance,
            "left_region": left_region, "at": position}


def graph_planner_for(key):
    """The existing planner, or None when the zone has no hand graph."""
    try:
        from ttbot.navigation.graph_io import load_graph
        from ttbot.navigation.navigation import GraphPlanner
        graph = load_graph(DATA / "graphs.json", key)
        return GraphPlanner(graph)
    except Exception:
        return None


def evaluate(key, limit_pairs=None, verbose=True):
    region = load_region(key)
    if region is None:
        return None
    if region.labels:
        # An INTERIOR: no doors and no tunnels, three labelled points, and the
        # only drives that exist are the two the visit actually makes -- the
        # doormat to the NPC and back.  Both directions, because the exit leg
        # is not the approach reversed: it is seeded at a point 1.5 units
        # inside a doorway, which is the tightest goal in the building.
        # ARRIVAL here is the simulator's own 8 units, deliberately looser than
        # the leg's ``INTERIOR_ARRIVAL_RADIUS``; what this answers is whether
        # the field REACHES, and the leg's radius is checked by the tests.
        goals = [(name, name, point) for name, point in sorted(region.labels.items())
                 if name != "expected-spawn"]
        starts = [(name, name, point) for name, point in sorted(region.labels.items())]
        return _evaluate_pairs(key, region, goals, starts, None, limit_pairs, verbose)
    goals = [("tunnel", t.label or f"{t.dest_hood}/{t.dest_zone}", t.approach)
             for t in region.tunnels]
    # ``building`` is None for a building the game gives no name -- not every
    # landmark has one, and those are the ones with no NPC behind them.
    starts = [("door", (d.building or d.code)[:26], d.approach)
              for d in region.doors]
    starts += [("tunnel", t.label or "?", t.approach) for t in region.tunnels]

    return _evaluate_pairs(key, region, goals, starts, graph_planner_for(key),
                           limit_pairs, verbose)


def _evaluate_pairs(key, region, goals, starts, planner, limit_pairs, verbose):
    results, failures = [], []
    off_graph = 0
    pairs = 0
    for gkind, gname, goal in goals:
        try:
            field = FlowField(region, goal)
        except FieldUnreachable:
            failures.append({"goal": gname, "why": "goal not on walkable ground"})
            continue
        for skind, sname, start in starts:
            if tuple(start) == tuple(goal):
                continue
            if limit_pairs and pairs >= limit_pairs:
                break
            pairs += 1
            if planner is not None:
                try:
                    planner.plan(tuple(start), None)
                except Exception as exc:
                    if type(exc).__name__ == "OffGraphError":
                        off_graph += 1
                except BaseException:
                    pass
            if not field.reachable(start):
                failures.append({"from": sname, "to": gname, "why": "unreachable"})
                continue
            out = simulate(region, field, start, goal)
            out.update({"from": sname, "to": gname})
            results.append(out)
            if not out["ok"]:
                failures.append(out)

    ok = [r for r in results if r["ok"]]
    if verbose:
        print(f"=== {key} ===")
        print(f"  pairs simulated: {len(results)}   arrived: {len(ok)} "
              f"({100.0 * len(ok) / max(1, len(results)):.1f}%)")
        if ok:
            travel = sorted(r["travelled"] for r in ok)
            clear = sorted(r["min_clearance"] for r in ok)
            print(f"  path length: median {statistics.median(travel):,.0f} "
                  f"max {travel[-1]:,.0f} units")
            print(f"  min clearance to a wall along the drive: "
                  f"median {statistics.median(clear):.1f} "
                  f"p10 {clear[max(0, len(clear) // 10)]:.1f} worst {clear[0]:.1f}")
            escapes = sum(r["left_region"] for r in ok)
            print(f"  ticks spent outside the walkable region: {escapes}")
        if planner is not None:
            print(f"  the OLD planner refused the start position as off-graph on "
                  f"{off_graph}/{pairs} of the same pairs "
                  f"({100.0 * off_graph / max(1, pairs):.0f}%)")
        for f in failures[:8]:
            print(f"  FAIL {f.get('from')} -> {f.get('to')}: {f.get('why')} "
                  f"{f.get('at', '')}")
    return {"key": key, "results": results, "failures": failures,
            "off_graph": off_graph, "pairs": pairs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", action="append")
    ap.add_argument("--pairs", type=int, default=None,
                    help="cap pairs per zone (default: all)")
    ap.add_argument("--json", help="write the raw results here")
    args = ap.parse_args(argv)

    out = []
    for key in (args.zone or available_zones()):
        report = evaluate(key, args.pairs)
        if report:
            out.append(report)
        print()
    total = sum(len(r["results"]) for r in out)
    ok = sum(sum(1 for x in r["results"] if x["ok"]) for r in out)
    print(f"TOTAL: {ok}/{total} simulated drives arrived "
          f"({100.0 * ok / max(1, total):.1f}%)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    main()
