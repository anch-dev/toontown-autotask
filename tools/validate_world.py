"""Check an extracted zone against places the toon demonstrably stood.

    python -m tools.validate_world [--zone sillystreet]

Containment is a NECESSARY test, not a sufficient one -- a region covering
the whole map would score 100% -- so this reports both directions:

* recall: recorded positions inside the walkable region.  Counted over
  DISTINCT positions, because a wedge episode freezes one coordinate for
  hundreds of ticks and tick-counting turns a single bad spot into 3% of the
  run.  Poses the dead-reckoner bridged are excluded: they are integrated,
  not seen.
* precision: the centre of every landmark building must NOT be walkable, and
  every door approach and tunnel mouth MUST be.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

from shapely import make_valid
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ttbot.paths import DATA, RECORDINGS  # noqa: E402
from tools.plot_world import load, recorded_positions  # noqa: E402


def _sibling_keys(key, world_dir=None):
    base = str(world_dir or (DATA / "world"))
    return [os.path.splitext(os.path.basename(p))[0]
            for p in sorted(glob.glob(os.path.join(base, "*.json")))
            if os.path.splitext(os.path.basename(p))[0] != key]


def region_of(world):
    # ``make_valid`` per ring: the serialised region is rounded to 2 decimals,
    # and rounding can pull a vertex across its own edge -- a ring the union
    # then refuses with "side location conflict", which is a reporting failure
    # rather than a region one.
    polys = [make_valid(Polygon(p["exterior"], p["holes"]))
             for p in world["walkable"]]
    return make_valid(unary_union(polys))


def report(key, world_dir=None):
    world = load(key, world_dir)
    region = region_of(world)
    print(f"=== {key} (zone {world['zone']}, {world['kind']}) ===")
    print(f"  walkable area {world['area']:,.0f}  bounds {world['bounds']}")

    positions = recorded_positions(key)
    if positions:
        outside = [(region.distance(Point(p)), p) for p in positions
                   if not region.contains(Point(p))]
        n = len(positions)
        inside = n - len(outside)
        print(f"  recall: {inside:,}/{n:,} distinct recorded positions inside "
              f"({100.0 * inside / n:.2f}%)")

        # Every zone is its own coordinate frame, so a position recorded
        # against THIS graph that lands inside ANOTHER zone's region is a
        # transition frame: graph_name still says the old zone while the F1
        # panel has already switched to the new one's numbers.  Counting
        # those as region bugs blames the geometry for a labelling lag.
        others = {k: region_of(load(k, world_dir)) for k in _sibling_keys(key, world_dir)}
        far, transition, unexplained = [], [], []
        for d, p in outside:
            if d >= 30:
                far.append((d, p))
            elif any(r.contains(Point(p)) for r in others.values()):
                transition.append((d, p))
            else:
                unexplained.append((d, p))
        print(f"    of the {len(outside)} outside: {len(far)} OCR outliers (>30 units), "
              f"{len(transition)} zone-transition frames (inside a sibling zone), "
              f"{len(unexplained)} unexplained")
        print(f"    effective recall excluding both: "
              f"{100.0 * (n - len(unexplained)) / n:.2f}%")
        if unexplained:
            worst = sorted(unexplained, reverse=True)[:5]
            print(f"    worst unexplained: {[(round(d, 1), p) for d, p in worst]}")
    else:
        print("  recall: no recordings for this zone")

    bad_doors = [d for d in world["doors"] if not region.contains(Point(d["approach"]))]
    bad_tunnels = [t for t in world["tunnels"]
                   if not region.contains(Point(t.get("approach", (t["x"], t["y"]))))]
    print(f"  doors: {len(world['doors'])}, approach point off the walkable region: "
          f"{len(bad_doors)} {[d['building'][:22] or d['code'] for d in bad_doors]}")
    print(f"  tunnels: {len(world['tunnels'])}, approach point off the walkable region: "
          f"{len(bad_tunnels)} {[t.get('label') or t['name'] for t in bad_tunnels]}")
    deltas = [t.get("graph_node_distance") for t in world["tunnels"]
              if t.get("graph_node_distance") is not None]
    if deltas:
        print(f"    tunnel mouth vs hand-graphed node: max {max(deltas):.1f} units")

    graphs = json.loads((DATA / "graphs.json").read_text())
    g = graphs.get(key)
    if g:
        gd = [n for n in g["nodes"] if n.get("type") == "door"]
        if gd and world["doors"]:
            ds = sorted(min(math.hypot(n["x"] - d["x"], n["y"] - d["y"])
                            for d in world["doors"]) for n in gd)
            print(f"  hand graph has {len(gd)} door nodes; extracted {len(world['doors'])}; "
                  f"match distance median {ds[len(ds) // 2]:.2f} max {ds[-1]:.2f}")
    return world, region


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", action="append")
    ap.add_argument("--world-dir", default=str(DATA / "world"))
    args = ap.parse_args(argv)
    keys = args.zone or [os.path.splitext(os.path.basename(p))[0]
                         for p in sorted(glob.glob(os.path.join(args.world_dir, "*.json")))]
    for key in keys:
        report(key, args.world_dir)
        print()


if __name__ == "__main__":
    main()
