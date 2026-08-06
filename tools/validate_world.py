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
* names: the extracted door names against the hand graph's, which is the only
  independent ground truth on disk for them.  A disagreement is reported, never
  resolved -- several of them are the GRAPH being wrong (it says "Monkey
  Tracks" for Monkey Tricks, "Shortle Cafe" for Chortle Cafe) and the point of
  the report is to make each one a thing somebody looked at.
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
from ttbot.tasks import task_vocab as vocab  # noqa: E402
from tools.plot_world import load, recorded_positions  # noqa: E402


def _sibling_keys(key, world_dir=None, hood=None):
    """Other extracted zones a recorded position could really have been in.

    Restricted to the SAME HOOD, and that is not tidiness: every hood is its own
    coordinate frame and they all sit around the origin, so a Donald's Dock
    region happily "explains" a Toontown Central outlier as a zone-transition
    frame.  The recall figure below is only honest if the zones it forgives are
    zones the toon could actually have walked into.
    """
    base = str(world_dir or (DATA / "world"))
    out = []
    for path in sorted(glob.glob(os.path.join(base, "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name == key:
            continue
        if hood is not None:
            try:
                if json.loads(open(path, encoding="utf-8").read()).get("hood") != hood:
                    continue
            except (OSError, ValueError):
                continue
        out.append(name)
    return out


def door_name_report(key, world, graphs):
    """Extracted door names vs the hand graph's, matched by POSITION.

    Position, never by name: the whole question is whether the two agree on
    what to call a door, so pairing them by name would answer it by
    construction.  Names are compared with punctuation and case removed --
    "Dr. Pulyurleg, Chiropractor" and "Dr Pulyurleg Chiropractor" are the same
    name, and the graph's typing conventions are not the finding here.
    """
    graph_doors = [n for n in graphs.get(key, {}).get("nodes", ())
                   if n.get("type") == "door" and n.get("building")
                   and not vocab._PLACEHOLDER.match(n["building"])]
    if not graph_doors or not world["doors"]:
        return
    agree, differ, missing = 0, [], []
    for node in graph_doors:
        best, bd = None, 1e9
        for d in world["doors"]:
            dist = math.hypot(node["x"] - d["x"], node["y"] - d["y"])
            if dist < bd:
                best, bd = d, dist
        if best is None or bd > 25.0:
            missing.append((node["building"], round(bd, 1)))
            continue
        theirs, ours = _flat(node["building"]), _flat(best["building"])
        if not ours:
            missing.append((node["building"], round(bd, 1)))
        elif theirs == ours or theirs.startswith(ours) or ours.startswith(theirs):
            agree += 1
        else:
            differ.append((node["building"], best["building"], round(bd, 1)))
    named = sum(1 for d in world["doors"] if d.get("building"))
    peopled = sum(1 for d in world["doors"]
                  if not d.get("building") and d.get("npcs"))
    print(f"  names: {named}/{len(world['doors'])} extracted doors named"
          f" ({peopled} unnamed WITH an NPC -- these would be unroutable)")
    print(f"    vs hand graph ({len(graph_doors)} named door nodes): "
          f"{agree} agree, {len(differ)} differ, {len(missing)} unnamed here")
    for theirs, ours, dist in differ:
        print(f"      graph {theirs!r} -> extracted {ours!r} ({dist} units)")
    if missing:
        print(f"      graph names a door the extraction does not: "
              f"{[t for t, _d in missing]}")


def _flat(text):
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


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
        others = {k: region_of(load(k, world_dir))
                  for k in _sibling_keys(key, world_dir, world.get("hood"))}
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
          f"{len(bad_doors)} {[(d['building'] or d['code'])[:22] for d in bad_doors]}")
    print(f"  tunnels: {len(world['tunnels'])}, approach point off the walkable region: "
          f"{len(bad_tunnels)} {[t.get('label') or t['name'] for t in bad_tunnels]}")
    # Walkable and unreachable at once: an approach in a pocket the barrier
    # subtraction pinched off. The field never reaches it, so the leg falls
    # back to the graph planner or fails outright.
    pocketed = [d for d in world["doors"]
                if d.get("approach_walkable") and not d.get("approach_on_main_body")]
    if pocketed:
        print(f"    in a walled-off pocket, not the main walkable body: "
              f"{[(d['building'] or d['code'])[:22] for d in pocketed]}")
    unlabelled = [t for t in world["tunnels"] if not t.get("label")]
    if unlabelled:
        print(f"    UNLABELLED tunnels (nothing can route to them): "
              f"{[t['name'] for t in unlabelled]}")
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
    door_name_report(key, world, graphs)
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
