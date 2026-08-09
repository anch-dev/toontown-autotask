"""Check an extracted zone against places the toon demonstrably stood.

    python -m tools.validate_world [--zone sillystreet]

Containment is a NECESSARY test, not a sufficient one -- a region covering
the whole map would score 100% -- so this reports both directions:

* recall: recorded positions inside the walkable region.  Counted over
  DISTINCT positions, because a wedge episode freezes one coordinate for
  hundreds of ticks and tick-counting turns a single bad spot into 3% of the
  run.  Poses the dead-reckoner bridged are excluded: they are integrated,
  not seen.
* precision: the INSIDE of every landmark building must NOT be walkable, and
  every door approach and tunnel mouth MUST be.  The docstring promised the
  first of those from the day this file was written and the code never did it
  (noticed 2026-08-08, when dropping the camera baffles made it the test that
  mattered); :func:`solid_building_report` is it.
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
from tools.plot_world import load, recorded_poses, recorded_positions  # noqa: E402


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


# How far behind a door's own plane to probe for walkable ground.  The door
# origin sits ON the façade, so anything past it along the INWARD normal is
# inside the building -- and a building is the one place in a zone that is
# certainly not walkable, whatever else the region gets wrong.  Several depths
# because a shallow one is inside the doorway's own recess (the toon really can
# stand a step into a doorway) and a deep one leaves a small landmark out the
# back, so the shape of the answer across the sweep is the finding, not any
# single number.
BUILDING_PROBE_DEPTHS = (3.0, 5.0, 8.0, 12.0)
# ``extract_world.DOOR_THROAT_RADIUS``, restated rather than imported: this
# module is deliberately free of panda3d and shapely-heavy extractor imports.
DOOR_THROAT_RADIUS = 2.0


def solid_building_report(world, region):
    """The precision half: a building's inside must not be walkable ground.

    Recall alone cannot fail -- a region covering the whole map contains every
    recorded pose -- so something has to say the region STOPS somewhere, and
    the landmark buildings are the only structures in a zone whose interior is
    known solid without asking the geometry that is under test.

    Probed from the DOORS rather than from the landmark's own ``pos``, which is
    not its centre (a DNA landmark is placed by a corner along the street) and
    is not in the payload anyway.  A door origin is on the façade plane with a
    normal that says which way is out, so stepping the other way is a point
    inside the building by construction.

    **A flipped normal reads as a false alarm here and that is deliberate**: a
    door whose ``approach_mirrored`` is set has had its normal reversed, so the
    "inward" probe walks OUTWARD, into open ground -- which is exactly the
    thing worth surfacing, since a flip is either a mirrored model or a fenced
    façade and this report cannot tell which.  They are counted separately so
    an ordinary hole in a wall is not hidden among them.

    A probe that lands in ANOTHER doorway is skipped, for the reason
    ``extract_world.resolve_approaches`` skips a standoff there: it is that
    door's hole, not a hole in this wall.  Donald's Dock's two Toon HQ doorways
    are 10.3 units apart, so the deepest probe walks straight through the
    building and out of its sibling.
    """
    doors = world.get("doors") or []
    if not doors:
        return
    others = [(d["x"], d["y"]) for d in doors]
    rows = []
    for depth in BUILDING_PROBE_DEPTHS:
        hit, hit_mirrored = [], []
        for d in doors:
            nx, ny = d.get("nx", 0.0), d.get("ny", 0.0)
            if not (nx or ny):
                continue
            probe = (d["x"] - nx * depth, d["y"] - ny * depth)
            if not region.contains(Point(probe)):
                continue
            if any(o != (d["x"], d["y"])
                   and math.dist(probe, o) <= DOOR_THROAT_RADIUS
                   for o in others):
                continue
            name = (d.get("building") or d.get("code") or "?")[:22]
            (hit_mirrored if d.get("approach_mirrored") else hit).append(name)
        rows.append((depth, hit, hit_mirrored))
    print(f"  solid buildings: {len(doors)} door(s) probed inward at "
          + ", ".join(f"{d:g}" for d in BUILDING_PROBE_DEPTHS) + " units")
    for depth, hit, hit_mirrored in rows:
        note = ""
        if hit_mirrored:
            note = (f"; {len(hit_mirrored)} more behind a FLIPPED normal "
                    f"(the probe ran outward): {sorted(set(hit_mirrored))}")
        print(f"    {depth:5.1f} units in: {len(hit)} walkable "
              f"{sorted(set(hit))[:6]}{note}")


def fishing_report(world, region):
    """The pond, and whether a fishing task could be driven here.

    Two points and one question each.  A dock board is where the toon STANDS to
    cast, so it has to be inside the walkable region or the leg can never
    arrive -- the boards are also hazards the router cuts out of the mask, but
    the leg that targets one whitelists its own hazard
    (``navigate_mission._hazard_points_for``), so this is asking about the raw
    region.  The fisherman is the same question one walk later.
    """
    fishing = world.get("fishing") or {}
    docks, fisherman = fishing.get("docks") or [], fishing.get("fisherman")
    if not docks and not fisherman:
        return
    off = [d for d in docks if not region.contains(Point((d["x"], d["y"])))]
    print(f"  fishing: {len(docks)} dock board(s), "
          f"{len(off)} off the walkable region {[d['code'] for d in off][:4]}")
    if docks:
        first = docks[0]
        print(f"    the board a task would drive to (first by position): "
              f"({first['x']}, {first['y']}) {first['code']}")
    if fisherman is None:
        print("    NO npc_fisherman_origin_0 -- nothing here can sell a bucket")
    else:
        print(f"    fisherman ({fisherman['x']}, {fisherman['y']})  "
              f"walkable={region.contains(Point((fisherman['x'], fisherman['y'])))}")


def region_of(world):
    # ``make_valid`` per ring: the serialised region is rounded to 2 decimals,
    # and rounding can pull a vertex across its own edge -- a ring the union
    # then refuses with "side location conflict", which is a reporting failure
    # rather than a region one.
    polys = [make_valid(Polygon(p["exterior"], p["holes"]))
             for p in world["walkable"]]
    return make_valid(unary_union(polys))


# How far outside the room a recorded pose has to be before it stops being a
# claim ABOUT that room.  A street has SIBLING regions to explain a transition
# frame away with (``_sibling_keys``); an interior has none, because every
# interior is drawn around the origin and they overlap almost exactly, so the
# test has to be distance -- and distance from the REGION, not from its
# bounding box, because these rooms are 20-90 units across and a box slack big
# enough to be safe on Toon HQ is most of Silly Street on ``indoor1``.
#
# 8 units: the walls are already inset by the toon radius, the deepest real
# miss in any shell is 2.1, and everything past it on disk is the graph key
# outliving the zone -- the toon has crossed the door into a completely
# different coordinate frame and the telemetry says ``indoor1`` for a few more
# ticks, so a street pose 40 or 400 units away arrives wearing this label.
INTERIOR_POSE_SLACK = 8.0


def interior_report(key, world, region, positions):
    """The interior-specific half of :func:`report`.

    An interior has no doors, no tunnels and no names to check.  What it has
    instead is three labelled points that the whole indoor pipeline steers at,
    and the question worth asking of each is the same one ``evaluate_field_nav``
    asks of a door approach: **is it somewhere the toon can be**, and did the
    toon ever actually go there.
    """
    labels = world.get("labels") or {}
    if not labels:
        print("  labels: NONE -- nothing indoors can be steered at")
        return
    inside = [p for p in positions
              if region.distance(Point(p)) <= INTERIOR_POSE_SLACK]
    if positions:
        held = len(positions) - len(inside)
        got = sum(1 for p in inside if region.contains(Point(p)))
        print(f"  recall inside the building: {got}/{len(inside)} "
              f"({100.0 * got / max(1, len(inside)):.1f}%); "
              f"{held} of {len(positions)} recorded pose(s) sit further than "
              f"{INTERIOR_POSE_SLACK:.0f} units from the room and are the "
              f"graph key outliving the zone")
    for name in sorted(labels):
        point = labels[name]
        walkable = region.contains(Point(point))
        line = (f"  label {name:16s} {point}  walkable={walkable}")
        if inside:
            nearest = min(math.hypot(p[0] - point[0], p[1] - point[1])
                          for p in inside)
            line += f"  closest recorded pose {nearest:.2f} units"
        print(line + ("" if walkable else "   <-- the field cannot be seeded here"))
    # Everywhere the toon demonstrably stood that the region calls solid, with
    # the deep ones named: a hole in the room is a leg that cannot be driven,
    # and a hole AT THE NPC is the visit not working at all.
    missed = sorted(((region.distance(Point(p)), p) for p in inside
                     if not region.contains(Point(p))), reverse=True)
    deep = [(round(d, 1), p) for d, p in missed if d > 1.5]
    if deep:
        print(f"    {len(deep)} recorded pose(s) more than 1.5 units inside "
              f"what the region calls solid: {deep[:6]}")


def report(key, world_dir=None):
    world = load(key, world_dir)
    region = region_of(world)
    print(f"=== {key} (zone {world['zone']}, {world['kind']}) ===")
    print(f"  walkable area {world['area']:,.0f}  bounds {world['bounds']}")

    if world.get("kind") == "interior":
        interior_report(key, world, region, recorded_positions(key))
        return world, region

    poses = recorded_poses(key)
    heights = {(x, y): z for x, y, z in poses}
    positions = [(x, y) for x, y, _z in poses]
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
        # ... and a position in this zone's own WATER is the fourth kind, new
        # with the water cut and the loudest of the four if it is not named.
        # Donald's Dock's only recordings are the run that DROWNED there, so
        # 213 of its 288 distinct positions are the toon in the harbour: the
        # raw recall reads 24.65% and every one of the missing poses is the
        # incident this cut exists to prevent.  A pose the region deliberately
        # does not contain is not a region bug -- but it is not an OCR outlier
        # or a labelling lag either, so it gets its own line rather than being
        # folded into "unexplained" (which would look like a defect) or into
        # "effective" (which would hide it).
        # **WET IS A HEIGHT, NOT A PLACE** (2026-08-09).  This used to ask
        # only whether the pose sat inside the water polygon, which reads every
        # miss along a shoreline as "cut on purpose" -- and at Donald's Dock
        # that hid a real defect behind a reassuring line: 85 distinct poses
        # the panel read at z 3.28 to 7.73, up to 13.7 units inside what the
        # region calls solid, counted as the toon being in the harbour.  A pose
        # the panel read ABOVE the waterline was on something; only its own z
        # can say so, and a pose with no z read stays wet-if-in-the-water,
        # which is the old behaviour for the only case that cannot be judged.
        water = region_of({"walkable": world.get("water") or []})
        waterline = float((world.get("source") or {}).get("water_z", -1.0))
        far, wet, dry_solid, transition, unexplained = [], [], [], [], []
        for d, p in outside:
            if not water.is_empty and water.distance(Point(p)) <= 1.5:
                z = heights.get(tuple(p))
                if z is None or z <= waterline:
                    wet.append((d, p))
                else:
                    dry_solid.append((d, p, z))
            elif d >= 30:
                far.append((d, p))
            elif any(r.contains(Point(p)) for r in others.values()):
                transition.append((d, p))
            else:
                unexplained.append((d, p))
        print(f"    of the {len(outside)} outside: {len(far)} OCR outliers (>30 units), "
              f"{len(transition)} zone-transition frames (inside a sibling zone), "
              f"{len(wet)} IN THIS ZONE'S WATER (cut on purpose), "
              f"{len(dry_solid)} DRY but inside the cut, "
              f"{len(unexplained)} unexplained")
        print(f"    effective recall excluding all three: "
              f"{100.0 * (n - len(unexplained) - len(dry_solid)) / n:.2f}%")
        if dry_solid:
            worst = sorted(dry_solid, reverse=True)[:5]
            print(f"    {len(dry_solid)} pose(s) the panel read ABOVE the "
                  f"waterline (z > {waterline:g}) that the region calls solid "
                  f"-- these are region defects, not water: "
                  f"{[(round(d, 1), p, round(z, 2)) for d, p, z in worst]}")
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
    solid_building_report(world, region)
    fishing_report(world, region)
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
