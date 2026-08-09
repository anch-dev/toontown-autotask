"""Every FLOOR collision node in the game, with its area and its z band.

    python -m tools.floor_inventory [--water] [--zone <key>] [--json <path>]

OFFLINE, once per game patch.  This is the instrument
:data:`extract_world.WATER_FLOORS` was read off, and the thing to re-run when
the guard in :func:`extract_world._unclassified_water` reports a node in
neither water table.

**Why a name table and not a height.**  The obvious way to find water is "ground
far below the walkable surface", and it does not survive the whole game: the
waterline ``WATER_Z`` is a Toontown Central calibration, Minnie's Melodyland's
whole playground sits at a modal z of -14.60 and Lawbot HQ's plaza at -68.40,
and per-zone thresholds fare no better -- "more than 3 below this zone's own
modal ground" takes 11,525 square units of The Brrrgh, which is the FROZEN pond
the toon walks across.  The DNA, meanwhile, gives every pond and the harbour a
collision node of its own and names it.  So the question this tool answers is
"what are all the floors called", and the answer is a table somebody read.

``--water`` narrows it to the nodes whose name mentions water, which is the
view the table was written from.  Read it with three things in mind, all of
them cases that bit:

* **A pond's BED and its BANK look alike.**  ``collision_DDpd_pond`` (z -4.00)
  is water and ``collision_DDpd_floor`` (z 0.00) is the ground around it, and
  the same pairing is on all five street pond tiles.  Cut the pair and the
  street goes with the pond.
* **One model's names LIE.**  ``prop_DD_street_water`` calls its 957 sq unit
  basin ``floor`` and the 1,600 sq unit bank around it
  ``DD_street_water_floor_collisions`` -- so a "'water' in the node name" rule
  gets Lighthouse Lane exactly backwards.  This is why the table is keyed on
  (model, node) and read by eye rather than matched.
* **Ice is not water.**  The Brrrgh's pond is frozen and walked on.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np
from panda3d.core import CollisionPolygon
from shapely.geometry import Polygon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import extract_world as ew  # noqa: E402
from tools import ttr_dna  # noqa: E402

# What makes a node worth a human's attention in ``--water``.  Deliberately
# WIDER than anything the table matches on -- it is a reading aid, not a rule.
WATER_WORDS = ("pond", "water", "lake", "river", "sea_", "harbour", "harbor",
               "swim", "drown", "fish")


def floor_rows(node, dz):
    """(name, zmin, zmax, polys, area, mask) per collision node holding floors.

    The normal is taken from the TRANSFORMED triangle rather than from
    ``solid.get_normal()``, because a node's net transform can flip it.
    """
    rows = []
    for np_ in node.find_all_matches("**/+CollisionNode"):
        cn = np_.node()
        xform = np_.get_net_transform().get_mat()
        zs, area, n = [], 0.0, 0
        for i in range(cn.get_num_solids()):
            solid = cn.get_solid(i)
            if not isinstance(solid, CollisionPolygon):
                continue
            pts = [xform.xform_point(solid.get_point(j))
                   for j in range(solid.get_num_points())]
            if len(pts) < 3:
                continue
            a = np.array([pts[0].x, pts[0].y, pts[0].z])
            b = np.array([pts[1].x, pts[1].y, pts[1].z])
            c = np.array([pts[2].x, pts[2].y, pts[2].z])
            normal = np.cross(b - a, c - a)
            length = float(np.linalg.norm(normal))
            if length == 0 or abs(normal[2] / length) < ew.FLOOR_DOT:
                continue
            poly = Polygon([(p.x, p.y) for p in pts])
            if not poly.is_valid or poly.area <= 0:
                continue
            area += poly.area
            zs += [p.z + dz for p in pts]
            n += 1
        if n:
            rows.append((np_.get_name(), min(zs), max(zs), n, area,
                         hex(cn.get_into_collide_mask().get_word())))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ttr")
    ap.add_argument("--zone", action="append")
    ap.add_argument("--water", action="store_true",
                    help="only nodes whose name mentions water")
    ap.add_argument("--json", help="also write the whole inventory here")
    args = ap.parse_args(argv)

    ew.mount(args.ttr)
    ttr_dna.extract_dna(str(ew.DNA_CACHE), args.ttr)
    resolvers: dict[str, ew.CodeResolver] = {}
    inv: dict[tuple, dict] = {}
    for spec in ew.ZONES:
        if args.zone and spec["key"] not in args.zone:
            continue
        hood = spec["hood"]
        if hood not in resolvers:
            files = [str(ew.DNA_CACHE / n) for n in ttr_dna.HOOD_STORAGE[hood]]
            resolvers[hood] = ew.CodeResolver(ttr_dna.Storage(files))
        res = resolvers[hood]
        scene = ttr_dna.parse_scene(str(ew.DNA_CACHE / spec["dna"]))
        placements = ([(c, p) for c, p, _h, _z in scene.streets]
                      + [(lm.code, lm.pos) for lm in scene.landmarks]
                      + [(c, p) for c, _n, p, _h, _z in scene.props])
        for code, pos in placements:
            node = res.node(code) if code else None
            if node is None:
                continue
            dz = float(pos[2]) if len(pos) > 2 else 0.0
            for name, lo, hi, n, area, mask in floor_rows(node, dz):
                e = inv.setdefault((code, name),
                                   dict(code=code, name=name, lo=lo, hi=hi,
                                        polys=n, area=area, mask=mask,
                                        zones=set()))
                e["lo"] = min(e["lo"], lo)
                e["hi"] = max(e["hi"], hi)
                e["area"] = max(e["area"], area)
                e["zones"].add(spec["key"])
        print(f"  scanned {spec['key']}", file=sys.stderr)

    rows = sorted(inv.values(), key=lambda e: e["lo"])
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump([dict(e, zones=sorted(e["zones"])) for e in rows], fh, indent=1)
        print(f"wrote {args.json}")

    if args.water:
        rows = [e for e in rows
                if any(w in e["name"].lower() or w in e["code"].lower()
                       for w in WATER_WORDS)]

    print(f"\n{len(rows)} floor node(s)"
          + ("  [water-named only]" if args.water else "")
          + f"\n{'z lo':>9} {'z hi':>8} {'polys':>6} {'area':>10} {'mask':>5}  "
          f"{'verdict':8s} {'model':30s} {'node':38s} zones")
    tally = collections.Counter()
    for e in rows:
        key = (e["code"], e["name"])
        verdict = ("WATER" if key in ew.WATER_FLOORS
                   else "dry" if key in ew.WATER_NOT else "-")
        tally[verdict] += 1
        print(f"{e['lo']:9.2f} {e['hi']:8.2f} {e['polys']:6d} {e['area']:10,.0f} "
              f"{e['mask']:>5s}  {verdict:8s} {e['code'][:30]:30s} "
              f"{e['name'][:38]:38s} {len(e['zones'])}x {sorted(e['zones'])[:3]}")
    if args.water:
        missing = [e for e in rows
                   if (e["code"], e["name"]) not in ew.WATER_FLOORS
                   and (e["code"], e["name"]) not in ew.WATER_NOT
                   and int(e["mask"], 16) & ew.FLOOR_MASK]
        print(f"\nclassified WATER {tally['WATER']}, explicitly dry {tally['dry']}, "
              f"unclassified FLOOR nodes {len(missing)}")
        for e in missing:
            print(f"  UNCLASSIFIED  {e['code']} / {e['name']}  "
                  f"z {e['lo']:.2f}..{e['hi']:.2f}  {e['area']:,.0f} sq  "
                  f"{sorted(e['zones'])}")
        if not missing:
            print("  -- extract_world.WATER_FLOORS covers every water-named "
                  "floor node in the game")


if __name__ == "__main__":
    main()
