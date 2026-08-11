"""What cutting the water costs, per zone and per shore margin.

    python -m tools.water_report [--zone <key>] [--margin 0,1.2,2.5,4]

OFFLINE, and it re-extracts from the DNA rather than reading
``data/world/*.json`` -- the question is what the margin DOES, so it has to be
swept before the payload is written.

Three numbers decide a margin and they pull against each other:

* **the cut** -- exposed water plus its shore.  Bigger is safer while the toon
  is beside the water and worse everywhere else, because a shore wide enough
  is a shore that pinches the walk behind it.
* **severing** -- the share of the region left in its largest component, and
  how many doors and tunnels fall off it.  This is the failure CLAUDE.md warns
  about: "a keep-out big enough to cover a pond can cut a zone in two and a
  severed zone is an unroutable leg."
* **recorded poses inside the cut** -- ground the toon has demonstrably stood
  on.  A cut containing recorded poses is not conservative, it is WRONG, and
  it is the only one of the three that can say so on its own.

The zones with no named water are reported too, with the pond ``low_ground``
still finds in them (:data:`extract_world.WATER_UNNAMED`), because "this zone
has water the table does not know about" is the thing a summary would hide.
"""

from __future__ import annotations

import argparse
import os
import sys

from shapely.geometry import Point
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import building_names, ttr_dna  # noqa: E402
from tools import extract_world as ew  # noqa: E402
from tools.plot_world import recorded_positions  # noqa: E402


def _region(spec, resolver, scene, names, margin):
    doors = ew.door_origins(scene, resolver, names)
    ground, barrier, obstacles, floors, throats, wet = ew.build_region(
        scene, spec, resolver, doors=doors, verbose=False, water_margin=margin)
    seeds = [Point(x, y) for (kind, x, y, _z, _b) in scene.suit_points.values()
             if kind == "STREET_POINT"]
    seeds += [Point(t.pos[0], t.pos[1]) for t in scene.tunnels]
    seeds += [Point(d["x"], d["y"]) for d in doors]
    region = ew.keep_reachable(ground, barrier, seeds, throats, verbose=False)
    region = region.simplify(0.01, preserve_topology=True)
    # This function replicates ``extract_zone``'s region build, so it has to
    # replicate all of it: a sweep measured on unsnapped geometry would be
    # counting components and pockets the payload does not have.
    region = ew.snap_to_grid(region, verbose=False)
    region = ew.drop_subcell_holes(region, verbose=False)
    body = ew.main_body(region)
    ew.resolve_approaches(doors, region, body, verbose=False)
    tunnels = ew.extract_tunnels(scene, resolver, region)
    return dict(region=region, body=body, doors=doors, tunnels=tunnels,
                floors=floors, wet=wet)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ttr")
    ap.add_argument("--zone", action="append")
    ap.add_argument("--margin", default="0,1.2,2.5,4.0",
                    help="shore widths to sweep (comma separated)")
    args = ap.parse_args(argv)
    margins = [float(v) for v in args.margin.split(",")]

    ew.mount(args.ttr)
    ttr_dna.extract_dna(str(ew.DNA_CACHE), args.ttr)
    names = building_names.load()
    resolvers: dict[str, ew.CodeResolver] = {}

    print(f"{'zone':22s} {'margin':>6s} {'region':>10s} {'cut':>9s} "
          f"{'main body':>10s} {'doors off':>9s} {'tuns off':>8s} {'poses in cut':>12s}")
    unnamed = []
    for spec in ew.ZONES:
        if args.zone and spec["key"] not in args.zone:
            continue
        hood = spec["hood"]
        if hood not in resolvers:
            files = [str(ew.DNA_CACHE / n) for n in ttr_dna.HOOD_STORAGE[hood]]
            resolvers[hood] = ew.CodeResolver(ttr_dna.Storage(files))
        scene = ttr_dna.parse_scene(str(ew.DNA_CACHE / spec["dna"]))
        poses = recorded_positions(spec["key"])

        base = None
        for margin in margins:
            r = _region(spec, resolvers[hood], scene, names, margin)
            if r["wet"] is None:
                if margin == margins[0]:
                    # No named water.  Say what height still finds, if anything.
                    left = ew.low_ground(r["floors"], r["region"])
                    note = ("none" if not left else
                            f"{sum(p.area for _d, p in left):,.0f} sq at "
                            f"{min(d for d, _p in left):.2f} -- NOT NAMED")
                    print(f"{spec['key']:22s} {'--':>6s} "
                          f"{r['region'].area:10,.0f} {'':>9s} {'':>10s} {'':>9s} "
                          f"{'':>8s}   low_ground: {note}")
                    if left:
                        unnamed.append((spec["key"],
                                        sum(p.area for _d, p in left),
                                        min(d for d, _p in left)))
                break
            if base is None:
                base = r["region"].area + r["wet"].area
            cut = r["wet"].buffer(margin)
            in_cut = sum(1 for p in poses if cut.contains(Point(p))) if poses else 0
            off_d = sum(1 for d in r["doors"]
                        if not r["body"].contains(Point(d["approach"])))
            off_t = sum(1 for t in r["tunnels"]
                        if not r["body"].contains(Point(t["approach"])))
            print(f"{spec['key']:22s} {margin:6.1f} {r['region'].area:10,.0f} "
                  f"{cut.area:9,.0f} {100.0 * r['body'].area / r['region'].area:9.1f}% "
                  f"{off_d:9d} {off_t:8d} "
                  f"{in_cut:6d}/{len(poses) if poses else 0:<5d}")

    if unnamed:
        print("\nPonds the DNA does not name (extract_world.WATER_UNNAMED):")
        for key, area, depth in unnamed:
            print(f"  {key:22s} {area:9,.0f} sq units at z {depth:7.2f} "
                  f"-- still in the region, still nothing consumes it")


if __name__ == "__main__":
    main()
