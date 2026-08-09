"""Render an extracted zone: walkable region, doors, tunnels, obstacles.

    python -m tools.plot_world [--zone sillystreet] [--graph] [--poses]

``--graph`` overlays the hand-made graph from ``graphs.json`` and ``--poses``
overlays every distinct position in ``recordings/`` for that zone, which is
what turns a picture into a check: the recorded positions are places the toon
demonstrably stood, so any that fall outside the blue are region bugs.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402
from shapely.geometry import LineString, Point as ShapelyPoint  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ttbot.paths import DATA, RECORDINGS, REPO_ROOT  # noqa: E402

WORLD_DIR = DATA / "world"
OUT_DIR = REPO_ROOT / "build" / "world_plots"


def load(key, world_dir=None):
    path = os.path.join(str(world_dir or WORLD_DIR), key + ".json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


_POS_CACHE = REPO_ROOT / "build" / "recorded_positions.json"


def _corpus_stamp() -> str:
    """What the cache was built FROM: how many recordings, and the newest one.

    **A STALE CACHE IS SILENT AND IT LIES QUIETLY** (2026-08-09).  The old
    cache had no stamp, so a corpus that had grown since it was written was
    never re-read -- and the failure has no error in it: ``validate_world``
    simply printed *"recall: no recordings for this zone"* for Donald's Dock
    on the very day two Donald's Dock runs were recorded, and every ``ab_*``
    harness silently measured the old set.  Deleting the file by hand was the
    documented remedy and it is not one, because nothing tells you to.
    """
    names = sorted(os.path.basename(d)
                   for d in glob.glob(os.path.join(str(RECORDINGS), "*"))
                   if os.path.exists(os.path.join(d, "telemetry.jsonl")))
    return f"{len(names)}:{names[-1] if names else ''}"


def recorded_poses(graph_name, use_cache=True):
    """[(x, y, z or None)] the toon really occupied, from the ring recordings.

    ``z`` is the F1 panel's third number for that position -- the lowest one
    seen there, so a spot the toon both walked over and fell through reads as
    the fall.  It is what separates *the region cut this on purpose (it is
    water)* from *the region is wrong here*, which
    :func:`validate_world.report` could not tell apart while it had only x/y.

    Cached under build/: the sweep reads every telemetry line in every
    recording (~1.5 M rows), which is 40 s a zone and makes iterating on the
    extractor painful.  The cache carries a corpus stamp and re-reads itself
    when the recordings change -- see :func:`_corpus_stamp`.
    """
    stamp = _corpus_stamp()
    cache = {}
    if use_cache and _POS_CACHE.exists():
        try:
            cache = json.loads(_POS_CACHE.read_text())
        except Exception:
            cache = {}
        if cache.get("_corpus") != stamp:
            cache = {}
        elif graph_name in cache:
            return [tuple(p) for p in cache[graph_name]]
    seen: dict = {}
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
                if row.get("graph_name") != graph_name or not row.get("position"):
                    continue
                fix = row.get("fix") or {}
                if fix.get("dead_reckoned"):
                    continue
                p = row["position"]
                key = (round(float(p[0]), 1), round(float(p[1]), 1))
                raw = fix.get("raw")
                z = raw.get("z") if isinstance(raw, dict) else None
                if z is not None:
                    z = float(z)
                previous = seen.get(key, "missing")
                if previous == "missing":
                    seen[key] = z
                elif z is not None and (previous is None or z < previous):
                    seen[key] = z
    out = [(x, y, z) for (x, y), z in sorted(seen.items())]
    if use_cache:
        cache["_corpus"] = stamp
        cache[graph_name] = out
        _POS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _POS_CACHE.write_text(json.dumps(cache))
    return out


def recorded_positions(graph_name, use_cache=True):
    """Distinct (x, y) the toon really occupied.  See :func:`recorded_poses`."""
    return [(x, y) for x, y, _z in recorded_poses(graph_name, use_cache)]


def draw_region(ax, world, **kw):
    for poly in world["walkable"]:
        ax.add_patch(MplPolygon(poly["exterior"], closed=True, **kw))
        for hole in poly["holes"]:
            ax.add_patch(MplPolygon(hole, closed=True, facecolor="white",
                                    edgecolor="#9ab8dc", linewidth=0.4, zorder=2))


def plot(key, world_dir=None, with_graph=True, with_poses=True, out_dir=None):
    world = load(key, world_dir)
    fig, ax = plt.subplots(figsize=(14, 14))
    draw_region(ax, world, facecolor="#cfe8ff", edgecolor="#2f6fbf", linewidth=0.7, zorder=1)

    # Obstacles are drawn in WORLD units, not points: a line width is points
    # on the page, so a radius-8 capsule renders the same size whatever the
    # zoom and makes a tree look like a building.
    for ob in world["obstacles"]:
        if ob["kind"] == "sphere":
            shape = ShapelyPoint(ob["c"]).buffer(ob["r"])
        else:
            shape = LineString([ob["a"], ob["b"]]).buffer(ob["r"])
        ax.add_patch(MplPolygon(list(shape.exterior.coords), closed=True,
                                facecolor="#7a4b00", edgecolor="none", alpha=0.5, zorder=4))

    if with_poses:
        pts = recorded_positions(key)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ".", color="#2a9d4a",
                    ms=1.0, alpha=0.35, zorder=5,
                    label=f"recorded position ({len(pts):,} distinct)")

    if with_graph:
        graphs = json.loads((DATA / "graphs.json").read_text())
        g = graphs.get(key)
        if g:
            idx = {n["id"]: n for n in g["nodes"]}
            for e in g["edges"]:
                a, b = idx[e["start"]], idx[e["end"]]
                ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "-", color="#111", lw=1.3, zorder=7)
            ax.plot([], [], "-", color="#111", lw=1.3, label="hand-made graph")

    for d in world["doors"]:
        ok = d["approach_walkable"]
        ax.plot(d["x"], d["y"], "*", color="#e07000" if ok else "#c00000", ms=11,
                markeredgecolor="k", markeredgewidth=0.4, zorder=9)
        ax.plot([d["x"], d["approach"][0]], [d["y"], d["approach"][1]],
                "-", color="#e07000", lw=0.9, zorder=8)
    for t in world["tunnels"]:
        ax.plot(t["x"], t["y"], "s", color="#00a0a0", ms=10,
                markeredgecolor="k", markeredgewidth=0.5, zorder=9)
        ax.annotate(t.get("label") or f"{t['dest_hood']}/{t['dest_zone']}",
                    (t["x"], t["y"]), fontsize=9, color="#007070", weight="bold",
                    xytext=(6, 6), textcoords="offset points", zorder=10)

    # An INTERIOR has no doors and no tunnels; what it has is the three
    # labelled points every indoor leg steers at, plus the NPC origins they are
    # derived from.  Drawing the origin AND its stand point with the step
    # between them is the whole picture: the origin is where the art is and the
    # stand point is where the toon can be, and the gap is the counter.
    labels = world.get("labels") or {}
    for name, point in sorted(labels.items()):
        colour = {"npc": "#b000b0", "exit": "#e07000"}.get(name, "#0070d0")
        ax.plot(point[0], point[1], "o", color=colour, ms=10,
                markeredgecolor="k", markeredgewidth=0.5, zorder=9)
        ax.annotate(name, (point[0], point[1]), fontsize=10, color=colour,
                    weight="bold", xytext=(7, 5), textcoords="offset points",
                    zorder=10)
    for npc in world.get("npcs") or ():
        ox, oy = npc["origin"][0], npc["origin"][1]
        ax.plot(ox, oy, "x", color="#b000b0", ms=9, markeredgewidth=1.6, zorder=9)
        if npc.get("stand"):
            ax.plot([ox, npc["stand"][0]], [oy, npc["stand"][1]], ":",
                    color="#b000b0", lw=1.2, zorder=8)
    for door in world.get("door_origins") or ():
        ax.plot(door["x"], door["y"], "x", color="#e07000", ms=9,
                markeredgewidth=1.6, zorder=9)
    if labels:
        ax.plot([], [], "o", color="#b000b0", ms=9,
                label=f"derived label ({len(labels)})")
        ax.plot([], [], "x", color="#b000b0", ms=9, markeredgewidth=1.6,
                label=f"model origin ({len(world.get('npcs') or ())} npc, "
                      f"{len(world.get('door_origins') or ())} door)")

    ax.plot([], [], "*", color="#e07000", ms=11, label=f"door ({len(world['doors'])})")
    ax.plot([], [], "s", color="#00a0a0", ms=9, label=f"tunnel ({len(world['tunnels'])})")
    if world["obstacles"]:
        ax.plot([], [], "-", color="#7a4b00", lw=3,
                label=f"prop obstacle ({len(world['obstacles'])})")
    # Clip to the region, not to the data: a handful of OCR outliers hundreds
    # of units away otherwise set the extent and shrink the map to a stamp.
    x0, y0, x1, y1 = world["bounds"]
    pad = 0.05 * max(x1 - x0, y1 - y0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_title(f"{key}  (zone {world['zone']}) — walkable region from game collision "
                 f"geometry\narea {world['area']:,.0f} sq units, "
                 f"toon radius {world['source']['toon_radius']}")
    ax.legend(loc="best", fontsize=9)

    out_dir = out_dir or OUT_DIR
    os.makedirs(str(out_dir), exist_ok=True)
    path = os.path.join(str(out_dir), f"world_{key}.png")
    fig.savefig(path, dpi=105, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_all(keys, world_dir=None, **kw):
    return [plot(k, world_dir, **kw) for k in keys]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", action="append")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-poses", action="store_true")
    ap.add_argument("--world-dir", default=str(WORLD_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    keys = args.zone or [os.path.splitext(os.path.basename(p))[0]
                         for p in sorted(glob.glob(os.path.join(args.world_dir, "*.json")))]
    for key in keys:
        path = plot(key, args.world_dir, not args.no_graph, not args.no_poses, args.out)
        print("wrote", path)


if __name__ == "__main__":
    main()
