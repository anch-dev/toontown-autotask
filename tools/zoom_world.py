"""Plot a WINDOW of an extracted zone, not the whole thing.

``plot_world`` draws a zone to fit, which for a playground is ~300 units across
a 14-inch figure -- fine for "is the shape right", useless for "is this doorway
wide enough for the toon".  Every Donald's Dock question so far has been the
second kind.

    python -m tools.zoom_world donaldsdock --centre -95 -60 --span 60

Draws the walkable region, the recorded poses, doors, tunnels, prop obstacles
and the low-ground pools, with a metre grid, into ``build/world_zooms/``.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.plot_world import load, recorded_positions  # noqa: E402
from ttbot.paths import REPO_ROOT  # noqa: E402

OUT_DIR = REPO_ROOT / "build" / "world_zooms"


def zoom(key, centre, span, world_dir=None, out_dir=None, poses=True):
    world = load(key, world_dir)
    cx, cy = centre
    half = span / 2.0
    fig, ax = plt.subplots(figsize=(11, 11))

    for poly in world["walkable"]:
        ax.add_patch(MplPolygon(poly["exterior"], closed=True, facecolor="#cfe8ff",
                                edgecolor="#2f6fbf", linewidth=0.8, zorder=1))
        for hole in poly["holes"]:
            ax.add_patch(MplPolygon(hole, closed=True, facecolor="white",
                                    edgecolor="#9ab8dc", linewidth=0.6, zorder=2))
    for pool in world.get("low_ground", ()):
        ax.add_patch(MplPolygon(pool["exterior"], closed=True, facecolor="#7fd1ff",
                                edgecolor="#0a6ea8", linewidth=0.8, alpha=0.55,
                                zorder=3, label=None))
    for ob in world["obstacles"]:
        shape = (Point(ob["c"]).buffer(ob["r"]) if ob["kind"] == "sphere"
                 else LineString([ob["a"], ob["b"]]).buffer(ob["r"]))
        ax.add_patch(MplPolygon(list(shape.exterior.coords), closed=True,
                                facecolor="#7a4b00", edgecolor="none",
                                alpha=0.45, zorder=4))
    if poses:
        pts = [p for p in recorded_positions(key)
               if abs(p[0] - cx) <= half * 1.2 and abs(p[1] - cy) <= half * 1.2]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=6,
                       c="#1f9d55", alpha=0.65, zorder=6,
                       label=f"recorded pose ({len(pts)})")
    for d in world.get("doors", ()):
        ax.plot([d["x"]], [d["y"]], marker="*", ms=15, c="#e8590c", zorder=8)
        ax.annotate(d.get("building") or d.get("sign") or "door", (d["x"], d["y"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points", zorder=9)
        ap = d.get("approach")
        if ap:
            ax.plot([ap[0]], [ap[1]], marker="o", ms=6, mfc="none", c="#e8590c", zorder=8)
            ax.plot([d["x"], ap[0]], [d["y"], ap[1]], c="#e8590c", lw=0.8, zorder=8)
    for t in world.get("tunnels", ()):
        ax.plot([t["x"]], [t["y"]], marker="s", ms=11, c="#0b7285", zorder=8)
        ax.annotate(t.get("dest_key") or t.get("label") or "tunnel", (t["x"], t["y"]),
                    fontsize=8, xytext=(4, -10), textcoords="offset points", zorder=9)
        ap = t.get("approach")
        if ap:
            ax.plot([ap[0]], [ap[1]], marker="o", ms=6, mfc="none", c="#0b7285", zorder=8)

    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.set_title(f"{key} @ ({cx:g}, {cy:g}) span {span:g}u — blue walkable, "
                 f"white solid, cyan low ground")
    ax.legend(loc="upper left", fontsize=8)
    out = os.path.join(str(out_dir or OUT_DIR),
                       f"zoom_{key}_{int(cx)}_{int(cy)}_{int(span)}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key")
    ap.add_argument("--centre", nargs=2, type=float, required=True)
    ap.add_argument("--span", type=float, default=60.0)
    ap.add_argument("--world-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--no-poses", action="store_true")
    a = ap.parse_args(argv)
    zoom(a.key, tuple(a.centre), a.span, a.world_dir, a.out_dir, not a.no_poses)


if __name__ == "__main__":
    main()
