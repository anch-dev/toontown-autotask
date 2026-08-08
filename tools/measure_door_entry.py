"""How close to the middle of a door does the bot actually walk?

    python -m tools.measure_door_entry [--recordings recordings] [--door "Toon HQ"]

Offline, reads ``telemetry.jsonl`` only.  This is the measurement that turns
"the bot enters Toon HQ at the corner of the door" into a number, and it is
kept as a tool because the shape of it is easy to get wrong in two ways that
both produce confident nonsense:

* **One sample per EPISODE, not per tick.**  A toon that sat in one spot for
  2 000 ticks would otherwise vote 2 000 times and drown out every clean
  approach on disk.
* **The sample is the pose CLOSEST to the door origin**, never the deepest
  ``along``.  Taking the deepest sweeps in poses from across the street --
  ``along`` is a projection, so a toon 200 units up the road on the door's
  axis scores higher than one standing on the doormat, and the pooled numbers
  come out at +-230 units.

An episode that never got within ``--within`` units of the door never
approached it and is dropped.

The door frame, for a door with outward normal ``n``:

    along   = (p - origin) . (-n)     positive = past the door plane, inside
    lateral = (p - origin) . (ny, -nx)  positive = right of the way OUT

It also reports the thing the offsets do not say on their own: how the toon
was AIMED when the runner decided it had arrived at the mouth and started
driving forward blind (``ENTERING TUNNEL``).  An entry that is centred but
30 degrees off the door normal is still a corner entry a second later.

``--simulate`` is the other half, and it is what turns a steering change into
a number without a live run: take every recorded pose at which the runner
entered ``ENTERING TUNNEL``, and drive it to a verdict through
``navigation.advance_simulation`` -- once through the entry the code SHIPS and
once through the graph-derived one it used to ship, so the two arms differ
only in the sequencer.  A pose that is already in the doorway is dropped: it
has nothing left to prove and would score for both arms on the first tick.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttbot.navigation.navigation import game_heading_to_math  # noqa: E402
from ttbot.paths import DATA, REPO_ROOT  # noqa: E402

WITHIN = 8.0
DRIVING_STATES = ("DRIVING", "ENTERING TUNNEL", "ACQUIRING", "TRANSITION")


def _zone_doors(key, _cache={}):
    """Every door of one extracted zone, as (building, origin_node, x, y, n)."""
    if key not in _cache:
        path = os.path.join(DATA, "world", f"{key}.json")
        doors = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            for door in payload.get("doors", ()):
                if not door.get("building"):
                    continue
                doors.append({
                    "building": door["building"],
                    "node": door.get("origin_node", "?"),
                    "origin": (float(door["x"]), float(door["y"])),
                    "normal": (float(door["nx"]), float(door["ny"])),
                    "approach": tuple(door["approach"]) if door.get("approach") else None,
                })
        _cache[key] = doors
    return _cache[key]


def door_frame(door, point):
    """(along, lateral) of ``point`` in the door's own frame."""
    ox, oy = door["origin"]
    nx, ny = door["normal"]
    dx, dy = point[0] - ox, point[1] - oy
    return (-(dx * nx + dy * ny), dx * ny - dy * nx)


def _target_building(leg):
    """'ttc -> Toon HQ (drive through)' -> 'Toon HQ'."""
    if not leg or "->" not in leg:
        return None
    tail = leg.split("->", 1)[1].strip()
    if tail.endswith(")") and "(" in tail:
        tail = tail[: tail.rindex("(")].strip()
    return tail or None


def _episodes(rows):
    """Contiguous runs of driving ticks on one leg of one graph."""
    episode, key = [], None
    for row in rows:
        if row.get("mission_state") not in DRIVING_STATES:
            continue
        here = (row.get("graph_name"), row.get("leg"))
        if here != key:
            if episode:
                yield key, episode
            key, episode = here, []
        if row.get("position"):
            episode.append(row)
    if episode:
        yield key, episode


def _votes_from(path, within):
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for (graph, leg), episode in _episodes(rows):
        building = _target_building(leg)
        if not graph or not building:
            continue
        doors = [d for d in _zone_doors(graph) if d["building"] == building]
        if not doors:
            continue
        best = None
        for row in episode:
            point = row["position"]
            for door in doors:
                gap = math.dist(point, door["origin"])
                if best is None or gap < best[0]:
                    best = (gap, door, row)
        if best is None or best[0] > within:
            continue
        gap, door, row = best
        along, lateral = door_frame(door, row["position"])
        # How the toon was aimed when the runner started driving blind.
        aim = None
        for probe in episode:
            if probe.get("mission_state") == "ENTERING TUNNEL":
                nx, ny = door["normal"]
                inward = math.degrees(math.atan2(-ny, -nx))
                facing = game_heading_to_math(probe["heading"])
                aim = (facing - inward + 180.0) % 360.0 - 180.0
                break
        yield {"zone": graph, "building": building, "node": door["node"],
               "gap": gap, "along": along, "lateral": lateral,
               "aim": aim, "ticks": len(episode), "path": path}


# -- the simulation arm ------------------------------------------------------

# How far past the door plane counts as genuinely IN the doorway, and how far
# either side of centre.  The half-width is the throat ``door_throats`` carves
# (DOOR_THROAT_RADIUS 2.0) less a little; the depth is one walking step.
IN_DEPTH = 1.5
IN_HALF_WIDTH = 1.75
SIM_STEPS = 160
# Past this the toon has left the entrance neighbourhood, which is the runner's
# own ``ENTRANCE_ESCAPE_DISTANCE`` -- it would replan and try again.
SIM_ESCAPED = 14.0


def _tunnel_entries(path):
    """Every pose at which the runner started driving blind into a door."""
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    previous = None
    for row in rows:
        state = row.get("mission_state")
        if state == "ENTERING TUNNEL" and previous != "ENTERING TUNNEL":
            building = _target_building(row.get("leg"))
            zone, point = row.get("graph_name"), row.get("position")
            if building and zone and point and row.get("heading") is not None:
                doors = [d for d in _zone_doors(zone) if d["building"] == building]
                if doors:
                    yield (zone, building,
                           min(doors, key=lambda d: math.dist(point, d["origin"])),
                           tuple(point), float(row["heading"]))
        previous = state


def _in_the_doorway(door, point):
    along, lateral = door_frame(door, point)
    return along >= IN_DEPTH and abs(lateral) <= IN_HALF_WIDTH


def _drive_entry(mode, zone, building, door, point, heading, region, graphs):
    """Drive one recorded entry pose to a verdict under one entry path."""
    from ttbot.mission.navigate_mission import (      # noqa: PLC0415
        DOOR_STANDOFF_UNITS, DoorEntry, door_entry_applies, door_entry_command,
        door_entry_from_world, drive_toward_command,
    )
    from ttbot.navigation.navigation import advance_simulation, door_standoff

    origin = door["origin"]
    if mode == "shipped":
        entry, aim = door_entry_from_world(_WorldDoor(door)), origin
    else:
        entry, aim = None, door["approach"] or origin
        graph = graphs.get(zone)
        node_id = _graph_door(graph, building, origin)
        if node_id is not None:
            aim = tuple(graph.nodes[node_id]["pos"])
            if (graph.nodes[node_id].get("type", "waypoint") == "door"
                    and door_entry_applies(zone, graph)):
                entry = DoorEntry(door_standoff(
                    graph, node_id, standoff_distance=DOOR_STANDOFF_UNITS))
    # ``advance_simulation`` moves 2.0 units forward or turns 8 degrees per
    # call and never both, so a STEP is a tick of wall clock -- which is what
    # "the toon takes forever getting through a door" actually means.  The
    # retreat counter is the gag-shop regression made visible: a sequencer that
    # walks the toon back OUT to a standoff it is already past scores every one
    # of those ticks here.
    started, retreated = math.dist(point, origin), 0
    for step in range(1, SIM_STEPS + 1):
        command = (door_entry_command(entry, point, heading, aim)[0]
                   if entry is not None
                   else drive_toward_command(point, heading, aim))
        before = math.dist(point, origin)
        point, heading = advance_simulation(point, heading, command)
        if math.dist(point, origin) > before + 1e-9:
            retreated += 1
        along, lateral = door_frame(door, point)
        if along >= IN_DEPTH:
            verdict = "entered" if abs(lateral) <= IN_HALF_WIDTH else "at the corner"
            return verdict, step, retreated, started
        if (region is not None and not region.contains(point)
                and math.dist(point, origin) > 3.0):
            return "into a wall", step, retreated, started
        if math.dist(point, origin) > SIM_ESCAPED:
            return "walked away", step, retreated, started
    return "never got in", SIM_STEPS, retreated, started


class _WorldDoor:
    """The three fields ``door_entry_from_world`` reads, off the JSON."""

    def __init__(self, door):
        self.nx, self.ny = door["normal"]
        self.approach = door["approach"]
        self.position = door["origin"]


def _graph_door(graph, building, near):
    if graph is None:
        return None
    want = building.strip().lower()
    best = None
    for node, data in graph.nodes(data=True):
        if (data.get("building") or "").strip().lower() != want:
            continue
        gap = math.dist(tuple(data["pos"]), near)
        if best is None or gap < best[0]:
            best = (gap, node)
    return best[1] if best else None


def simulate(args):
    from ttbot.navigation.graph_io import _load_all, load_graph   # noqa: PLC0415
    from ttbot.navigation.world_region import load_region         # noqa: PLC0415
    from ttbot.paths import GRAPHS_JSON                           # noqa: PLC0415

    graphs, regions = {}, {}
    for key in _load_all(GRAPHS_JSON):
        try:
            graphs[key] = load_graph(GRAPHS_JSON, key)
        except Exception:                       # pragma: no cover - defensive
            pass

    entries, skipped = [], 0
    for name in sorted(os.listdir(args.recordings)):
        if args.since and name < args.since:
            continue
        path = os.path.join(args.recordings, name, "telemetry.jsonl")
        if not os.path.exists(path):
            continue
        try:
            for sample in _tunnel_entries(path):
                if _in_the_doorway(sample[2], sample[3]):
                    skipped += 1
                else:
                    entries.append(sample)
        except (OSError, ValueError, KeyError):
            pass
    if args.door:
        entries = [e for e in entries if e[1] in set(args.door)]
    if not entries:
        print("no ENTERING-TUNNEL entries on door legs")
        return 0

    print(f"{len(entries)} recorded ENTERING-TUNNEL entry poses driven to a "
          f"verdict ({skipped} dropped: already in the doorway)\n")
    tally, steps, retreats = {}, {}, {}
    for zone, building, door, point, heading in entries:
        if zone not in regions:
            try:
                regions[zone] = load_region(zone)
            except Exception:                   # pragma: no cover - defensive
                regions[zone] = None
        for mode in ("graph-derived", "shipped"):
            verdict, took, retreated, _from = _drive_entry(
                mode, zone, building, door, point, heading, regions[zone], graphs)
            key = (zone, building, mode)
            tally.setdefault(key, collections.Counter())[verdict] += 1
            if verdict == "entered":
                steps.setdefault(key, []).append(took)
            retreats.setdefault(key, []).append(retreated)

    for zone, building in sorted({(k[0], k[1]) for k in tally}):
        cells = []
        for mode in ("graph-derived", "shipped"):
            key = (zone, building, mode)
            counts = tally[key]
            total = sum(counts.values())
            took = steps.get(key) or [float("nan")]
            cells.append(f"{counts['entered']:3d}/{total:<3d} ({counts['entered']/total:4.0%})"
                         f" {statistics.median(took):5.1f} ticks")
        print(f"  {zone:15} {building:<36} was {cells[0]}  ->  now {cells[1]}")
    print()
    for mode in ("graph-derived", "shipped"):
        counts, took, back = collections.Counter(), [], []
        for (_z, _b, m), c in tally.items():
            if m == mode:
                counts.update(c)
                took += steps.get((_z, _b, m), [])
                back += retreats.get((_z, _b, m), [])
        total = sum(counts.values())
        print(f"  {mode:>14}: {counts['entered']}/{total} entered "
              f"({counts['entered']/total:.0%})   "
              + "  ".join(f"{v}={counts[v]}" for v in
                          ("entered", "at the corner", "into a wall",
                           "walked away", "never got in")))
        print(f"  {'':>14}  median {statistics.median(took):.0f} ticks to get in; "
              f"{sum(1 for b in back if b)} of {len(back)} entries spend ticks "
              f"walking AWAY from the door ({sum(back)} ticks in total)")
    return 0


def _summarise(label, votes):
    lateral = sorted(v["lateral"] for v in votes)
    along = sorted(v["along"] for v in votes)
    aims = sorted(abs(v["aim"]) for v in votes if v["aim"] is not None)
    crossed = sum(1 for v in votes if v["along"] > 0.0)
    print(f"  {label:<44} n={len(votes):4d}  lateral med {_med(lateral):+6.2f}"
          f"  |lat| p90 {_p(sorted(abs(x) for x in lateral), 90):5.2f}"
          f"  along med {_med(along):+6.2f}  crossed {crossed}/{len(votes)}"
          + (f"  aim-off med {_med(aims):5.1f} deg (n={len(aims)})" if aims else ""))


def _med(values):
    return statistics.median(values) if values else float("nan")


def _p(values, pct):
    if not values:
        return float("nan")
    return values[min(len(values) - 1, int(round(pct / 100.0 * (len(values) - 1))))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", default=os.path.join(REPO_ROOT, "recordings"))
    parser.add_argument("--within", type=float, default=WITHIN,
                        help="drop episodes that never got this close (units)")
    parser.add_argument("--door", action="append",
                        help="only this building (repeatable)")
    parser.add_argument("--since", help="only recording dirs sorting >= this")
    parser.add_argument("--simulate", action="store_true",
                        help="drive every recorded entry pose through both "
                             "entry paths and score which one gets in")
    args = parser.parse_args(argv)

    if args.simulate:
        return simulate(args)

    votes = []
    for name in sorted(os.listdir(args.recordings)):
        if args.since and name < args.since:
            continue
        path = os.path.join(args.recordings, name, "telemetry.jsonl")
        if not os.path.exists(path):
            continue
        try:
            votes.extend(_votes_from(path, args.within))
        except (OSError, ValueError, KeyError) as error:
            print(f"  skipped {name}: {error}")
    if args.door:
        wanted = set(args.door)
        votes = [v for v in votes if v["building"] in wanted]
    if not votes:
        print("no door-leg episodes came within the radius")
        return 0

    print(f"{len(votes)} door-leg episodes within {args.within:.0f} units "
          f"(one vote each, the pose closest to the door origin)\n")
    keys = sorted({(v["zone"], v["building"], v["node"]) for v in votes})
    for zone, building, node in keys:
        group = [v for v in votes
                 if (v["zone"], v["building"], v["node"]) == (zone, building, node)]
        _summarise(f"{zone} {building} {node}", group)
    print()
    _summarise("ALL", votes)
    hq = [v for v in votes if v["building"] != "Toon HQ"]
    if hq and len(hq) != len(votes):
        _summarise("pooled, excluding Toon HQ", hq)
        right = sum(1 for v in hq if v["lateral"] > 0)
        print(f"  {'':<44} {right} right of centre, {len(hq) - right} left "
              "-- there is no general bias to chase")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
