"""Derive navigation data from the game's own collision geometry.

    python -m tools.extract_world [--plot] [--ttr <install>] [--zone <key>]

OFFLINE ONLY, run once per game patch.  Writes ``data/world/<key>.json``:
the walkable polygon, the doors, the tunnels and the point obstacles for a
zone, all in the coordinate frame the F1 panel reports -- no registration,
no affine fit.  The bot loads that JSON; panda3d never enters the driving
path (see ``tools/ttr_dna.py`` for why that matters).

**The walkable region is the game's answer, not an approximation of it.**
Every street module carries horizontal ``CollisionPolygon``s -- the road at
z=-0.5, the sidewalks at z=0 -- and those ARE the surface the client's
floor ray lands on.  So the region is: union of placed floor polygons,
minus the buildings' vertical barrier polygons buffered by the toon's
radius, keeping only the components something can actually stand in.

Two things about that pipeline are easy to get subtly wrong.

*A vertical collision quad projects to a LINE, not an area.*  Buildings are
sealed on three sides and open at the back, because the back is never
reachable, so they do not polygonise into footprints.  Synthesising a
"building box" instead means guessing a depth, and every façade whose guess
is too deep eats the sidewalk in FRONT of it: a depth of 20 cost 6% of all
recorded Silly Street positions.  Buffering the real segments by the toon
radius costs 0.3% and is where the game actually stops the toon.

*The toon radius is measured, not chosen.*  Sweeping it against 56k recorded
positions, containment holds flat to ~1.2 and falls off a cliff by 1.5 --
that cliff is the toon's collision sphere, and TOON_RADIUS sits just under it.

*A floor is not automatically somewhere to walk.*  The ponds are floors like
any other and the toon wades straight into them, so the extractor also carries
each floor's HEIGHT and emits the ground whose top surface is underwater --
``low_ground`` below.  **Nothing consumes it** as of 2026-08-06: pricing those
cells up in the field was tried and did not stop the toon wading (CLAUDE.md's
pond paragraph).  The polygons are measured and kept for whoever retries it.
z is only ever read that
way: it says nothing about hazard PROPS (the fishing dock is raised, the
party gate sits at 2.6), which are named by the DNA instead.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

from panda3d.core import loadPrcFileData

loadPrcFileData("", "window-type none\naudio-library-name null\nnotify-level-util fatal\n")

from panda3d.core import (  # noqa: E402
    CollisionCapsule, CollisionNode, CollisionPolygon, CollisionSphere,
    Filename, Loader, NodePath, VirtualFileSystem, get_model_path,
)
from shapely import make_valid  # noqa: E402
from shapely.geometry import LineString, Point, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import building_names, ttr_dna  # noqa: E402
from ttbot.paths import DATA, REPO_ROOT  # noqa: E402

WORLD_DIR = DATA / "world"
DNA_CACHE = REPO_ROOT / "build" / "dna"

# Measured: containment holds to ~1.2 and collapses by 1.5 (see module docstring).
TOON_RADIUS = 1.2
# A floor polygon points up; a barrier points sideways.  Between the two are
# ramps and stairs, which ARE walkable and are kept with the floors.
FLOOR_DOT = 0.90
WALL_DOT = 0.30
# How far in front of a door the approach point sits.  The cog's own
# FRONT_DOOR_POINT is ~4 units out and lands on the doormat.
DOOR_STANDOFF = 4.0

ZONES = [
    {"key": "ttc", "dna": "toontown_central_sz.xml", "hood": "TT",
     "kind": "playground", "zone": 2000},
    {"key": "sillystreet", "dna": "toontown_central_2100.xml", "hood": "TT",
     "kind": "street", "zone": 2100},
    {"key": "loopylane", "dna": "toontown_central_2200.xml", "hood": "TT",
     "kind": "street", "zone": 2200},
    {"key": "punchlineplace", "dna": "toontown_central_2300.xml", "hood": "TT",
     "kind": "street", "zone": 2300},
    # A SECOND HOOD, and it needed no code: ``HOOD_STORAGE`` already covers
    # TT/DD/MM/DG/BR/DL and the names come out of the same table, so this is a
    # list entry and a re-run.  Nothing routes here yet -- there is no
    # inter-playground router and no hand graph -- but the doors, the names and
    # the walkable region are all real, which is what makes the next
    # playground a data question rather than a code one.
    {"key": "donaldsdock", "dna": "donalds_dock_sz.xml", "hood": "DD",
     "kind": "playground", "zone": 1000},
]

# Branch zone -> the key this extractor writes it under.  Declared rather than
# derived from the DNA filename, and cross-checked against ``scene.zone`` at
# extraction time, because it is what turns a tunnel's ``dest_zone`` into a
# destination the router can name (see ``label_tunnels``).
ZONE_KEYS = {spec["zone"]: spec["key"] for spec in ZONES}


# --------------------------------------------------------------------------
# panda3d plumbing
# --------------------------------------------------------------------------

_mounted = False


def mount(ttr: str | None = None) -> None:
    global _mounted
    if _mounted:
        return
    import glob
    vfs = VirtualFileSystem.get_global_ptr()
    for mf in sorted(glob.glob(os.path.join(ttr_dna.ttr_root(ttr), "phase_*.mf"))):
        vfs.mount(Filename.from_os_specific(mf), "/ttr", VirtualFileSystem.MFReadOnly)
    get_model_path().prepend_directory("/ttr")
    _mounted = True


_model_cache: dict[str, NodePath | None] = {}


def load_model(path: str) -> NodePath | None:
    if path not in _model_cache:
        node = Loader.get_global_ptr().load_sync(Filename("/ttr/" + path + ".bam"))
        _model_cache[path] = NodePath(node) if node is not None else None
    return _model_cache[path]


class CodeResolver:
    """DNA code -> the model subtree that carries its collision geometry."""

    def __init__(self, storage: ttr_dna.Storage):
        self.storage = storage
        self._cache: dict[str, NodePath | None] = {}

    def node(self, code: str) -> NodePath | None:
        if code in self._cache:
            return self._cache[code]
        hit = self.storage.model_of(code)
        result = None
        if hit is not None:
            path, node_name = hit
            model = load_model(path)
            if model is not None:
                if node_name == "":
                    result = model
                else:
                    found = model.find("**/" + (node_name or code))
                    result = None if (found is None or found.is_empty()) else found
        self._cache[code] = result
        return result


# Toontown's collide masks.  Reading geometry without them takes the
# CAMERA's collision for the toon's: every landmark ships a
# ``*_camera_collisions`` node whose only job is to stop the camera clipping
# into the building, and it is neither floor nor wall for anything that walks.
WALL_MASK = 0x01
FLOOR_MASK = 0x02
CAMERA_MASK = 0x04


def collision_solids(root: NodePath):
    """[(kind, payload)] for every collision solid under ``root``, in its frame.

    ``kind`` is 'floor' | 'wall' for polygons, 'capsule' | 'sphere' for the
    point obstacles props use (hydrants, trees, lamp posts).

    Classification is by COLLIDE MASK first and geometry second.  Orientation
    alone cannot tell a wall from a camera baffle, and the two are
    deliberately drawn in the same place.

    ``*trigger*`` nodes are skipped by NAME, not by mask: the tunnel entry
    trigger ships with the wall bitmask set and the game re-masks it at
    runtime, so trusting the file makes a 15-unit sphere of solid rock out of
    the doorway the toon is supposed to walk through.
    """
    out = []
    for cnp in root.find_all_matches("**/+CollisionNode"):
        if "trigger" in cnp.get_name().lower():
            continue
        node = cnp.node()
        mask = node.get_into_collide_mask().get_word()
        if not mask & (WALL_MASK | FLOOR_MASK):
            continue
        xform = cnp.get_mat(root)
        for i in range(node.get_num_solids()):
            solid = node.get_solid(i)
            if isinstance(solid, CollisionPolygon):
                pts = [xform.xform_point(solid.get_point(j))
                       for j in range(solid.get_num_points())]
                normal = xform.xform_vec(solid.get_normal())
                normal.normalize()
                horizontal = abs(normal[2]) >= FLOOR_DOT
                # Ramps and stairs read as neither; they are walked on, so
                # they go with the floors when the node is a floor node.
                if horizontal or abs(normal[2]) > WALL_DOT:
                    if mask & FLOOR_MASK:
                        out.append(("floor", [(p[0], p[1], p[2]) for p in pts]))
                elif mask & WALL_MASK:
                    out.append(("wall", [(p[0], p[1], p[2]) for p in pts]))
            elif isinstance(solid, CollisionCapsule):
                if not mask & WALL_MASK:
                    continue
                a = xform.xform_point(solid.get_point_a())
                b = xform.xform_point(solid.get_point_b())
                out.append(("capsule", ((a[0], a[1]), (b[0], b[1]), solid.get_radius())))
            elif isinstance(solid, CollisionSphere):
                if not mask & WALL_MASK:
                    continue
                c = xform.xform_point(solid.get_center())
                out.append(("sphere", ((c[0], c[1]), solid.get_radius())))
    return out


def _poly(points):
    if len(points) < 3:
        return None
    p = Polygon(points)
    if not p.is_valid:
        p = make_valid(p)
    return p if (p.geom_type in ("Polygon", "MultiPolygon") and p.area > 1e-9) else None


# --------------------------------------------------------------------------
# region assembly
# --------------------------------------------------------------------------


def build_region(scene, spec, resolver, toon_radius=TOON_RADIUS, verbose=True):
    floors, barriers, obstacles = [], [], []
    missing = set()

    def add_solids(code, pos, heading):
        node = resolver.node(code) if code else None
        if node is None:
            if code:
                missing.add(code)
            return
        dz = float(pos[2]) if len(pos) > 2 else 0.0
        for kind, payload in collision_solids(node):
            if kind in ("floor",):
                p = _poly(ttr_dna.place(payload, pos, heading))
                if p is not None:
                    # ``place`` is a yaw and a translation, so z survives it
                    # unrotated: the world height of a floor is its local z
                    # plus the placement's own.  Kept per polygon because the
                    # WALKING surface at a point is the topmost floor over it
                    # and nothing else -- see ``low_ground``.
                    zs = [q[2] + dz for q in payload]
                    floors.append((sum(zs) / len(zs), p))
            elif kind == "wall":
                world = ttr_dna.place(payload, pos, heading)
                distinct = sorted(set(world))
                if len(distinct) >= 2:
                    barriers.append(LineString([distinct[0], distinct[-1]]))
            elif kind == "capsule":
                (ax, ay), (bx, by), r = payload
                a, b = ttr_dna.place([(ax, ay, 0), (bx, by, 0)], pos, heading)
                obstacles.append({"kind": "capsule", "a": a, "b": b, "r": r})
            elif kind == "sphere":
                (cx, cy), r = payload
                (c,) = ttr_dna.place([(cx, cy, 0)], pos, heading)
                obstacles.append({"kind": "sphere", "c": c, "r": r})

    # NO SEPARATE TERRAIN LOAD.  The playground's terrain model is a PROP in
    # the DNA -- ``toontown_central`` at (0,0,0) heading -90 -- so the prop
    # loop below already places it, correctly rotated.  Loading it again by
    # path and adding its polygons unrotated (which is what this used to do)
    # stamped a second copy of the whole playground 90 degrees out: 14,122
    # square units of walkable ground, 18% of TTC's region, that not one of
    # 87,484 recorded poses ever stood on, while removing it costs 0.2.  It
    # also broke the height map, because the phantom has no floor under it and
    # a cell with no floor reads as "infinitely low" -- which is how the pond
    # test first came back claiming the toon lived in the water.
    for code, pos, heading, _zone in scene.streets:
        add_solids(code, pos, heading)
    for lm in scene.landmarks:
        add_solids(lm.code, lm.pos, lm.heading)
    for code, pos, heading, _zone in scene.props:
        add_solids(code, pos, heading)
    # Tunnels carry their own floor.  Skipping them leaves a hole exactly at
    # the mouth -- which is a place the toon provably stands, since walking
    # through it is how it leaves the zone, and it is the LAST thing a leg
    # aims at.  Punchline's ttc mouth alone accounted for 194 positions the
    # region called unreachable.
    for tun in scene.tunnels:
        add_solids(tun.code, tun.pos, tun.heading)

    # A flat_building's collision is not in its model: DNA generates a wall
    # along the façade, local (0,0) -> (width,0).
    for _block, width, pos, heading, _zone in scene.flats:
        if width > 0:
            barriers.append(LineString(ttr_dna.place([(0, 0, 0), (width, 0, 0)], pos, heading)))

    ground = unary_union([p for _z, p in floors])
    # Capsules and spheres are barriers too, and on the playground they are
    # the ONLY collision some buildings have -- the Library, the Bank and
    # Toon Hall are capsules, not walls, so a region built from wall polygons
    # alone runs straight through them.
    blockers = [b.buffer(toon_radius) for b in barriers]
    for ob in obstacles:
        pad = ob["r"] + toon_radius
        if ob["kind"] == "sphere":
            blockers.append(Point(ob["c"]).buffer(pad))
        else:
            blockers.append(LineString([ob["a"], ob["b"]]).buffer(pad))
    barrier = unary_union(blockers) if blockers else None

    if verbose and missing:
        print(f"    unresolved codes: {sorted(missing)}")
    return ground, barrier, obstacles, floors


# A pocket smaller than this is not somewhere a toon can be: the toon's own
# footprint is ~4.5 sq units at TOON_RADIUS.
MIN_GROUND_AREA = 25.0
MIN_FRAGMENT_AREA = 4.0


def keep_reachable(ground, barrier, seeds, verbose=True):
    """Drop pockets nothing can stand in, then apply the barriers.

    Two rules, and the ORDER is what matters.  Connectivity is judged on the
    raw GROUND: buffering the barriers first pinches every doorway by
    ``2 * toon_radius`` and severs genuinely reachable ground, which on the
    TTC playground orphaned 7.4k square units of bridge and lawn.

    The filter is AREA, not reachability from a seed.  Seeding looks more
    principled and is worse: the seeds are suit points, doors and tunnels,
    and a real place can have none of them -- Silly Street's pond is its own
    ground component with no door on it, so a seeded filter silently deleted
    4.5k square units that the hand graph routes a leg through.  Anything
    ground-sized is kept; only the slivers barrier subtraction leaves behind
    are dropped.
    """
    parts = [p for p in getattr(ground, "geoms", [ground]) if p.area >= MIN_GROUND_AREA]
    dropped = getattr(ground, "geoms", [ground])
    n_dropped = sum(1 for p in dropped if p.area < MIN_GROUND_AREA)
    if verbose and n_dropped:
        print(f"    dropped {n_dropped} sub-{MIN_GROUND_AREA:g} ground pocket(s)")
    ground = unary_union(parts) if parts else ground
    region = ground.difference(barrier) if barrier is not None else ground
    frags = [p for p in getattr(region, "geoms", [region]) if p.area >= MIN_FRAGMENT_AREA]
    if verbose:
        print(f"    components: {len(list(getattr(region, 'geoms', [region])))} "
              f"-> {len(frags)} after dropping sub-{MIN_FRAGMENT_AREA:g} fragments")
    return unary_union(frags) if frags else region


# The waterline, read off the toon rather than chosen.  The F1 panel's third
# number is the toon's own height, and over every recorded pose the extracted
# floors predict it to a median 0.03 (p10 -0.07, p90 +0.12).  On that evidence:
# the deepest DRY ground the toon has ever stood on is the road at -0.50, no
# street pose has ever read below -1.0 at all, and the TTC pond runs to -6.2.
# So -1.0 is not a guess, it is the gap between the two populations.
WATER_Z = -1.0
# Sliver floor.  Below this a "pond" is quantisation noise on a bank, not a
# place a route could meaningfully cross.
MIN_WATER_AREA = 16.0


def low_ground(floors, region, threshold=WATER_Z):
    """Walkable ground whose TOP surface is below ``threshold``: the ponds.

    Every pond in Toontown Central is a horizontal ``CollisionPolygon`` like
    any other floor, so the region derived from the game's own collision data
    includes the water and a field planned over it will happily route a leg
    straight through -- live, on an ordinary ``ttc -> loopylane`` drive, 828
    ticks below z=-3 with the toon waist-deep at (-68.6, 24.5, **-6.158**).
    The graph never had the problem because a drawn corridor simply did not go
    there; the field plans the whole zone, so it has to be told.

    Told, and then not listened to: the field COST built on this was removed on
    2026-08-06 because it did not keep the toon dry -- a cost bends the chosen
    route, and the walkable mask ``GapPlanner`` steers by never had the water
    cut out of it, so nothing pushes a displaced toon back onto land.  This
    output has no consumer today.  It is kept because it is measured and
    because the next attempt (water as a mask keepout) needs exactly it.

    **The surface at a point is the TOPMOST floor over it, never just "a floor
    below the threshold".**  Floors stack -- a bridge over the pond, the bank
    shelf under the lawn -- so testing polygons one at a time calls 29% of the
    TTC playground water, including the ground the toon walks to the tunnels.
    Subtracting the high floors from the low ones is what makes it the SURFACE,
    and it takes the count to the pond and nothing else.

    Returned as ``(depth, polygon)`` pairs; ``depth`` is the deepest
    contributing floor, so a caller can price a pond by how deep it is.
    """
    low = [(z, p) for z, p in floors if z < threshold]
    if not low:
        return []
    high = [p for z, p in floors if z >= threshold]
    water = unary_union([p for _z, p in low])
    if high:
        water = water.difference(unary_union(high))
    water = water.intersection(region)
    out = []
    for part in getattr(water, "geoms", [water]):
        if part.geom_type != "Polygon" or part.area < MIN_WATER_AREA:
            continue
        depths = [z for z, p in low if p.intersects(part)]
        out.append((min(depths) if depths else threshold, part))
    return out


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------


def door_origins(scene, resolver, names=None):
    """Every landmark door: world position, outward normal, building name.

    A landmark's front faces local -Y, so the outward normal is that
    direction turned by the building's heading.  Geometry only -- no region
    needed -- because these double as reachability seeds.

    **``building`` is the game's own name for it, and ``sign`` is the artwork.**
    The name comes from the block number through
    ``building_names.interior_zone`` -- an arithmetic join, not a match -- and
    the reconstructed sign is kept beside it because it is what the player sees
    and it is how a suspicious name gets cross-checked.  ``task_resolver`` must
    match on ``building``: "PAPER AIRPLANES CHEAP!" is the sign of the building
    *Paper Airplanes*, and the seven cinemas have no sign text at all.

    ``building`` is None when the game gives the building no name.  That is a
    real answer, not a gap: every such building in Toontown Central is also
    empty of NPCs, so no task card can name one (see ``building_names``).
    """
    names = names if names is not None else building_names.load()
    branch = scene.zone - scene.zone % 100
    doors = []
    for lm in scene.landmarks:
        node = resolver.node(lm.code)
        if node is None:
            continue
        zone = building_names.interior_zone(branch, lm.block)
        title = names.title(zone, lm.building_type)
        for origin in node.find_all_matches("**/*door_origin*"):
            local = origin.get_pos(node)
            dx, dy = ttr_dna.rotate(local[0], local[1], lm.heading)
            nx, ny = ttr_dna.rotate(0.0, -1.0, lm.heading)
            doors.append({
                "building": title, "sign": lm.sign,
                "block": lm.block, "interior_zone": zone, "code": lm.code,
                "npcs": list(names.npc_names(zone)),
                "origin_node": origin.get_name(), "building_type": lm.building_type,
                "x": round(lm.pos[0] + dx, 2), "y": round(lm.pos[1] + dy, 2),
                "nx": round(nx, 4), "ny": round(ny, 4),
            })
    return doors


# Distances to try when stepping out of a doorway, nearest-to-DOOR_STANDOFF
# first.  A fixed standoff is wrong at both ends: the playground's Bank and
# Toon Hall sit back behind a step, so 4 units still lands on the building.
_STANDOFFS = (4.0, 5.0, 3.0, 6.0, 7.0, 2.5, 8.0, 9.0, 10.0)


def main_body(region):
    """The zone's largest walkable component -- everything drives on it.

    A region has dozens of components: the street, plus every scrap of pavement
    the barrier subtraction pinched off behind a wall.  A door whose approach
    lands in one of those scraps is walkable and unreachable at once, which is
    the worst of both -- ``FieldFollower`` builds a field that never reaches it
    and the leg silently falls back to the graph planner (or, with no graph
    node, fails).
    """
    parts = list(getattr(region, "geoms", [region]))
    return max(parts, key=lambda g: g.area) if parts else region


def resolve_approaches(doors, region, body=None, verbose=True):
    """Give each door a point in front of it that is actually walkable.

    Searches outward along the normal, then inward in case the building's local
    frame is mirrored.  A door with no walkable approach keeps its nominal
    point and is FLAGGED rather than dropped -- a door the region cannot reach
    is a finding about the region, and silently discarding it would hide
    exactly the buildings worth looking at.

    **Within a direction, a standoff on the zone's main body beats a nearer one
    in a pocket** -- and only within: preferring the main body across the sign
    flip would answer "the front of this building is walled off" with a point
    round the BACK.  Measured over all five extracted zones this moves exactly
    one door, Toon Hall's, from a 77-square-unit porch (unreachable from
    anywhere, so a visit there resolved and could not be driven) out to a
    10-unit standoff on the playground proper.  The two gag shops also sit in
    pockets and are deliberately left where they are: no OUTWARD standoff
    reaches the main body, their pockets are connected at raster resolution
    (which is what the follower actually uses), and the Toontown Central one is
    the live-tested gag-shop detour.
    """
    body = body if body is not None else main_body(region)
    pocketed = []
    for d in doors:
        found = None
        for sign in (1.0, -1.0):
            walkable = [
                (dist, (d["x"] + d["nx"] * dist * sign,
                        d["y"] + d["ny"] * dist * sign))
                for dist in _STANDOFFS
                if region.contains(Point((d["x"] + d["nx"] * dist * sign,
                                          d["y"] + d["ny"] * dist * sign)))
            ]
            if not walkable:
                continue
            on_body = [pair for pair in walkable if body.contains(Point(pair[1]))]
            dist, cand = (on_body or walkable)[0]
            found = (cand, sign, dist, bool(on_body))
            break
        if found:
            (cand, sign, dist, on_body) = found
            if sign < 0:
                d["nx"], d["ny"] = -d["nx"], -d["ny"]
            d["approach"] = [round(cand[0], 2), round(cand[1], 2)]
            d["standoff"] = dist
            d["approach_walkable"] = True
            d["approach_on_main_body"] = on_body
            if not on_body:
                pocketed.append(d)
        else:
            d["approach"] = [round(d["x"] + d["nx"] * DOOR_STANDOFF, 2),
                             round(d["y"] + d["ny"] * DOOR_STANDOFF, 2)]
            d["standoff"] = DOOR_STANDOFF
            d["approach_walkable"] = False
            d["approach_on_main_body"] = False
    if verbose and pocketed:
        print(f"    NOTE {len(pocketed)} door approach(es) in a walled-off "
              f"pocket rather than on the main walkable body: "
              f"{[(d['building'] or d['code'])[:24] for d in pocketed]}")
    return doors


# Props whose collision does something the bot cannot handle: walking onto one
# opens a UI or changes zone, and either way the F1 panel goes and the run is
# lost until a watchdog fires.  The DNA NAMES them, which is the whole point --
# the alternative is hand-placed circles that go stale and miss instances (the
# graph knew ONE TTC fishing spot; the DNA has four).
#
# Radius is generous on purpose: the trigger fires anywhere on the boards or
# the gate, and the cost is a few square metres of playground the toon has no
# other reason to occupy.  NOT a z question -- the dock is raised and the party
# gate sits at z 2.6; height identifies neither.
HAZARD_PROPS = {
    "fishing_spot": ("fishing", 14.0),
    "prop_party_gate": ("party_gate", 16.0),
}


def extract_hazards(scene):
    """Named props the router must treat as solid."""
    out = []
    for code, pos, _hpr, _zone in scene.props:
        spec = HAZARD_PROPS.get(code)
        if spec is None:
            continue
        kind, radius = spec
        out.append({"kind": kind, "code": code,
                    "x": round(float(pos[0]), 2), "y": round(float(pos[1]), 2),
                    "r": radius})
    return out


def extract_tunnels(scene, resolver, region):
    """Tunnel mouths.

    ``linktunnel_<hood>_<zone>`` names the destination outright.  The prop's
    own ``pos`` is the MODEL origin, which for the playground tunnels sits
    ~110 units from anywhere a toon can stand; the mouth is the model's
    ``tunnel_origin`` node, and its transform lands within ~5 units of every
    hand-graphed tunnel node.  ``prop_GS_tunnel`` has no such node and falls
    back to the centre of its ``sign_front`` geometry.
    """
    out = []
    for tun in scene.tunnels:
        node = resolver.node(tun.code)
        local = None
        if node is not None:
            origin = node.find("**/tunnel_origin")
            if origin is not None and not origin.is_empty():
                p = origin.get_pos(node)
                local = (p[0], p[1])
            else:
                for cand in ("sign_front", "safe_zone_entrance_front",
                             "neighborhood_tunnel_front"):
                    found = node.find("**/" + cand)
                    if found is None or found.is_empty():
                        continue
                    bounds = found.get_tight_bounds(node)
                    if bounds:
                        local = ((bounds[0][0] + bounds[1][0]) / 2,
                                 (bounds[0][1] + bounds[1][1]) / 2)
                        break
        if local is None:
            print(f"    tunnel {tun.name}: no mouth node, using prop origin")
            local = (0.0, 0.0)
        dx, dy = ttr_dna.rotate(local[0], local[1], tun.heading)
        mx, my = tun.pos[0] + dx, tun.pos[1] + dy
        # ``tunnel_origin`` is the mouth PLANE -- the boundary between the
        # zone's ground and the tunnel's own -- so it lands on the region's
        # edge rather than inside it, and `contains` is false by a hair.  A
        # navigation target has to be somewhere the toon can stand, so step
        # back along the tunnel axis until it is.
        ax, ay = ttr_dna.rotate(0.0, -1.0, tun.heading)
        stand = (mx, my)
        if not region.contains(Point(stand)):
            for sign in (1.0, -1.0):
                for dist in _STANDOFFS:
                    cand = (mx + ax * dist * sign, my + ay * dist * sign)
                    if region.contains(Point(cand)):
                        stand = cand
                        break
                if stand != (mx, my):
                    break
        out.append({
            "name": tun.name, "code": tun.code, "dest_hood": tun.dest_hood,
            "dest_zone": tun.dest_zone, "heading": round(tun.heading, 2),
            "x": round(mx, 2), "y": round(my, 2),
            "approach": [round(stand[0], 2), round(stand[1], 2)],
            "approach_walkable": bool(region.contains(Point(stand))),
        })
    return out


def destination_key(tunnel):
    """Where a tunnel goes, as a key -- derived, never inherited.

    ``linktunnel_tt_2226`` names hood ``tt`` and zone 2226, and 2226's branch
    is 2200, which this extractor writes as ``loopylane``.  A destination in a
    zone nothing has extracted has no such key and falls back to
    ``<hood>_<branch>`` -- ``dd_1100``.

    NOT the bare hood abbreviation, which is what the hand graphs happen to
    call those tunnels and was the first thing tried: Donald's Dock's
    playground has three street tunnels (1101, 1225, 1301) and they would all
    have come out ``dd``, which collapses three destinations into one the
    moment anything looks a tunnel up by name.  The branch keeps them apart and
    costs nothing, since a hand-graphed tunnel keeps its own label anyway.
    """
    zone = tunnel.get("dest_zone", -1)
    hood = (tunnel.get("dest_hood") or "").lower()
    if isinstance(zone, int) and zone >= 0:
        branch = zone - zone % 100
        return ZONE_KEYS.get(branch) or (f"{hood}_{branch}" if hood else None)
    return hood or None


def label_tunnels(tunnels, graph_key):
    """Give every tunnel a ``dest_key``, and a ``label`` the graphs still know.

    The destination has always been free -- ``linktunnel_tt_2226`` says so
    outright -- but the NAME downstream keys on (``street_playgrounds``,
    ``shuttle_labels``, ``_return_leg``, ``_target_point``) was inherited from
    the nearest hand-graphed tunnel node, so a zone with no hand graph got
    ``label=None`` and could not be routed to at all.

    Both are now written, and they are different questions:

    * ``dest_key`` is derived from the DNA and is always present.  It is what a
      newly extracted zone routes on.
    * ``label`` is what THIS repo's graphs call the tunnel, which is
      inconsistent by history -- Silly Street labels the way home ``ttc``,
      Loopy Lane labels the same tunnel ``ttc-tunnel`` -- so it is still
      inherited by position where a hand graph exists.  Renaming those is a
      graph migration, not this change; falling back to ``dest_key`` where no
      graph exists is what makes the migration unnecessary for new zones.
    """
    for tun in tunnels:
        tun["dest_key"] = destination_key(tun)
    try:
        graphs = json.loads((DATA / "graphs.json").read_text())
    except Exception:
        graphs = {}
    nodes = [n for n in graphs.get(graph_key, {}).get("nodes", [])
             if n.get("type") == "tunnel"]
    for tun in tunnels:
        best, best_d = None, 1e9
        for n in nodes:
            d = math.hypot(tun["x"] - n["x"], tun["y"] - n["y"])
            if d < best_d:
                best, best_d = n, d
        inherited = best.get("label") if (best and best_d <= 20.0) else None
        tun["label"] = inherited or tun["dest_key"]
        tun["graph_node_distance"] = round(best_d, 2) if best else None


# --------------------------------------------------------------------------
# serialisation
# --------------------------------------------------------------------------


def region_to_json(region, precision=2):
    polys = []
    for g in getattr(region, "geoms", [region]):
        if g.geom_type != "Polygon":
            continue
        polys.append({
            "exterior": [[round(x, precision), round(y, precision)]
                         for x, y in g.exterior.coords],
            "holes": [[[round(x, precision), round(y, precision)] for x, y in r.coords]
                      for r in g.interiors],
        })
    return polys


def extract_zone(spec, resolver, scene, verbose=True, names=None):
    # The declared zone is what ``ZONE_KEYS`` turns a tunnel's destination into,
    # so a wrong one silently mislabels every tunnel that points here.
    if spec.get("zone") is not None and spec["zone"] != scene.zone:
        raise ValueError(f"{spec['key']}: ZONES says zone {spec['zone']} but "
                         f"{os.path.basename(scene.path)} is zone {scene.zone}")
    if verbose:
        print(f"  {spec['key']}: {len(scene.streets)} street tiles, "
              f"{len(scene.landmarks)} landmarks, {len(scene.flats)} flats, "
              f"{len(scene.props)} props, {len(scene.tunnels)} tunnels")
    ground, barrier, obstacles, floors = build_region(
        scene, spec, resolver, verbose=verbose)

    doors = door_origins(scene, resolver, names)
    seeds = [Point(x, y) for (kind, x, y, _z, _b) in scene.suit_points.values()
             if kind == "STREET_POINT"]
    seeds += [Point(t.pos[0], t.pos[1]) for t in scene.tunnels]
    seeds += [Point(d["x"], d["y"]) for d in doors]
    region = keep_reachable(ground, barrier, seeds, verbose=verbose)
    region = region.simplify(0.01, preserve_topology=True)

    body = main_body(region)
    resolve_approaches(doors, region, body, verbose=verbose)
    tunnels = extract_tunnels(scene, resolver, region)
    hazards = extract_hazards(scene)
    water = low_ground(floors, region)
    label_tunnels(tunnels, spec["key"])

    payload = {
        "key": spec["key"],
        "zone": scene.zone,
        "kind": spec["kind"],
        "hood": spec["hood"],
        "source": {"dna": os.path.basename(scene.path), "tool": "tools/extract_world.py",
                   "toon_radius": TOON_RADIUS, "door_standoff": DOOR_STANDOFF,
                   "water_z": WATER_Z,
                   "names": (names or building_names.load()).source.get("fetched", "")},
        "bounds": [round(v, 2) for v in region.bounds],
        "area": round(region.area, 1),
        "walkable": region_to_json(region),
        # Walkable, and the toon should not choose to walk it: ponds.  A COST
        # to the field, never a hole -- see world_region.WalkableRegion.
        "low_ground": [dict(depth=round(depth, 2), **poly)
                       for depth, part in water
                       for poly in region_to_json(part)],
        "doors": doors,
        "tunnels": tunnels,
        "hazards": hazards,
        "obstacles": [
            {"kind": o["kind"],
             **({"a": [round(o["a"][0], 2), round(o["a"][1], 2)],
                 "b": [round(o["b"][0], 2), round(o["b"][1], 2)]} if o["kind"] == "capsule"
                else {"c": [round(o["c"][0], 2), round(o["c"][1], 2)]}),
             "r": round(o["r"], 2)}
            for o in obstacles],
        "battle_cells": [{"x": round(x, 2), "y": round(y, 2), "w": w, "h": h}
                         for (x, y, w, h, _z) in scene.battle_cells],
    }
    if verbose:
        print(f"    walkable area {region.area:,.0f}  doors {len(doors)}  "
              f"tunnels {len(tunnels)}  obstacles {len(obstacles)}  "
              f"battle cells {len(scene.battle_cells)}")
        if water:
            print(f"    low ground (z < {WATER_Z}): {len(water)} pool(s), "
                  f"{sum(p.area for _d, p in water):,.0f} sq units, "
                  f"deepest {min(d for d, _p in water):.2f}")
        bad = [d for d in doors if not d["approach_walkable"]]
        if bad:
            print(f"    NOTE {len(bad)} door approach point(s) not on walkable ground: "
                  f"{[(d['building'] or d['code'])[:24] for d in bad]}")
        # An unnamed door is expected, not a failure -- but an unnamed door with
        # an NPC behind it would be a task the bot could never route, so the two
        # are counted apart.
        unnamed = [d for d in doors if not d["building"]]
        peopled = [d for d in unnamed if d["npcs"]]
        print(f"    named {len(doors) - len(unnamed)}/{len(doors)} doors"
              + (f"; {len(unnamed)} unnamed" if unnamed else "")
              + (f", of which {len(peopled)} HAVE an NPC -- these need a name "
                 f"from somewhere: {[d['block'] for d in peopled]}" if peopled else ""))
        off = [t for t in tunnels if not body.contains(Point(t["approach"]))]
        if off:
            print(f"    NOTE {len(off)} tunnel approach(es) off the main "
                  f"walkable body: {[t.get('label') or t['name'] for t in off]}")
        for t in tunnels:
            print(f"    tunnel -> {t['dest_hood']}/{t['dest_zone']} at "
                  f"({t['x']}, {t['y']}) dest_key={t.get('dest_key')} "
                  f"label={t.get('label')} "
                  f"graph_delta={t.get('graph_node_distance')}")
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ttr", help="Toontown Rewritten install directory")
    ap.add_argument("--zone", action="append", help="only this graph key (repeatable)")
    ap.add_argument("--plot", action="store_true", help="also write a PNG per zone")
    ap.add_argument("--out", default=str(WORLD_DIR))
    args = ap.parse_args(argv)

    mount(args.ttr)
    print(f"DNA cache: {DNA_CACHE}")
    ttr_dna.extract_dna(str(DNA_CACHE), args.ttr)

    os.makedirs(args.out, exist_ok=True)
    names = building_names.load()
    print(f"Building names: {names} ({names.source.get('origin', 'MISSING')})")
    resolvers: dict[str, CodeResolver] = {}
    written = []
    for spec in ZONES:
        if args.zone and spec["key"] not in args.zone:
            continue
        hood = spec["hood"]
        if hood not in resolvers:
            files = [str(DNA_CACHE / n) for n in ttr_dna.HOOD_STORAGE[hood]]
            resolvers[hood] = CodeResolver(ttr_dna.Storage(files))
        scene = ttr_dna.parse_scene(str(DNA_CACHE / spec["dna"]))
        payload = extract_zone(spec, resolvers[hood], scene, names=names)
        path = os.path.join(args.out, spec["key"] + ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        size = os.path.getsize(path) / 1024.0
        print(f"    -> {path} ({size:,.0f} KB)")
        written.append(path)

    if args.plot:
        from tools.plot_world import plot_all
        plot_all([spec["key"] for spec in ZONES
                  if not args.zone or spec["key"] in args.zone], args.out)
    return written


if __name__ == "__main__":
    main()
