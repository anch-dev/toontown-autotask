"""The zone's real walkable area, as a thing steering can ask questions of.

Loads ``data/world/<key>.json`` (written offline by ``tools/extract_world.py``
from the game's own collision geometry) and answers the two questions the
steering layers already ask of a ``CorridorArea``:

    area.contains(point)        -> bool
    area.boundary_margin(point) -> float

That is the whole integration surface.  ``GapPlanner._wall_blocks`` builds its
per-bin wall histogram out of ``any(area.contains(p) for area in
context.walkable)`` and never looks inside an area, so handing it a
``WalkableRegion`` instead of a tuple of drawn rectangles changes what the
histogram SEES without changing a line of the histogram.  Cog avoidance,
``AvoidanceState``, the recorder, replay and the visualizer are all untouched.

**Why a raster and not the polygon.**  A shapely ``contains`` on a 3 000-vertex
multipolygon costs ~40 us; VFH probes two points per bearing bin, and the bins
plus the follower's cruise gate come to ~90 queries a tick, which is 4 ms of
the loop's ~33 ms budget spent asking where the pavement is.  A 1-unit
occupancy grid answers in a numpy index -- ~1 us -- and a Silly Street grid is
400x610, under a megabyte.  The cost of the raster is quantisation: a point
within half a cell of the boundary can read either way, which is far below the
OCR's own noise and an order of magnitude below the toon radius the region is
already inset by.

``clearance`` comes free with it: one ``cv2.distanceTransform`` over the mask
gives the distance to the nearest blocked cell at every point, which is what
``boundary_margin`` returns and what the flow field's wall-avoidance cost is
shaped by.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ttbot.paths import DATA

WORLD_DIR = DATA / "world"

# One world unit per cell.  The toon walks ~20 units/s and the tightest real
# gap on any TTC street is a ~10-unit doorway, so a 1-unit cell resolves every
# passage that matters while keeping the biggest zone under a megabyte.
DEFAULT_CELL = 1.0
# Cells of margin around the zone's bounds, so a query just outside the world
# still lands in the array instead of raising.
PAD_CELLS = 4


Point = tuple[float, float]


class Hazard:
    """A named prop the router must treat as solid.

    Walking onto one opens a UI (the fishing rod, the party gate) or changes
    zone, and either way the F1 panel goes and the run is lost until a
    watchdog fires.  These are extracted from the DNA by name -- see
    ``tools/extract_world.HAZARD_PROPS`` -- not inferred from geometry, and
    NOT from height: the dock is a raised platform and the gate sits above
    ground level, so z identifies neither.
    """

    __slots__ = ("kind", "code", "x", "y", "r")

    def __init__(self, kind="", code="", x=0.0, y=0.0, r=0.0):
        self.kind, self.code = kind, code
        self.x, self.y, self.r = float(x), float(y), float(r)

    @property
    def center(self):
        return (self.x, self.y)

    def __repr__(self):
        return f"<Hazard {self.kind} ({self.x:.1f},{self.y:.1f}) r={self.r:.0f}>"


@dataclass(frozen=True)
class Door:
    """A building door: where it is, which way is out, where to stand.

    ``building`` is the name the GAME uses -- what a task card prints -- joined
    to this door by block number through ``tools/building_names.py``.  ``sign``
    is the artwork above it, reconstructed from the DNA, and is deliberately
    NOT what anything matches on: the sign of *Paper Airplanes* reads "PAPER
    AIRPLANES CHEAP!" and the seven cinemas have no sign text at all.

    ``building`` is None for a building the game does not name.  Every such
    door in Toontown Central has ``npcs`` empty too, so nothing can ever be
    sent there; keeping the pair together is what makes that checkable.
    """

    building: str | None
    x: float
    y: float
    nx: float
    ny: float
    approach: Point
    code: str = ""
    block: int = -1
    building_type: str = ""
    sign: str = ""
    interior_zone: int | None = None
    npcs: tuple[str, ...] = ()
    # Which interior LAYOUT is behind this door (``indoor0``/``indoor1``/
    # ``indoor2``), derived offline from the interior zone --
    # ``tools/extract_world.interior_shell_for_zone``.  This is the answer
    # ``indoor_visit.match_interior`` otherwise spends the toon's first indoor
    # pose working out, and it is available before the toon has moved.
    interior_shell: str | None = None

    @property
    def position(self) -> Point:
        return (self.x, self.y)


@dataclass(frozen=True)
class Tunnel:
    """A zone portal.

    ``dest_key`` is derived from the DNA (``linktunnel_tt_2226`` -> the zone
    this repo extracts as ``loopylane``) and is always present.  ``label`` is
    what the hand graphs call it, which is inconsistent by history -- Silly
    Street says ``ttc``, Loopy Lane says ``ttc-tunnel`` for the same tunnel --
    and falls back to ``dest_key`` where no hand graph exists, which is what
    lets a newly extracted zone be routed to at all.
    """

    label: str | None
    dest_hood: str
    dest_zone: int
    x: float
    y: float
    approach: Point
    dest_key: str | None = None

    @property
    def position(self) -> Point:
        return (self.x, self.y)


class WalkableRegion:
    """Occupancy + clearance raster for one zone."""

    def __init__(self, key, polygons, bounds, cell=DEFAULT_CELL,
                 doors=(), tunnels=(), obstacles=(), battle_cells=(), zone=0, kind="",
                 hazards=(), labels=None):
        self.key = key
        self.zone = zone
        self.kind = kind
        self.cell = float(cell)
        self.polygons = polygons
        self.doors = tuple(doors)
        self.tunnels = tuple(tunnels)
        self.obstacles = tuple(obstacles)
        self.hazards = tuple(hazards)
        self.battle_cells = tuple(battle_cells)
        # Named points inside the zone: an INTERIOR's ``exit`` / ``npc`` /
        # ``expected-spawn``, derived from the shipped model's own origin nodes
        # (``tools/extract_world.extract_interior``).  Empty for a street,
        # which names its destinations with doors and tunnels instead.  The
        # keys are ``graph_io``'s interior label vocabulary verbatim, so a
        # ``LabelTarget`` resolves against either source with the same string.
        self.labels = dict(labels or {})

        x0, y0, x1, y1 = bounds
        # Kept (it used to be consumed and dropped) because "how big is this
        # zone" is a question with consumers outside the raster: the dashboard
        # fits its map column to it, and a 20-unit room and a 700-unit street
        # cannot share one viewport rule.
        self.bounds = (float(x0), float(y0), float(x1), float(y1))
        self.origin = (x0 - PAD_CELLS * self.cell, y0 - PAD_CELLS * self.cell)
        width = int(math.ceil((x1 - x0) / self.cell)) + 2 * PAD_CELLS
        height = int(math.ceil((y1 - y0) / self.cell)) + 2 * PAD_CELLS
        self.shape = (height, width)

        mask = np.zeros(self.shape, dtype=np.uint8)
        for poly in polygons:
            ext = self._to_px(poly["exterior"])
            if len(ext) >= 3:
                cv2.fillPoly(mask, [ext], 1)
            for hole in poly["holes"]:
                px = self._to_px(hole)
                if len(px) >= 3:
                    cv2.fillPoly(mask, [px], 0)
        self.mask = mask
        # Distance (in cells) from every walkable cell to the nearest blocked
        # one; scaled to world units on read.
        self._clearance = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * self.cell

        # NOTHING here reads water, and since 2026-08-09 nothing has to: the
        # named ponds and Donald's Dock harbour are already ABSENT from
        # ``walkable``, cut at extraction time with a shore
        # (``extract_world.WATER_FLOORS``), so they are a hole in this mask
        # exactly like a wall and ``GapPlanner`` pushes a displaced toon back
        # out of them.  That is the layer a COST could never be: pricing the
        # water up in the field was tried on 2026-08-06 and did not keep the
        # toon dry, because a cost bends the chosen route and nothing bends the
        # follower's own +/-15-20 unit wander.
        #
        # ``low_ground`` still rides in the payload and still has no consumer.
        # It is no longer "the ponds": it is the ponds the DNA does not NAME,
        # which is Toontown Central's and Acorn Acres' (both baked into the
        # terrain mesh).  TTC's is the one the toon has waded through and
        # walked back out of, so it is cosmetic where the harbour was fatal --
        # see docs/CROSS_TOONTOWN.md before cutting it too.

    # -- construction ------------------------------------------------------

    def _to_px(self, points):
        ox, oy = self.origin
        return np.array([[int(round((x - ox) / self.cell)),
                          int(round((y - oy) / self.cell))] for x, y in points],
                        dtype=np.int32)

    @classmethod
    def load(cls, key, world_dir=None, cell=DEFAULT_CELL):
        path = Path(world_dir or WORLD_DIR) / f"{key}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data, cell=cell)

    @classmethod
    def from_dict(cls, data, cell=DEFAULT_CELL):
        doors = [Door(building=d.get("building") or None, x=d["x"], y=d["y"],
                      nx=d.get("nx", 0.0), ny=d.get("ny", 0.0),
                      approach=tuple(d.get("approach", (d["x"], d["y"]))),
                      code=d.get("code", ""), block=d.get("block", -1),
                      building_type=d.get("building_type", ""),
                      sign=d.get("sign", ""),
                      interior_zone=d.get("interior_zone"),
                      npcs=tuple(d.get("npcs", ())),
                      interior_shell=d.get("interior_shell"))
                 for d in data.get("doors", ())]
        tunnels = [Tunnel(label=t.get("label"), dest_hood=t.get("dest_hood", ""),
                          dest_zone=t.get("dest_zone", -1), x=t["x"], y=t["y"],
                          approach=tuple(t.get("approach", (t["x"], t["y"]))),
                          dest_key=t.get("dest_key"))
                   for t in data.get("tunnels", ())]
        return cls(key=data["key"], polygons=data["walkable"], bounds=data["bounds"],
                   cell=cell, doors=doors, tunnels=tunnels,
                   hazards=[Hazard(kind=h.get("kind", ""), code=h.get("code", ""),
                                   x=h["x"], y=h["y"], r=h.get("r", 12.0))
                            for h in data.get("hazards", ())],
                   obstacles=data.get("obstacles", ()),
                   battle_cells=data.get("battle_cells", ()),
                   zone=data.get("zone", 0), kind=data.get("kind", ""),
                   labels={name: (float(p[0]), float(p[1]))
                           for name, p in (data.get("labels") or {}).items()
                           if p is not None})

    # -- grid <-> world ----------------------------------------------------

    def to_cell(self, point) -> tuple[int, int]:
        ox, oy = self.origin
        return (int((point[1] - oy) / self.cell), int((point[0] - ox) / self.cell))

    def to_world(self, row, col) -> Point:
        ox, oy = self.origin
        return (ox + (col + 0.5) * self.cell, oy + (row + 0.5) * self.cell)

    def in_bounds(self, row, col) -> bool:
        return 0 <= row < self.shape[0] and 0 <= col < self.shape[1]

    # -- the CorridorArea surface -----------------------------------------

    def with_keepout(self, circles):
        """A copy with ``(x, y, radius)`` discs cut out of the walkable mask.

        Used for hazards that are walkable ground the toon must not choose to
        stand on -- the FISHING DOCK above all.  Stepping onto the boards
        raises the fishing UI, which covers the F1 panel, and the bot then
        reads a toon it cannot locate: the graph corridors never came near the
        pond, but a region is the WHOLE playground and the dock is part of it.

        Cut from the mask rather than merely priced up in the field, because
        the mask is also what ``GapPlanner`` builds its wall histogram from --
        so a dock becomes a wall the cog avoider will not steer into either,
        not just a cell the route prefers to skip.  A leg that is TARGETING
        the dock (a fishing task) simply does not apply the keepout.
        """
        circles = [c for c in circles if c and c[2] > 0]
        if not circles:
            return self
        clone = object.__new__(WalkableRegion)
        clone.__dict__.update(self.__dict__)
        mask = self.mask.copy()
        for (x, y, radius) in circles:
            row, col = self.to_cell((x, y))
            rad = max(1, int(round(radius / self.cell)))
            cv2.circle(mask, (col, row), rad, 0, -1)
        clone.mask = mask
        clone._clearance = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * self.cell
        clone.keepout = tuple(circles)
        return clone

    def contains(self, point, *, longitudinal_inset: float = 0.0) -> bool:
        """Whether the toon's CENTRE may be here.

        ``longitudinal_inset`` exists on ``CorridorArea`` to shrink a corridor
        along its own axis; a region has no axis, so it is accepted (callers
        pass it positionally nowhere, but the protocol includes it) and has no
        effect.
        """
        row, col = self.to_cell(point)
        if not self.in_bounds(row, col):
            return False
        return bool(self.mask[row, col])

    def boundary_margin(self, point) -> float:
        """Distance from ``point`` to the nearest non-walkable cell, in units."""
        row, col = self.to_cell(point)
        if not self.in_bounds(row, col):
            return 0.0
        return float(self._clearance[row, col])

    # ``clearance`` reads better at the call sites that are asking about room
    # rather than about a boundary; same number.
    clearance = boundary_margin

    # -- helpers -----------------------------------------------------------

    def nearest_walkable(self, point, max_radius: float = 30.0) -> Point | None:
        """The closest place the toon could actually be.

        Used when a pose reads just outside the region -- OCR noise, a wedge
        against geometry, the half-cell quantisation -- so the planner has
        somewhere to plan FROM instead of refusing the tick.  The old
        graph-based planner's answer to that situation was ``OffGraphError``
        and a trip through RECOVER_LOCALIZATION.
        """
        if self.contains(point):
            return point
        row, col = self.to_cell(point)
        steps = int(math.ceil(max_radius / self.cell))
        best, best_d2 = None, None
        for radius in range(1, steps + 1):
            for dr in range(-radius, radius + 1):
                for dc in (-radius, radius) if abs(dr) != radius else range(-radius, radius + 1):
                    r, c = row + dr, col + dc
                    if not self.in_bounds(r, c) or not self.mask[r, c]:
                        continue
                    world = self.to_world(r, c)
                    d2 = (world[0] - point[0]) ** 2 + (world[1] - point[1]) ** 2
                    if best_d2 is None or d2 < best_d2:
                        best, best_d2 = world, d2
            if best is not None:
                return best
        return None

    @property
    def named_doors(self) -> tuple[Door, ...]:
        """The doors a task can actually name.  Unnamed ones have no NPC."""
        return tuple(d for d in self.doors if d.building)

    def door_by_building(self, name: str, near: Point | None = None) -> Door | None:
        """The door of a building, optionally the one closest to ``near``.

        ``near`` is not decoration: **a building can have more than one door**,
        and answering with whichever is first in the file is a real error, not
        a tie.  Toontown Central's Toon HQ has two door origins 19 units apart,
        and the one the hand graph recorded -- the one every live run has
        walked through -- is the second.  Callers that know where the door is
        meant to be (a leg targeting a graph node) pass it.
        """
        want = _normalise(name)
        if not want:
            return None
        exact, loose = [], []
        for door in self.doors:
            have = _normalise(door.building)
            if not have:
                continue
            if have == want:
                exact.append(door)
            elif want in have or have in want:
                loose.append(door)
        if not exact and not loose:
            return None
        if not exact:
            shortest = min(len(_normalise(d.building)) for d in loose)
            exact = [d for d in loose if len(_normalise(d.building)) == shortest]
        if near is None or len(exact) == 1:
            return exact[0]
        return min(exact, key=lambda d: (d.x - near[0]) ** 2 + (d.y - near[1]) ** 2)

    def point_by_label(self, label: str) -> Point | None:
        """A named point in this zone, or None.

        Today this is an interior's ``exit`` / ``npc`` / ``expected-spawn``.
        It answers the same question a hand graph's labelled node does, and it
        answers it BETTER for exactly the reason the region exists: the
        extracted point is chosen against the walkable mask, so it can be
        seeded as a flow-field goal, where a node hand-placed by standing
        somewhere may not be -- Toon HQ's graphed ``npc`` sits inside the
        counter and its ``exit`` 4.9 units outside the room, and a field seeded
        at either is unreachable from everywhere.
        """
        point = self.labels.get(label)
        return tuple(point) if point else None

    def tunnel_by_label(self, label: str) -> Tunnel | None:
        """A tunnel by the hand graph's label OR by its derived destination.

        Both, because the two vocabularies coexist for as long as the hand
        graphs do: Loopy Lane's graph labels the way home ``ttc-tunnel`` while
        the DNA says the destination is ``ttc``, and a caller holding either
        one is asking the same question.  Checked in that order so an existing
        graph label always wins.
        """
        for tunnel in self.tunnels:
            if tunnel.label == label:
                return tunnel
        for tunnel in self.tunnels:
            if tunnel.dest_key and tunnel.dest_key == label:
                return tunnel
        return None

    def __repr__(self):
        return (f"<WalkableRegion {self.key} zone={self.zone} "
                f"{self.shape[1]}x{self.shape[0]} cells @{self.cell} "
                f"doors={len(self.doors)} tunnels={len(self.tunnels)}>")


def _normalise(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


_CACHE: dict[tuple[str, float], WalkableRegion] = {}


def load_region(key, world_dir=None, cell=DEFAULT_CELL) -> WalkableRegion | None:
    """Cached loader.  Returns None when the zone has no extracted world."""
    ck = (key, cell)
    if ck not in _CACHE:
        try:
            _CACHE[ck] = WalkableRegion.load(key, world_dir, cell)
        except (OSError, KeyError, ValueError):
            return None
    return _CACHE[ck]


def available_zones(world_dir=None) -> list[str]:
    base = Path(world_dir or WORLD_DIR)
    if not base.exists():
        return []
    return sorted(p.stem for p in base.glob("*.json"))
