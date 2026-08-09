"""What places exist, and how a toon WALKS between them.

``data/world/<key>.json`` read as an index rather than as geometry: the key,
the human name, what kind of place it is, and every tunnel out of it with the
key of the zone on the other side.  That is the whole of Toontown's walking
topology -- every hood, every Cog HQ entrance and every minigame hub is
reachable on foot, and the DNA names all of them (docs/CROSS_TOONTOWN.md).

**Why this module exists at all.** Four tables in four modules used to spell
out ``{"Toontown Central": "ttc"}``, deliberately duplicated so the driving
path adds no import -- and every one of them was the reason a second hood
could not be routed to.  They are still four tables, because the import-order
discipline they were written for is still real; each is now a DERIVATION of
the one rule here.  Adding a zone is a ``tools/extract_world.ZONES`` entry and
a re-run, exactly as it is for the geometry.

**It is a LEAF.**  stdlib plus :mod:`ttbot.paths`, nothing else -- no cv2, no
numpy, no networkx, no graph, no resolver.  ``ttbot/`` is layered
(navigation <- mission <- tasks) and this is asked from every layer, so it
must be safe to import from all of them, including at module scope.  It reads
the same committed JSON :class:`~ttbot.navigation.world_region.WalkableRegion`
does, but it never rasterises anything: that module builds a distance
transform over the whole zone on construction, and the questions here are
"what is this place called" and "where does that tunnel go".

**A zone is here whether or not it has a hand graph.**  That is the point:
``graphs.json`` covers six zones and the extraction covers thirty, and a
street known only to the extraction is still a street a route may cross.
Whether a leg can be DRIVEN in it is a different question and lives in
``task_missions``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ttbot.paths import DATA

WORLD_DIR = DATA / "world"

# What ``kind`` a payload carries, as far as anything here cares.  ``street``
# and ``interior`` exist too and are simply not either of these.
PLAYGROUND_KIND = "playground"
# A place that is neither a playground nor one of its streets: Goofy Speedway,
# the golf hub, a Cog HQ courtyard.  Walkable, standable, and a toon can end up
# in one -- FM-66 stranded one in Goofy Speedway -- so they are indexed like
# anywhere else.
HUB_KINDS = ("hub", "cog_hq")


@dataclass(frozen=True)
class Tunnel:
    """One tunnel mouth: what it is called here, and where it comes out.

    ``dest_key`` is DERIVED from the DNA (``linktunnel_tt_2226`` -> zone 2226
    -> branch 2200 -> ``loopylane``), so it is always right and always
    present once the far side is extracted.  ``label`` is what THIS repo's
    hand graphs happen to call the same tunnel, which is inconsistent by
    history -- Silly Street labels the way home ``ttc`` and Loopy Lane labels
    the same tunnel ``ttc-tunnel``, and Alto Avenue labels its LOOPY LANE
    tunnel ``ttc``.  So routing keys on ``dest_key`` and only the leg TARGET
    consults the label.
    """

    dest_key: str | None
    label: str | None
    approach: tuple[float, float] | None
    name: str = ""


@dataclass(frozen=True)
class Zone:
    """One extracted place."""

    key: str
    name: str
    kind: str
    hood: str
    zone: int
    tunnels: tuple[Tunnel, ...] = ()

    @property
    def is_playground(self) -> bool:
        return self.kind == PLAYGROUND_KIND

    def tunnel_to(self, dest_key: str) -> Tunnel | None:
        """The tunnel out of here that comes out in ``dest_key``, or None."""
        for tunnel in self.tunnels:
            if tunnel.dest_key == dest_key:
                return tunnel
        return None


_CACHE: dict[str, dict[str, Zone]] = {}


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def zones(world_dir: Path | str = WORLD_DIR) -> dict[str, Zone]:
    """``{key: Zone}`` for every extracted OUTDOOR zone.

    Interiors are excluded: a building's inside has no tunnels, is not a place
    a walking route passes through, and its key is a LAYOUT rather than a
    location -- ``indoor1`` names every L-shaped room in the game at once.

    Cached on the directory, like every other reader of ``data/world/``: it is
    committed data that only ``tools/extract_world.py`` writes, offline, once
    per game patch.
    """
    cache_key = str(world_dir)
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    out: dict[str, Zone] = {}
    try:
        paths = sorted(Path(world_dir).glob("*.json"))
    except OSError:
        paths = []
    for path in paths:
        data = _read(path)
        if not data or data.get("kind") == "interior":
            continue
        key = data.get("key") or path.stem
        tunnels = tuple(
            Tunnel(
                dest_key=t.get("dest_key"),
                label=t.get("label"),
                approach=((float(t["approach"][0]), float(t["approach"][1]))
                          if t.get("approach") and len(t["approach"]) >= 2
                          else None),
                name=t.get("name", ""),
            )
            for t in data.get("tunnels", ())
        )
        out[key] = Zone(
            key=key,
            # A payload written before ``name`` existed falls back to its key,
            # which is wrong-looking rather than crashing -- the same choice
            # ``building_names`` makes for an unresolved symbol.
            name=data.get("name") or key,
            kind=data.get("kind", ""),
            hood=data.get("hood", ""),
            zone=int(data.get("zone", 0) or 0),
            tunnels=tunnels,
        )
    _CACHE[cache_key] = out
    return out


def zone(key: str | None, world_dir: Path | str = WORLD_DIR) -> Zone | None:
    return zones(world_dir).get(key) if key else None


def playground_keys(world_dir: Path | str = WORLD_DIR) -> frozenset[str]:
    """Every extracted playground's graph key."""
    return frozenset(k for k, z in zones(world_dir).items() if z.is_playground)


def playground_names(world_dir: Path | str = WORLD_DIR) -> dict[str, str]:
    """``{key: display name}`` for every extracted playground.

    The display name is the string ``task_vocab`` uses, because that is the
    closed vocabulary the Shticker book's "You are in:" box is matched
    against -- so this is also, read the other way, the book's own
    name -> key table.
    """
    return {k: z.name for k, z in sorted(zones(world_dir).items())
            if z.is_playground}


def parent_playgrounds(world_dir: Path | str = WORLD_DIR) -> dict[str, str]:
    """``{zone key: playground key}`` for everything hanging off a playground.

    A playground's tunnels lead to its own streets and, twice, to a neighbour
    HUB (Toontown Central -> Goofy Speedway, Donald's Dock -> Acorn Acres), so
    "belongs to this playground" is *the far side is not itself a playground*.
    The hubs are deliberately included: Goofy Speedway is where FM-66 stranded
    a toon with nothing in the bot able to get it out, and the whole answer to
    that is that one tunnel puts it back in Toontown Central.

    Nothing is hand-listed and nothing is inherited from a hand graph, which
    matters because the hand labels disagree with the geometry on at least one
    tunnel: Alto Avenue's is labelled ``ttc`` and comes out in Loopy Lane.
    """
    known = zones(world_dir)
    out: dict[str, str] = {}
    for key, place in sorted(known.items()):
        if not place.is_playground:
            continue
        for tunnel in place.tunnels:
            dest = tunnel.dest_key
            if not dest or dest == key:
                continue
            far = known.get(dest)
            if far is not None and far.is_playground:
                continue
            out.setdefault(dest, key)
    return out


def playground_of(key: str | None, world_dir: Path | str = WORLD_DIR) -> str | None:
    """The playground ``key`` hangs off (itself, if it IS one), or None."""
    if not key:
        return None
    if key in playground_keys(world_dir):
        return key
    return parent_playgrounds(world_dir).get(key)


def neighbours(key: str, world_dir: Path | str = WORLD_DIR) -> tuple[str, ...]:
    """Every zone reachable from ``key`` by ONE tunnel, extracted ones only.

    A destination nothing has extracted is dropped rather than named: a route
    that steps into a zone with no walkable region is a route the bot cannot
    drive, and truncating silently is what §4 of docs/CROSS_TOONTOWN.md asks
    this not to do -- see :func:`route`, which reports the hop it could not
    make.
    """
    known = zones(world_dir)
    place = known.get(key)
    if place is None:
        return ()
    seen: list[str] = []
    for tunnel in place.tunnels:
        dest = tunnel.dest_key
        if dest and dest != key and dest in known and dest not in seen:
            seen.append(dest)
    return tuple(seen)


def route(start: str, goal: str,
          world_dir: Path | str = WORLD_DIR) -> tuple[str, ...] | None:
    """The shortest walking route ``start`` -> ``goal``, zone keys included.

    ``(start, ..., goal)``, so a one-element result means "already there" and a
    two-element one means a single tunnel.  None means there is no walk, which
    is a real answer and not only a data gap: **a Cog HQ courtyard is a one-way
    door.**  You enter one from Oak Street / Polar Place / Pajama Place / the
    golf hub, and not one of the four ships an outbound ``linktunnel`` -- so a
    route may END in one and can never pass THROUGH one.  That falls out of the
    edges rather than being written down here.

    Breadth-first, so the route is minimal in TUNNEL CROSSINGS.  That is the
    right cost function and not merely the easy one: a crossing is a loading
    screen plus the length of a street past every cog on it, and the streets do
    not differ enough for a distance model to beat counting them.
    """
    known = zones(world_dir)
    if start not in known or goal not in known:
        return None
    if start == goal:
        return (start,)
    frontier = [start]
    came_from: dict[str, str | None] = {start: None}
    while frontier:
        nxt: list[str] = []
        for key in frontier:
            for dest in neighbours(key, world_dir):
                if dest in came_from:
                    continue
                came_from[dest] = key
                if dest == goal:
                    path = [goal]
                    while came_from[path[-1]] is not None:
                        path.append(came_from[path[-1]])
                    return tuple(reversed(path))
                nxt.append(dest)
        frontier = nxt
    return None


def unreachable_reason(start: str, goal: str,
                       world_dir: Path | str = WORLD_DIR) -> str:
    """Why :func:`route` said None -- a sentence for a dashboard/console.

    Names the missing END rather than a hop, because with the whole game
    extracted the only two ways to get None are a zone this repo has never
    extracted and a zone with no way out (see :func:`route`).
    """
    known = zones(world_dir)
    missing = [k for k in (start, goal) if k not in known]
    if missing:
        return (f"{' and '.join(missing)} has not been extracted "
                f"(tools/extract_world.py)")
    if not neighbours(start, world_dir):
        return (f"{known[start].name} has no tunnel out of it in the game's "
                f"own data -- there is no walking route from there")
    return (f"no chain of tunnels connects {known[start].name} to "
            f"{known[goal].name}")


def display_name(key: str | None, world_dir: Path | str = WORLD_DIR) -> str | None:
    place = zone(key, world_dir)
    return place.name if place is not None else None
