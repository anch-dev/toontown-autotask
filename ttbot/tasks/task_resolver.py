"""Resolve a :class:`~task_reader.Task` into a navigable destination.

A ``Task`` says *what* to do ("defeat 6 Bloodsuckers", "visit the building
'Jest for Laughs' on Loopy Lane").  :class:`ResolvedDestination` says *where*:
a playground + street (a graphs.json graph key) and a concrete target -- a
shop DOOR (node id + building name), a COG spec to farm, a TUNNEL, or NONE.

Resolution rules
----------------
* **VISIT / DELIVER** -- ``task.location`` carries the street + building.  The
  street is mapped to a zone key; the building is fuzzy-matched (task_vocab
  conventions) against the doors that zone is known to have.  A decisive match
  -> DOOR.  When the task has a building but no street, every known zone's
  doors are searched.  A delivery is a visit that happens to be carrying
  something: the destination is the same door, and handing the item over is
  part of the NPC conversation, which is the user's half either way.

  **The door names come from the EXTRACTED WORLD first, the hand graph second**
  (``data/world/<key>.json``, written by ``tools/extract_world.py`` from the
  game's own building table -- see ``tools/building_names.py``).  The graph's
  names are a human's typing against a shop sign and they are wrong in places
  the card is not: "Monkey Tracks" for *Monkey Tricks*, "Shortle Cafe" for
  *Chortle Cafe*, "Rubber Chicken Sandwhiches", and "Now Playing Steamboat
  Willie" -- a marquee -- for the building the game calls *Toontown Playhouse*.
  They are also INCOMPLETE: the Toontown Central playground hand-graphs two
  doors, and the extraction names nine, which is what makes the Library, the
  Bank, the School House, Toon Hall, the Clothing Shop and the Pet Shop
  routable at all.  A graph door the extraction does not know is still searched
  and still wins on its own merits, so nothing that resolved before stops
  resolving.

  A matched door carries BOTH a ``door_point`` (the extracted approach, which
  is by construction somewhere the toon can stand) and, when the hand graph has
  a node within :data:`DOOR_NODE_MATCH_UNITS` of it, that node.  The node is
  what the indoor pipeline keys its spawn table on and what the door guard
  whitelists, so it is kept wherever it exists; the point is what lets a door
  with no node be driven to at all.
* **DEFEAT_COG** -- if the task pins a street, use it; otherwise pick the best
  street for the cog's department from ``street_cog_spawns.json`` (e.g. a
  Lawbot task -> Loopy Lane, 70% Lawbot).  Target = COG spec.  That table now
  covers all seventeen streets, derived from the game's own ``SuitHoodInfo``
  (``tools/street_cog_spawns.py``), so the choice is constrained to the toon's
  OWN hood first -- Polar Place is 85% Lawbot at levels 7-9, which is a fight a
  Toontown Central toon should not be walked five zones to lose.
* **RECOVER** -- resolves exactly like DEFEAT_COG (the item drops from
  defeating those cogs).
* **RECOVER_ACTIVITY** -- "by: Fishing" and friends.  No cog drops the item, so
  there is no street to farm; the destination is a **DOCK** in a playground and
  the mission is the fishing loop (:mod:`fishing_session`, FISHING.md).  Only
  activities the bot can actually do resolve -- ``vocab.SUPPORTED_ACTIVITIES``
  -- and every other "by:" card is still NONE with a reason.  Reading the kind
  at all is what buys that: an unrecognised "by:" card is a RECOVER with an
  unreadable source, which resolves to a *generic* hunt and farms a street for
  an item no cog carries.
* **COMPLETE** -- a finished task, which still has to be handed in.  The card's
  "Return to:" block is either a named building (resolved exactly like a VISIT)
  or ``Toon HQ / Any Street / Any Neighborhood``, which resolves to the
  playground's own Toon HQ door.
* **DEFEAT_BUILDING / unknown** -> NONE with a reason.
* A street with no graph in graphs.json -> ``resolvable=False`` with a reason.

Import discipline: torch is never imported.  ``task_reader`` is TYPE_CHECKING
only (a Task is passed in already built); the resolver itself only needs
task_vocab, generate_nametags and graph_io.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ttbot.paths import DATA, GRAPHS_JSON, REPO_ROOT, SPAWNS_JSON
from typing import TYPE_CHECKING, Any, Optional

from ttbot.mission import entry_check

from ttbot.tasks import task_vocab as vocab
from ttbot.perception.generate_nametags import COGS

if TYPE_CHECKING:
    from ttbot.tasks.task_reader import Task

BASE_DIR = REPO_ROOT

# ---- target kinds ---------------------------------------------------------
DOOR = "DOOR"
COG = "COG"
DOCK = "DOCK"          # a fishing dock + the fisherman who buys the bucket
TUNNEL = "TUNNEL"      # reserved for playground/tunnel targets (unused today)
NONE = "NONE"

# ---- fishing --------------------------------------------------------------
# The two nodes a playground graph needs before a fishing task can run.  Both
# are ordinary labelled nodes, so graphing a pond enables fishing there with no
# code change -- the same "it is all graph data" property interiors have.
#
# The dock is matched on a PREFIX, for two reasons.  A pond has several boards
# to stand on, so they are numbered (`fishing_dock`, `fishing_dock2`, ...) and
# the first by label is taken -- any board fishes the same pond, so all that
# matters is that it is the SAME board every run.  And a label is a human's
# typing: the shipped TTC pond was graphed `fishing-pod-1`, so the prefix is
# the bare word rather than a spelling of "dock", which costs nothing and
# saves a graph migration for a hyphen.  ``fisherman`` does not collide -- it
# starts "fisher", not "fishing".
FISHING_DOCK_PREFIX = "fishing"
FISHING_DOCK_LABEL = "fishing_dock"     # the canonical spelling, for messages
FISHERMAN_LABEL = "fisherman"
# Where to fish when the toon's own playground has no graphed pond.  Every
# playground has one, so this is a "which graph do we have" fallback rather
# than a game fact.
DEFAULT_FISHING_PLAYGROUND = "ttc"

# ---- cog hunts ------------------------------------------------------------
# Which hood to farm in when the toon's own is unknown.  Not a preference: the
# suit table covers all seventeen streets now and it carries the LEVEL band
# with the split, so the globally densest street for a department is usually
# one the toon has no business on -- Polar Place is 85% Lawbot at levels 7-9
# against Loopy Lane's 70% at 1-3.  Toontown Central is the one hood every toon
# can fight in, so an unknown location gets it rather than the global best.
# The same shape, and the same reasoning, as DEFAULT_FISHING_PLAYGROUND.
DEFAULT_COG_PLAYGROUND = "ttc"

# ---- fixed public cog -> department table (32 suits) ----------------------
COG_DEPARTMENTS: dict[str, str] = {
    name: dept for dept, names in COGS.items() for name in names
}

# The sentinel meaning "whichever cog is nearest" in a homing spec.  Matching
# needs no classifier at all, which is why every unnameable spec ends here.
HOME_ANY = "any"


def homing_spec(
    name: str | None, dept: str | None = None
) -> tuple[str, tuple[str, ...]]:
    """Translate a task's cog word into ``(label, allowed names)`` for homing.

    The word a task CARD prints and the word a nametag CLASSIFIER returns come
    from different vocabularies, and conflating them is FM-14 -- a "defeat 3
    Cogs" task armed the literal string ``"Cogs"``, which no classifier can
    ever return, so the toon shuttled the street avoiding every cog on it.

    Three cases:

    * a specific cog (``"Bloodsucker"``, or the card's plural
      ``"Bloodsuckers"``) -> itself, no allow-list.  The only case where the
      two vocabularies already agreed.
    * a **department** (``"Lawbot"`` / ``"Lawbots"``, or ``dept`` alongside a
      generic word) -> that department's eight cog names as the allow-list,
      because no nametag says "Lawbot".  ``dept`` alone is NOT enough to widen
      a spec: the resolver fills it in for a specific cog too, so the specific
      case is tested first.
    * anything else -- a generic word, an unknown word, nothing at all ->
      :data:`HOME_ANY`.  Skelecogs and v2.0 cogs land here deliberately: they
      wear the same NAMES as their flesh counterparts, so no name-based spec
      distinguishes them (exact on TTC streets, where nothing else spawns).

    Returns a plain tuple pair rather than a ``HomeTarget`` so the pure
    steering side (``navigate_street --home-cog``) can use it without dragging
    in the mission layer.
    """
    canonical = vocab.COG_PLURALS.get(name, name) if name else None
    if canonical in vocab.COG_NAMES:
        return canonical, ()
    department = None
    if canonical in vocab.COG_DEPTS:                     # "Lawbot"
        department = canonical
    elif canonical in vocab.DEPT_PLURALS:                # "Lawbots"
        department = vocab.DEPT_PLURALS[canonical]
    elif dept in vocab.COG_DEPTS:                        # generic word + dept
        department = dept
    if department:
        return department, tuple(COGS[department])
    return HOME_ANY, ()

# Placeholder door names to skip when matching (nameless3, HQdoor0, door1, ...).
_PLACEHOLDER = vocab._PLACEHOLDER

# Playground graphs and their display names.  A DOOR target on one of these is
# reached without a tunnel leg (see task_missions.build_task_mission).
# DERIVED from the extracted world (``ttbot.world_index``, a stdlib-only leaf,
# so the resolver stays import-light) rather than listed -- the fourth of the
# four tables docs/CROSS_TOONTOWN.md §2 is about, and the one the name of a
# hood is read out of.  The literal is the fallback for an install with no
# data/world/.
def _playground_graph_names() -> dict[str, str]:
    from ttbot import world_index

    return world_index.playground_names() or {"ttc": "Toontown Central"}


PLAYGROUND_GRAPH_NAMES: dict[str, str] = _playground_graph_names()

# The building a finished task is handed in at, as graphs.json names its door.
TOON_HQ_BUILDING = "Toon HQ"

# ...and as THE GAME names it, which is not one string: ``zone2TitleDict``
# leaves every HQ blank and the name is filled in from the DNA building TYPE
# (``building_names.TYPE_TITLES``) -- except in Donald's Dock and Minnie's
# Melodyland, whose two playground HQs the table does name, as **"Toon
# Headquarters"**.  Measured over all thirty extracted zones: 22 doors read
# "Toon HQ" and those two read "Toon Headquarters", nothing else.  So the
# turn-in door is found by either spelling and the resolved ``building`` is
# whichever one that door actually carries -- ``region.door_by_building`` is
# asked with it later and matches on the name the extraction wrote.
TOON_HQ_BUILDINGS = (TOON_HQ_BUILDING, "Toon Headquarters")

# Where ``tools/extract_world.py`` writes its zones.  Kept local, and read with
# plain ``json``, for the same reason PLAYGROUND_GRAPH_NAMES is kept local: the
# resolver stays import-light.  ``world_region.WalkableRegion`` is the runtime
# view of the same files and it rasterises the whole zone on construction --
# several megabytes and a distance transform to answer "what is this door
# called".
WORLD_DIR = DATA / "world"

# How far a hand-graphed door node may sit from an extracted door and still be
# the same door.  Measured over every graphed Toontown Central zone: the worst
# pairing is 7.1 units (Loopy Lane) and the medians are 1.4-3.0, so 25 is loose
# enough to survive a re-graph and far tighter than the ~40-unit spacing
# between neighbouring shop fronts.
DOOR_NODE_MATCH_UNITS = 25.0


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CogSpec:
    """The cogs a DEFEAT_COG / RECOVER task wants farmed."""
    name: str | None = None            # canonical cog / 'Cogs' / dept name
    dept: str | None = None            # Sellbot | Cashbot | Lawbot | Bossbot
    min_level: int | None = None
    count: int | None = None

    def describe(self) -> str:
        who = self.name or (self.dept + " cogs" if self.dept else "cogs")
        bits = []
        if self.count is not None:
            bits.append(f"{self.count}x")
        bits.append(who)
        tail = []
        if self.dept and self.name and self.name not in (self.dept, self.dept + "s"):
            tail.append(self.dept)
        if self.min_level is not None:
            tail.append(f"lvl {self.min_level}+")
        s = " ".join(bits)
        return f"{s} ({', '.join(tail)})" if tail else s


@dataclass
class ResolvedDestination:
    """Where the runner should go for a task, and what to do there."""
    resolvable: bool
    target_kind: str = NONE            # DOOR | COG | DOCK | TUNNEL | NONE
    playground: str | None = None
    street: str | None = None          # graphs.json graph key (e.g. 'loopylane')
    street_name: str | None = None     # human street name ('Loopy Lane')
    door_node: Any | None = None       # graph node id for a DOOR target
    # World coordinates to stand at, from the extracted door's approach point.
    # Additive and independent of ``door_node``: a door the hand graph never
    # recorded has a point and no node, and the leg is driven to the point.
    door_point: tuple[float, float] | None = None
    building: str | None = None        # matched door building name
    cog_spec: CogSpec | None = None
    # DOCK: the board to stand on and the NPC who buys the bucket. Additive,
    # defaulted, so every existing consumer is unaffected.
    dock_node: Any | None = None
    fisherman_node: Any | None = None
    # The same two as WORLD COORDINATES, when only the extracted world knows
    # them. Exclusive with the nodes above rather than additive to them, unlike
    # ``door_point``: a door's two sources describe one doorway, while a pond's
    # describe different BOARDS, so carrying both would let the leg drive to
    # one and the whitelist reason about the other (see `_fishing_nodes`).
    dock_point: tuple[float, float] | None = None
    fisherman_point: tuple[float, float] | None = None
    activity: str | None = None        # what the card said to do ('Fishing')
    reason: str = ""

    def describe(self) -> str:
        """One-line human summary for the dashboard current-target panel."""
        where = self.street_name or self.street
        if self.target_kind == DOOR:
            node = "" if self.door_node is None else f" (node {self.door_node})"
            return f"{where}: enter '{self.building}'{node}"
        if self.target_kind == COG:
            spec = self.cog_spec.describe() if self.cog_spec else "cogs"
            return f"{where}: defeat {spec}"
        if self.target_kind == DOCK and (self.dock_node is not None
                                         or self.dock_point is not None):
            # Guarded on the dock, not on ``resolvable``: an unresolved DOCK
            # has nothing to describe but its reason, and hiding that behind
            # "fishing at the dock (node None)" is how a graphing job the user
            # has to do goes unreported on the dashboard.
            what = (self.activity or "fish").lower()
            spot = (f"node {self.dock_node}" if self.dock_node is not None
                    else f"{self.dock_point}")
            return f"{where}: {what} at the dock ({spot})"
        if self.target_kind == TUNNEL:
            return f"{where}: take the tunnel"
        # NONE / unresolvable
        prefix = "unresolved" if not self.resolvable else "no target"
        return f"{prefix}: {self.reason}" if self.reason else prefix


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# playground name for a given street (reverse of vocab.STREETS)
_STREET_TO_PLAYGROUND: dict[str, str] = {
    street: pg for pg, streets in vocab.STREETS.items() for street in streets
}


def graph_key(street_name: str) -> str:
    """Normalise a human street name to a graphs.json key convention."""
    return street_name.lower().replace(" ", "").replace("'", "")


def _available_graphs(graphs_path: Path) -> set[str]:
    try:
        return set(json.loads(Path(graphs_path).read_text()))
    except (OSError, ValueError):
        return set()


def _door_nodes(graphs_path: Path, name: str) -> list[tuple[Any, str]]:
    """(node_id, building) for every named (non-placeholder) door node."""
    return [(node, building) for node, building, _pos in
            _graph_doors(graphs_path, name)]


_GRAPH_DOOR_CACHE: dict[tuple[str, float], dict[str, list]] = {}


def _graph_doors(graphs_path: Path,
                 name: str) -> list[tuple[Any, str, tuple[float, float] | None]]:
    """(node_id, building, position) for every named door node in one graph.

    Reads graphs.json ONCE per file mtime rather than once per zone per
    resolve.  A search with no street pinned asks fifteen zones, each of which
    was re-reading and re-parsing the whole 15-graph file through
    ``graph_io.load_graph`` -- 15 ms a resolve, all of it the same parse.

    Keyed on the modification time, not merely on the path, because
    ``graphs.json`` is the user's live working data: Graph Studio rewrites it
    while the bot is running, and a plain cache would serve doors that no
    longer exist for the rest of the session.
    """
    path = Path(graphs_path)
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return []
    if key not in _GRAPH_DOOR_CACHE:
        _GRAPH_DOOR_CACHE.clear()
        _GRAPH_DOOR_CACHE[key] = {}
    cache = _GRAPH_DOOR_CACHE[key]
    if name not in cache:
        from ttbot.navigation.graph_io import load_graph
        try:
            graph = load_graph(path, name)
        except (OSError, ValueError):
            cache[name] = []
        else:
            cache[name] = [
                (node, data["building"],
                 (float(data["pos"][0]), float(data["pos"][1]))
                 if data.get("pos") else None)
                for node, data in graph.nodes(data=True)
                if data.get("type") == "door" and data.get("building")
                and not _PLACEHOLDER.match(data["building"])
            ]
    return cache[name]


_WORLD_CACHE: dict[str, Any] = {}


def _world_doors(key: str, world_dir: Path | str = WORLD_DIR) -> list[dict[str, Any]]:
    """Named doors out of ``data/world/<key>.json``, or [] when there is none.

    Read as plain JSON rather than through ``world_region``: this needs three
    fields per door and that module builds an occupancy raster for the whole
    zone.  Cached because a resolve searches every zone.
    """
    ck = f"{world_dir}|{key}"
    if ck not in _WORLD_CACHE:
        try:
            data = json.loads(Path(world_dir, f"{key}.json").read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        _WORLD_CACHE[ck] = [d for d in data.get("doors", ()) if d.get("building")]
    return _WORLD_CACHE[ck]


def world_door_points(
    key: str, world_dir: Path | str = WORLD_DIR
) -> list[tuple[float, float]]:
    """EVERY door in ``data/world/<key>.json`` as its approach point.

    The complete door set for a zone, straight from the game's own DNA, and
    the only table a "which door did the toon cross at" question may be asked
    against. Two reasons it is not the hand graph:

    * **Completeness.** On the streets the two agree exactly (30/23/43), but
      the TTC playground has **9** extracted doors against the hand graph's
      **2** -- and the seven the graph never recorded (Library, School House,
      Bank, Clothing Shop, Pet Shop, Toon Hall) are precisely the ones a
      playground VISIT now routes to.
    * **Agreement.** Where both know a door they disagree by up to 7.1 units
      (loopylane), which is a large fraction of the margin such a question
      turns on. Mixing the two sources would compare a toon's position against
      a table drawn to two different conventions.

    ``_world_doors`` cannot serve this: it keeps only doors with a *building*
    name, and 5 doors on every TTC street have none (cog buildings and
    untitled landmarks). A nameless door is still a door the toon can walk
    into, so leaving them out would make a neighbour invisible and the answer
    wrong in the safe-looking direction.

    The ``approach`` point (the standoff the toon actually stands on), never
    the door's own origin: it is what a ``ResolvedDestination.door_point``
    carries, so the target and the table are the same convention -- and every
    extracted door has one.
    """
    ck = f"{world_dir}|{key}|points"
    if ck not in _WORLD_CACHE:
        try:
            data = json.loads(Path(world_dir, f"{key}.json").read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        points = []
        for door in data.get("doors", ()):
            approach = door.get("approach")
            if approach and len(approach) >= 2:
                points.append((float(approach[0]), float(approach[1])))
            elif door.get("x") is not None and door.get("y") is not None:
                points.append((float(door["x"]), float(door["y"])))
        _WORLD_CACHE[ck] = points
    return _WORLD_CACHE[ck]


def world_entrances(
    key: str, world_dir: Path | str = WORLD_DIR
) -> list[entry_check.Entrance]:
    """EVERY way out of ``data/world/<key>.json`` -- doors AND tunnels.

    :func:`world_door_points`' richer sibling, for the one question that
    cannot be answered with a bare list of points: *what did the toon just
    walk into*.  A black screen is a door and a tunnel alike, so both belong
    in one table, and the answer has to carry the entrance's IDENTITY (two
    doors of Toon HQ are one building) and, for a tunnel, WHERE IT GOES --
    ``dest_key`` is the difference between "you are on Punchline Place now"
    and a book reset asked to find out.

    Cached like the rest of this module: extraction is offline and the file
    changes once per game patch, while this is asked on the tick a blackout
    begins.
    """
    ck = f"{world_dir}|{key}|entrances"
    if ck not in _WORLD_CACHE:
        try:
            data = json.loads(Path(world_dir, f"{key}.json").read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        _WORLD_CACHE[ck] = entry_check.doors_and_tunnels(data)
    return _WORLD_CACHE[ck]


def world_fishing(
    key: str, world_dir: Path | str = WORLD_DIR
) -> tuple[list[tuple[float, float]], tuple[float, float] | None]:
    """``(dock boards, fisherman)`` out of ``data/world/<key>.json``.

    The pond as the game describes it, for a playground the hand graph has not
    labelled -- which is every playground but Toontown Central.  Both come
    straight out of the DNA (``tools/extract_world.extract_fishing``): a board
    is a ``fishing_spot*`` prop and the prop's own origin IS the pose the toon
    fishes from, confirmed to 0.02 units against the one hand-graphed pond and
    against FM-54's live run; the fisherman is the ``npc_fisherman_origin_0``
    DCS node, one per playground in all six.

    The board ORDER is the extractor's -- sorted by position -- and is the
    whole of "which board".  Any board fishes the same pond, so there is
    nothing to choose between them, but it has to be the SAME board on every
    run or a re-extraction silently moves the destination.

    Plain JSON rather than ``world_region``, for ``_world_doors``' reason: that
    module rasterises the whole zone on construction and this is two points.
    """
    ck = f"{world_dir}|{key}|fishing"
    if ck not in _WORLD_CACHE:
        try:
            data = json.loads(Path(world_dir, f"{key}.json").read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        fishing = data.get("fishing") or {}
        docks = [(float(d["x"]), float(d["y"]))
                 for d in fishing.get("docks") or () if "x" in d and "y" in d]
        man = fishing.get("fisherman")
        _WORLD_CACHE[ck] = (
            docks,
            (float(man["x"]), float(man["y"])) if man else None,
        )
    return _WORLD_CACHE[ck]


_WORLD_KEYS: dict[str, set[str]] = {}


def _world_keys(world_dir: Path | str = WORLD_DIR) -> set[str]:
    """Which zones have been extracted.  Cached: the directory is committed
    data that only ``tools/extract_world.py`` writes, and it is offline."""
    if str(world_dir) not in _WORLD_KEYS:
        try:
            keys = {p.stem for p in Path(world_dir).glob("*.json")}
        except OSError:
            keys = set()
        _WORLD_KEYS[str(world_dir)] = keys
    return _WORLD_KEYS[str(world_dir)]


@dataclass(frozen=True)
class _DoorCandidate:
    """One door a card could be naming, however this repo happens to know it."""
    name: str
    node: Any | None = None
    point: tuple[float, float] | None = None
    from_world: bool = False


def _door_candidates(graphs_path: Path, key: str,
                     world_dir: Path | str = WORLD_DIR) -> list[_DoorCandidate]:
    """Every door of one zone, extracted world first, hand graph for the rest.

    The two are joined by POSITION -- an extracted door adopts the hand-graph
    node within :data:`DOOR_NODE_MATCH_UNITS` of it -- because joining them by
    name would defeat the point: the names disagree, and the extraction's is
    the one the game prints.  A graph door no extracted door claimed is kept as
    its own candidate, so a zone with no extracted world (every interior, and
    any zone the extractor has not covered) resolves exactly as it always did.

    The pairing is CLOSEST-PAIR-FIRST, not door-by-door in file order.  A
    building can have two doors -- Toontown Central's Toon HQ has two, 19 units
    apart -- and taking each door's nearest free node as it comes lets the
    first one claim a node 19 units away that the second one is 1.5 units from.
    """
    graph_doors = _graph_doors(graphs_path, key)
    world_doors = _world_doors(key, world_dir)

    pairs = sorted(
        (((pos[0] - door["x"]) ** 2 + (pos[1] - door["y"]) ** 2) ** 0.5, i, gnode)
        for i, door in enumerate(world_doors)
        for gnode, _building, pos in graph_doors
        if pos is not None
    )
    adopted: dict[int, Any] = {}
    claimed: set[Any] = set()
    for dist, i, gnode in pairs:
        if dist > DOOR_NODE_MATCH_UNITS:
            break
        if i in adopted or gnode in claimed:
            continue
        adopted[i], _ = gnode, claimed.add(gnode)

    out: list[_DoorCandidate] = []
    for i, door in enumerate(world_doors):
        approach = door.get("approach") or (door["x"], door["y"])
        out.append(_DoorCandidate(name=door["building"], node=adopted.get(i),
                                  point=(float(approach[0]), float(approach[1])),
                                  from_world=True))
    for gnode, building, _pos in graph_doors:
        if gnode not in claimed:
            out.append(_DoorCandidate(name=building, node=gnode))
    return out


def _fuzzy_best(text: str, candidates: list[str],
                cutoff: float = 78.0) -> tuple[str | None, float]:
    """Best fuzzy match (task_vocab convention: fuzz.ratio, 0-100 cutoff)."""
    if not text or not candidates:
        return None, 0.0
    try:
        from rapidfuzz import fuzz, process
        got = process.extractOne(text, candidates, scorer=fuzz.ratio,
                                 score_cutoff=cutoff)
        return (got[0], got[1]) if got else (None, 0.0)
    except ImportError:
        import difflib
        got = difflib.get_close_matches(text, candidates, n=1,
                                        cutoff=cutoff / 100.0)
        if not got:
            return None, 0.0
        ratio = difflib.SequenceMatcher(None, text, got[0]).ratio() * 100.0
        return got[0], ratio


def _ratio(text: str, other: str) -> float:
    """task_vocab's similarity, one pair at a time (0-100)."""
    try:
        from rapidfuzz import fuzz
        return float(fuzz.ratio(text, other))
    except ImportError:
        import difflib
        return difflib.SequenceMatcher(None, text, other).ratio() * 100.0


def _best_candidate(building: str, candidates: list[_DoorCandidate],
                    cutoff: float = 78.0) -> tuple[_DoorCandidate | None, float]:
    """Best door for a card's building name; the extracted name breaks ties.

    Ties happen because a door is often known twice over -- once from the
    extraction and once from a hand graph that agrees with it -- and preferring
    the extracted one is what carries the approach point through.
    """
    best, best_score = None, 0.0
    for cand in candidates:
        score = _ratio(building, cand.name)
        if score < cutoff:
            continue
        if best is None or score > best_score or (
                score == best_score and cand.from_world and not best.from_world):
            best, best_score = cand, score
    return best, best_score


def _dept_of(task: "Task") -> str | None:
    """Best-effort cog department for a DEFEAT/RECOVER task, or None."""
    if task.dept in vocab.COG_DEPTS:
        return task.dept
    cog = task.cog
    if not cog:
        return None
    if cog in COG_DEPARTMENTS:
        return COG_DEPARTMENTS[cog]
    if cog in vocab.COG_PLURALS:                      # a plural slipped through
        return COG_DEPARTMENTS.get(vocab.COG_PLURALS[cog])
    if cog in vocab.COG_DEPTS:                        # 'Lawbot'
        return cog
    if cog in vocab.DEPT_PLURALS:                     # 'Lawbots'
        return vocab.DEPT_PLURALS[cog]
    return None                                       # generic 'Cogs'/'Skelecogs'


def _load_spawns(spawns_path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(spawns_path).read_text())
    except (OSError, ValueError):
        return {"streets": {}}


def _best_street_for_dept(dept: str | None, spawns: dict[str, Any],
                          available: set[str],
                          home: str | None = None) -> tuple[str | None, str]:
    """Pick the (street_name, note) with the highest share of `dept`.

    **The toon's OWN HOOD outranks the share, and that is a safety rule.**
    Since 2026-08-08 the suit splits cover all seventeen streets rather than
    Toontown Central's three (``tools/street_cog_spawns.py``, derived from the
    game's own ``SuitHoodInfo``), and the table carries the LEVEL band with the
    split: Barnacle Boulevard is 90% Bossbot at levels 2-4, Walrus Way is 90%
    Bossbot at levels 5-7 and Polar Place is 85% Lawbot at 7-9.  Ranking on
    share alone would answer "find me a Bossbot" for a starter toon in
    Toontown Central with a street in The Brrrgh -- a five-crossing walk to a
    fight it cannot win.  A card's own street still wins over all of this; this
    is only consulted when the card names none.

    ``home`` is the toon's playground graph key.  ``_resolve_cog`` never
    passes None -- an unknown location gets :data:`DEFAULT_COG_PLAYGROUND`,
    because "I do not know where the toon is" must not become "walk to The
    Brrrgh" -- but None is honoured here as the unconstrained global answer,
    which is what the old rule was.  Ties and the generic (dept is None) case
    prefer a graphed street, since only a graphed street can be patrolled.
    """
    streets: dict[str, Any] = spawns.get("streets", {})
    if not streets:
        return None, "no suit-split data available"
    from ttbot import world_index

    attached = world_index.parent_playgrounds()
    ranked: list[tuple[int, float, int, str]] = []
    for name, info in streets.items():
        key = graph_key(name)
        share = float(info.get("suit_split", {}).get(dept, 0)) if dept else 0.0
        at_home = 1 if (home and attached.get(key) == home) else 0
        is_graphed = 1 if key in available else 0
        ranked.append((at_home, share, is_graphed, name))
    # own hood, then highest share, then graphed
    ranked.sort(key=lambda t: t[:3], reverse=True)
    best = ranked[0][3]
    where = (f" in {world_index.display_name(home) or home}"
             if home and ranked[0][0] else "")
    if dept is None:
        # generic cogs roam every street; steer to a graphed one if any
        graphed = [n for h, _s, g, n in ranked if g and (not home or h)]
        best = graphed[0] if graphed else best
        return best, ("generic cogs: any street works, chose a graphed street"
                      + where)
    return best, (f"{dept} is densest on {best}"
                  f" ({streets[best]['suit_split'][dept]}%){where}")


# ---------------------------------------------------------------------------
# Per-kind resolution
# ---------------------------------------------------------------------------

def _unresolvable(kind: str, reason: str) -> ResolvedDestination:
    return ResolvedDestination(resolvable=False, target_kind=kind, reason=reason)


def _zone_display_name(key: str) -> str | None:
    """Human name for a zone key -- a street's, or a playground's."""
    return _street_name(key) or PLAYGROUND_GRAPH_NAMES.get(key)


def _resolve_visit(task: "Task", graphs_path: Path,
                   world_dir: Path | str = WORLD_DIR) -> ResolvedDestination:
    building = (task.location.building or "").strip()
    street = task.location.street
    available = _available_graphs(graphs_path)
    known = available | _world_keys(world_dir)

    if not building:
        return _unresolvable(
            NONE, f"{task.kind or 'VISIT'} task has no building name to match")

    # Candidate zones to search: the pinned street, else the pinned PLAYGROUND,
    # else everything this repo knows the doors of -- graphed or extracted.
    #
    # THE PLAYGROUND PIN IS LOAD-BEARING AND WAS MISSING (2026-08-09).  A card
    # for a building in a playground puts the bare word "Playground" in its
    # STREET slot and the playground's own name on the line below, so it pins
    # ``location.playground`` and never a street -- which this function knew
    # (the comment said so) and did not read.  The unpinned branch then scored
    # the building against EVERY zone and broke ties toward a graphed one, and
    # a Pet Shop, a Gag Shop and a Clothing Shop exist in all seven
    # playgrounds at fuzzy 100.  Measured: ``VISIT Pet Shop / Donald's Dock``
    # resolved to **Toontown Central**'s door at (-117.54, 68.43), as did the
    # Gag Shop; only "Toon Headquarters" escaped, and only because Toontown
    # Central spells its own "Toon HQ".  The whole of Donald's Dock's
    # playground was therefore unreachable by name.
    #
    # Strict, exactly as ``street`` is: a card that names a playground and a
    # building not in it is a card that did not read, and refusing says so
    # where the wide search silently drives to another hood.
    if street:
        key = graph_key(street)
        if key not in known:
            return ResolvedDestination(
                resolvable=False, target_kind=DOOR, playground=_playground(street),
                street=key, street_name=street,
                reason=f"street '{street}' is not graphed yet")
        search = [(street, key)]
    elif task.location.playground:
        pinned = task.location.playground
        key = _playground_key(pinned)
        if key is None or key not in known:
            return ResolvedDestination(
                resolvable=False, target_kind=DOOR, playground=pinned,
                street=key, street_name=pinned,
                reason=f"playground '{pinned}' has no extracted world yet")
        search = [(pinned, key)]
    else:
        search = [(_zone_display_name(k), k) for k in sorted(known)]

    best: tuple[float, str, _DoorCandidate, str | None] | None = None
    for sname, key in search:
        cand, score = _best_candidate(
            building, _door_candidates(graphs_path, key, world_dir))
        if cand is None:
            continue
        # Ties prefer a zone that is actually graphed: an extracted zone with no
        # graph cannot be routed to yet, and refusing there while an equally
        # good graphed match exists would be a regression for nothing.
        if best is None or score > best[0] or (
                score == best[0] and key in available and best[1] not in available):
            best = (score, key, cand, sname)

    if best is None:
        where = f" on {street}" if street else ""
        return ResolvedDestination(
            resolvable=False, target_kind=DOOR, playground=_playground(street),
            street=graph_key(street) if street else None, street_name=street,
            reason=f"building '{building}' not found{where}")

    score, key, cand, sname = best
    where = _playground(sname) or PLAYGROUND_GRAPH_NAMES.get(key)
    source = "extracted world" if cand.from_world else "hand graph"
    return ResolvedDestination(
        resolvable=True, target_kind=DOOR, playground=where,
        street=key, street_name=sname or _zone_display_name(key),
        door_node=cand.node, door_point=cand.point, building=cand.name,
        reason=f"matched door '{cand.name}' ({source}, fuzzy {score:.0f})")


def _resolve_complete(task: "Task", graphs_path: Path,
                      world_dir: Path | str = WORLD_DIR,
                      current_graph: str | None = None) -> ResolvedDestination:
    """A FINISHED task: drive to wherever it is handed in.

    The card's own "Return to:" block says where.  Two shapes exist:

    * a named building ("Return to: Honey Haha / The Laughin' Place / Silly
      Street") -- identical to a VISIT, so it resolves through the same path;
    * ``Toon HQ / Any Street / Any Neighborhood`` -- an HQ Officer, and any HQ
      will do, so the playground's own Toon HQ door is the shortest trip.  A
      toon out on a street gets walked back in through the tunnel first
      (``build_task_mission`` handles the playground-door case).

    Which playground: **the toon's own, then any other**.  Every hood has a
    Toon HQ and any HQ Officer will take a finished task, so the nearest one
    is the right one -- and now that there IS an inter-playground router
    (docs/CROSS_TOONTOWN.md §4) the difference is a five-crossing walk rather
    than nothing.  ``current_graph`` is the toon's ``CurrentArea.graph_key``;
    a street resolves to its own playground, and an unknown area falls through
    to the old "first one" order, which is what this always did.

    The DOOR comes from :func:`_door_candidates`, so a playground the hand
    graph never covered still resolves: the extraction names all seven Toon
    HQs and the graph names one.

    The turn-in itself is the user's: like every other DOOR task the executor
    parks inside with controls off and acks once the toon walks back out.
    """
    if task.location.building:
        dest = _resolve_visit(task, graphs_path, world_dir)
        if dest.resolvable:
            dest.reason = f"turn the finished task in at '{dest.building}'"
            return dest
        # A building that matches nothing is not the end of it: a card naming
        # both a building and Toon HQ still has an HQ Officer to hand it to.
        if not task.location.toon_hq:
            return dest
    if not task.location.toon_hq:
        return _unresolvable(
            NONE, "COMPLETE task: the card names nowhere to turn it in")

    known = _available_graphs(graphs_path) | _world_keys(world_dir)
    home = _playground_graph_of(current_graph, graphs_path)
    order = [key for key in (home,) if key in PLAYGROUND_GRAPH_NAMES]
    order += [key for key in sorted(set(PLAYGROUND_GRAPH_NAMES) & known)
              if key not in order]
    for key in order:
        doors = [c for c in _door_candidates(graphs_path, key, world_dir)
                 if c.name in TOON_HQ_BUILDINGS]
        # A Toon HQ has TWO doorways and only one of them is usually paired to
        # a graph node.  Prefer the paired one, so Toontown Central resolves to
        # node 11 and drives byte-for-byte as it did.
        hq = next((c for c in doors if c.node is not None),
                  doors[0] if doors else None)
        if hq is None:
            continue
        name = PLAYGROUND_GRAPH_NAMES[key]
        who = f" ({task.npc})" if task.npc else ""
        return ResolvedDestination(
            resolvable=True, target_kind=DOOR, playground=name,
            street=key, street_name=name, door_node=hq.node,
            door_point=hq.point,
            building=hq.name,
            reason=f"turn the finished task in at {name}'s {hq.name}{who}")
    return _unresolvable(
        NONE, f"no known {TOON_HQ_BUILDING!r} door to turn the task in at")


def _resolve_cog(task: "Task", graphs_path: Path,
                 spawns_path: Path,
                 current_graph: str | None = None) -> ResolvedDestination:
    available = _available_graphs(graphs_path)
    spawns = _load_spawns(spawns_path)
    dept = _dept_of(task)

    street = task.location.street
    note = ""
    if not street:
        street, note = _best_street_for_dept(
            dept, spawns, available,
            home=(_playground_graph_of(current_graph, graphs_path)
                  or DEFAULT_COG_PLAYGROUND))
        if street is None:
            return _unresolvable(NONE, note)

    key = graph_key(street)
    count = task.count if task.count is not None else (
        task.progress[1] if task.progress else None)
    spec = CogSpec(name=task.cog, dept=dept,
                   min_level=task.min_level, count=count)

    if key not in available:
        return ResolvedDestination(
            resolvable=False, target_kind=COG, playground=_playground(street),
            street=key, street_name=street, cog_spec=spec,
            reason=f"street '{street}' is not graphed yet"
                   + (f" ({note})" if note else ""))
    return ResolvedDestination(
        resolvable=True, target_kind=COG, playground=_playground(street),
        street=key, street_name=street, cog_spec=spec,
        reason=note or f"farm {spec.describe()} on {street}")


@dataclass(frozen=True)
class _FishingSpot:
    """One end of a fishing trip, however this repo happens to know it.

    Exactly ``_DoorCandidate``'s shape and for the same reason: the hand graph
    and the extracted world are two tables for one thing, and a caller wants
    whichever exists without asking which.  ``known`` is the only question the
    resolver puts to it.
    """

    node: Any | None = None
    point: tuple[float, float] | None = None
    from_world: bool = False

    @property
    def known(self) -> bool:
        return self.node is not None or self.point is not None


def _fishing_nodes(
    graphs_path: Path, key: str, world_dir: Path | str = WORLD_DIR
) -> tuple[_FishingSpot, _FishingSpot, list[str]]:
    """``(dock, fisherman, problems)`` for one playground; unknown ends empty.

    **The hand graph answers first and the extracted world answers the rest**,
    which is ``_door_candidates``' rule and is not merely tidiness here: the
    two sources describe DIFFERENT BOARDS.  A door's graph node and its
    extracted approach are two descriptions of one doorway, so preferring the
    extracted one is an improvement; a pond has four to eight boards and the
    graph labelled whichever one somebody stood on, so preferring the
    extraction would silently move the destination of the one pond that has
    been fished live.  Toontown Central therefore keeps ``fishing-pod-1`` and
    ``fisherman`` byte-for-byte, and only a playground the graph never
    labelled is driven off the DNA.

    The graph half is read off ordinary node LABELS, which is what makes a pond
    graph data rather than a table in this file: label a board ``fishing_dock``
    (anything starting ``fishing``) and the spot the fisherman stands at
    ``fisherman``, and that playground fishes with no code change here -- the
    same property `interior_problems` gives interiors.

    Several boards is the normal case -- a pond has a whole jetty -- so the
    dock label is a prefix and the FIRST by label wins.  Any board fishes the
    same pond, so there is nothing to choose between them; taking the first
    sorted one only matters because it must be the same board every run.  The
    extracted half applies the identical rule one table over, sorting by
    POSITION (see :func:`world_fishing`) because a DNA prop has no label to
    sort on.

    A labelled node typed as an ENTRANCE (``door``/``tunnel``) is a problem,
    not a match -- the exact mistake the shipped TTC pond was first graphed
    with, and it fails far from here: ``GraphPlanner`` strips door nodes from
    the routing backbone, so a fisherman whose only corridor runs through a
    door-typed dock is unreachable ("every path crosses ... a non-target
    entrance"), and `door_avoidance` vetoes the walk up to the board itself.
    Refusing HERE with the retype instruction is what turns an afternoon of
    "the bot just doesn't drive" into a one-line Graph Studio fix -- the same
    reason `interior_problems` names a half-graphed interior (and the same
    lesson as indoor1, which was labelled but still typed ``door``).
    """
    from ttbot.navigation.graph_io import load_graph

    docks: list[tuple[str, Any]] = []
    fisherman: Any | None = None
    problems: list[str] = []
    try:
        graph = load_graph(Path(graphs_path), key)
    except (OSError, ValueError):
        graph = None
    for node, data in (graph.nodes(data=True) if graph is not None else ()):
        label = data.get("label")
        if not label:
            continue
        is_dock = label.startswith(FISHING_DOCK_PREFIX)
        if not is_dock and label != FISHERMAN_LABEL:
            continue
        node_type = data.get("type")
        if node_type in ("door", "tunnel"):
            problems.append(
                f"{label!r} is typed {node_type!r} -- retype it a plain "
                f"waypoint in Graph Studio (GRAPH_SCHEMA.md: entrances are "
                f"stripped from the routing backbone and door-vetoed)"
            )
            continue
        if is_dock:
            docks.append((label, node))
        else:
            fisherman = node
    docks.sort(key=lambda pair: pair[0])
    world_docks, world_fisherman = world_fishing(key, world_dir)
    dock = (_FishingSpot(node=docks[0][1]) if docks
            else _FishingSpot(point=world_docks[0], from_world=True)
            if world_docks else _FishingSpot())
    man = (_FishingSpot(node=fisherman) if fisherman is not None
           else _FishingSpot(point=world_fisherman, from_world=True)
           if world_fisherman else _FishingSpot())
    return dock, man, problems


def _resolve_activity(
    task: "Task", graphs_path: Path, current_graph: str | None = None,
    world_dir: Path | str = WORLD_DIR,
) -> ResolvedDestination:
    """"Recover 4 Goldfish by: Fishing" -> a dock and a fisherman.

    Only activities the bot can actually do get this far
    (``vocab.SUPPORTED_ACTIVITIES``); everything else keeps the old refusal,
    which is the whole reason the "by:" label is read at all -- unrecognised,
    the card is a cog recover whose source snapped onto nothing, i.e. a GENERIC
    hunt for an item no cog carries (FM-28).

    **Which playground**: the toon's own if it has both labelled nodes, else
    Toontown Central.  A fishing task names no place -- every playground has a
    pond and the game does not care which one the fish come out of -- so the
    only question is which pond is graphed, and the cheapest correct answer is
    "the one the toon is standing in".  ``current_graph`` is the toon's
    ``CurrentArea.graph_key``; a street resolves to its own playground, and an
    unknown area falls through to the default.

    **A playground with no such nodes refuses, naming the missing label** -- and
    it still does, because a playground with an extracted world does not reach
    the refusal at all (:func:`_fishing_nodes`).  That is the honest failure for
    a pond neither source knows: the alternative -- guessing a node near the
    water -- walks the toon into the pond and never casts.  The message now
    says which of the two tables was consulted, since "graph it in Graph
    Studio" is the wrong instruction for a zone that only wants extracting.
    """
    what = (task.activity or "that activity")
    if what not in vocab.SUPPORTED_ACTIVITIES:
        return _unresolvable(NONE, f"recovering by {what.lower()} is not supported")

    # Graphed OR extracted: every playground ships a pond and an
    # ``npc_fisherman_origin_0``, so "which ponds exist" is no longer a
    # graphing question (docs/CROSS_TOONTOWN.md §7).
    known = _available_graphs(graphs_path) | _world_keys(world_dir)
    # The toon's own playground first (a street counts as its playground), then
    # the default, then whatever else is known -- so a run never fails for
    # want of a pond that exists somewhere.  ``DEFAULT_FISHING_PLAYGROUND`` is
    # therefore only ever reached when the toon's own playground has no pond
    # either source can name, or when the area is unknown.
    home = _playground_graph_of(current_graph, graphs_path)
    order: list[str] = []
    for key in (home, DEFAULT_FISHING_PLAYGROUND):
        if key and key in known and key not in order:
            order.append(key)
    for key in sorted(set(PLAYGROUND_GRAPH_NAMES) & known):
        if key not in order:
            order.append(key)
    if not order:
        return _unresolvable(
            NONE, f"no graphed playground to {what.lower()} in")

    problems: list[str] = []
    for key in order:
        dock, fisherman, node_problems = _fishing_nodes(
            graphs_path, key, world_dir)
        name = PLAYGROUND_GRAPH_NAMES.get(key, key)
        if dock.known and fisherman.known:
            where = " (from the extracted world)" if (
                dock.from_world or fisherman.from_world) else ""
            return ResolvedDestination(
                resolvable=True, target_kind=DOCK, playground=name,
                street=key, street_name=name,
                dock_node=dock.node, fisherman_node=fisherman.node,
                dock_point=dock.point, fisherman_point=fisherman.point,
                activity=what,
                reason=f"{what.lower()} at {name}'s pond{where} "
                       f"(dock {dock.node if dock.node is not None else dock.point}, "
                       f"fisherman {fisherman.node if fisherman.node is not None else fisherman.point})")
        if node_problems:
            # A labelled-but-entrance-typed node is the more actionable story
            # than "no node labelled": the label IS there, the type is wrong.
            problems.append(f"{key}: " + "; ".join(node_problems))
            continue
        missing = []
        if not dock.known:
            missing.append(
                f"{FISHING_DOCK_LABEL!r} (the casting spot; anything starting "
                f"{FISHING_DOCK_PREFIX!r})"
            )
        if not fisherman.known:
            missing.append(f"{FISHERMAN_LABEL!r} (who buys the bucket)")
        extracted = "and data/world/%s.json has no pond either" % key if (
            key in _world_keys(world_dir)) else (
            "and %s has not been extracted (tools/extract_world.py)" % key)
        problems.append(f"{key} has no node labelled " + " or ".join(missing)
                        + " " + extracted)
    return ResolvedDestination(
        resolvable=False, target_kind=DOCK,
        playground=PLAYGROUND_GRAPH_NAMES.get(order[0], order[0]),
        street=order[0], street_name=PLAYGROUND_GRAPH_NAMES.get(order[0]),
        activity=what,
        reason="; ".join(problems)
               + " - graph the pond in Graph Studio, or extract the zone, to "
                 "enable fishing")


def _playground_graph_of(
    graph: str | None, graphs_path: Path
) -> str | None:
    """The playground graph key ``graph`` belongs to (itself, if it IS one).

    Local rather than imported from `task_missions`, which imports THIS module:
    the dependency only runs one way, and the question is one lookup deep.

    Two sources, graph first, exactly as ``task_missions.street_playgrounds``
    has them: a playground graph labels its tunnel nodes with the street key
    behind each, and the extracted world derives the same attachment from the
    DNA for the twenty-four zones no graph covers.
    """
    if not graph:
        return None
    if graph in PLAYGROUND_GRAPH_NAMES:
        return graph
    try:
        graphs = json.loads(Path(graphs_path).read_text())
    except (OSError, ValueError):
        graphs = {}
    for key in PLAYGROUND_GRAPH_NAMES:
        entry = graphs.get(key) or {}
        for node in entry.get("nodes", ()):
            if node.get("type") == "tunnel" and node.get("label") == graph:
                return key
    from ttbot import world_index

    return world_index.parent_playgrounds().get(graph)


def _playground(street: str | None) -> str | None:
    return _STREET_TO_PLAYGROUND.get(street) if street else None


def _street_name(key: str) -> str | None:
    """Best-effort human street name for a graphs.json key."""
    for s in vocab.ALL_STREETS:
        if graph_key(s) == key:
            return s
    return None


def _playground_key(name: str | None) -> str | None:
    """Zone key for a playground's own NAME, the inverse of
    :data:`PLAYGROUND_GRAPH_NAMES`.

    The names are the extraction's, which ``extract_world`` writes as the
    ``task_vocab`` spelling verbatim -- so read the other way this table IS the
    book's name-to-key map, and an exact hit is the normal case.  The
    casefolded compare is only for the apostrophe-and-capital noise a hand
    written scenario file carries ("donald's dock"); nothing OCR produces
    reaches here, because the location box is matched against a closed
    vocabulary long before this.
    """
    if not name:
        return None
    wanted = name.strip()
    if not wanted:
        return None
    for key, display in PLAYGROUND_GRAPH_NAMES.items():
        if display == wanted:
            return key
    folded = wanted.casefold()
    for key, display in PLAYGROUND_GRAPH_NAMES.items():
        if display.casefold() == folded:
            return key
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def resolve(task: "Task", graphs_path: Path | str = GRAPHS_JSON,
            spawns_path: Path | str = SPAWNS_JSON, *,
            current_graph: str | None = None,
            world_dir: Path | str = WORLD_DIR) -> ResolvedDestination:
    """Resolve one Task into a :class:`ResolvedDestination`.

    ``current_graph`` (a graphs.json key -- ``CurrentArea.graph_key``) is only
    consulted by the kinds that have a CHOICE of destination: fishing (every
    playground has a pond, so the toon's own is the shortest trip), a COMPLETE
    handed in at an HQ Officer (every playground has a Toon HQ, and any officer
    takes any task) and a cog hunt whose card names no street (every hood has
    cogs, and the ones in another hood are levels 5-9).  Keyword-only and defaulted, so the
    two-positional call every existing caller makes -- including
    `TaskExecutor.resolve_fn` and its fakes -- is unchanged.
    """
    graphs_path = Path(graphs_path)
    spawns_path = Path(spawns_path)
    kind = task.kind
    if kind in ("VISIT", "DELIVER"):
        return _resolve_visit(task, graphs_path, world_dir)
    if kind in ("DEFEAT_COG", "WANTED", "RECOVER"):
        return _resolve_cog(task, graphs_path, spawns_path, current_graph)
    if kind == "RECOVER_ACTIVITY":
        return _resolve_activity(task, graphs_path, current_graph, world_dir)
    if kind == "DEFEAT_BUILDING":
        return _unresolvable(NONE, "cog-building tasks are not supported")
    if kind == "COMPLETE":
        return _resolve_complete(task, graphs_path, world_dir, current_graph)
    return _unresolvable(NONE, f"unhandled task kind '{kind}'")
