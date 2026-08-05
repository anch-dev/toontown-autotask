"""Resolve a :class:`~task_reader.Task` into a navigable destination.

A ``Task`` says *what* to do ("defeat 6 Bloodsuckers", "visit the building
'Jest for Laughs' on Loopy Lane").  :class:`ResolvedDestination` says *where*:
a playground + street (a graphs.json graph key) and a concrete target -- a
shop DOOR (node id + building name), a COG spec to farm, a TUNNEL, or NONE.

Resolution rules
----------------
* **VISIT / DELIVER** -- ``task.location`` carries the street + building.  The
  street is mapped to a graphs.json key; the building is fuzzy-matched
  (task_vocab conventions) against that graph's door-node ``building`` names.  A
  decisive match -> DOOR.  When the task has a building but no street, every
  graphed street's doors are searched.  A delivery is a visit that happens to be
  carrying something: the destination is the same door, and handing the item
  over is part of the NPC conversation, which is the user's half either way.
* **DEFEAT_COG** -- if the task pins a street, use it; otherwise pick the best
  Toontown Central street for the cog's department from ``street_cog_spawns.json``
  (e.g. a Lawbot task -> Loopy Lane, 70% Lawbot).  Target = COG spec.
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

from ttbot.paths import GRAPHS_JSON, REPO_ROOT, SPAWNS_JSON
from typing import TYPE_CHECKING, Any, Optional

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
# reached without a tunnel leg (see task_missions.build_task_mission).  Source
# of truth for the mapping is book_reset.PLAYGROUND_GRAPHS; kept local so the
# resolver stays import-light, exactly as task_missions.PLAYGROUND_GRAPHS is.
PLAYGROUND_GRAPH_NAMES: dict[str, str] = {"ttc": "Toontown Central"}

# The building a finished task is handed in at, as graphs.json names its door.
TOON_HQ_BUILDING = "Toon HQ"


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
    building: str | None = None        # matched door building name
    cog_spec: CogSpec | None = None
    # DOCK: the board to stand on and the NPC who buys the bucket. Additive,
    # defaulted, so every existing consumer is unaffected.
    dock_node: Any | None = None
    fisherman_node: Any | None = None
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
        if self.target_kind == DOCK and self.dock_node is not None:
            # Guarded on the node, not on ``resolvable``: an unresolved DOCK
            # has nothing to describe but its reason, and hiding that behind
            # "fishing at the dock (node None)" is how a graphing job the user
            # has to do goes unreported on the dashboard.
            what = (self.activity or "fish").lower()
            return f"{where}: {what} at the dock (node {self.dock_node})"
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
    from ttbot.navigation.graph_io import load_graph
    try:
        graph = load_graph(Path(graphs_path), name)
    except (OSError, ValueError):
        return []
    out: list[tuple[Any, str]] = []
    for node, data in graph.nodes(data=True):
        if data.get("type") != "door":
            continue
        building = data.get("building")
        if building and not _PLACEHOLDER.match(building):
            out.append((node, building))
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
                          available: set[str]) -> tuple[str | None, str]:
    """Pick the (street_name, note) with the highest share of `dept`.

    Ties and the generic (dept is None) case prefer a graphed street.
    """
    streets: dict[str, Any] = spawns.get("streets", {})
    if not streets:
        return None, "no suit-split data available"
    ranked: list[tuple[float, int, str]] = []
    for name, info in streets.items():
        share = float(info.get("suit_split", {}).get(dept, 0)) if dept else 0.0
        is_graphed = 1 if graph_key(name) in available else 0
        ranked.append((share, is_graphed, name))
    # highest share, then graphed, wins
    ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
    best = ranked[0][2]
    if dept is None:
        # generic cogs roam every street; steer to a graphed one if any
        graphed = [n for _, g, n in ranked if g]
        best = graphed[0] if graphed else best
        return best, "generic cogs: any street works, chose a graphed street"
    return best, f"{dept} is densest on {best} ({streets[best]['suit_split'][dept]}%)"


# ---------------------------------------------------------------------------
# Per-kind resolution
# ---------------------------------------------------------------------------

def _unresolvable(kind: str, reason: str) -> ResolvedDestination:
    return ResolvedDestination(resolvable=False, target_kind=kind, reason=reason)


def _resolve_visit(task: "Task", graphs_path: Path) -> ResolvedDestination:
    building = (task.location.building or "").strip()
    street = task.location.street
    available = _available_graphs(graphs_path)

    if not building:
        return _unresolvable(
            NONE, f"{task.kind or 'VISIT'} task has no building name to match")

    # candidate streets to search: the pinned one, else every graphed street
    if street:
        key = graph_key(street)
        if key not in available:
            return ResolvedDestination(
                resolvable=False, target_kind=DOOR, playground=_playground(street),
                street=key, street_name=street,
                reason=f"street '{street}' is not graphed yet")
        search = [(street, key)]
    else:
        search = [(_street_name(k), k) for k in sorted(available)]

    best: tuple[float, str, Any, str, str] | None = None  # score,key,node,bldg,street
    for sname, key in search:
        doors = _door_nodes(graphs_path, key)
        match, score = _fuzzy_best(building, [b for _, b in doors])
        if match is None:
            continue
        node = next(n for n, b in doors if b == match)
        if best is None or score > best[0]:
            best = (score, key, node, match, sname)

    if best is None:
        where = f" on {street}" if street else ""
        return ResolvedDestination(
            resolvable=False, target_kind=DOOR, playground=_playground(street),
            street=graph_key(street) if street else None, street_name=street,
            reason=f"building '{building}' not found{where}")

    _score, key, node, bldg, sname = best
    return ResolvedDestination(
        resolvable=True, target_kind=DOOR, playground=_playground(sname),
        street=key, street_name=sname, door_node=node, building=bldg,
        reason=f"matched door '{bldg}' (fuzzy {_score:.0f})")


def _resolve_complete(task: "Task", graphs_path: Path) -> ResolvedDestination:
    """A FINISHED task: drive to wherever it is handed in.

    The card's own "Return to:" block says where.  Two shapes exist:

    * a named building ("Return to: Honey Haha / The Laughin' Place / Silly
      Street") -- identical to a VISIT, so it resolves through the same path;
    * ``Toon HQ / Any Street / Any Neighborhood`` -- an HQ Officer, and any HQ
      will do, so the playground's own Toon HQ door is the shortest trip.  A
      toon out on a street gets walked back in through the tunnel first
      (``build_task_mission`` handles the playground-door case).

    Which playground: the resolver is not told where the toon is standing, so
    it takes the first graphed one.  That is exact while ``ttc`` is the only
    graphed playground and there is no inter-playground router either way; a
    second graphed playground needs the toon's current one passed in here.

    The turn-in itself is the user's: like every other DOOR task the executor
    parks inside with controls off and acks once the toon walks back out.
    """
    if task.location.building:
        dest = _resolve_visit(task, graphs_path)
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

    from ttbot.navigation.graph_io import find_building, load_graph

    available = _available_graphs(graphs_path)
    for key in sorted(set(PLAYGROUND_GRAPH_NAMES) & available):
        try:
            graph = load_graph(Path(graphs_path), key)
        except (OSError, ValueError):
            continue
        node = find_building(graph, TOON_HQ_BUILDING)
        if node is None:
            continue
        name = PLAYGROUND_GRAPH_NAMES[key]
        who = f" ({task.npc})" if task.npc else ""
        return ResolvedDestination(
            resolvable=True, target_kind=DOOR, playground=name,
            street=key, street_name=name, door_node=node,
            building=TOON_HQ_BUILDING,
            reason=f"turn the finished task in at {name}'s Toon HQ{who}")
    return _unresolvable(
        NONE, f"no graphed {TOON_HQ_BUILDING!r} door to turn the task in at")


def _resolve_cog(task: "Task", graphs_path: Path,
                 spawns_path: Path) -> ResolvedDestination:
    available = _available_graphs(graphs_path)
    spawns = _load_spawns(spawns_path)
    dept = _dept_of(task)

    street = task.location.street
    note = ""
    if not street:
        street, note = _best_street_for_dept(dept, spawns, available)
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


def _fishing_nodes(
    graphs_path: Path, key: str
) -> tuple[Any | None, Any | None, list[str]]:
    """``(dock, fisherman, problems)`` in one playground graph; None for absent.

    Read off ordinary node LABELS, which is what makes a pond graph data rather
    than a table in this file: label a board ``fishing_dock`` (anything
    starting ``fishing``) and the spot the fisherman stands at ``fisherman``,
    and that playground fishes with no code change here -- the same property
    `interior_problems` gives interiors.

    Several boards is the normal case -- a pond has a whole jetty -- so the
    dock label is a prefix and the FIRST by label wins.  Any board fishes the
    same pond, so there is nothing to choose between them; taking the first
    sorted one only matters because it must be the same board every run.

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

    try:
        graph = load_graph(Path(graphs_path), key)
    except (OSError, ValueError):
        return None, None, []
    docks: list[tuple[str, Any]] = []
    fisherman: Any | None = None
    problems: list[str] = []
    for node, data in graph.nodes(data=True):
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
    return (docks[0][1] if docks else None), fisherman, problems


def _resolve_activity(
    task: "Task", graphs_path: Path, current_graph: str | None = None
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

    **A playground with no such nodes refuses, naming the missing label.**  That
    is the honest failure until the pond is graphed: the alternative -- guessing
    a node near the water -- walks the toon into the pond and never casts.
    """
    what = (task.activity or "that activity")
    if what not in vocab.SUPPORTED_ACTIVITIES:
        return _unresolvable(NONE, f"recovering by {what.lower()} is not supported")

    available = _available_graphs(graphs_path)
    # The toon's own playground first (a street counts as its playground), then
    # the default, then whatever else is graphed -- so a run never fails for
    # want of a pond that exists somewhere.
    home = _playground_graph_of(current_graph, graphs_path)
    order: list[str] = []
    for key in (home, DEFAULT_FISHING_PLAYGROUND):
        if key and key in available and key not in order:
            order.append(key)
    for key in sorted(set(PLAYGROUND_GRAPH_NAMES) & available):
        if key not in order:
            order.append(key)
    if not order:
        return _unresolvable(
            NONE, f"no graphed playground to {what.lower()} in")

    problems: list[str] = []
    for key in order:
        dock, fisherman, node_problems = _fishing_nodes(graphs_path, key)
        name = PLAYGROUND_GRAPH_NAMES.get(key, key)
        if dock is not None and fisherman is not None:
            return ResolvedDestination(
                resolvable=True, target_kind=DOCK, playground=name,
                street=key, street_name=name,
                dock_node=dock, fisherman_node=fisherman,
                activity=what,
                reason=f"{what.lower()} at {name}'s pond "
                       f"(dock node {dock}, fisherman node {fisherman})")
        if node_problems:
            # A labelled-but-entrance-typed node is the more actionable story
            # than "no node labelled": the label IS there, the type is wrong.
            problems.append(f"{key}: " + "; ".join(node_problems))
            continue
        missing = []
        if dock is None:
            missing.append(
                f"{FISHING_DOCK_LABEL!r} (the casting spot; anything starting "
                f"{FISHING_DOCK_PREFIX!r})"
            )
        if fisherman is None:
            missing.append(f"{FISHERMAN_LABEL!r} (who buys the bucket)")
        problems.append(f"{key} has no node labelled " + " or ".join(missing))
    return ResolvedDestination(
        resolvable=False, target_kind=DOCK,
        playground=PLAYGROUND_GRAPH_NAMES.get(order[0], order[0]),
        street=order[0], street_name=PLAYGROUND_GRAPH_NAMES.get(order[0]),
        activity=what,
        reason="; ".join(problems)
               + " - graph the pond in Graph Studio to enable fishing")


def _playground_graph_of(
    graph: str | None, graphs_path: Path
) -> str | None:
    """The playground graph key ``graph`` belongs to (itself, if it IS one).

    Local rather than imported from `task_missions`, which imports THIS module:
    the dependency only runs one way, and the question is one lookup deep.
    """
    if not graph:
        return None
    if graph in PLAYGROUND_GRAPH_NAMES:
        return graph
    try:
        graphs = json.loads(Path(graphs_path).read_text())
    except (OSError, ValueError):
        return None
    for key in PLAYGROUND_GRAPH_NAMES:
        entry = graphs.get(key) or {}
        for node in entry.get("nodes", ()):
            if node.get("type") == "tunnel" and node.get("label") == graph:
                return key
    return None


def _playground(street: str | None) -> str | None:
    return _STREET_TO_PLAYGROUND.get(street) if street else None


def _street_name(key: str) -> str | None:
    """Best-effort human street name for a graphs.json key."""
    for s in vocab.ALL_STREETS:
        if graph_key(s) == key:
            return s
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def resolve(task: "Task", graphs_path: Path | str = GRAPHS_JSON,
            spawns_path: Path | str = SPAWNS_JSON, *,
            current_graph: str | None = None) -> ResolvedDestination:
    """Resolve one Task into a :class:`ResolvedDestination`.

    ``current_graph`` (a graphs.json key -- ``CurrentArea.graph_key``) is only
    consulted by the kinds that have a CHOICE of destination, which today is
    fishing: every playground has a pond, so the toon's own is the shortest
    trip.  Keyword-only and defaulted, so the two-positional call every existing
    caller makes -- including `TaskExecutor.resolve_fn` and its fakes -- is
    unchanged.
    """
    graphs_path = Path(graphs_path)
    spawns_path = Path(spawns_path)
    kind = task.kind
    if kind in ("VISIT", "DELIVER"):
        return _resolve_visit(task, graphs_path)
    if kind in ("DEFEAT_COG", "WANTED", "RECOVER"):
        return _resolve_cog(task, graphs_path, spawns_path)
    if kind == "RECOVER_ACTIVITY":
        return _resolve_activity(task, graphs_path, current_graph)
    if kind == "DEFEAT_BUILDING":
        return _unresolvable(NONE, "cog-building tasks are not supported")
    if kind == "COMPLETE":
        return _resolve_complete(task, graphs_path)
    return _unresolvable(NONE, f"unhandled task kind '{kind}'")
