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
* **RECOVER_ACTIVITY** -- "by: Fishing" and friends: no cog drops it, so there
  is no street to farm and no mission to run.  NONE with a reason.  Reading the
  kind at all is what buys that: an unrecognised "by:" card is a RECOVER with an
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
from typing import TYPE_CHECKING, Any, Optional

import task_vocab as vocab
from generate_nametags import COGS

if TYPE_CHECKING:
    from task_reader import Task

BASE_DIR = Path(__file__).resolve().parent
GRAPHS_JSON = BASE_DIR / "graphs.json"
SPAWNS_JSON = BASE_DIR / "street_cog_spawns.json"

# ---- target kinds ---------------------------------------------------------
DOOR = "DOOR"
COG = "COG"
TUNNEL = "TUNNEL"      # reserved for playground/tunnel targets (unused today)
NONE = "NONE"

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
    target_kind: str = NONE            # DOOR | COG | TUNNEL | NONE
    playground: str | None = None
    street: str | None = None          # graphs.json graph key (e.g. 'loopylane')
    street_name: str | None = None     # human street name ('Loopy Lane')
    door_node: Any | None = None       # graph node id for a DOOR target
    building: str | None = None        # matched door building name
    cog_spec: CogSpec | None = None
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
    from graph_io import load_graph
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

    from graph_io import find_building, load_graph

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
            spawns_path: Path | str = SPAWNS_JSON) -> ResolvedDestination:
    """Resolve one Task into a :class:`ResolvedDestination`."""
    graphs_path = Path(graphs_path)
    spawns_path = Path(spawns_path)
    kind = task.kind
    if kind in ("VISIT", "DELIVER"):
        return _resolve_visit(task, graphs_path)
    if kind in ("DEFEAT_COG", "WANTED", "RECOVER"):
        return _resolve_cog(task, graphs_path, spawns_path)
    if kind == "RECOVER_ACTIVITY":
        # "Recover 4 Goldfish by: Fishing" -- no cog drops it, so there is no
        # street to farm. Refusing is the whole point of reading it: without
        # the kind it looked like a cog recover with an unreadable source,
        # which resolves to a GENERIC hunt and farms a street for nothing.
        what = (task.activity or "that activity").lower()
        return _unresolvable(NONE, f"recovering by {what} is not supported")
    if kind == "DEFEAT_BUILDING":
        return _unresolvable(NONE, "cog-building tasks are not supported")
    if kind == "COMPLETE":
        return _resolve_complete(task, graphs_path)
    return _unresolvable(NONE, f"unhandled task kind '{kind}'")
