"""Which entrance did the toon just walk into, and was it the one it meant?

**A DOOR AND A TUNNEL ARE THE SAME BLACK SCREEN**, and until this module
existed the only thing the bot asked about one was *which leg am I on*:

* a leg marked ``drive_through`` treated ANY black screen as the tunnel (or
  the door) it was aiming at, so a shop clipped on the way to a tunnel mouth
  advanced the leg and moved ``CurrentArea`` into a zone the toon was never
  in -- live 2026-08-08, ``recordings/20260808-014904-flight``: the toon
  walked into Toontown Central's **Pet Shop**, 1.6 units off its doormat and
  70.7 units from the Loopy Lane tunnel, and the runner spent the rest of the
  run planning in Loopy Lane's coordinate frame;
* and a leg NOT marked ``drive_through`` treated every black screen as a
  wrong DOOR, so a tunnel walked into by accident got "turn round and walk
  out" asked to undo a journey.

The question both of those are guessing at is answerable, because the crossing
happens at a place and the game's own DNA says where every place is: the last
pose read off the screen before the blackout, against the zone's extracted
door and tunnel table (``data/world/<zone>.json``).  It is the same table and
the same reasoning as :func:`task_missions.wrong_door_reason`, generalised to
tunnels and to any leg.

Three rules, each measured over every zone crossing in ``recordings/`` (354
with an identifiable target; ``python -m tools.eval_entry_check`` reproduces
every number here, and ``docs/FAILURE_MODES.md`` FM-86 has the story):

**The target is an IDENTITY, not a point.**  Toontown Central's Toon HQ has
two door origins 26 units apart and both of them lead into Toon HQ, so a
plain nearest-point comparison calls half of its own arrivals a wrong door --
14 of them on disk.  The identity is the building NAME for a door and the
DESTINATION for a tunnel, and a door with no name gets one of its own
(``#<index>``) rather than sharing "nameless" with every other unnamed door
on the street.

**Nothing near enough is UNKNOWN, never "wrong".**  The pose is the last one
the SCREEN gave, which on a bad OCR patch can be seconds and tens of units
stale; ``MAX_GAP`` 20.0 refuses to name a crossing from such a pose.  Ten
crossings on disk fall here, every one of them legitimate, with staleness up
to 20 s -- and every one of the five real mistakes has its crossing named
within 9.8 units.

**The margin is what makes it safe to act on.**  A neighbour has to be
``MARGIN`` (6.0) units NEARER than anything belonging to the target before the
crossing is called wrong, which is ``WRONG_DOOR_MARGIN``'s measurement exactly:
the tightest extracted door pair in the game is 18.3 units, so this needs the
toon 3 units past the midpoint -- standing on the neighbour's doormat.  Scored
over the 339 legitimate crossings on disk it fires **0** times, and over the
five known mistakes it fires **5**.

Pure stdlib.  No graph, no world loader, no cv2: the table is handed in (see
``task_resolver.world_entrances``), which is what lets the detector unit-test
with no game and no data files.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import dist as _distance
from typing import Iterable, Optional, Sequence

Point = tuple[float, float]

DOOR = "door"
TUNNEL = "tunnel"

#: The crossing is the one the leg was aiming at (or close enough to it that
#: nothing may be concluded against it).  Carry on.
EXPECTED = "expected"
#: The crossing was at a DIFFERENT entrance, by more than :data:`MARGIN`.
WRONG = "wrong"
#: No pose, no table, or nothing within :data:`MAX_GAP` -- no opinion.  Every
#: caller treats this exactly as it behaved before this module existed.
UNKNOWN = "unknown"

#: How much NEARER a neighbouring entrance must be than the target's own
#: before the crossing is called wrong.  See ``task_missions.WRONG_DOOR_MARGIN``
#: for the door measurement; tunnels are far further apart than doors are.
MARGIN = 6.0

#: How far the last screen-read pose may be from an entrance and still name
#: it.  Beyond this the pose is stale (dead reckoning had already taken over,
#: or the panel had been unreadable for seconds) and the crossing is UNKNOWN.
MAX_GAP = 20.0

#: What the DNA's two-letter hood codes are called in English.  A closed
#: vocabulary -- there are six neighbourhoods and the Speedway, and the codes
#: are the game's own (``dest_hood`` on every extracted tunnel) -- and it earns
#: its place because a tunnel's own ``label`` is not a name a human can read:
#: Punchline Place's Donald's Dock tunnel is labelled ``dd``, and that word is
#: what a run that gave up there printed as the place it was stuck in.  A code
#: not in here keeps the label, which is what happened before this existed.
HOOD_NAMES = {
    "tt": "Toontown Central",
    "dd": "Donald's Dock",
    "dg": "Daisy Gardens",
    "mm": "Minnie's Melodyland",
    "br": "The Brrrgh",
    "dl": "Donald's Dreamland",
    "gs": "Goofy Speedway",
    "gz": "Chip 'n Dale's Acorn Acres",
}


@dataclass(frozen=True)
class Entrance:
    """One way out of a zone, as the extracted world knows it.

    ``point`` is the APPROACH (the standoff the toon actually stands on),
    never the door's own origin inside the wall -- the two name the same
    entrance on all 421 crossings on disk, but the approach is nearer the
    pose on 196 of them and the origin on 47, and the approach is the
    convention ``ResolvedDestination.door_point`` already uses.

    ``identity`` is what "the same entrance" means: two doors of one building
    share it, two doors of different buildings never do, and a tunnel's is its
    destination zone.
    """

    kind: str
    identity: str
    point: Point
    name: Optional[str] = None
    dest_key: Optional[str] = None

    @property
    def is_tunnel(self) -> bool:
        return self.kind == TUNNEL

    def describe(self) -> str:
        what = self.name or self.identity
        if self.is_tunnel:
            # The NAME first and the key only as a fallback: for a tunnel out
            # of the neighbourhood the name is "Donald's Dock" where the key
            # is ``dd_1100``, and this string is read by humans.
            return f"the tunnel to {what or self.dest_key}"
        return f"the door to {what}" if self.name else "an unnamed door"


@dataclass(frozen=True)
class Crossing:
    """What :func:`classify_crossing` concluded about one black screen."""

    verdict: str
    entrance: Optional[Entrance] = None
    detail: str = ""

    @property
    def wrong(self) -> bool:
        return self.verdict == WRONG

    @property
    def is_tunnel(self) -> bool:
        return self.entrance is not None and self.entrance.is_tunnel

    @property
    def dest_key(self) -> Optional[str]:
        return None if self.entrance is None else self.entrance.dest_key


def nearest_entrance(
    position: Optional[Point],
    entrances: Optional[Sequence[Entrance]],
    *,
    max_gap: float = MAX_GAP,
) -> Optional[Entrance]:
    """The entrance the toon was standing on, or None if none is near enough."""
    if position is None or not entrances:
        return None
    best = min(entrances, key=lambda e: _distance(position, e.point))
    if _distance(position, best.point) > max_gap:
        return None
    return best


def identity_at(
    point: Optional[Point],
    entrances: Optional[Sequence[Entrance]],
    *,
    max_gap: float = MAX_GAP,
) -> Optional[str]:
    """Which entrance a TARGET point names, by identity.

    The target arrives as a point rather than a name (a leg carries a graph
    node or an extracted approach, and the two disagree by up to 10 units),
    so the identity is read back off the table.  ``max_gap`` is generous for
    exactly that reason: a hand-placed tunnel node sits wherever the toon
    happened to be standing when it was recorded.
    """
    entrance = nearest_entrance(point, entrances, max_gap=max_gap)
    return None if entrance is None else entrance.identity


def classify_crossing(
    position: Optional[Point],
    entrances: Optional[Sequence[Entrance]],
    *,
    target_point: Optional[Point] = None,
    expects_entry: bool = True,
    margin: float = MARGIN,
    max_gap: float = MAX_GAP,
) -> Crossing:
    """Was this black screen the entrance the leg was driving into?

    ``expects_entry`` False is a leg that was walking to a WAYPOINT: no black
    screen it produces can be right, so the answer is WRONG whatever the
    geometry says -- but the geometry still gets to NAME the entrance, which
    is the difference between "turn round and walk out" and "you are in
    another zone now".

    UNKNOWN is the answer to every kind of not-knowing, and every caller must
    read it as "carry on as before": no pose, no table, no target, or a pose
    too far from anything to name.  Silence is the default because a false
    WRONG on a legitimate arrival costs the leg, while a missed one costs a
    walk in and back out.
    """
    crossed = nearest_entrance(position, entrances, max_gap=max_gap)
    if not expects_entry:
        # Nothing was being entered, so the fact of the transition settles it.
        where = crossed.describe() if crossed else "somewhere it cannot name"
        return Crossing(WRONG, crossed, f"the toon walked into {where}")
    if crossed is None:
        if position is None:
            return Crossing(UNKNOWN, None, "no pose was read before the blackout")
        if not entrances:
            return Crossing(UNKNOWN, None, "this zone has no extracted entrances")
        return Crossing(
            UNKNOWN,
            None,
            f"no entrance within {max_gap:.0f} units of "
            f"({position[0]:.1f}, {position[1]:.1f})",
        )
    if target_point is None:
        return Crossing(UNKNOWN, crossed, "the leg named no target point")
    target_identity = identity_at(target_point, entrances, max_gap=max_gap)
    if target_identity is None:
        # The leg is not driving at anything in this table (a waypoint leg
        # whose caller still said expects_entry, a target in another zone).
        # Compare the raw points instead, which is all the evidence there is.
        target_gap = _distance(position, target_point)
    else:
        if crossed.identity == target_identity:
            return Crossing(
                EXPECTED, crossed, f"crossed at {crossed.describe()}, as planned"
            )
        target_gap = min(
            _distance(position, e.point)
            for e in entrances
            if e.identity == target_identity
        )
    gap = _distance(position, crossed.point)
    if target_gap - gap < margin:
        return Crossing(
            EXPECTED,
            crossed,
            f"{crossed.describe()} is {gap:.1f} units away against the "
            f"target's {target_gap:.1f} -- too close to call",
        )
    return Crossing(
        WRONG,
        crossed,
        f"the toon crossed at {crossed.describe()} ({gap:.1f} units away), "
        f"not the one the leg was driving to ({target_gap:.1f} units away)",
    )


def doors_and_tunnels(world: dict) -> list[Entrance]:
    """Build the table from one parsed ``data/world/<zone>.json`` document.

    Lives here rather than in the loader so the CONVENTION -- approach points,
    per-door identities, a tunnel keyed on where it goes -- is written once,
    beside the rule that reads it.
    """
    rows: list[Entrance] = []
    for index, door in enumerate(world.get("doors") or ()):
        approach = door.get("approach")
        if not approach or len(approach) < 2:
            continue
        name = (door.get("building") or "").strip() or None
        rows.append(
            Entrance(
                kind=DOOR,
                # An UNNAMED door gets an identity of its own. Fifteen of
                # Toontown Central's landmarks have no title and five doors on
                # every street are nameless, and letting them share one would
                # make walking into one of them look like arriving at another.
                identity=name.lower() if name else f"#{index}",
                point=(float(approach[0]), float(approach[1])),
                name=name,
            )
        )
    home_hood = (world.get("hood") or "").lower()
    for tunnel in world.get("tunnels") or ():
        approach = tunnel.get("approach")
        if not approach or len(approach) < 2:
            continue
        dest = tunnel.get("dest_key")
        dest_hood = (tunnel.get("dest_hood") or "").lower()
        label = tunnel.get("label") or tunnel.get("name")
        rows.append(
            Entrance(
                kind=TUNNEL,
                identity=f"->{(dest or label or '?').lower()}",
                point=(float(approach[0]), float(approach[1])),
                # A tunnel that LEAVES the neighbourhood is named after where
                # it goes, because that string is what the stand-down prints:
                # Punchline Place's Donald's Dock tunnel is labelled ``dd``,
                # so a run that gave up there reported being stuck in "dd"
                # (live 2026-08-08, recordings/20260808-154249-flight) -- the
                # one line a human gets told. A tunnel that stays INSIDE the
                # hood keeps its label, which already names the street and is
                # the better answer: all three of Toontown Central's are
                # ``dest_hood: tt``, so a hood name there would call Loopy
                # Lane, Silly Street and Punchline Place the same thing.
                name=(
                    HOOD_NAMES.get(dest_hood, label)
                    if dest_hood and dest_hood != home_hood else label
                ),
                dest_key=dest,
            )
        )
    return rows


def summarise(entrances: Iterable[Entrance]) -> str:
    """One line naming a table, for the console when a verdict looks wrong."""
    rows = list(entrances)
    doors = sum(1 for e in rows if not e.is_tunnel)
    return f"{doors} doors + {len(rows) - doors} tunnels"
