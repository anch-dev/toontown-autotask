"""Who is in this fight, how hurt they are, and which of them died.

The battle-UI v2 answer to "the level of the cog" being the only thing a fight
could ever report.  One :class:`CogRoster` lives for one battle and is fed the
cog list off every frame that parsed one; it maintains a stable identity per
cog across rounds and publishes, at the end, exactly what
``battle_report``/``task_executor`` need: how many cogs were defeated, and what
they were.

Pure by construction -- stdlib only, and every input is duck-typed
(``level`` / ``health_fraction`` / ``hp`` / ``max_hp`` / ``bar_bbox`` /
``name``), exactly like :mod:`battle_report`.  It never captures, never clicks
and never imports cv2, so it tests against hand-written rosters with no game.

Three things are load-bearing.

**A cog's identity is its POSITION IN THE ROW, matched, not its index.**  The
roster is read left to right off the plates, so the index of a surviving cog
SHIFTS the moment one beside it dies -- index 1 of round 4 is index 2 of round
3.  Keying the tally on the raw index therefore double-counts one cog and loses
another.  What does not change is the left-to-right ORDER: cogs stand still in a
Toontown battle, and a dead one is removed rather than the rest re-arranging.
So each observation is aligned to the tracked roster as a monotone assignment
(:func:`align`) scored on level, name, hit points and bar position -- an
alignment, not a nearest-neighbour match, because the answer must stay in order.

**A cog is defeated by VANISHING, not by its bar reading empty.**  The bar is
~40 px wide, so at level 3 (20 hp) one hit point is two pixels and the last one
rounds however it likes; but a defeated cog's plate is gone from the frame
entirely.  The bar is what says *whether one more gag finishes it* -- a policy
question -- and the plate's absence is what says *it is dead*.

**An absence is only evidence on a frame that parsed a roster at all.**  During
an attack movie the plates leave the screen and ``read_cogs`` returns [] for
every cog at once; counting that as four deaths is the obvious bug.  So
:meth:`CogRoster.observe` ignores an empty roster outright, and a cog must be
missing from ``defeat_after`` consecutive NON-empty ones before it is called
dead.

What this deliberately does NOT do is attribute a defeat to whoever landed the
blow.  In a multi-toon battle another toon's gag kills cogs our policy never
targeted, and separating those needs per-toon damage tracking the reader does
not have.  A defeat here means "this cog died during this fight", which is also
what a Toontown task counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Optional, Sequence

# How many consecutive roster-bearing observations a cog must be missing from
# before it is called defeated.  Two, not one: a single frame can lose a plate
# to a camera swing or a gag animation passing in front of it, and a wrongly
# banked defeat is the expensive direction (it acks a task the toon has not
# finished).  Costs one tick of latency, which nothing is waiting on.
DEFEAT_AFTER = 2

# Alignment scores.  Named rather than inline because the balance between them
# is the whole behaviour: a NAME disagreement must outweigh everything else
# (two cogs of the same level are common; two with the same name in one battle
# are rare and matching them wrongly is invisible), and a position agreement
# must never outvote a level disagreement (the camera moves between rounds).
SCORE_NAME_SAME = 6.0
SCORE_NAME_DIFF = -8.0
SCORE_LEVEL_SAME = 3.0
SCORE_LEVEL_DIFF = -5.0
SCORE_POSITION_MAX = 1.5        # scaled by how close the bars are
SCORE_HP_MONOTONE = 0.5         # health only ever goes down
SCORE_HP_ROSE = -1.5
GAP_TRACKED = -1.5              # a tracked cog with no observation (died?)
GAP_OBSERVED = -2.5             # an observation with no tracked cog (joined?)
# How far apart two health bars may be and still look like the same cog, as a
# fraction of the frame width.  Generous: the battle camera drifts between
# rounds, so position is a tie-break, never a test.
POSITION_TOLERANCE = 0.14


def _get(obj: Any, name: str, default=None):
    value = getattr(obj, name, default)
    return default if value is None else value


def _bar_centre(cog: Any) -> Optional[float]:
    bar = getattr(cog, "bar_bbox", None)
    if not bar:
        centre = getattr(cog, "light_center", None)
        return float(centre[0]) if centre else None
    return float(bar[0]) + float(bar[2]) / 2.0


@dataclass
class TrackedCog:
    """One cog, followed across the rounds of a single battle."""

    key: int                                  # stable id for this battle
    level: Optional[int] = None
    name: Optional[str] = None
    name_confidence: float = 0.0
    department: Optional[str] = None
    max_hp: Optional[int] = None
    hp: Optional[int] = None
    health_fraction: Optional[float] = None
    bar_x: Optional[float] = None
    index: Optional[int] = None               # roster position when last seen
    alive: bool = True
    defeat_reason: str = ""
    observations: int = 0
    missing_streak: int = 0
    # Identity is expensive (a click, a panel read and a click to close), so the
    # controller asks once per cog and remembers the answer here -- including
    # the fact that it already tried and got nothing, which is what stops it
    # clicking the same unreadable plate every round.
    identity_attempts: int = 0
    # Did this cog WALK INTO the fight, or was it here when it started?  Set by
    # CogRoster._adopt.  A joiner always arrives on the LEFT, which is what
    # shifts every roster index below it -- so it is the event most likely to be
    # behind a downstream oddity, and worth naming in the log for that alone.
    joined: bool = False

    @property
    def identified(self) -> bool:
        return bool(self.name)

    def describe(self) -> str:
        who = self.name or f"cog {self.key}"
        lvl = f"L{self.level}" if self.level is not None else "L?"
        hp = f" {self.hp}/{self.max_hp}hp" if self.hp is not None and self.max_hp else ""
        return f"{who} {lvl}{hp}"


@dataclass(frozen=True)
class DefeatedCog:
    """What a defeat was, for whoever is counting them."""

    level: Optional[int] = None
    name: Optional[str] = None
    department: Optional[str] = None
    reason: str = ""

    def describe(self) -> str:
        who = self.name or "a cog"
        return f"{who} (L{self.level})" if self.level is not None else who


def _pair_score(tracked: TrackedCog, observed: Any, frame_width: float) -> float:
    """How much do these two look like the same cog?"""
    score = 0.0
    o_name = getattr(observed, "name", None)
    if tracked.name and o_name:
        score += SCORE_NAME_SAME if tracked.name == o_name else SCORE_NAME_DIFF
    o_level = getattr(observed, "level", None)
    if tracked.level is not None and o_level is not None:
        score += (SCORE_LEVEL_SAME if int(tracked.level) == int(o_level)
                  else SCORE_LEVEL_DIFF)
    o_x = _bar_centre(observed)
    if tracked.bar_x is not None and o_x is not None and frame_width > 0:
        gap = abs(tracked.bar_x - o_x) / frame_width
        score += SCORE_POSITION_MAX * max(0.0, 1.0 - gap / POSITION_TOLERANCE)
    o_hp = getattr(observed, "hp", None)
    if tracked.hp is not None and o_hp is not None:
        # Cogs do not heal in a Toontown battle, so a bar that came back FULLER
        # is evidence these are different cogs (one death and a left-shift looks
        # exactly like that).  One hit point of slack absorbs the rounding.
        score += (SCORE_HP_MONOTONE if int(o_hp) <= int(tracked.hp) + 1
                  else SCORE_HP_ROSE)
    return score


def align(tracked: Sequence[TrackedCog], observed: Sequence[Any],
          frame_width: float = 800.0) -> list[Optional[int]]:
    """Best ORDER-PRESERVING assignment of observations to tracked cogs.

    Returns a list parallel to ``observed`` holding, for each observation, the
    index into ``tracked`` it belongs to (or None: a cog that just joined the
    fight).  Order-preserving because the plates are read left to right and a
    Toontown battle never re-arranges its cogs -- so the alignment is a
    Needleman-Wunsch over two short sequences, not a nearest-neighbour match,
    and a cog that died in the middle costs one gap instead of shifting every
    identity after it by one.

    Both gaps are allowed and mean different things: an unmatched TRACKED cog
    may have been defeated, an unmatched OBSERVED one is a cog that walked into
    the battle.  Their penalties differ accordingly -- joining is the rarer
    event, so an unexplained extra observation should prefer to be explained as
    an existing cog that moved.
    """
    n, m = len(tracked), len(observed)
    if n == 0:
        return [None] * m
    if m == 0:
        return []
    neg = float("-inf")
    # best[i][j] = best score aligning tracked[:i] with observed[:j]
    best = [[neg] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            here = best[i][j]
            if here == neg:
                continue
            if i < n and j < m:
                s = here + _pair_score(tracked[i], observed[j], frame_width)
                if s > best[i + 1][j + 1]:
                    best[i + 1][j + 1], back[i + 1][j + 1] = s, ("match", i, j)
            if i < n:
                s = here + GAP_TRACKED
                if s > best[i + 1][j]:
                    best[i + 1][j], back[i + 1][j] = s, ("skip-tracked", i, j)
            if j < m:
                s = here + GAP_OBSERVED
                if s > best[i][j + 1]:
                    best[i][j + 1], back[i][j + 1] = s, ("skip-observed", i, j)
    out: list[Optional[int]] = [None] * m
    i, j = n, m
    while (i, j) != (0, 0):
        step = back[i][j]
        if step is None:            # unreachable in practice; fail open
            break
        kind, pi, pj = step
        if kind == "match":
            out[pj] = pi
        i, j = pi, pj
    return out


@dataclass
class CogRoster:
    """The cogs of ONE battle, tracked across its rounds.

    Feed it :meth:`observe` on every frame whose plates parsed; ask it
    :attr:`defeated` at the end.  :meth:`finish` closes the fight: a battle that
    ENDED is a battle with no cogs left in it, so on a win the survivors are
    defeats too (usually the killing blow, whose movie hides the plates, so it
    is never observed as a vanishing).
    """

    defeat_after: int = DEFEAT_AFTER
    frame_width: float = 800.0
    cogs: list[TrackedCog] = field(default_factory=list)
    observations: int = 0
    finished: bool = False
    # Did OUR TOON ever get a turn in this fight?  Set by the controller when a
    # gag panel (or the "waiting for other Toons" box that replaces it) is on
    # screen.  It is what :meth:`finish` requires before banking survivors --
    # see the live evidence in its docstring.
    fought: bool = False
    # Cogs adopted but not yet handed to the caller (see drain_new).
    _unreported: list[TrackedCog] = field(default_factory=list)
    _next_key: int = 0

    # -- reading -----------------------------------------------------------

    @property
    def alive(self) -> list[TrackedCog]:
        """Living cogs in LEFT-TO-RIGHT SCREEN order.

        Screen order, not insertion order, and the difference is load-bearing:
        :func:`align` is a MONOTONE assignment against the observed row, so the
        two sequences have to be ordered the same way or nothing lines up.

        Insertion order equals screen order only while cogs are adopted left to
        right -- true of the roster a battle opens with, and false the moment a
        cog JOINS on the left of one already tracked, since ``_adopt`` appends.
        The two orders then disagree for the rest of the fight, so every frame
        adopts a fresh duplicate of the joiner while the previous duplicate goes
        missing and is banked as a defeat.  Measured on a 2-cog fight whose
        joiner arrived on the left: **13 tracked cogs and 13 defeats**, i.e. a
        cog hunt's tally inflated six-fold.  Sorting here is the whole fix.

        **And that is the NORMAL case, not an edge one**: a cog joining a
        Toontown battle always arrives on the LEFT (user, 2026-08-07).  So this
        sort is on the hot path for every reinforced fight, and the
        joiner-on-the-right case -- which happened to be the one that worked --
        is the one that never occurs.

        ``bar_x`` is the cog's own health-bar centre, which is what "where it
        stands" means; a cog that has never had one sorts last, where the
        alignment's gap handling already deals with it.
        """
        return sorted(
            (c for c in self.cogs if c.alive),
            key=lambda c: (c.bar_x is None,
                           c.bar_x if c.bar_x is not None else 0.0,
                           c.key),
        )

    @property
    def dead(self) -> list[TrackedCog]:
        return [c for c in self.cogs if not c.alive]

    @property
    def defeated(self) -> tuple[DefeatedCog, ...]:
        return tuple(
            DefeatedCog(level=c.level, name=c.name, department=c.department,
                        reason=c.defeat_reason)
            for c in self.cogs if not c.alive
        )

    def by_index(self, index: Optional[int]) -> Optional[TrackedCog]:
        """The living cog currently at roster position ``index``."""
        if index is None:
            return None
        for cog in self.alive:
            if cog.index == index:
                return cog
        return None

    def describe(self) -> str:
        if not self.cogs:
            return "no cogs seen"
        alive = ", ".join(c.describe() for c in self.alive) or "none"
        dead = ", ".join(c.describe() for c in self.dead)
        out = f"alive: {alive}"
        if dead:
            out += f" | defeated: {dead}"
        return out

    # -- writing -----------------------------------------------------------

    def observe(self, cogs: Sequence[Any], *,
                frame_width: Optional[float] = None) -> None:
        """Take one frame's parsed roster.

        An EMPTY roster is ignored, not treated as "everyone died": the plates
        are world-attached and leave the frame together during every attack
        movie, so an empty read is almost always the camera rather than the
        battle.  It is also why the defeat rule counts consecutive NON-empty
        observations.
        """
        if self.finished or not cogs:
            return
        if frame_width:
            self.frame_width = float(frame_width)
        self.observations += 1
        living = self.alive
        assignment = align(living, cogs, self.frame_width)
        matched: set[int] = set()
        for position, (observed, slot) in enumerate(zip(cogs, assignment)):
            if slot is None:
                tracked = self._adopt(observed)
            else:
                tracked = living[slot]
                matched.add(slot)
            self._update(tracked, observed, position)
        for slot, tracked in enumerate(living):
            if slot in matched:
                continue
            tracked.missing_streak += 1
            if tracked.missing_streak >= self.defeat_after:
                tracked.alive = False
                tracked.index = None
                tracked.defeat_reason = "plate gone"

    def note_identity(self, cog: TrackedCog, *, name: Optional[str],
                      department: Optional[str] = None,
                      confidence: float = 0.0) -> None:
        """Record what the info panel said about ``cog`` (see the module note).

        The attempt is counted whether or not it produced a name, which is what
        keeps the controller from re-clicking a plate whose panel will not read.
        """
        cog.identity_attempts += 1
        if name:
            cog.name = name
            cog.name_confidence = float(confidence)
        if department:
            cog.department = department

    def finish(self, *, won: bool) -> None:
        """Close the fight.

        ``won`` means the battle ended with the toon still in place (the
        ``exited`` outcome, no RUN) -- a Toontown battle ends when its last cog
        is gone, so every survivor is a defeat that the killing blow's movie hid
        the plates for.  A fight that was RUN from, timed out or was never a
        battle at all closes with the survivors still alive, uncounted.

        **``won`` alone is not enough, and the first live run is why.**  A won
        fight leaves the toon in ACQUIRING with the battle's UI still on screen
        for a beat, so the runner's battle signal fires again and the SAME fight
        is entered two or three more times -- three consecutive `rounds=0`
        re-entries reporting the identical roster (`levels=2,2`, then
        `levels=2,1` on the next lap), each exiting on the coordinate probe and
        each banking the whole roster again.  Eight defeats were banked for two
        fights.  (That re-entry is not a v2 bug: v1 banks one phantom defeat per
        echo the same way, and only the per-cog tally made it legible.)

        ``fought`` is what separates them, and it is deliberately not
        "rounds > 0" -- FM-68 rejected that test for a good reason, since a real
        fight another toon finishes while ours is still choosing acts in no
        round at all.  But that toon DID have a gag panel in front of it.  An
        echo never does: every one of them logged "no legible gag panel in the
        battle".  So the question is whether our toon was ever offered a turn.
        """
        if self.finished:
            return
        self.finished = True
        if not won or not self.fought:
            return
        for cog in self.cogs:
            if cog.alive:
                cog.alive = False
                cog.index = None
                cog.defeat_reason = "battle ended"

    # -- internals ---------------------------------------------------------

    def _adopt(self, observed: Any) -> TrackedCog:
        cog = TrackedCog(key=self._next_key)
        self._next_key += 1
        # A cog adopted on the FIRST observation was already in the fight; one
        # adopted later WALKED IN.  The distinction is worth keeping because the
        # two mean different things to a watcher -- "who am I fighting" against
        # "the fight just got harder" -- and because a join is the event that
        # shifts every roster index, which is the thing most likely to be
        # blamed when something downstream looks wrong.
        cog.joined = self.observations > 1
        self.cogs.append(cog)
        self._unreported.append(cog)
        return cog

    def drain_new(self) -> list[TrackedCog]:
        """Cogs first seen since the last call, for the log and telemetry.

        Drained rather than pushed at a callback, so this module keeps having
        no opinion about logging and stays testable as a pure function of the
        rosters it was shown.
        """
        out, self._unreported = self._unreported, []
        return out

    def _update(self, tracked: TrackedCog, observed: Any, position: int) -> None:
        tracked.missing_streak = 0
        tracked.observations += 1
        tracked.index = position
        level = getattr(observed, "level", None)
        if level is not None:
            tracked.level = int(level)
        max_hp = getattr(observed, "max_hp", None)
        if max_hp is not None:
            tracked.max_hp = int(max_hp)
        hp = getattr(observed, "hp", None)
        if hp is not None:
            # Monotone by construction: cogs do not heal, so a bar that reads
            # fuller than last round is quantisation on a 40-px bar, not news.
            # Keeping the minimum makes "one more gag finishes it" a claim the
            # policy can act on rather than a number that flickers upward.
            tracked.hp = int(hp) if tracked.hp is None else min(tracked.hp, int(hp))
        frac = getattr(observed, "health_fraction", None)
        if frac is not None:
            tracked.health_fraction = float(frac)
        name = getattr(observed, "name", None)
        if name and not tracked.name:
            tracked.name = name
            tracked.name_confidence = float(_get(observed, "name_confidence", 0.0))
        dept = getattr(observed, "department", None)
        if dept and not tracked.department:
            tracked.department = dept
        x = _bar_centre(observed)
        if x is not None:
            tracked.bar_x = x


def annotate(cogs: Sequence[Any], roster: CogRoster) -> list[Any]:
    """Copy ``cogs`` with the roster's memory of each one stamped on.

    Two things travel: the remembered **name**/department, so a policy sees a
    named cog on every round after the identity click rather than only on the
    frame the panel was up; and the **roster key**, this cog's stable identity
    for the length of the battle.

    The key is what lets a policy keep hitting one cog until it falls.  It
    cannot use ``index`` for that -- the index is the position in the row, so it
    shifts when a neighbour dies or when a cog JOINS to the left, which is the
    side they always join on.  The key is stamped whenever the roster knows this
    cog AT ALL, including before it has a name, because a policy needs to commit
    to a target long before the identity click has got round to it.

    A copy, never a mutation: ``BattleState`` is also what the battle report
    reads back, and a name written onto a frame's own roster would make a
    remembered identity look like a fresh reading.
    """
    out = []
    for position, cog in enumerate(cogs):
        tracked = roster.by_index(position)
        if tracked is None:
            out.append(cog)
            continue
        try:
            out.append(replace(cog, name=tracked.name or getattr(cog, "name", None),
                               name_confidence=tracked.name_confidence,
                               department=(tracked.department
                                           or getattr(cog, "department", None)),
                               roster_key=tracked.key))
        except TypeError:           # not a dataclass (test fakes): leave it be
            out.append(cog)
    return out
